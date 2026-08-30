import argparse
import json
import csv
import os
import re
import string
from collections import Counter
from datetime import datetime
from typing import List

import joblib
import numpy as np
import requests
from tqdm import tqdm
from resultrecorders import ResultRecorder
from timingrecorders import TimingRecorder, TimedAction, TimedLLM, FIELDS
from wikiesearchagents import WikiSearchAgent
from rag import RAGConfig, Retriever, RetrievalResult, build_method


from agentlite.actions import BaseAction, FinishAct, ThinkAct
from agentlite.actions.InnerActions import INNER_ACT_KEY
from agentlite.agents import BaseAgent
from agentlite.commons import AgentAct, TaskPackage
from agentlite.llm.agent_llms import BaseLLM, get_llm_backend
from agentlite.llm.LLMConfig import LLMConfig
from agentlite.logging.terminal_logger import AgentLogger



def download_file(url, filename):
    """
    Download a file from a URL and save it locally.
    """
    response = requests.get(url)
    response.raise_for_status()  # Check if the download was successful
    with open(filename, "wb") as f:
        f.write(response.content)
    print(f"Downloaded {filename}")


def load_hotpot_qa_data(level):
    """
    Load HotpotQA data for a given level. If data doesn't exist, download it.
    """
    file_path = f"./data/{level}.joblib"
    data_url = (
        f"https://github.com/salesforce/BOLAA/raw/main/hotpotqa_run/data/{level}.joblib"
    )

    if not os.path.exists(file_path):
        print(f"{level} data not found, downloading...")
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        download_file(data_url, file_path)
    # joblib requires python 3.10 or higher.
    # BOLAA .joblib files were pickled with older pandas; pandas 2.x moved
    # some index module paths (e.g. pandas.core.indexes.numeric). Register
    # shims so unpickling works across pandas versions.
    import sys as _sys
    import types as _types
    import pandas as _pd
    if "pandas.core.indexes.numeric" not in _sys.modules:
        _m = _types.ModuleType("pandas.core.indexes.numeric")
        for _n in ("NumericIndex", "Float64Index", "Int64Index", "UInt64Index"):
            setattr(_m, _n, getattr(_pd, _n, _pd.Index))
        _sys.modules["pandas.core.indexes.numeric"] = _m
    return joblib.load(file_path)


def normalize_answer(s):
    """
    Normalize answers for evaluation.
    """

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    """
    Compute the F1 score between prediction and ground truth answers.
    """
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0, 0, 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def run_hotpot_qa_retrieval(level="easy", rag_config=None, num_tests=None):
    """Measure ANN recall against exact cosine retrieval on HotpotQA queries."""
    with open(rag_config, "r") as f:
        config = RAGConfig(**json.load(f))

    if config.retrieve_method.lower() not in ("ivf", "ivfpq", "hnsw"):
        raise ValueError(f"Retrieval recall evaluation supports IVF, IVFPQ, and HNSW methods")

    ntop_k = config.retrieve_ntop_k
    method = build_method(config.retrieve_method, config.index_path, config.retrieve_effort)
    rerank_model = config.rerank_model
    rerank_ntop_k = config.rerank_ntop_k
    rerank_method = config.rerank_method
    candidate_k = int(rerank_ntop_k) if rerank_method else int(ntop_k)

    hotpot_data = load_hotpot_qa_data(level).reset_index(drop=True)
    if num_tests is not None:
        hotpot_data = hotpot_data.head(num_tests)
    questions = hotpot_data["question"].tolist()

    print("=" * 100)
    print("HotpotQA retrieval recall evaluation")
    print(f"Dataset level: {level}")
    print(f"Number of queries: {len(questions)}")
    print(f"Used dimension: {config.useddim}")
    print(f"Index path: {config.index_path}")
    print(f"Retrieve model: {config.retrieve_model}")
    print(f"Retrieve ntop-k: {config.retrieve_ntop_k}")
    print(f"Retrieve method: {config.retrieve_method}")
    if config.retrieve_method.lower() in ("ivf", "ivfpq"):
        print(f"IVF nprobe: {config.retrieve_effort}")
    elif config.retrieve_method.lower() == "hnsw":
        print(f"HNSW efSearch: {config.retrieve_effort}")
    print(f"Rerank model: {config.rerank_model}")
    print(f"Rerank ntop-k: {config.rerank_ntop_k}")
    print(f"Rerank method: {config.rerank_method}")

    golden_retriever = Retriever(
        device=config.device,
        useddim=config.useddim,
        index_path=config.index_path,
        retrieve_model=config.retrieve_model,
        retrieve_ntop_k=config.retrieve_ntop_k,
        retrieve_method="cosine",
        retrieve_effort=config.retrieve_effort,
        rerank_model=rerank_model,
        rerank_ntop_k=rerank_ntop_k,
        rerank_method=rerank_method,
    )

    recalls = []
    exact_matches = 0
    matched_total = 0
    golden_total = 0

    progress = tqdm(questions, desc="Testing retrieval recall")
    for question in progress:
        query_embedding = golden_retriever._embed_query(question)
        golden_indices, _ = golden_retriever.method.retrieve(None, query_embedding, golden_retriever._embeddings, ntop_k)
        tested_indices, tested_scores = method.retrieve(None, query_embedding, golden_retriever._embeddings, candidate_k)

        golden_ids = {golden_retriever._node_ids[index] for index in golden_indices}
        if rerank_method:
            candidate_ids = [golden_retriever._node_ids[index] for index in tested_indices]
            candidate_texts = golden_retriever._lookup_nns_texts(candidate_ids)
            candidates = [
                RetrievalResult(
                    node_id=node_id,
                    text=candidate_texts.get(node_id, ""),
                    score=float(score),
                    metadata={},
                )
                for node_id, score in zip(candidate_ids, tested_scores)
            ]
            reranked_results = golden_retriever._rerank(candidates, query=question, top_k=ntop_k)
            tested_ids = {result.node_id for result in reranked_results}
        else:
            tested_ids = {golden_retriever._node_ids[index] for index in tested_indices}
        matched = len(golden_ids & tested_ids)
        recall = matched / len(golden_ids) if golden_ids else 0.0

        recalls.append(recall)
        matched_total += matched
        golden_total += len(golden_ids)
        exact_matches += int(golden_ids == tested_ids)
        progress.set_postfix(mean_recall=f"{np.mean(recalls):.4f}")

    mean_recall = float(np.mean(recalls))
    print("=" * 100)
    print(f"Recall@{ntop_k}: {mean_recall:.4f}")
    print(f"Matched golden results: {matched_total}/{golden_total}")
    print(f"Exact top-{ntop_k} set matches: {exact_matches}/{len(questions)}")
    return mean_recall


def run_hotpot_qa_agent(level="easy", llm_name="gpt-3.5-turbo-16k-0613", agent_arch="react", search_mode="web", rag_config=None, num_tests=None, PROMPT_DEBUG_FLAG=False, TIMING_FLAG=False):
    """
    Test the WikiSearchAgent with a specified dataset level and LLM.
    """

    # build the rag configuration
    if search_mode == "rag":
        with open(rag_config, "r") as f:
            data = json.load(f)
        rag_config = RAGConfig(**data)
    # build the search agent
    llm_config = LLMConfig({"llm_name": llm_name, "temperature": 0.0})
    # running xlam 
    if llm_name in ["xlam", "xlam_v2"]:
        llm_config = LLMConfig(
            {
                "llm_name": llm_name, 
                "temperature": 0.0, 
                "base_url": "http://localhost:8000/v1",
                "api_key": "EMPTY"
            }
        )
    if llm_name in ["glm-5.2"]:
        llm_config = LLMConfig(
            {
                "llm_name": "zai-org/GLM-5.2",
                "temperature": 0.0,
                "base_url": "https://api.siliconflow.cn/v1",
                "api_key": os.environ.get("SILICONFLOW_API_KEY", "EMPTY"),
                "max_tokens": 1024,
            }
        )
    if llm_name in ["llama-3.2-3b-instruct", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-35b-a3b", "qwen3.5-122b-a10b"]:
        llm_config = LLMConfig(
            {
                "llm_name": llm_name, 
                "temperature": 0.0, 
                "base_url": "http://127.0.0.1:8081/v1",
                "api_key": "EMPTY"
            }
        )
    if TIMING_FLAG:
        timing_recorder = TimingRecorder(llama_log_path="./llama.log")
        llm = TimedLLM(get_llm_backend(llm_config), timing_recorder)
        agent = WikiSearchAgent(llm=llm, agent_arch=agent_arch, search_mode=search_mode, rag_config=rag_config, PROMPT_DEBUG_FLAG=PROMPT_DEBUG_FLAG)
        agent.actions = [TimedAction(action, timing_recorder) for action in agent.actions]
    else:
        llm = get_llm_backend(llm_config)
        agent = WikiSearchAgent(llm=llm, agent_arch=agent_arch, search_mode=search_mode, rag_config=rag_config, PROMPT_DEBUG_FLAG=PROMPT_DEBUG_FLAG)
    # add several demo trajectories to the search agent for the HotPotQA benchmark
    hotpot_data = load_hotpot_qa_data(level)
    hotpot_data = hotpot_data.reset_index(drop=True)
    if num_tests is not None:
        hotpot_data = hotpot_data.head(num_tests)
    task_instructions = [
        (row["question"], row["answer"]) for _, row in hotpot_data.iterrows()
    ]
    f1_list, correct, results = [], 0, {}
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = f"results/{agent_arch}_{llm_name}_hotpotqa_result_{level}_{timestamp}.csv"
    timing_path = f"results/{agent_arch}_{llm_name}_hotpotqa_timing_{level}_{timestamp}.csv"
    result_recorder = ResultRecorder(result_path=result_path, llm_model=llm_name, dataset=level, num_tests=num_tests, search_mode=search_mode, rag_config=rag_config, agent=agent)
    for task_id, (test_task, answer) in enumerate(tqdm(task_instructions, desc="Processing")):
        test_task_pack = TaskPackage(instruction=test_task)
        if TIMING_FLAG:
            timing_recorder.record_task_begin(task_id)
        response = agent(test_task_pack)
        if TIMING_FLAG:
            timing_recorder.record_task_end()
        execution = agent.short_term_memory.get_action_chain(task=test_task_pack)
        f1, _, _ = f1_score(response, answer)
        f1_list.append(f1)
        acc = int(response == answer)
        correct += acc
        results[test_task] = (response, answer)

        avg_f1 = np.mean(f1_list)
        avg_acc = correct / (task_id + 1)
        
        result_recorder.record_result(f1=f1, acc=acc, avg_f1=avg_f1, avg_acc=avg_acc, question=test_task, answer=answer, response=response, execution=execution)
        if TIMING_FLAG:
            writeheader_flog = not os.path.exists(timing_path)
            with open(timing_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                if writeheader_flog:
                    writer.writeheader()
                writer.writerows(timing_recorder.steps)
            
    return avg_f1, avg_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Search Agent on the HotPotQA Benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--level",
        type=str,
        choices=["easy", "medium", "hard"],
        default="medium",
        help="Difficulty level of the dataset.",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="gpt-3.5-turbo-16k-0613",
        help="Name of the language model",
    )
    parser.add_argument(
        "--agent_arch",
        type=str,
        choices=["react", "act", "planact", "planreact", "zs", "zst"],
        default="react",
        help="agent reasoning type",
    )
    parser.add_argument(
        "--search_mode",
        type=str,
        choices=["web", "rag"],
        default="web",
        help="Use online Wikipedia API or local RAG retrieval.",
    )
    parser.add_argument(
        "--rag_config",
        type=str,
        default=None,
        help="Path to a JSON file containing local RAG configuration.",
    )
    parser.add_argument(
        "--num_tests",
        type=int,
        default=None,
        help="Number of HotpotQA samples to evaluate.",
    )
    parser.add_argument(
        "--timing",
        action='store_true',
        help="record timing flag",
    )
    parser.add_argument(
        "--debug",
        action='store_true',
        help="debug flag",
    )
    parser.add_argument(
        "--recall",
        action="store_true",
        help="evaluate retrieval recall against exact cosine without running the agent",
    )
    args = parser.parse_args()

    if args.recall:
        run_hotpot_qa_retrieval(level=args.level, rag_config=args.rag_config, num_tests=args.num_tests)
    else:
        f1, acc = run_hotpot_qa_agent(level=args.level, llm_name=args.llm, agent_arch=args.agent_arch, search_mode=args.search_mode, rag_config=args.rag_config, num_tests=args.num_tests, PROMPT_DEBUG_FLAG=args.debug, TIMING_FLAG=args.timing)
        print(
            f"{'+'*100}\nLLM model: {args.llm}, Dataset: {args.level}, Result: F1-Score = {f1:.4f}, Accuracy = {acc:.4f}"
        )
