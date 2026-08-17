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
from rag import RAGConfig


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
    if llm_name in ["llama-3.2-3b-instruct", "qwen3.5-4b", "qwen3.5-9b", "qwen3.5-35b-a3b"]:
        llm_config = LLMConfig(
            {
                "llm_name": llm_name, 
                "temperature": 0.0, 
                "base_url": os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
                "api_key": "EMPTY"
            }
        )
    if TIMING_FLAG:
        timing_recorder = TimingRecorder(
            llama_log_path=os.environ.get("LLAMA_LOG_PATH", "./llama.log")
        )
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
    _results_dir = os.environ.get("PROFILE_DIR", "results")
    os.makedirs(_results_dir, exist_ok=True)
    result_path = f"{_results_dir}/{agent_arch}_{llm_name}_hotpotqa_result_{level}_{timestamp}.csv"
    timing_path = f"{_results_dir}/{agent_arch}_{llm_name}_hotpotqa_timing_{level}_{timestamp}.csv"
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
            with open(timing_path, "a", newline="") as f:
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
    args = parser.parse_args()

    f1, acc = run_hotpot_qa_agent(level=args.level, llm_name=args.llm, agent_arch=args.agent_arch, search_mode=args.search_mode, rag_config=args.rag_config, num_tests=args.num_tests, PROMPT_DEBUG_FLAG=args.debug, TIMING_FLAG=args.timing)
    print(
        f"{'+'*100}\nLLM model: {args.llm}, Dataset: {args.level}, Result: F1-Score = {f1:.4f}, Accuracy = {acc:.4f}"
    )
