import argparse
import json
import csv
import os
import re
import string
import zipfile
from collections import Counter
from datetime import datetime
from typing import List

from tqdm import tqdm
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
    import gdown

    gdown.download(id=url, output=filename, quiet=False)
    print(f"Downloaded {filename}")


def load_musique_data(split="dev", dataset="ans"):
    """
    Load MuSiQue data for a given split. If data does not exist, download it.
    """
    archive_path = "./data/musique_v1.0.zip"
    file_path = f"./data/musique_{dataset}_v1.0_{split}.jsonl"
    data_url = "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
    
    if not os.path.exists(file_path):
        print(f"MuSiQue {dataset} {split} data not found, downloading...")
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        download_file(data_url, archive_path)
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(".")

    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def normalize_answer(s):
    """
    Normalize answers for evaluation. Same logic as HotpotQA.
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


def best_f1_score(prediction, answers):
    """
    Compute the best F1 score across MuSiQue's answer aliases.
    """
    best_f1, best_precision, best_recall = 0, 0, 0
    for answer in answers:
        f1, precision, recall = f1_score(prediction, answer)
        if f1 > best_f1:
            best_f1, best_precision, best_recall = f1, precision, recall
    return best_f1, best_precision, best_recall


def exact_match(prediction, answers):
    """
    Check exact match across MuSiQue's answer aliases.
    """
    prediction = normalize_answer(prediction)
    return any(prediction == normalize_answer(answer) for answer in answers)


def run_musique_agent(split="dev", dataset="ans", llm_name="gpt-3.5-turbo-16k-0613", agent_arch="react", search_mode="web", rag_config=None, num_tests=None, PROMPT_DEBUG_FLAG=False, TIMING_FLAG=False):
    """
    Test the WikiSearchAgent with a specified MuSiQue split and LLM.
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
    # Reuse the HotPotQA search agent
    musique_data = load_musique_data(split=split, dataset=dataset)
    if num_tests is not None:
        musique_data = musique_data[:num_tests]
    task_instructions = [
        (row["question"], row["answer"], row.get("answer_aliases", [])) for row in musique_data
    ]
    f1_list, correct, results = [], 0, {}
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = f"results/{agent_arch}_{llm_name}_musique_result_{dataset}_{split}_{timestamp}.csv"
    timing_path = f"results/{agent_arch}_{llm_name}_musique_timing_{dataset}_{split}_{timestamp}.csv"
    for task_id, (test_task, answer, answer_aliases) in enumerate(tqdm(task_instructions, desc="Processing")):
        answers = [answer] + [alias for alias in answer_aliases if alias != answer]
        test_task_pack = TaskPackage(instruction=test_task)
        if TIMING_FLAG:
            timing_recorder.record_task_begin(task_id)
        response = agent(test_task_pack)
        if TIMING_FLAG:
            timing_recorder.record_task_end()
        execution = agent.short_term_memory.get_action_chain(task=test_task_pack)
        f1, _, _ = best_f1_score(response, answers)
        f1_list.append(f1)
        correct += int(exact_match(response, answers))
        results[test_task] = (response, answer)

        avg_f1 = sum(f1_list) / len(f1_list)
        acc = correct / len(task_instructions)
        
        dump_str = f"{test_task}\t{answer}\t{response}\t{f1:.4f}\t{acc:.4f}\t{execution}\n"
        with open(result_path, "a") as f:
            f.write(dump_str)
        if TIMING_FLAG:
            writeheader_flog = not os.path.exists(timing_path)
            with open(timing_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                if writeheader_flog:
                    writer.writeheader()
                writer.writerows(timing_recorder.steps)
            
    return avg_f1, acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test Search Agent on the MuSiQue Benchmark"
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "dev", "test"],
        default="dev",
        help="Dataset split.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["ans", "full"],
        default="ans",
        help="MuSiQue dataset variant.",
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
        help="Number of MuSiQue samples to evaluate.",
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

    f1, acc = run_musique_agent(split=args.split, dataset=args.dataset, llm_name=args.llm, agent_arch=args.agent_arch, search_mode=args.search_mode, rag_config=args.rag_config, num_tests=args.num_tests, PROMPT_DEBUG_FLAG=args.debug, TIMING_FLAG=args.timing)
    print(
        f"{'+'*100}\nLLM model: {args.llm}, Dataset: {args.dataset}-{args.split}, Result: F1-Score = {f1:.4f}, Accuracy = {acc:.4f}"
    )
