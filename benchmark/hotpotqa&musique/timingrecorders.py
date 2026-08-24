import os
import re
import time


FIELDS = [
    "task_id",
    "step_id",
    "action",
    "prefill_time_ms",
    "decode_time_ms",
    "tool_time_ms",
    "llm_time_ms",
    "prefill_tokens",
    "prefill_cached_tokens",
    "prefill_effective_tokens",
    "decode_tokens",
    "max_new_tokens",
    "query",
    "query_chars",
    "observation_chars",
    "query_encode_time_ms",
    "query_search_time_ms",
    "query_load_text_time_ms",
    "query_rerank_time_ms",
    "corpus_size",
    "perstep_time_ms",
    "prefill_total_time_ms",
    "decode_total_time_ms",
    "tool_total_time_ms",
    "llm_total_time_ms",
    "query_encode_total_time_ms",
    "query_search_total_time_ms",
    "query_load_text_total_time_ms",
    "query_rerank_total_time_ms",
    "pertask_time_ms",
]


def parse_llama_timing(llama_log_text):
    checkpoint_matches = re.findall(r"restored context checkpoint\s*\([^)]*n_past\s*=\s*([0-9]+)", llama_log_text)
    prefill_matches = re.findall(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens", llama_log_text)
    decode_matches = re.findall(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens", llama_log_text)
    total_matches = re.findall(r"total time\s*=\s*([0-9.]+)\s*ms", llama_log_text)

    prefill_time_ms = float(prefill_matches[-1][0]) if prefill_matches else 0.0
    prefill_cached_tokens = int(checkpoint_matches[-1]) if checkpoint_matches else 0
    prefill_effective_tokens = int(prefill_matches[-1][1]) if prefill_matches else 0
    prefill_tokens = prefill_cached_tokens + prefill_effective_tokens
    decode_time_ms = float(decode_matches[-1][0]) if decode_matches else 0.0
    decode_tokens = int(decode_matches[-1][1]) if decode_matches else 0
    llm_time_ms = float(total_matches[-1]) if total_matches else 0.0

    return (
        prefill_time_ms,
        decode_time_ms,
        llm_time_ms,
        prefill_tokens,
        prefill_cached_tokens,
        prefill_effective_tokens,
        decode_tokens,
    )


class TimingRecorder:
    def __init__(self, llama_log_path=None):
        self.llama_log_path = llama_log_path
        self.steps = []
        self.retrieval_timing = {}

    def record_task_begin(self, task_id):
        self.steps = []
        self.retrieval_timing = {}
        self.task_id = task_id
        self.task_start_time = time.perf_counter()

    def record_llm_begin(self, max_new_tokens=""):
        self.max_new_tokens = max_new_tokens
        self.step_start_time = time.perf_counter()
        self.record_llm_offset = os.path.getsize(self.llama_log_path)

    def record_llm_end(self):
        with open(self.llama_log_path, "r", errors="ignore") as f:
            f.seek(self.record_llm_offset)
            llama_log_text = f.read()
        (
            prefill_time_ms,
            decode_time_ms,
            llm_time_ms,
            prefill_tokens,
            prefill_cached_tokens,
            prefill_effective_tokens,
            decode_tokens,
        ) = parse_llama_timing(llama_log_text)
        self.steps.append(
            {
                "task_id": self.task_id,
                "step_id": len(self.steps),
                "action": "",
                "prefill_time_ms": prefill_time_ms,
                "decode_time_ms": decode_time_ms,
                "tool_time_ms": 0,
                "llm_time_ms": llm_time_ms,
                "prefill_tokens": prefill_tokens,
                "prefill_cached_tokens": prefill_cached_tokens,
                "prefill_effective_tokens": prefill_effective_tokens,
                "decode_tokens": decode_tokens,
                "max_new_tokens": self.max_new_tokens,
                "query": "",
                "query_chars": 0,
                "observation_chars": 0,
                "query_encode_time_ms": 0,
                "query_search_time_ms": 0,
                "query_load_text_time_ms": 0,
                "query_rerank_time_ms": 0,
                "corpus_size": "",
            }
        )

    def record_action_begin(self):
        self.retrieval_timing = {}
        self.action_start_time = time.perf_counter()

    def record_retrieval_timing(
        self,
        query_encode_time_ms=0,
        query_search_time_ms=0,
        query_load_text_time_ms=0,
        query_rerank_time_ms=0,
        corpus_size="",
    ):
        self.retrieval_timing = {
            "query_encode_time_ms": query_encode_time_ms,
            "query_search_time_ms": query_search_time_ms,
            "query_load_text_time_ms": query_load_text_time_ms,
            "query_rerank_time_ms": query_rerank_time_ms,
            "corpus_size": corpus_size,
        }
    
    def record_action_end(self, action_name, query="", observation=""):
        query = "" if query is None else str(query)
        observation = "" if observation is None else str(observation)
        self.steps[-1]["action"] = action_name
        self.steps[-1]["query"] = query
        self.steps[-1]["query_chars"] = len(query)
        self.steps[-1]["observation_chars"] = len(observation)
        self.steps[-1].update(self.retrieval_timing)
        self.retrieval_timing = {}
        if action_name == "Wikipedia_Search":
            self.steps[-1]["tool_time_ms"] = (time.perf_counter() - self.action_start_time) * 1000
        self.steps[-1]["perstep_time_ms"] = (time.perf_counter() - self.step_start_time) * 1000

    def record_task_end(self):
        prefill_total_time_ms = sum(step["prefill_time_ms"] for step in self.steps)
        decode_total_time_ms = sum(step["decode_time_ms"] for step in self.steps)
        tool_total_time_ms = sum(step["tool_time_ms"] for step in self.steps)
        llm_total_time_ms = sum(step["llm_time_ms"] for step in self.steps)
        query_encode_total_time_ms = sum(step["query_encode_time_ms"] for step in self.steps)
        query_search_total_time_ms = sum(step["query_search_time_ms"] for step in self.steps)
        query_load_text_total_time_ms = sum(step["query_load_text_time_ms"] for step in self.steps)
        query_rerank_total_time_ms = sum(step["query_rerank_time_ms"] for step in self.steps)
        pertask_time_ms = (time.perf_counter() - self.task_start_time) * 1000
        for step in self.steps:
            step["prefill_total_time_ms"] = prefill_total_time_ms
            step["decode_total_time_ms"] = decode_total_time_ms
            step["tool_total_time_ms"] = tool_total_time_ms
            step["llm_total_time_ms"] = llm_total_time_ms
            step["query_encode_total_time_ms"] = query_encode_total_time_ms
            step["query_search_total_time_ms"] = query_search_total_time_ms
            step["query_load_text_total_time_ms"] = query_load_text_total_time_ms
            step["query_rerank_total_time_ms"] = query_rerank_total_time_ms
            step["pertask_time_ms"] = pertask_time_ms


class TimedLLM:
    def __init__(self, llm, timing_recorder):
        self.llm = llm
        self.timing_recorder = timing_recorder

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def run(self, prompt):
        self.timing_recorder.record_llm_begin(max_new_tokens=getattr(self.llm, "max_tokens", ""))
        response = self.llm.run(prompt)
        self.timing_recorder.record_llm_end()
        return response

    def __call__(self, prompt):
        return self.run(prompt)


class TimedAction:
    def __init__(self, action, timing_recorder):
        self.action = action
        self.action_name = action.action_name
        self.action_desc = action.action_desc
        self.params_doc = action.params_doc
        self.timing_recorder = timing_recorder
        if hasattr(self.action, "retriever"):
            self.action.retriever.timing_recorder = timing_recorder

    def __call__(self, **kwargs):
        query = kwargs.get("query", "") if self.action_name == "Wikipedia_Search" else ""
        self.timing_recorder.record_action_begin()
        observation = self.action(**kwargs)
        self.timing_recorder.record_action_end(self.action_name, query=query, observation=observation)
        return observation
