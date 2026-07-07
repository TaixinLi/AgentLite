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
    "perstep_time_ms",
    "prefill_total_time_ms",
    "decode_total_time_ms",
    "tool_total_time_ms",
    "llm_total_time_ms",
    "pertask_time_ms",
]


def parse_llama_timing(llama_log_text):
    prefill_matches = re.findall(r"prompt eval time\s*=\s*([0-9.]+)\s*ms", llama_log_text)
    decode_matches = re.findall(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms", llama_log_text)
    total_matches = re.findall(r"total time\s*=\s*([0-9.]+)\s*ms", llama_log_text)

    prefill_time_ms = float(prefill_matches[-1]) if prefill_matches else ""
    decode_time_ms = float(decode_matches[-1]) if decode_matches else ""
    llm_time_ms = float(total_matches[-1]) if total_matches else ""

    return prefill_time_ms, decode_time_ms, llm_time_ms


class TimingRecorder:
    def __init__(self, llama_log_path=None):
        self.llama_log_path = llama_log_path
        self.steps = []

    def record_task_begin(self, task_id):
        self.steps = []
        self.task_id = task_id
        self.task_start_time = time.perf_counter()

    def record_llm_begin(self):
        self.step_start_time = time.perf_counter()
        self.record_llm_offset = os.path.getsize(self.llama_log_path)

    def record_llm_end(self):
        with open(self.llama_log_path, "r", errors="ignore") as f:
            f.seek(self.record_llm_offset)
            llama_log_text = f.read()
        prefill_time_ms, decode_time_ms, llm_time_ms = parse_llama_timing(llama_log_text)
        self.steps.append(
            {
                "task_id": self.task_id,
                "step_id": len(self.steps),
                "action": "",
                "prefill_time_ms": prefill_time_ms,
                "decode_time_ms": decode_time_ms,
                "tool_time_ms": 0,
                "llm_time_ms": llm_time_ms,
            }
        )

    def record_action_begin(self):
        self.action_start_time = time.perf_counter()
    
    def record_action_end(self, action_name):
        self.steps[-1]["action"] = action_name
        if action_name == "Wikipedia_Search":
            self.steps[-1]["tool_time_ms"] = (time.perf_counter() - self.action_start_time) * 1000
        self.steps[-1]["perstep_time_ms"] = (time.perf_counter() - self.step_start_time) * 1000

    def record_task_end(self):
        prefill_total_time_ms = sum(step["prefill_time_ms"] for step in self.steps)
        decode_total_time_ms = sum(step["decode_time_ms"] for step in self.steps)
        tool_total_time_ms = sum(step["tool_time_ms"] for step in self.steps)
        llm_total_time_ms = sum(step["llm_time_ms"] for step in self.steps)
        pertask_time_ms = (time.perf_counter() - self.task_start_time) * 1000
        for step in self.steps:
            step["prefill_total_time_ms"] = prefill_total_time_ms
            step["decode_total_time_ms"] = decode_total_time_ms
            step["tool_total_time_ms"] = tool_total_time_ms
            step["llm_total_time_ms"] = llm_total_time_ms
            step["pertask_time_ms"] = pertask_time_ms


class TimedLLM:
    def __init__(self, llm, timing_recorder):
        self.llm = llm
        self.timing_recorder = timing_recorder

    def __getattr__(self, name):
        return getattr(self.llm, name)

    def run(self, prompt):
        self.timing_recorder.record_llm_begin()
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

    def __call__(self, **kwargs):
        self.timing_recorder.record_action_begin()
        observation = self.action(**kwargs)
        self.timing_recorder.record_action_end(self.action_name)
        return observation
