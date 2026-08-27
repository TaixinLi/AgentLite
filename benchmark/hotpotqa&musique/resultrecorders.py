import csv
import os


FIELDS = [
    "llm_model",
    "dataset",
    "avg_f1",
    "avg_acc",
    "avg_agent_steps",
    "avg_retrieval_steps",
    "num_tests",
    "f1",
    "acc",
    "question",
    "answer",
    "response",
    "search_mode",
    "device",
    "useddim",
    "index_path",
    "retrieve_model",
    "retrieve_ntop_k",
    "retrieve_method",
    "retrieve_effort",
    "rerank_model",
    "rerank_ntop_k",
    "rerank_method",
    "agent_steps",
    "agent_max_steps",
    "retrieval_steps",
    "execution",
]


class ResultRecorder:
    def __init__(
        self,
        result_path,
        llm_model,
        dataset,
        num_tests,
        search_mode,
        rag_config=None,
        agent=None,
    ):
        self.result_path = result_path
        self.llm_model = llm_model
        self.dataset = dataset
        self.num_tests = num_tests
        self.search_mode = search_mode
        self.rag_config = rag_config
        self.agent_max_steps = agent.max_exec_steps
        self.recorded_results = 0
        self.total_agent_steps = 0
        self.total_retrieval_steps = 0

    def _rag_value(self, name):
        if self.search_mode != "rag" or self.rag_config is None:
            return ""
        return getattr(self.rag_config, name, "")

    def _action_name(self, execution_step):
        if isinstance(execution_step, (tuple, list)) and execution_step:
            action = execution_step[0]
        else:
            action = execution_step
        return getattr(action, "name", "")

    def _agent_steps(self, execution):
        if isinstance(execution, str):
            return ""
        try:
            return len(execution)
        except TypeError:
            return ""

    def _retrieval_steps(self, execution):
        if isinstance(execution, str):
            return ""
        try:
            return sum(
                1 for step in execution
                if self._action_name(step) == "Wikipedia_Search"
            )
        except TypeError:
            return ""

    def record_result(
        self,
        f1,
        acc,
        avg_f1,
        avg_acc,
        question,
        answer,
        response,
        execution,
    ):
        agent_steps = self._agent_steps(execution)
        retrieval_steps = self._retrieval_steps(execution)
        self.recorded_results += 1
        self.total_agent_steps += agent_steps
        self.total_retrieval_steps += retrieval_steps
        avg_agent_steps = self.total_agent_steps / self.recorded_results
        avg_retrieval_steps = self.total_retrieval_steps / self.recorded_results

        writeheader_flag = not os.path.exists(self.result_path)
        with open(self.result_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if writeheader_flag:
                writer.writeheader()
            writer.writerow(
                {
                    "llm_model": self.llm_model,
                    "dataset": self.dataset,
                    "avg_f1": f"{avg_f1:.4f}",
                    "avg_acc": f"{avg_acc:.4f}",
                    "avg_agent_steps": f"{avg_agent_steps:.4f}",
                    "avg_retrieval_steps": f"{avg_retrieval_steps:.4f}",
                    "num_tests": self.num_tests,
                    "f1": f"{f1:.4f}",
                    "acc": f"{acc:.4f}",
                    "question": question,
                    "answer": answer,
                    "response": response,
                    "search_mode": self.search_mode,
                    "device": self._rag_value("device"),
                    "useddim": self._rag_value("useddim"),
                    "index_path": self._rag_value("index_path"),
                    "retrieve_model": self._rag_value("retrieve_model"),
                    "retrieve_ntop_k": self._rag_value("retrieve_ntop_k"),
                    "retrieve_method": self._rag_value("retrieve_method"),
                    "retrieve_effort": self._rag_value("retrieve_effort"),
                    "rerank_model": self._rag_value("rerank_model"),
                    "rerank_ntop_k": self._rag_value("rerank_ntop_k"),
                    "rerank_method": self._rag_value("rerank_method"),
                    "agent_steps": agent_steps,
                    "agent_max_steps": self.agent_max_steps,
                    "retrieval_steps": retrieval_steps,
                    "execution": execution,
                }
            )
