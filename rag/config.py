from dataclasses import dataclass
from typing import Optional

@dataclass
class RAGConfig:
    device: str
    useddim: int
    index_path: str
    retrieve_model: str
    retrieve_ntop_k: int
    retrieve_effort: int = 128
    retrieve_method: str
    rerank_model: Optional[str] = None
    rerank_ntop_k: Optional[int] = None
    rerank_method: Optional[str] = None
