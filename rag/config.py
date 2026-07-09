from dataclasses import dataclass
from typing import Optional

@dataclass
class RAGConfig:
    index_path: str
    embed_model: str
    embed_dim: int
    retrieve_method: str
    context_mode: str
    top_k: int
    device: str
    cache_path: Optional[str] = None
    rerank_model: Optional[str] = None
    rerank_top_k: Optional[int] = 50
    rerank_cache_path: Optional[str] = None