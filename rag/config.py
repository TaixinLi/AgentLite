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
    candidate_k: int = 100
    token_top_k: int = 64
    token_nprobe: int = 16
