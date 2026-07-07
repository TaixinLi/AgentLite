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