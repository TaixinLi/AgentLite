from dataclasses import dataclass
from typing import Optional

@dataclass
class RAGConfig:
    index_path: str
    embed_model: str
    embed_device: str
    embed_useddim: int
    retrieve_ntop_k: int
    retrieve_method: str
