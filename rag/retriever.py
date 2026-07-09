import json
from typing import Dict, List, Optional, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievalResult:
    node_id: str
    text: str
    score: float
    metadata: Dict[str, str]


class RetrievalStrategy:
    name = "base"

    def retrieve(self, query_embedding, document_embeddings, top_k: int):
        raise NotImplementedError


class CosineSimilarityStrategy(RetrievalStrategy):
    name = "cosine"

    def retrieve(self, query_embedding, document_embeddings, top_k: int):
        import torch
        import torch.nn.functional as F

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.unsqueeze(0)
        query_embedding = F.normalize(query_embedding.to(torch.float32), p=2, dim=1)
        document_embeddings = F.normalize(document_embeddings.to(torch.float32), p=2, dim=1)
        scores = torch.matmul(document_embeddings, query_embedding.squeeze(0))
        top_k = min(top_k, scores.shape[0])
        values, indices = torch.topk(scores, k=top_k)
        return indices.cpu().tolist(), values.cpu().tolist()


class FaissStrategy(RetrievalStrategy):
    """Base for FAISS-backed strategies. Holds a built faiss index; ignores
    document_embeddings since vectors live inside the faiss index."""
    name = "faiss"

    def __init__(self, index):
        self.index = index

    def retrieve(self, query_embedding, document_embeddings, top_k: int):
        import numpy as np
        import faiss
        q = query_embedding
        if hasattr(q, "cpu"):
            q = q.cpu().numpy()
        q = np.asarray(q, dtype="float32")
        if q.ndim == 1:
            q = q.reshape(1, -1)
        # index stores L2-normalized vectors; normalize query the same way.
        faiss.normalize_L2(q)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        scores = scores[0].tolist()
        indices = indices[0].tolist()
        pairs = [(int(i), float(sc)) for i, sc in zip(indices, scores) if i >= 0]
        if not pairs:
            return [], []
        idxs, scs = zip(*pairs)
        return list(idxs), list(scs)


class IVFStrategy(FaissStrategy):
    name = "ivf"

    def __init__(self, index, nprobe=128):
        super().__init__(index)
        index.nprobe = nprobe


class IVFPQStrategy(FaissStrategy):
    name = "ivfpq"

    def __init__(self, index, nprobe=128):
        super().__init__(index)
        index.nprobe = nprobe


class HNSWStrategy(FaissStrategy):
    name = "hnsw"

    def __init__(self, index, ef_search=128):
        super().__init__(index)
        index.hnsw.efSearch = ef_search


def build_strategy(name: str) -> RetrievalStrategy:
    """Return a strategy instance. For faiss strategies (ivf/ivfpq/hnsw) this
    returns None as a placeholder; Retriever.__init__ builds the real strategy
    after loading the faiss index file (it needs the index object to construct)."""
    if not name:
        raise ValueError("Retrieval strategy must be provided.")
    normalized = name.lower()
    if normalized == "cosine":
        return CosineSimilarityStrategy()
    if normalized in ("ivf", "ivfpq", "hnsw"):
        return None
    raise ValueError(f"Unsupported retrieval strategy: {name}")


def _load_faiss_strategy(index_dir, method: str) -> FaissStrategy:
    """Load the faiss index for `method` from {index_dir}/faiss/{method}.index
    and return the matching strategy."""
    import faiss
    from pathlib import Path
    index_path = Path(index_dir) / "faiss" / f"{method}.index"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Missing faiss index for strategy '{method}': {index_path}. "
            f"Build it first with build_faiss_index.py."
        )
    index = faiss.read_index(str(index_path))
    if method == "ivf":
        return IVFStrategy(index)
    if method == "ivfpq":
        return IVFPQStrategy(index)
    if method == "hnsw":
        return HNSWStrategy(index)
    raise ValueError(f"Unknown faiss strategy: {method}")


class Retriever:
    """
    Local Wikipedia retriever backed by precomputed embeddings.
    """

    def __init__(
        self,
        index_path: str,
        embed_model: str,
        embed_dim: int,
        retrieve_method: str,
        context_mode: str,
        top_k: int,
        device: str,
        cache_path: Optional[str] = None,
        rerank_model: Optional[str] = None,
        rerank_top_k: Optional[int] = 50,
        rerank_cache_path: Optional[str] = None,
    ) -> None:
        self.index_dir = Path(index_path)
        self._method = retrieve_method.lower() if retrieve_method else "cosine"
        self.strategy = build_strategy(retrieve_method)
        # For faiss strategies, build_strategy returns a placeholder None because
        # the strategy needs the loaded faiss index. Load it now.
        if self.strategy is None:
            self.strategy = _load_faiss_strategy(self.index_dir, self._method)
        self.embed_model_name = embed_model
        self.embedding_dim = int(embed_dim)
        self.cache_dir = cache_path
        self.rerank_model = rerank_model
        self.rerank_top_k = int(rerank_top_k) if rerank_top_k else 50
        self.rerank_cache_path = rerank_cache_path
        self._reranker = None
        self.top_k = int(top_k)
        self.device = device
        self.text_lookup = context_mode

        self._torch = None
        self._embedder = None
        self._node_ids: List[str] = []
        self._embeddings = None
        self._metadata_by_id: Optional[Dict[str, Dict[str, str]]] = None
        self._text_cache: Optional[Dict[str, str]] = None

        self._load_vectors()

    def _require_torch(self):
        if self._torch is not None:
            return self._torch
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "RAG mode requires torch. Install it in the agentlite environment "
                "before using WikipediaSearch(mode='rag')."
            ) from exc
        self._torch = torch
        return torch

    def _load_vectors(self) -> None:
        torch = self._require_torch()
        vector_path = self.index_dir / "rag_vector_cache_float16.pt"
        if not vector_path.is_file():
            raise FileNotFoundError(f"Missing vector cache: {vector_path}")
        vector_cache = torch.load(vector_path, map_location=self.device, weights_only=False)
        self._node_ids = list(vector_cache["node_ids"])
        self._embeddings = vector_cache["embs"].to(self.device)

    def _load_embedder(self):
        if self._embedder is not None:
            return self._embedder
        try:
            import torch
            import torch.nn.functional as F
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "RAG mode requires sentence-transformers and torch to embed queries. "
                "Install them in the agentlite environment before using local RAG."
            ) from exc

        model = SentenceTransformer(
            self.embed_model_name,
            trust_remote_code=True,
            cache_folder=self.cache_dir,
        )
        if hasattr(model, "max_seq_length"):
            # nomic supports 8192; BGE/BERT embedders cap at 512 position embeddings.
            normalized = self.embed_model_name.lower()
            model.max_seq_length = 8192 if "nomic" in normalized else 512
        self._embedder = (model, torch, F)
        return self._embedder

    def _embed_query(self, query: str):
        model, torch, F = self._load_embedder()
        normalized_name = self.embed_model_name.lower()
        if "nomic-embed-text-v1.5" in normalized_name:
            texts = [f"search_query: {query}"]
            embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            embeddings = F.layer_norm(embeddings, normalized_shape=(embeddings.shape[1],))
            embeddings = embeddings[:, : self.embedding_dim]
            return F.normalize(embeddings, p=2, dim=1).to(self.device)
        if "jina-embeddings-v3" in normalized_name:
            embeddings = model.encode(
                [query],
                task="retrieval.query",
                prompt_name="retrieval.query",
                truncate_dim=self.embedding_dim,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            if embeddings.shape[1] > self.embedding_dim:
                embeddings = embeddings[:, : self.embedding_dim]
            return F.normalize(embeddings, p=2, dim=1).to(self.device)
        if "bge-" in normalized_name:
            texts = [f"Represent this sentence for searching relevant passages: {query}"]
            embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            if embeddings.shape[1] > self.embedding_dim:
                embeddings = embeddings[:, : self.embedding_dim]
            return F.normalize(embeddings, p=2, dim=1).to(self.device)
        raise ValueError(f"Unsupported embedding model: {self.embed_model_name}")

    def _load_metadata(self) -> Dict[str, Dict[str, str]]:
        if self._metadata_by_id is not None:
            return self._metadata_by_id
        metadata_by_id: Dict[str, Dict[str, str]] = {}
        path = self.index_dir / "rag_node_metadata.jsonl"
        if path.is_file():
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    node_id = str(item.get("node_id") or "")
                    if node_id:
                        metadata_by_id[node_id] = item
        self._metadata_by_id = metadata_by_id
        return metadata_by_id

    def _load_text_cache(self) -> Dict[str, str]:
        if self._text_cache is not None:
            return self._text_cache
        torch = self._require_torch()
        path = self.index_dir / "rag_node_text_cache.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing text cache: {path}")
        self._text_cache = torch.load(path, map_location="cpu", weights_only=False)
        return self._text_cache

    def _load_texts_from_shards(self, node_ids: Sequence[str]) -> Dict[str, str]:
        torch = self._require_torch()
        pending = set(node_ids)
        found: Dict[str, str] = {}
        shards_dir = self.index_dir / "shards"
        for shard_path in sorted(shards_dir.glob("shard_*.pt")):
            if not pending:
                break
            shard = torch.load(shard_path, map_location="cpu", weights_only=False)
            for node_id, text in zip(shard.get("node_ids", []), shard.get("texts", [])):
                if node_id in pending:
                    found[node_id] = text
                    pending.remove(node_id)
        return found

    def _lookup_texts(self, node_ids: Sequence[str]) -> Dict[str, str]:
        if self.text_lookup == "shards":
            return self._load_texts_from_shards(node_ids)
        cache = self._load_text_cache()
        return {node_id: cache.get(node_id, "") for node_id in node_ids}

    def _load_reranker(self):
        if self._reranker is not None:
            return self._reranker
        if not self.rerank_model:
            return None
        from sentence_transformers import CrossEncoder
        self._reranker = CrossEncoder(
            self.rerank_model,
            max_length=512,
            model_kwargs={"torch_dtype": "float32"},
            cache_folder=self.rerank_cache_path,
        )
        return self._reranker

    def _rerank(self, query: str, results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        """Rerank candidate results with a cross-encoder, return top_k."""
        reranker = self._load_reranker()
        if reranker is None or not results:
            return results[:top_k]
        pairs = [(query, r.text) for r in results]
        scores = reranker.predict(pairs)
        # pair each result with its rerank score, sort desc, take top_k
        ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        out = []
        for r, sc in ranked[:top_k]:
            out.append(RetrievalResult(node_id=r.node_id, text=r.text, score=float(sc), metadata=r.metadata))
        return out

    def search(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        k = int(top_k or self.top_k)
        if k <= 0:
            return []
        # first-stage retrieval: pull more candidates if a reranker is configured
        first_k = max(k, self.rerank_top_k) if self.rerank_model else k
        query_embedding = self._embed_query(query)
        indices, scores = self.strategy.retrieve(query_embedding, self._embeddings, first_k)
        metadata_by_id = self._load_metadata()
        node_ids = [self._node_ids[idx] for idx in indices]
        texts_by_id = self._lookup_texts(node_ids)
        results = []
        for node_id, score in zip(node_ids, scores):
            results.append(
                RetrievalResult(
                    node_id=node_id,
                    text=texts_by_id.get(node_id, ""),
                    score=float(score),
                    metadata=metadata_by_id.get(node_id, {}),
                )
            )
        # second-stage dense rerank down to k
        if self.rerank_model:
            results = self._rerank(query, results, k)
        return results

    def format_results(self, query: str, top_k: Optional[int] = None) -> str:
        results = self.search(query=query, top_k=top_k)
        if not results:
            return "No results found."
        blocks = []
        for idx, item in enumerate(results, start=1):
            title = item.metadata.get("title") or item.node_id
            blocks.append(
                f"[{idx}] title: {title}\n"
                f"score: {item.score:.4f}\n"
                f"content: {item.text}"
            )
        return "\n\n".join(blocks)
