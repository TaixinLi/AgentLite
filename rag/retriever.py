import json
import struct
import time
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
    if normalized in ("colbert", "colbert_ivfpq"):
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
        candidate_k: int = 100,
        token_top_k: int = 64,
        token_nprobe: int = 16,
    ) -> None:
        self.index_dir = Path(index_path)
        self._method = retrieve_method.lower() if retrieve_method else "cosine"
        self._is_colbert = self._method in ("colbert", "colbert_ivfpq")
        self._is_colbert_ivfpq = self._method == "colbert_ivfpq"
        self.strategy = build_strategy(retrieve_method)
        # For faiss strategies, build_strategy returns a placeholder None because
        # the strategy needs the loaded faiss index. Load it now.
        if self.strategy is None and not self._is_colbert:
            self.strategy = _load_faiss_strategy(self.index_dir, self._method)
        self.embed_model_name = embed_model
        self.embedding_dim = int(embed_dim)
        self.cache_dir = cache_path
        self.top_k = int(top_k)
        self.device = device
        self.text_lookup = context_mode
        self.candidate_k = int(candidate_k)
        self.token_top_k = int(token_top_k)
        self.token_nprobe = int(token_nprobe)

        self._torch = None
        self._embedder = None
        self._node_ids: List[str] = []
        self._embeddings = None
        self._metadata_by_id: Optional[Dict[str, Dict[str, str]]] = None
        self._text_cache: Optional[Dict[str, str]] = None
        self._colbert_searcher = None
        self._colbert_context = None
        self._collection_path: Optional[Path] = None
        self._collection_offsets_path: Optional[Path] = None
        self._colbert_corpus_size = 0
        self._token_ivfpq_index = None
        self._token_offsets = None

        if self._is_colbert:
            self._load_colbert()
            if self._is_colbert_ivfpq:
                self._load_colbert_ivfpq()
        else:
            self._load_vectors()

    def _sync_device(self):
        torch = self._require_torch()
        if self.device == "cpu":
            return
        elif self.device == "cuda" and hasattr(torch, "cuda"):
            torch.cuda.synchronize(self.device)
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    def _record_retrieval_timing(
        self,
        query_encode_time_ms=0,
        query_topk_time_ms=0,
        query_search_time_ms=0,
        load_text_time_ms=0,
        corpus_size=None,
    ):
        timing_recorder = getattr(self, "timing_recorder", None)
        if timing_recorder is None:
            return
        timing_recorder.record_retrieval_timing(
            query_encode_time_ms=query_encode_time_ms,
            query_topk_time_ms=query_topk_time_ms,
            query_search_time_ms=query_search_time_ms,
            load_text_time_ms=load_text_time_ms,
            corpus_size=len(self._node_ids) if corpus_size is None else corpus_size,
        )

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

    def _load_colbert(self) -> None:
        """Load a ColBERT index and the pid-to-text lookup files written by its builder."""
        metadata_path = self.index_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"ColBERT index_path must be the directory containing metadata.json: {self.index_dir}"
            )
        index_root = self.index_dir.parent.parent
        self._collection_path = index_root / "collection.jsonl"
        self._collection_offsets_path = index_root / "collection.offsets"
        if not self._collection_path.is_file() or not self._collection_offsets_path.is_file():
            raise FileNotFoundError(
                "ColBERT collection lookup files are missing. Rebuild the index with "
                "colbert_build_index.py so collection.jsonl and collection.offsets are present."
            )
        if self._collection_offsets_path.stat().st_size % 8:
            raise RuntimeError(f"Invalid collection offsets file: {self._collection_offsets_path}")
        self._colbert_corpus_size = self._collection_offsets_path.stat().st_size // 8

        try:
            from colbert import Searcher
            from colbert.infra import Run, RunConfig
        except ImportError as exc:
            raise ImportError("retrieve_method='colbert' requires the colbert-ai package.") from exc

        # Keep the Run context alive because ColBERT consults its global config during search.
        self._colbert_context = Run().context(
            RunConfig(experiment=str(index_root), nranks=1, avoid_fork_if_possible=True)
        )
        self._colbert_context.__enter__()
        self._colbert_searcher = Searcher(
            index=str(self.index_dir),
            checkpoint=self.embed_model_name,
            verbose=0,
        )

    def _load_colbert_ivfpq(self) -> None:
        import faiss
        import numpy as np

        ivfpq_dir = self.index_dir / "token_ivfpq"
        index_path = ivfpq_dir / "index.faiss"
        offsets_path = ivfpq_dir / "token_offsets.npy"
        if not index_path.is_file() or not offsets_path.is_file():
            raise FileNotFoundError(
                "Missing token IVF-PQ index. Build it with build_colbert_token_ivfpq.py "
                f"under {ivfpq_dir}."
            )
        self._token_ivfpq_index = faiss.read_index(str(index_path))
        self._token_ivfpq_index.nprobe = self.token_nprobe
        self._token_offsets = np.load(offsets_path, mmap_mode="r")
        if len(self._token_offsets) - 1 != self._colbert_corpus_size:
            raise RuntimeError("Token IVF-PQ offsets do not match the ColBERT collection size.")

    @staticmethod
    def _title_from_colbert_text(text: str) -> str:
        prefix = "Title: "
        if text.startswith(prefix):
            return text[len(prefix):].split("\n", 1)[0].strip()
        return ""

    def _lookup_colbert_texts(self, pids: Sequence[int]) -> Dict[int, str]:
        if self._collection_path is None or self._collection_offsets_path is None:
            raise RuntimeError("ColBERT collection lookup was not initialized")
        texts: Dict[int, str] = {}
        with self._collection_offsets_path.open("rb") as offsets_file, self._collection_path.open(
            "rb"
        ) as collection_file:
            for pid in pids:
                if pid < 0 or pid >= self._colbert_corpus_size:
                    continue
                offsets_file.seek(pid * 8)
                offset = struct.unpack("<Q", offsets_file.read(8))[0]
                collection_file.seek(offset)
                line = collection_file.readline()
                try:
                    texts[pid] = json.loads(line)
                except (TypeError, json.JSONDecodeError):
                    texts[pid] = ""
        return texts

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

    def search(self, query: str, top_k: Optional[int] = None) -> List[RetrievalResult]:
        k = int(top_k or self.top_k)
        if self._is_colbert:
            if self._is_colbert_ivfpq:
                return self._search_colbert_ivfpq(query, k)
            return self._search_colbert(query, k)
        self._sync_device()
        start = time.perf_counter()
        query_embedding = self._embed_query(query)
        self._sync_device()
        query_encode_time_ms = (time.perf_counter() - start) * 1000

        self._sync_device()
        start = time.perf_counter()
        indices, scores = self.strategy.retrieve(query_embedding, self._embeddings, k)
        self._sync_device()
        query_topk_time_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        metadata_by_id = self._load_metadata()
        node_ids = [self._node_ids[idx] for idx in indices]
        texts_by_id = self._lookup_texts(node_ids)
        load_text_time_ms = (time.perf_counter() - start) * 1000
        self._record_retrieval_timing(
            query_encode_time_ms=query_encode_time_ms,
            query_topk_time_ms=query_topk_time_ms,
            load_text_time_ms=load_text_time_ms,
        )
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
        return results

    def _search_colbert(self, query: str, top_k: int) -> List[RetrievalResult]:
        if self._colbert_searcher is None:
            raise RuntimeError("ColBERT searcher was not initialized")
        self._sync_device()
        start = time.perf_counter()
        pids, _, scores = self._colbert_searcher.search(query, k=top_k)
        self._sync_device()
        query_search_time_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        texts_by_pid = self._lookup_colbert_texts(pids)
        load_text_time_ms = (time.perf_counter() - start) * 1000
        self._record_retrieval_timing(
            query_search_time_ms=query_search_time_ms,
            load_text_time_ms=load_text_time_ms,
            corpus_size=self._colbert_corpus_size,
        )
        results = []
        for pid, score in zip(pids, scores):
            text = texts_by_pid.get(pid, "")
            results.append(
                RetrievalResult(
                    node_id=str(pid),
                    text=text,
                    score=float(score),
                    metadata={"title": self._title_from_colbert_text(text)},
                )
            )
        return results

    def _search_colbert_ivfpq(self, query: str, top_k: int) -> List[RetrievalResult]:
        import faiss
        import numpy as np

        if self._colbert_searcher is None or self._token_ivfpq_index is None or self._token_offsets is None:
            raise RuntimeError("ColBERT token IVF-PQ retriever was not initialized")
        self._sync_device()
        start = time.perf_counter()
        query_vectors = self._colbert_searcher.encode(query).squeeze(0).float().cpu().numpy()
        # ColBERT pads queries to query_maxlen. Zeroed padding embeddings must not
        # participate in FAISS search, or they introduce arbitrary token matches.
        query_vectors = query_vectors[np.linalg.norm(query_vectors, axis=1) > 1e-6]
        if len(query_vectors) == 0:
            return []
        faiss.normalize_L2(query_vectors)
        scores, token_ids = self._token_ivfpq_index.search(query_vectors, self.token_top_k)
        candidate_scores = {}
        for row_scores, row_token_ids in zip(scores, token_ids):
            valid = row_token_ids >= 0
            if not np.any(valid):
                continue
            pids = np.searchsorted(self._token_offsets, row_token_ids[valid], side="right") - 1
            best_for_pid = {}
            for pid, score in zip(pids.tolist(), row_scores[valid].tolist()):
                best_for_pid[pid] = max(best_for_pid.get(pid, float("-inf")), score)
            for pid, score in best_for_pid.items():
                candidate_scores[pid] = candidate_scores.get(pid, 0.0) + score
        candidate_pids = [
            pid for pid, _ in sorted(candidate_scores.items(), key=lambda item: item[1], reverse=True)[: self.candidate_k]
        ]
        if not candidate_pids:
            return []
        pids, _, scores = self._colbert_searcher.search(query, k=top_k, pids=candidate_pids)
        self._sync_device()
        query_search_time_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        texts_by_pid = self._lookup_colbert_texts(pids)
        load_text_time_ms = (time.perf_counter() - start) * 1000
        self._record_retrieval_timing(
            query_search_time_ms=query_search_time_ms,
            load_text_time_ms=load_text_time_ms,
            corpus_size=self._colbert_corpus_size,
        )
        return [
            RetrievalResult(
                node_id=str(pid),
                text=texts_by_pid.get(pid, ""),
                score=float(score),
                metadata={"title": self._title_from_colbert_text(texts_by_pid.get(pid, ""))},
            )
            for pid, score in zip(pids, scores)
        ]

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
