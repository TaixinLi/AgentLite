import json
import time
import torch
import struct
import torch.nn.functional as F
from typing import Dict, List, Optional, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievalResult:
    node_id: str
    text: str
    score: float
    metadata: Dict[str, str]


class RetrievalMethod:
    name = "base"

    def retrieve(self, embedder, query_embedding, document_embeddings, top_k: int):
        raise NotImplementedError


class CosineMethod(RetrievalMethod):
    name = "cosine"

    def retrieve(self, embedder, query_embedding, document_embeddings, top_k: int):
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.unsqueeze(0)
        query_embedding = query_embedding.cpu().to(torch.float32)
        query_embedding = F.normalize(query_embedding, p=2, dim=1)
        query_embedding = query_embedding.to(dtype=document_embeddings.dtype)
        scores = torch.matmul(document_embeddings, query_embedding.squeeze(0))
        top_k = min(top_k, scores.shape[0])
        values, indices = torch.topk(scores, k=top_k)
        return indices.cpu().tolist(), values.float().cpu().tolist()


class FaissMethod(RetrievalMethod):
    """Base for FAISS-backed strategies. Holds a built faiss index; ignores
    document_embeddings since vectors live inside the faiss index."""
    name = "faiss"

    def __init__(self, index):
        self.index = index

    def retrieve(self, embedder, query_embedding, document_embeddings, top_k: int):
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


class IVFMethod(FaissMethod):
    name = "ivf"

    def __init__(self, index, nprobe=128):
        super().__init__(index)
        index.nprobe = nprobe


class IVFPQMethod(FaissMethod):
    name = "ivfpq"

    def __init__(self, index, nprobe=128):
        super().__init__(index)
        index.nprobe = nprobe


class HNSWMethod(FaissMethod):
    name = "hnsw"

    def __init__(self, index, ef_search=128):
        super().__init__(index)
        index.hnsw.efSearch = ef_search


class ColBERTMethod(RetrievalMethod):
    name = "colbert"

    def retrieve(self, embedder, query_embedding, document_embeddings, top_k: int):
        idxs, _, scs = embedder.dense_search(query_embedding.cpu(), k=top_k)
        return idxs, scs


def build_method(name: str, index_path: str, effort: int) -> RetrievalMethod:
    """Return a strategy instance. For faiss strategies (ivf/ivfpq/hnsw) this
    returns None as a placeholder; Retriever.__init__ builds the real strategy
    after loading the faiss index file (it needs the index object to construct)."""
    if not name:
        raise ValueError("Retrieval strategy must be provided.")
    normalized = name.lower()
    if normalized == "cosine":
        return CosineMethod()
    if normalized in ("ivf", "ivfpq", "hnsw"):
        import faiss
        from pathlib import Path
        index_path = Path(index_path) / "faiss" / f"{normalized}.index"
        index = faiss.read_index(str(index_path))
        if normalized == "ivf":
            return IVFMethod(index, effort)
        if normalized == "ivfpq":
            return IVFPQMethod(index, effort)
        if normalized == "hnsw":
            return HNSWMethod(index, effort)
    if normalized == "colbert":
        return ColBERTMethod()
    raise ValueError(f"Unsupported retrieval method: {name}")


class Retriever:
    """
    Local Wikipedia retriever backed by precomputed embeddings.
    """

    def __init__(
        self,
        device: str,
        useddim: int,
        index_path: str,
        retrieve_model: str,
        retrieve_ntop_k: int,
        retrieve_effort: int,
        retrieve_method: str,
        rerank_model: Optional[str] = None,
        rerank_ntop_k: Optional[int] = None,
        rerank_method: Optional[str] = None,
    ) -> None:
        self.device = device
        self.useddim = useddim
        self.index_path = Path(index_path)
        self.model= retrieve_model
        self.ntop_k = retrieve_ntop_k
        self.method = build_method(retrieve_method, index_path, retrieve_effort)
        self.rerank_model = rerank_model
        self.rerank_ntop_k = rerank_ntop_k
        self.rerank_method = rerank_method

        self._embedder = None
        self._context = None
        self._node_ids: List[str] = []
        self._embeddings = None
        self._metadata: Optional[Dict[str, Dict[str, str]]] = None
        self._textcache: Optional[Dict[str, str]] = None
        self._reranker = None

        if self.method.name == "colbert":
            self._load_context()
        if self.method.name in ("cosine", "ivf", "ivfpq", "hnsw"):
            self._load_vectors()

    def _sync_device(self):
        device = torch.device(self.device)
        if device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def _record_retrieval_timing(
        self,
        query_encode_time_ms=0,
        query_search_time_ms=0,
        query_load_text_time_ms=0,
        query_rerank_time_ms=0,
        corpus_size=None,
    ):
        timing_recorder = getattr(self, "timing_recorder", None)
        if timing_recorder is None:
            return
        timing_recorder.record_retrieval_timing(
            query_encode_time_ms=query_encode_time_ms,
            query_search_time_ms=query_search_time_ms,
            query_load_text_time_ms=query_load_text_time_ms,
            query_rerank_time_ms=query_rerank_time_ms,
            corpus_size=corpus_size,
        )

    def _load_vectors(self) -> None:
        vector_path = self.index_path / "rag_vector_cache_float16.pt"
        if not vector_path.is_file():
            raise FileNotFoundError(f"Missing vector cache: {vector_path}")
        vector_cache = torch.load(vector_path, map_location='cpu', weights_only=False)
        self._node_ids = list(vector_cache["node_ids"])
        if self.method.name == "cosine":
            self._embeddings = vector_cache["embs"].cpu()

    def _load_context(self) -> None:
        import colbert.modeling.base_colbert as base_colbert
        from colbert.infra import ColBERTConfig, Run, RunConfig

        ColBERTConfig.total_visible_gpus = 0
        base_colbert.DEVICE = torch.device(self.device)
        self._context = Run().context(
            RunConfig(
                root=str(self.index_path.parent),
                experiment=self.index_path.name,
                nranks=1,
                avoid_fork_if_possible=True
            )
        )
        self._context.__enter__()

    def _load_embedder(self):
        if self._embedder is not None:
            return self._embedder
        if self.method.name == 'colbert':
            from colbert import Searcher
            self._embedder = Searcher(index="wiki_colbert", checkpoint=self.model, verbose=0)
            self._embedder.checkpoint.to(self.device)
            return self._embedder
        if self.method.name in ("cosine", "ivf", "ivfpq", "hnsw"):
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(self.model, trust_remote_code=True, device=self.device)
            if hasattr(self._embedder, "max_seq_length"):
                # nomic supports 8192; BGE/BERT embedders cap at 512 position embeddings.
                normalized = self.model.lower()
                self._embedder.max_seq_length = 8192 if "nomic" in normalized else 512
            return self._embedder

    def _embed_query(self, query: str):
        model = self._load_embedder()
        normalized = self.model.lower()
        if "nomic-embed-text-v1.5" in normalized:
            texts = [f"search_query: {query}"]
            embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            embeddings = F.layer_norm(embeddings, normalized_shape=(embeddings.shape[1],))
            embeddings = embeddings[:, : self.useddim]
            return F.normalize(embeddings, p=2, dim=1).cpu()
        if "jina-embeddings-v3" in normalized:
            embeddings = model.encode(
                [query],
                task="retrieval.query",
                prompt_name="retrieval.query",
                truncate_dim=self.useddim,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            if embeddings.shape[1] > self.useddim:
                embeddings = embeddings[:, : self.useddim]
            return F.normalize(embeddings, p=2, dim=1).cpu()
        if "bge-base-en-v1.5" in normalized:
            texts = [f"Represent this sentence for searching relevant passages: {query}"]
            embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            if embeddings.ndim == 1:
                embeddings = embeddings.unsqueeze(0)
            embeddings = embeddings.to(torch.float32)
            if embeddings.shape[1] > self.useddim:
                embeddings = embeddings[:, : self.useddim]
            return F.normalize(embeddings, p=2, dim=1).cpu()
        if "colbert-ir/colbertv2.0" in normalized:
            return model.encode(query)
        raise ValueError(f"Unsupported retrieval model: {self.model}")

    def _load_nns_metadata(self):
        if self._metadata is not None:
            return self._metadata
        metadata: Dict[str, Dict[str, str]] = {}
        path = self.index_path / "rag_node_metadata.jsonl"
        if path.is_file():
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    node_id = str(item.get("node_id") or "")
                    if node_id:
                        metadata[node_id] = item
        self._metadata = metadata
        return self._metadata

    def _load_colbert_metadata(self, text: str):
        prefix = "Title: "
        if text.startswith(prefix):
            return text[len(prefix):].split("\n", 1)[0].strip()
        return ""
    
    def _load_nns_textcache(self):
        if self._textcache is not None:
            return self._textcache
        path = self.index_path / "rag_node_text_cache.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing text cache: {path}")
        self._textcache = torch.load(path, map_location="cpu", weights_only=False)
        return self._textcache
    
    def _lookup_nns_texts(self, node_ids: Sequence[str]):
        cache = self._load_nns_textcache()
        return {node_id: cache.get(node_id, "") for node_id in node_ids}

    def _lookup_colbert_texts(self, pids: Sequence[int]):
        collection_path = self.index_path / "collection.jsonl"
        offset_path = self.index_path / "collection.offsets"
        corpus_size = offset_path.stat().st_size // 8
        texts: Dict[int, str] = {}
        with collection_path.open("rb") as collection_file, offset_path.open("rb") as offsets_file:
            for pid in pids:
                if pid < 0 or pid >= corpus_size:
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

    def _load_reranker(self):
        if self._reranker is not None:
            return self._reranker
        normalized = self.rerank_method.lower()
        if normalized == "cosine":
            from sentence_transformers import SentenceTransformer
            self._reranker = SentenceTransformer(self.rerank_model, trust_remote_code=True, device=self.device)
            if hasattr(self._reranker, "max_seq_length"):
                # nomic supports 8192; BGE/BERT embedders cap at 512 position embeddings.
                self._reranker.max_seq_length = 8192 if "nomic" in self.rerank_model.lower() else 512
            return self._reranker
        if normalized == "crossencoder":
            # cross encoder cannot separate encoding and top-k computing, use cpu instead of input parameter 'device'
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.rerank_model, max_length=512, model_kwargs={"torch_dtype": torch.float32}, device='cpu')
            return self._reranker
        if normalized == "colbert":
            import colbert.modeling.base_colbert as base_colbert
            from colbert.infra import ColBERTConfig
            from colbert.modeling.checkpoint import Checkpoint
            colbert_config = ColBERTConfig.load_from_checkpoint(self.rerank_model)
            colbert_config.total_visible_gpus = 0
            base_colbert.DEVICE = torch.device(self.device)
            self._reranker = Checkpoint(self.rerank_model, colbert_config=colbert_config, verbose=0)
            self._reranker.to(self.device)
            return self._reranker
        raise ValueError(f"Unsupported rerank method: {self.rerank_method}")

    def _rerank(self, results: List[RetrievalResult], query: str, top_k: Optional[int] = None):
        reranker = self._load_reranker()
        texts = [r.text for r in results]
        normalized = self.rerank_method.lower()
        if normalized == "cosine":
            if "nomic-embed-text-v1.5" in self.rerank_model.lower():
                query_embedding = reranker.encode([f"search_query: {query}"], convert_to_tensor=True, show_progress_bar=False)
                document_embeddings = reranker.encode([f"search_document: {text}" for text in texts], convert_to_tensor=True, show_progress_bar=False)
                query_embedding = F.layer_norm(query_embedding.to(torch.float32), normalized_shape=(query_embedding.shape[-1],))[..., : self.useddim]
                document_embeddings = F.layer_norm(document_embeddings.to(torch.float32), normalized_shape=(document_embeddings.shape[-1],))[..., : self.useddim]
            elif "jina-embeddings-v3" in self.rerank_model.lower():
                query_embedding = reranker.encode(
                    [query],
                    task="retrieval.query",
                    prompt_name="retrieval.query",
                    truncate_dim=self.useddim,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
                document_embeddings = reranker.encode(
                    texts,
                    task="retrieval.passage",
                    prompt_name="retrieval.passage",
                    truncate_dim=self.useddim,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
                query_embedding = query_embedding.to(torch.float32)[..., : self.useddim]
                document_embeddings = document_embeddings.to(torch.float32)[..., : self.useddim]
            elif "bge-base-en-v1.5" in self.rerank_model.lower():
                query_embedding = reranker.encode([f"Represent this sentence for searching relevant passages: {query}"], convert_to_tensor=True, show_progress_bar=False)
                document_embeddings = reranker.encode(texts, convert_to_tensor=True, show_progress_bar=False)
                query_embedding = query_embedding.to(torch.float32)[..., : self.useddim]
                document_embeddings = document_embeddings.to(torch.float32)[..., : self.useddim]
            else:
                raise ValueError(f"Unsupported rerank model: {self.rerank_model}")

            query_embedding = F.normalize(query_embedding, p=2, dim=-1).cpu()
            document_embeddings = F.normalize(document_embeddings, p=2, dim=-1).cpu()
            scores = torch.matmul(document_embeddings, query_embedding.squeeze(0))
        elif normalized == "crossencoder":
            pairs = [(query, text) for text in texts]
            scores = torch.as_tensor(reranker.predict(pairs), dtype=torch.float32, device="cpu")
        elif normalized == "colbert":
            query_embedding = reranker.queryFromText([query], bsize=1, to_cpu=True).float().squeeze(0).cpu()
            document_embeddings = reranker.docFromText(texts, bsize=min(32, len(texts)), keep_dims=False, to_cpu=False, showprogress=False)[0]
            scores = [
                float("-inf")
                if document_embedding.numel() == 0
                else (document_embedding.float().cpu() @ query_embedding.T)
                .max(dim=0).values.sum().item()
                for document_embedding in document_embeddings
            ]
            scores = torch.tensor(scores, dtype=torch.float32, device="cpu")
        else:
            raise ValueError(f"Unsupported rerank method: {self.rerank_method}")

        scores = torch.as_tensor(scores, dtype=torch.float32, device="cpu").reshape(-1).nan_to_num(nan=float("-inf"))
        ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        results = []
        for result, score in ranked[:top_k]:
            results.append(
                RetrievalResult(
                    node_id=result.node_id,
                    text=result.text,
                    score=float(score),
                    metadata=result.metadata
                    )
                )
        return results

    def search(self, query: str):
        if self.rerank_method:
            k = int(self.rerank_ntop_k)
        else:
            k = int(self.ntop_k)
        if self.method.name == "colbert":
            self._sync_device()
            start = time.perf_counter()
            query_embedding = self._embed_query(query)
            self._sync_device()
            query_encode_time_ms = (time.perf_counter() - start) * 1000

            self._sync_device()
            start = time.perf_counter()
            pids, scores = self.method.retrieve(self._embedder, query_embedding, self._embeddings, k)
            self._sync_device()
            query_search_time_ms = (time.perf_counter() - start) * 1000
            
            start = time.perf_counter()
            texts = self._lookup_colbert_texts(pids)
            query_load_text_time_ms = (time.perf_counter() - start) * 1000
            offset_path = self.index_path / "collection.offsets"
            corpus_size = offset_path.stat().st_size // 8
            results = []
            for pid, score in zip(pids, scores):
                text = texts.get(pid, "")
                results.append(
                    RetrievalResult(
                        node_id=str(pid),
                        text=text,
                        score=float(score),
                        metadata={"title": self._load_colbert_metadata(text)},
                    )
                )
        if self.method.name in ("cosine", "ivf", "ivfpq", "hnsw"):
            self._sync_device()
            start = time.perf_counter()
            query_embedding = self._embed_query(query)
            self._sync_device()
            query_encode_time_ms = (time.perf_counter() - start) * 1000

            self._sync_device()
            start = time.perf_counter()
            indices, scores = self.method.retrieve(self._embedder, query_embedding, self._embeddings, k)
            self._sync_device()
            query_search_time_ms = (time.perf_counter() - start) * 1000

            start = time.perf_counter()
            metadata = self._load_nns_metadata()
            node_ids = [self._node_ids[idx] for idx in indices]
            texts = self._lookup_nns_texts(node_ids)
            query_load_text_time_ms = (time.perf_counter() - start) * 1000
            results = []
            for node_id, score in zip(node_ids, scores):
                results.append(
                    RetrievalResult(
                        node_id=node_id,
                        text=texts.get(node_id, ""),
                        score=float(score),
                        metadata=metadata.get(node_id, {}),
                    )
                )
        if self.rerank_method:
            self._sync_device()
            start = time.perf_counter()
            results = self._rerank(results, query=query, top_k=self.ntop_k)
            self._sync_device()
            query_rerank_time_ms = (time.perf_counter() - start) * 1000

        self._record_retrieval_timing(
            query_encode_time_ms=query_encode_time_ms,
            query_search_time_ms=query_search_time_ms,
            query_load_text_time_ms=query_load_text_time_ms,
            query_rerank_time_ms=query_rerank_time_ms if self.rerank_method else 0,
            corpus_size=corpus_size if self.method.name == "colbert" else len(self._node_ids)
        )
        return results

    def format_results(self, query: str):
        results = self.search(query=query)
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
