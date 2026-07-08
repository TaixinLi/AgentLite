"""Build FAISS indexes (IVF / IVF-PQ / HNSW) from rag_vector_cache_float16.pt.

Usage:
  python build_faiss_index.py \
    --index_dir embeds/emb_wiki_bge_base \
    --methods ivf ivfpq hnsw

Vectors are L2-normalized before indexing so cosine similarity == inner product.
Indexes are written to {index_dir}/faiss/{method}.index.
"""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import torch


def load_vectors(index_dir: Path):
    vector_path = index_dir / "rag_vector_cache_float16.pt"
    if not vector_path.is_file():
        raise FileNotFoundError(f"Missing vector cache: {vector_path}")
    cache = torch.load(vector_path, map_location="cpu", weights_only=False)
    embs = cache["embs"].to(torch.float32).numpy()
    faiss.normalize_L2(embs)  # inner product == cosine after normalize
    return embs


def build_ivf(embs, nlist):
    dim = embs.shape[1]
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embs)
    index.add(embs)
    return index


def build_ivfpq(embs, nlist, m, nbits):
    dim = embs.shape[1]
    if dim % m != 0:
        raise ValueError(f"embedding dim {dim} must be divisible by PQ m={m}")
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
    index.train(embs)
    index.add(embs)
    return index


def build_hnsw(embs, M, ef_construction):
    dim = embs.shape[1]
    index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(embs)
    return index


def main():
    p = argparse.ArgumentParser(description="Build FAISS indexes for the local RAG corpus.")
    p.add_argument("--index_dir", type=str, required=True)
    p.add_argument("--methods", nargs="+", choices=["ivf", "ivfpq", "hnsw"], default=["ivf", "ivfpq", "hnsw"])
    p.add_argument("--nlist", type=int, default=4096)
    p.add_argument("--m", type=int, default=64, help="IVFPQ subquantizers (must divide dim)")
    p.add_argument("--nbits", type=int, default=8, help="IVFPQ bits per code")
    p.add_argument("--M", type=int, default=32, help="HNSW graph degree")
    p.add_argument("--ef_construction", type=int, default=200)
    args = p.parse_args()

    index_dir = Path(args.index_dir)
    out_dir = index_dir / "faiss"
    out_dir.mkdir(parents=True, exist_ok=True)

    embs = load_vectors(index_dir)
    print(f"Loaded {embs.shape[0]} vectors, dim={embs.shape[1]}, dtype={embs.dtype}")

    meta = {"dim": int(embs.shape[1]), "n": int(embs.shape[0]), "methods": {}}

    if "ivf" in args.methods:
        print(f"Building IVF (nlist={args.nlist}) ...")
        idx = build_ivf(embs, args.nlist)
        faiss.write_index(idx, str(out_dir / "ivf.index"))
        meta["methods"]["ivf"] = {"nlist": args.nlist}
        print(f"  -> {out_dir / 'ivf.index'}")

    if "ivfpq" in args.methods:
        print(f"Building IVFPQ (nlist={args.nlist}, m={args.m}, nbits={args.nbits}) ...")
        idx = build_ivfpq(embs, args.nlist, args.m, args.nbits)
        faiss.write_index(idx, str(out_dir / "ivfpq.index"))
        meta["methods"]["ivfpq"] = {"nlist": args.nlist, "m": args.m, "nbits": args.nbits}
        print(f"  -> {out_dir / 'ivfpq.index'}")

    if "hnsw" in args.methods:
        print(f"Building HNSW (M={args.M}, ef_construction={args.ef_construction}) ...")
        idx = build_hnsw(embs, args.M, args.ef_construction)
        faiss.write_index(idx, str(out_dir / "hnsw.index"))
        meta["methods"]["hnsw"] = {"M": args.M, "ef_construction": args.ef_construction}
        print(f"  -> {out_dir / 'hnsw.index'}")

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("Done. meta:", meta)


if __name__ == "__main__":
    main()
