"""Build a FAISS token-level IVF-PQ index from an existing ColBERT index.

Each FAISS vector is one ColBERT document-token embedding. FAISS assigns
sequential embedding IDs, which map back to passage IDs through the saved
token_offsets.npy array. The original ColBERT residual index remains the
second-stage MaxSim reranker.
"""
import argparse
import json
import os
from pathlib import Path

import faiss
import numpy as np
import torch

from colbert.indexing.codecs.residual import ResidualCodec
from colbert.indexing.codecs.residual_embeddings import ResidualEmbeddings


def load_metadata(index_path: Path):
    with (index_path / "metadata.json").open() as handle:
        return json.load(handle)


def load_doclens(index_path: Path, num_chunks: int):
    doclens = []
    for chunk_id in range(num_chunks):
        with (index_path / f"doclens.{chunk_id}.json").open() as handle:
            doclens.extend(json.load(handle))
    return np.asarray(doclens, dtype=np.int64)


def load_vectors(codec: ResidualCodec, index_path: Path, chunk_id: int):
    compressed = ResidualEmbeddings.load(str(index_path), chunk_id)
    with torch.inference_mode():
        vectors = codec.decompress(compressed)
    return vectors.float().cpu().numpy()


def select_training_vectors(codec, index_path, num_chunks, train_size, sample_chunks):
    rng = np.random.default_rng(13)
    chunk_ids = np.unique(np.linspace(0, num_chunks - 1, sample_chunks, dtype=int))
    per_chunk = max(1, train_size // len(chunk_ids))
    samples = []
    for chunk_id in chunk_ids:
        vectors = load_vectors(codec, index_path, int(chunk_id))
        count = min(per_chunk, len(vectors))
        if count < len(vectors):
            vectors = vectors[rng.choice(len(vectors), size=count, replace=False)]
        samples.append(vectors)
        print(f"sampled chunk {chunk_id}: {count:,} vectors", flush=True)
    train_vectors = np.ascontiguousarray(np.concatenate(samples, axis=0), dtype=np.float32)
    if len(train_vectors) > train_size:
        train_vectors = train_vectors[:train_size]
    return train_vectors


def write_checkpoint(index, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    faiss.write_index(index, str(temporary))
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index_path", required=True, help="Existing ColBERT index directory.")
    parser.add_argument("--output_dir", default=None, help="Defaults to <index_path>/token_ivfpq.")
    parser.add_argument("--nlist", type=int, default=32768)
    parser.add_argument("--m", type=int, default=16, help="PQ subquantizers; must divide 128.")
    parser.add_argument("--nbits", type=int, default=8)
    parser.add_argument("--train_size", type=int, default=1_500_000)
    parser.add_argument("--sample_chunks", type=int, default=24)
    parser.add_argument("--checkpoint_chunks", type=int, default=20)
    parser.add_argument("--max_chunks", type=int, default=None, help="Testing only; builds a prefix index.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    index_path = Path(args.index_path)
    output_dir = Path(args.output_dir) if args.output_dir else index_path / "token_ivfpq"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_metadata(index_path)
    dim = int(metadata["config"]["dim"])
    num_chunks = int(metadata["num_chunks"])
    if args.max_chunks is not None:
        num_chunks = min(num_chunks, args.max_chunks)
    if dim % args.m:
        raise ValueError(f"dim={dim} must be divisible by m={args.m}")

    all_doclens = load_doclens(index_path, num_chunks)
    token_offsets = np.empty(len(all_doclens) + 1, dtype=np.int64)
    token_offsets[0] = 0
    np.cumsum(all_doclens, out=token_offsets[1:])
    expected_tokens = int(token_offsets[-1])
    np.save(output_dir / "token_offsets.npy", token_offsets)

    faiss_index_path = output_dir / "index.faiss"
    print(
        f"Building token IVF-PQ: chunks={num_chunks}, passages={len(all_doclens):,}, "
        f"tokens={expected_tokens:,}, dim={dim}, nlist={args.nlist}, m={args.m}, nbits={args.nbits}",
        flush=True,
    )
    codec = ResidualCodec.load(str(index_path))

    if args.resume and faiss_index_path.exists():
        index = faiss.read_index(str(faiss_index_path))
        start_token = int(index.ntotal)
        print(f"Resuming from {start_token:,} indexed tokens", flush=True)
    else:
        train_vectors = select_training_vectors(
            codec, index_path, num_chunks, args.train_size, args.sample_chunks
        )
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, args.nlist, args.m, args.nbits, faiss.METRIC_INNER_PRODUCT)
        print(f"Training FAISS on {len(train_vectors):,} token vectors", flush=True)
        index.train(train_vectors)
        del train_vectors
        start_token = 0

    consumed = 0
    next_chunk = 0
    while next_chunk < num_chunks and consumed < start_token:
        with (index_path / f"doclens.{next_chunk}.json").open() as handle:
            chunk_tokens = int(sum(json.load(handle)))
        consumed += chunk_tokens
        next_chunk += 1
    if consumed != start_token:
        raise RuntimeError(
            f"Checkpoint ntotal={start_token:,} is not at a ColBERT chunk boundary ({consumed:,})."
        )

    for chunk_id in range(next_chunk, num_chunks):
        vectors = load_vectors(codec, index_path, chunk_id)
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        del vectors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"indexed chunk {chunk_id + 1}/{num_chunks}: ntotal={index.ntotal:,}", flush=True)
        if (chunk_id + 1) % args.checkpoint_chunks == 0 or chunk_id + 1 == num_chunks:
            write_checkpoint(index, faiss_index_path)
            print(f"checkpointed {faiss_index_path}", flush=True)

    if int(index.ntotal) != expected_tokens:
        raise RuntimeError(f"Expected {expected_tokens:,} token vectors, indexed {index.ntotal:,}")
    with (output_dir / "meta.json").open("w") as handle:
        json.dump(
            {
                "source_colbert_index": str(index_path),
                "passages": int(len(all_doclens)),
                "tokens": expected_tokens,
                "dim": dim,
                "nlist": args.nlist,
                "m": args.m,
                "nbits": args.nbits,
                "metric": "inner_product",
            },
            handle,
            indent=2,
        )
    print(f"Done: {faiss_index_path}", flush=True)


if __name__ == "__main__":
    main()
