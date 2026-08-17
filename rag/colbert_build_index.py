"""Build ColBERTv2 index from Wikipedia paragraphs.

Usage:
  # smoke test 2 docs (uses a separate index name)
  python colbert_build_index.py --max_docs 2 --index_name wiki_colbert_smoke --overwrite
  # full 5.2M docs
  python colbert_build_index.py --overwrite
"""
import os
import bz2
import json
import argparse
import struct
import subprocess
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/home/xuzm/data/huggingface")

from colbert import Indexer
from colbert.infra import Run, RunConfig

# Paths
INPUT_DIR = "/home/xuzm/data/ICCAD2026/rag_cag_algorithm/TurboRAG/wikpedia_paragraphs"
MODEL_PATH = "/home/xuzm/data/huggingface/hub/models--colbert-ir--colbertv2.0/snapshots/main"
INDEX_ROOT = "/home/xuzm/data/AgenticSearch/embeds/colbert_wiki_index"
INDEX_NAME = "wiki_colbert"


def iter_paragraphs(input_dir, max_docs=None):
    """Yield paragraph text from bz2 JSONL files, matching the BGE corpus order."""
    count = 0
    for bz2_file in sorted(Path(input_dir).glob("**/*.bz2")):
        try:
            with bz2.open(bz2_file, mode="rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    title = str(rec.get("title") or "").strip()
                    text = rec.get("text")
                    if isinstance(text, list):
                        body = " ".join(str(t) for t in text)
                    else:
                        body = str(text or "").strip()
                    if title and body:
                        doc_text = f"Title: {title}\n\n{body}"
                    else:
                        doc_text = title or body
                    if not doc_text:
                        continue
                    yield doc_text
                    count += 1
                    if max_docs and count >= max_docs:
                        return
        except Exception as e:
            print(f"  WARN: error reading {bz2_file}: {e}", flush=True)
            continue
    print(f"  total docs iterated: {count}", flush=True)


def save_collection(collection, index_root):
    """Persist texts and fixed-width offsets for random pid-based lookup."""
    collection_path = Path(index_root) / "collection.jsonl"
    offsets_path = Path(index_root) / "collection.offsets"
    with collection_path.open("wb") as collection_file, offsets_path.open("wb") as offsets_file:
        for document in collection:
            offsets_file.write(struct.pack("<Q", collection_file.tell()))
            line = json.dumps(document, ensure_ascii=False).encode("utf-8") + b"\n"
            collection_file.write(line)
    return collection_path, offsets_path


def main():
    parser = argparse.ArgumentParser(description="Build ColBERTv2 index from Wikipedia paragraphs.")
    parser.add_argument("--max_docs", type=int, default=None, help="Limit docs for a smoke test; omit for all docs.")
    parser.add_argument("--index_name", default=INDEX_NAME, help="ColBERT index name.")
    parser.add_argument("--nbits", type=int, default=2, choices=[1, 2, 4, 8], help="Residual bits per dimension.")
    parser.add_argument("--kmeans_niters", type=int, default=None, help="K-means iterations; defaults to 1 for smoke tests and the checkpoint default for full builds.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing index.")
    args = parser.parse_args()

    print(f"=== ColBERTv2 Index Builder ===", flush=True)
    print(f"  model: {MODEL_PATH}", flush=True)
    print(f"  input: {INPUT_DIR}", flush=True)
    print(f"  index_root: {INDEX_ROOT}", flush=True)
    print(f"  index_name: {args.index_name}", flush=True)
    print(f"  max_docs: {args.max_docs or 'ALL'}", flush=True)
    print(f"  nbits: {args.nbits}", flush=True)

    print("\n=== Loading collection ===", flush=True)
    collection = list(iter_paragraphs(INPUT_DIR, max_docs=args.max_docs))
    print(f"  loaded {len(collection)} docs", flush=True)
    if not collection:
        raise RuntimeError("No documents loaded")

    os.makedirs(INDEX_ROOT, exist_ok=True)
    collection_file, offsets_file = save_collection(collection, INDEX_ROOT)
    print(f"  collection saved to {collection_file}", flush=True)
    print(f"  offsets saved to {offsets_file}", flush=True)

    print("\n=== Building ColBERTv2 index ===", flush=True)
    run_config = RunConfig(
        experiment=INDEX_ROOT,
        nranks=1,
        avoid_fork_if_possible=True,
    )
    with Run().context(run_config):
        indexer = Indexer(
            checkpoint=MODEL_PATH,
            verbose=4,
            config=None,
        )
        indexer.configure(nbits=args.nbits)
        if args.kmeans_niters is not None:
            indexer.configure(kmeans_niters=args.kmeans_niters)
        elif args.max_docs and args.max_docs < 10000:
            indexer.configure(kmeans_niters=1)
        print(
            f"  effective config: nbits={indexer.config.nbits}, "
            f"kmeans_niters={indexer.config.kmeans_niters}",
            flush=True,
        )
        indexer.index(
            name=args.index_name,
            collection=collection,
            overwrite="force_silent_overwrite" if args.overwrite else False,
        )
    index_path = Path(INDEX_ROOT) / "indexes" / args.index_name
    print(f"\n=== Index built at {index_path} ===", flush=True)
    subprocess.run(["du", "-sh", str(index_path)], check=False)


if __name__ == "__main__":
    main()
