#!/usr/bin/env python3
"""
Ingest documents into a FAISS HNSW index with OpenAI embeddings and enriched metadata.

Usage:
    python ingest.py --data_dir data --index_dir index --batch_size 64 --api_key sk-...
"""
import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
import faiss
from openai import OpenAI
from utils import *

# Cache directory for embeddings
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

# Embedding model and cost (update as needed)
EMBED_MODEL = "text-embedding-3-small"
COST_PER_1K_TOKENS = 0.0004  # adjust per OpenAI pricing


def create_embeddings_openai(texts, api_key, model=EMBED_MODEL, batch_size=32):
    """
    Call OpenAI embeddings in batches to avoid token limits.
    Returns list of vectors.
    """
    client = OpenAI(api_key=api_key)
    all_vectors = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(
            model=model,
            input=batch
        )
        batch_vectors = [r.embedding for r in resp.data]
        all_vectors.extend(batch_vectors)

    # Cost estimate (rough)
    total_chars = sum(len(t) for t in texts)
    total_tokens = total_chars / 4
    cost = total_tokens / 1000 * COST_PER_1K_TOKENS
    print(
        f"INFO: Embedded {len(texts)} chunks (~{int(total_tokens)} tokens), "
        f"approx cost: ${cost:.6f}"
    )
    return all_vectors



def get_cached_embeddings(file_path: Path, api_key: str, model: str, texts: list):
    """
    Load embeddings from cache if available, else compute and save them.
    Cache filename is based on file stem and model.
    """
    cache_path = CACHE_DIR / f"{file_path.stem}.{model}.emb.json"

    # Remove empty cache files
    if cache_path.exists() and cache_path.stat().st_size == 0:
        cache_path.unlink()

    # Load cache if available and matches number of texts
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) == len(texts):
                return [np.array(e, dtype="float32") for e in data]
            else:
                print(f"WARNING: cache length mismatch for {cache_path}. Recomputing.")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"WARNING: Failed to read cache {cache_path}, regenerating embeddings. Error: {e}")

    # Compute embeddings
    vectors = create_embeddings_openai(texts, api_key, model)

    # Save to cache
    serial = [v.tolist() if isinstance(v, np.ndarray) else v for v in vectors]
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(serial, f)

    return [np.array(v, dtype="float32") for v in vectors]


def build_index(data_dir: str, index_dir: str, api_key: str, batch_size: int = 64, embed_model: str = EMBED_MODEL):
    data_dir = Path(data_dir)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in data_dir.iterdir() if p.is_file()])
    if not files:
        raise RuntimeError(f"No files found in {data_dir}")

    all_chunks = []
    for path in files:
        text = load_document(str(path))
        chunks = chunk_with_metadata(text, filename=path.name, max_chunk_size=1500, overlap=250)
        for c in chunks:
            all_chunks.append({
                "paper": c["paper"],
                "paper_id": c["paper_id"],
                "chunk_id": c["chunk_id"],
                "section": c["section"],
                "subsection": c["subsection"],
                "topics": c["topics"],
                "keywords": c["keywords"],
                "text": c["text"]
            })

    # Compute embeddings file-by-file (with caching) to avoid repeated calls
    vectors = []
    metadata = []
    start_idx = 0
    for path in files:
        file_chunks = [it for it in all_chunks if it["paper"] == path.name]
        if not file_chunks:
            continue
        texts = [it["text"] for it in file_chunks]
        embs = get_cached_embeddings(path, api_key, embed_model, texts)
        for i, e in enumerate(embs):
            vectors.append(np.array(e, dtype="float32"))
            metadata.append({
                "paper": file_chunks[i]["paper"],
                "paper_id": file_chunks[i]["paper_id"],
                "chunk_id": file_chunks[i]["chunk_id"],
                "section": file_chunks[i]["section"],
                "subsection": file_chunks[i]["subsection"],
                "topics": file_chunks[i]["topics"],
                "keywords": file_chunks[i]["keywords"],
                "text": file_chunks[i]["text"]
            })
        start_idx += len(file_chunks)

    if len(vectors) == 0:
        raise RuntimeError("No embeddings were created.")

    # Build HNSW FAISS index
    dim = vectors[0].shape[0]
    xb = np.stack(vectors).astype("float32")
    index = faiss.IndexHNSWFlat(dim, 32)  # M=32
    index.hnsw.efConstruction = 200
    index.add(xb)

    # Persist index and metadata
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # Also produce a mapping from paper_id -> list of indices (positions in metadata)
    paper_map = {}
    for idx, m in enumerate(metadata):
        pid = m.get("paper_id", "unknown")
        paper_map.setdefault(pid, []).append(idx)
    with open(index_dir / "paper_index_map.json", "w", encoding="utf-8") as f:
        json.dump(paper_map, f, ensure_ascii=False, indent=2)

    print(f"Built HNSW index with {len(metadata)} chunks at {index_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--index_dir", type=str, default="index")
    parser.add_argument("--api_key", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embed_model", type=str, default=EMBED_MODEL)
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set (or pass --api_key).")

    build_index(args.data_dir, args.index_dir, api_key, batch_size=args.batch_size, embed_model=args.embed_model)
