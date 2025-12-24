"""
Interactive local RAG system for PEAD papers.
Run: python app.py
Type your questions directly in the terminal.
"""

import os
import json
import re
from pathlib import Path
from typing import List, Optional
import numpy as np
import faiss
from openai import OpenAI
from utils import clean_text

# ANSI color codes for terminal output
COLOR_QUESTION = "\033[95m"  # bright magenta
COLOR_ANSWER = "\033[92m"    # bright green
COLOR_RESET = "\033[0m"      # reset to default

INDEX_DIR = "index_final"
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
TOP_K = 12
MAX_TOKENS = 2048

# Load FAISS index and metadata
if not Path(INDEX_DIR).exists():
    raise RuntimeError(f"Index directory '{INDEX_DIR}' not found. Run ingest.py first.")

_index = faiss.read_index(str(Path(INDEX_DIR) / "faiss.index"))
with open(Path(INDEX_DIR) / "metadata.json", "r", encoding="utf-8") as f:
    METADATA = json.load(f)

# Precompute paper_id -> chunk indices mapping
PAPER_TO_CHUNKS = {}
for i, m in enumerate(METADATA):
    pid = m.get("paper_id")
    if pid not in PAPER_TO_CHUNKS:
        PAPER_TO_CHUNKS[pid] = []
    PAPER_TO_CHUNKS[pid].append(i)

def embed_query_openai(text: str, api_key: str, model: str = EMBED_MODEL) -> np.ndarray:
    """Generate embedding using OpenAI"""
    client = OpenAI(api_key=api_key)
    resp = client.embeddings.create(model=model, input=[text])
    return np.array(resp.data[0].embedding, dtype="float32")

def detect_papers_in_query(query: str, metadata: List[dict]) -> Optional[List[str]]:
    """Return list of paper_ids mentioned in the query, or None if unspecified."""
    found = []
    query_lower = query.lower()
    for m in metadata:
        paper_id = m["paper_id"]
        paper_name = m["paper"].lower()
        if paper_name in query_lower or paper_id.replace("_", " ") in query_lower:
            if paper_id not in found:
                found.append(paper_id)
    #return found if found else None
    if found:
        print(f"INFO: Detected paper_ids in query: {found}")
        return found
    else:
        print("INFO: No specific paper_id detected in query.")
        return None

def retrieve_chunks(query_emb: np.ndarray, paper_filter: Optional[List[str]] = None, top_k: int = TOP_K):
    """Retrieve top-K chunks optionally filtered by paper_id"""
    if paper_filter:
        # Get indices of all chunks belonging to these papers
        candidate_idxs = []
        for pid in paper_filter:
            candidate_idxs.extend(PAPER_TO_CHUNKS.get(pid, []))
        if not candidate_idxs:
            return []
        # Build a temporary FAISS index for filtered chunks
        filtered_vectors = np.stack([_index.reconstruct(i) for i in candidate_idxs]).astype("float32")
        tmp_index = faiss.IndexFlatIP(filtered_vectors.shape[1])
        faiss.normalize_L2(filtered_vectors)
        tmp_index.add(filtered_vectors)
        faiss.normalize_L2(query_emb)
        D, I = tmp_index.search(query_emb, min(top_k, len(candidate_idxs)))
        # Map back to original metadata indices
        retrieved = [METADATA[candidate_idxs[i]] for i in I[0]]
    else:
        faiss.normalize_L2(query_emb)
        # Normalize vectors in main index before search
        D, I = _index.search(query_emb, top_k)
        retrieved = [METADATA[i] for i in I[0]]
    return retrieved



def build_prompt(question: str, retrieved_chunks: List[dict], paper_specific: bool):
    """
    Construct LLM prompt with paper-level citations.
    - paper_specific: if True, only a single paper is targeted, so use [paper_id] directly.
    """
    # Build context snippets
    paper_to_texts = {}
    for chunk in retrieved_chunks:
        pid = chunk["paper_id"]
        paper_to_texts.setdefault(pid, []).append(clean_text(chunk["text"])[:700])
    
    context_parts = []
    for pid, texts in paper_to_texts.items():
        combined = "\n".join(texts)
        context_parts.append(f"[{pid}] {combined}")
    context = "\n\n".join(context_parts)

    instructions = (
        "You are an expert medical research assistant. Use ONLY the context excerpts below to answer the question. "
        "Provide a detailed answer and include inline citations using paper_id only.\n\n"
        f"Context excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "- Base your answer only on the excerpts above.\n"
        "- Use [paper_id] citations for each factual claim.\n"
        "- Provide complete information regarding the query as much as possible.\n"
        "- Answer concisely and to-the-point unless otherwise asked. For historical, review, or summary based queries, produce a detailed answer covering all key points.\n"
        "- If the context does not contain the answer, say 'Not found in provided documents.'\n"
        "- Do NOT provide medical advice or treatment recommendations.\n"
        "- Do NOT infer beyond what is stated in the provided contents.\n"
        "- Summarize findings in neutral, academic language.\n"
        "- If evidence is mixed, limited, or inconclusive, explicitly state so."
    )
    return instructions



def ask_question(query: str, api_key: str):
    query_emb = embed_query_openai(query, api_key)
    query_emb = np.expand_dims(query_emb, axis=0)
    
    # Detect if query specifies a paper
    specified_papers = detect_papers_in_query(query, METADATA)
    
    # Retrieve relevant chunks
    retrieved = retrieve_chunks(query_emb, paper_filter=specified_papers)
    if not retrieved:
        return "No relevant documents found."
    
    # Build prompt with paper-level citations
    prompt = build_prompt(query, retrieved, paper_specific=bool(specified_papers))
    
    # Call LLM
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a detailed research assistant."},
            {"role": "user", "content": prompt}
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        n=1
    )
    answer = resp.choices[0].message.content.strip()
    return answer

def interactive_loop():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable must be set.")
    print("PEAD RAG Assistant Ready. Type your questions below (Ctrl+C to exit).")
    while True:
        try:
            query = input(f"\n{COLOR_QUESTION}Q: {COLOR_RESET}").strip()
            if not query:
                continue
            ans = ask_question(query, api_key)
            print(f"{COLOR_ANSWER}A: {ans}{COLOR_RESET}\n")
        except KeyboardInterrupt:
            print(f"\n{COLOR_QUESTION}Exiting.{COLOR_RESET}")
            break
        except Exception as e:
            print(f"{COLOR_ANSWER}Error: {e}{COLOR_RESET}")

if __name__ == "__main__":
    interactive_loop()
