# utils.py (updated)
import os
import re
import logging
import hashlib
from typing import List, Tuple, Optional, Dict
import fitz  # PyMuPDF
import nltk

# Optional token-aware chunking (better). If tiktoken is installed we will use it.
try:
    import tiktoken  # type: ignore
    TIKTOKEN_AVAILABLE = True
except Exception:
    TIKTOKEN_AVAILABLE = False

# Ensure sentence tokenizer & stopwords are available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# --- basic utils ------------------------------------------------------------

def clean_text(text: str) -> str:
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)  # collapse many blank lines
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def load_txt(file_path: str) -> str:
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    return clean_text(text)

def load_pdf(file_path: str) -> str:
    text = ""
    try:
        with fitz.open(file_path) as doc:
            # keep page breaks (two newlines) to help heading detection
            for page_num, page in enumerate(doc):
                try:
                    page_text = page.get_text("text")
                    if page_text:
                        text += page_text + "\n\n"
                except Exception as e:
                    logging.warning(f"Failed to extract page {page_num} from {file_path}: {e}")
    except Exception as e:
        logging.error(f"Could not open PDF {file_path}: {e}")
        return ""
    return clean_text(text)

def load_document(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.txt':
        return load_txt(file_path)
    elif ext == '.pdf':
        return load_pdf(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def sane_paper_id(filename: str) -> str:
    stem = os.path.splitext(os.path.basename(filename))[0]
    pid = re.sub(r'[^0-9a-zA-Z]+', '_', stem).strip('_').lower()
    return pid or "paper"

def fingerprint(text: str) -> str:
    s = re.sub(r'\s+', ' ', text).strip().lower()
    return hashlib.md5(s.encode('utf-8')).hexdigest()

# --- heading extraction ----------------------------------------------------

# blacklist of noisy short words that earlier keyword extractor picked from headings
_HEADING_NOISE = set([
    "they", "their", "these", "this", "table", "figure", "chapter", "section",
    "further", "however", "also", "the", "and", "but", "for", "with"
])

def extract_section_heading(paragraph: str) -> Optional[Tuple[str, Optional[str]]]:
    """
    Robust detection of section headings.
    Returns (section, subsection) or None.
    Heuristics covered:
      - Numbered headings: "1. Introduction", "1.1. ...."
      - Numbered without trailing dot: "1 Introduction"
      - Roman numerals: "I. BACKGROUND"
      - Title-cased short line followed by body
      - ALL CAPS short line
    Works best when paragraph starts with the heading on its own first line (we keep page breaks).
    """
    if not paragraph:
        return None
    lines = [ln.strip() for ln in paragraph.split("\n") if ln.strip()]
    if not lines:
        return None
    first = lines[0]

    # 1.1. Title  OR  1.1 Title  OR  1 Title
    m = re.match(r'^\s*(\d+(?:\.\d+){0,2})\.?\s+(.{2,200})$', first)
    if m:
        title = m.group(2).strip().rstrip(':').strip()
        if len(title.split()) <= 12 and title.split()[0].lower() not in _HEADING_NOISE:
            return (title.title(), None)

    # Roman numerals: I. TITLE
    m = re.match(r'^\s*([IVXLC]+)\.\s+(.{2,200})$', first, flags=re.IGNORECASE)
    if m:
        title = m.group(2).strip().rstrip(':').strip()
        return (title.title(), None)

    # ALL CAPS short line (likely heading)
    if first.isupper() and 3 < len(first) < 120:
        t = first.title().strip()
        if t.split()[0].lower() not in _HEADING_NOISE:
            return (t, None)

    # Title-cased short first line followed by body -> heading
    if len(first) < 100 and first == first.title() and len(lines) > 1:
        # avoid false positives like "Table 1. Something" by checking first token
        first_tok = first.split()[0].rstrip('.').lower()
        if first_tok not in _HEADING_NOISE:
            return (first.strip(), None)

    return None

# --- keyword & topic extraction -------------------------------------------

# stopwords and a small blacklist of words that appeared as noisy keywords
_STOP = set(stopwords.words('english'))
_NOISY_WORDS = set([
    "they", "their", "these", "this", "there", "here", "which", "however",
    "further", "also", "table", "figure", "author", "authors", "study", "studies",
    "research", "page", "et", "al", "i", "ii", "iii"
])

_MEDICAL_WHITELIST = [
    "type 2 diabetes",    "hypertension",    "covid-19",    "sars-cov-2",    "cardiovascular disease",
    "blood pressure",    "hba1c",    "mortality",    "hospitalization",    "randomized controlled trial",
    "rct",     "systematic review",     "placebo",     "confidence interval",    "adverse events",    "treatment",    "intervention"
]


def _clean_kw_candidate(s: str) -> str:
    s = re.sub(r'\s+', ' ', s).strip()
    s = s.strip('.,:;()[]')
    return s

def extract_keywords(text: str, max_keywords: int = 12) -> List[str]:
    """
    Improved keyword extractor:
      - picks multi-word TitleCase sequences (2+ words)
      - picks acronyms (ALLCAPS)
      - picks medical whitelist terms (case-insensitive)
      - filters stopwords and noisy tokens
      - preserves order and deduplicates
    """
    text = re.sub(r'\s+', ' ', text)
    candidates: List[str] = []

    # 1) multi-word TitleCase phrases (2+ words)
    for m in re.finditer(r'((?:\b[A-Z][a-z0-9]{1,}\b(?:\s+|[-\s])){2,6})', text):
        phrase = _clean_kw_candidate(m.group(0))
        if phrase:
            candidates.append(phrase)

    # 2) acronyms/allcaps (2-6 chars)
    for m in re.finditer(r'\b([A-Z]{2,6})\b', text):
        acr = m.group(1).strip()
        candidates.append(acr)

    # 3) medical whitelist matches
    lowered = text.lower()
    for term in _MEDICAL_WHITELIST:
        if term in lowered:
            candidates.append(term)

    # 4) fallback - capitalized words (single)
    if len(candidates) < max_keywords:
        for w in re.findall(r'\b([A-Z][a-z]{3,})\b', text):
            candidates.append(w)

    # filter & deduplicate while preserving order
    seen = set()
    out: List[str] = []
    for c in candidates:
        ck = c.strip()
        if not ck:
            continue
        kl = ck.lower()
        # drop noisy single tokens or stopwords
        if kl in _NOISY_WORDS or kl in _STOP:
            continue
        # drop tokens that are just names might still be useful but frequently noisy;
        # keep if they co-occur with a medical term or multiword phrase
        # (we keep single capitalized tokens only if they are meaningful/acronym)
        if len(ck.split()) == 1 and not ck.isupper() and len(ck) < 4:
            continue
        if kl not in seen:
            out.append(ck)
            seen.add(kl)
        if len(out) >= max_keywords:
            break

    # final pass: if we have nothing, pick some safe words (avoid filler)
    if not out:
        for w in re.findall(r'\b([A-Za-z]{4,})\b', text):
            wl = w.lower()
            if wl not in _STOP and wl not in _NOISY_WORDS:
                out.append(w)
                if len(out) >= max_keywords:
                    break

    return out[:max_keywords]

# topics derived from keywords - small helper
def derive_topics(keywords: List[str], max_topics: int = 5) -> List[str]:
    topics = []
    for k in keywords:
        kl = k.lower()
        # prefer short domain phrases or whitelist
        if len(k.split()) <= 4 and kl not in topics:
            topics.append(k)
        if len(topics) >= max_topics:
            break
    return topics

# --- chunking (token-aware when possible) ---------------------------------

def _count_tokens_tiktoken(text: str, model: str = "gpt2") -> int:
    """
    If tiktoken is available, use it to count tokens. Default model name is not critical:
    user can change model when calling chunk_text via the token_model argument.
    """
    if not TIKTOKEN_AVAILABLE:
        raise RuntimeError("tiktoken not available")
    enc = tiktoken.get_encoding("cl100k_base") if hasattr(tiktoken, "get_encoding") else tiktoken.encoding_for_model(model)
    return len(enc.encode(text))

def chunk_text(
    text: str,
    chunk_size: int = 1500,
    overlap: int = 250,
    use_sentence_split: bool = True,
    token_model: Optional[str] = None
) -> List[str]:
    """
    Split text into overlapping chunks.

    - If tiktoken is installed and token_model provided (or default), we split by token counts (preferred).
    - Otherwise we approximate tokens via 4 chars -> 1 token and split by character counts.
    - chunk_size and overlap units: tokens if tiktoken used, else characters approximation.
    """
    if not text:
        return []

    # token-aware mode
    token_mode = TIKTOKEN_AVAILABLE and (token_model is not None or TIKTOKEN_AVAILABLE)
    approx_char_per_token = 4.0

    if token_mode:
        # use tiktoken encoding
        enc = None
        try:
            # prefer cl100k_base tokenization (OpenAI)
            enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            try:
                enc = tiktoken.encoding_for_model(token_model) if token_model else tiktoken.get_encoding("cl100k_base")
            except Exception:
                enc = None

        # fallback to sentence-based grouping but count tokens via encoding
        sentences = nltk.sent_tokenize(text) if use_sentence_split else [text]
        chunks: List[str] = []
        current = []
        current_tokens = 0
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            tcount = len(enc.encode(s)) if enc else max(1, int(len(s) / approx_char_per_token))
            if not current or current_tokens + tcount <= chunk_size:
                current.append(s)
                current_tokens += tcount
            else:
                chunks.append(" ".join(current).strip())
                # overlap: keep last sentences that amount to ~overlap tokens
                if overlap > 0:
                    # build overlap by walking current backwards
                    ov_tokens = 0
                    overlap_parts = []
                    for part in reversed(current):
                        part_tok = len(enc.encode(part)) if enc else max(1, int(len(part) / approx_char_per_token))
                        if ov_tokens + part_tok > overlap:
                            break
                        overlap_parts.insert(0, part)
                        ov_tokens += part_tok
                    current = overlap_parts + [s] if overlap_parts else [s]
                    current_tokens = ov_tokens + tcount
                else:
                    current = [s]
                    current_tokens = tcount
        if current:
            chunks.append(" ".join(current).strip())
        logging.info(f"chunk_text(token-aware) -> {len(chunks)} chunks (chunk_size={chunk_size} tokens, overlap={overlap} tokens)")
        return chunks

    # fallback: character-based approximation (4 chars per token)
    if use_sentence_split:
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current = []
        cur_len = 0
        for s in sentences:
            slen = len(s)
            if cur_len + slen <= chunk_size or not current:
                current.append(s)
                cur_len += slen
            else:
                chunks.append(" ".join(current).strip())
                # keep overlap characters from previous chunk end
                overlap_text = " ".join(current)[-overlap:].strip()
                if overlap_text:
                    current = [overlap_text, s]
                    cur_len = len(overlap_text) + slen
                else:
                    current = [s]
                    cur_len = slen
        if current:
            chunks.append(" ".join(current).strip())
    else:
        # pure char-split fallback
        chunks = []
        start = 0
        L = len(text)
        while start < L:
            end = min(L, start + chunk_size)
            chunks.append(text[start:end].strip())
            start += chunk_size - overlap
    logging.info(f"chunk_text(char-approx) -> {len(chunks)} chunks (chunk_size~{chunk_size} chars, overlap~{overlap} chars)")
    return chunks

def paragraph_split(text: str, max_chunk_size: int = 1500, overlap: int = 250, token_model: Optional[str] = None) -> List[str]:
    """
    Split text into logical paragraph-aware chunks. It will merge short adjacent paragraphs so that tiny
    paragraphs do not create many tiny chunks.
    """
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    # merge short paras (e.g., <300 chars) with next to reduce fragmentation
    merged_paras = []
    i = 0
    while i < len(paras):
        p = paras[i]
        if len(p) < 300 and i + 1 < len(paras):
            # merge until combined length > 300 or next is long
            merged = p
            j = i + 1
            while j < len(paras) and len(merged) < 600:
                merged += "\n\n" + paras[j]
                j += 1
            merged_paras.append(merged)
            i = j
        else:
            merged_paras.append(p)
            i += 1

    chunks = []
    for p in merged_paras:
        if TIKTOKEN_AVAILABLE and token_model:
            # use token-aware chunking to respect tokens
            # approximate token count via tiktoken if available
            p_chunks = chunk_text(p, chunk_size=max_chunk_size, overlap=overlap, use_sentence_split=True, token_model=token_model)
        else:
            p_chunks = chunk_text(p, chunk_size=max_chunk_size, overlap=overlap, use_sentence_split=True)
        chunks.extend(p_chunks)
    logging.info(f"paragraph_split -> {len(chunks)} chunks from {len(merged_paras)} merged paragraphs")
    return chunks

# --- final chunk_with_metadata --------------------------------------------

def chunk_with_metadata(
    text: str,
    filename: Optional[str] = None,
    max_chunk_size: int = 1500,
    overlap: int = 250,
    token_model: Optional[str] = None
) -> List[Dict]:
    """
    Splits document text into enriched chunks:
      - paper, paper_id, chunk_id
      - section, subsection
      - topics, keywords
      - text (full chunk)
    Uses token-aware splitting if tiktoken is available and token_model passed.
    """
    paper_name = filename or "paper"
    paper_id = sane_paper_id(paper_name)
    paras = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    chunks = []
    fp_seen = set()
    for i, p in enumerate(paras):
        heading = extract_section_heading(p)
        section = heading[0] if heading else ""
        subsection = heading[1] if heading and heading[1] else None
        p_chunks = paragraph_split(p, max_chunk_size=max_chunk_size, overlap=overlap, token_model=token_model)
        for j, c in enumerate(p_chunks):
            fp = fingerprint(c)
            if fp in fp_seen:
                continue
            fp_seen.add(fp)
            kws = extract_keywords(c, max_keywords=12)
            topics = derive_topics(kws, max_topics=5)
            chunks.append({
                "paper": paper_name,
                "paper_id": paper_id,
                "chunk_id": f"{i}_{j}",
                "section": section,
                "subsection": subsection,
                "topics": topics,
                "keywords": kws,
                "text": c
            })
    logging.info(f"chunk_with_metadata -> produced {len(chunks)} chunks for {paper_name}")
    return chunks
