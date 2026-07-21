
from __future__ import annotations
from typing import List, Dict, Any, Tuple
import re

def split_text_into_chunks(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> List[str]:
    # Creating chunker by characters with overlap
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - chunk_overlap
        if start < 0: start = 0
    return chunks

def sentence_split(text: str) -> List[str]:
    # Spliting Sentence
    return re.split(r'(?<=[.!?])\s+', text.strip())

def highlight_sentences(query: str, text: str, max_sentences: int = 5) -> str:
    sentences = sentence_split(text)
    q_terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
    scored = []
    for s in sentences:
        s_terms = set(re.findall(r"\w+", s.lower()))
        score = sum(1 for t in q_terms if t in s_terms)
        if score > 0:
            scored.append((score, s))
    scored.sort(key=lambda x: (-x[0], len(x[1])))
    selected = [s for _, s in scored[:max_sentences]]
    return " ".join(selected) if selected else sentences[:2][0] if sentences else text
