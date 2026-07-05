"""
Simple RAG (Retrieval-Augmented Generation) layer.

WHY TF-IDF instead of embeddings:
- Zero external dependency / no embedding-API cost or network call
- Deterministic, fast, and fully explainable for a 60-minute build
- Easy to swap for a vector DB (e.g. FAISS + OpenAI/Anthropic embeddings) later
  without changing the calling code - retrieve_context() is the only touchpoint.

This is the "real engineering improvement" for this project: instead of the
naive baseline (dump the entire policy folder into the prompt, or keyword-match
a single file), we chunk every document into paragraphs, index them with
TF-IDF, and retrieve only the top-k most relevant chunks for the user's
specific question. This keeps the LLM prompt small, relevant, and cheap, and
lets us cite which document(s) an answer came from.
"""
import os
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "policies")

_chunks = []          # list[str]
_sources = []         # list[str]  (filename each chunk came from)
_vectorizer = None
_matrix = None


def _load_and_index():
    global _chunks, _sources, _vectorizer, _matrix
    _chunks, _sources = [], []

    for filepath in sorted(glob.glob(os.path.join(DATA_DIR, "*.txt"))):
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        # chunk by paragraph - simple and effective for short policy docs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for p in paragraphs:
            _chunks.append(p)
            _sources.append(os.path.basename(filepath))

    if not _chunks:
        _vectorizer, _matrix = None, None
        return

    _vectorizer = TfidfVectorizer(stop_words="english")
    _matrix = _vectorizer.fit_transform(_chunks)


# build the index once at import time
_load_and_index()


def retrieve_context(question: str, top_k: int = 2, min_score: float = 0.05):
    """
    Returns (context_text, sources) where context_text is the concatenation of
    the top_k most relevant chunks, and sources is the list of filenames used.
    Returns ("", []) if nothing relevant is found above min_score.
    """
    if _vectorizer is None or not _chunks:
        return "", []

    q_vec = _vectorizer.transform([question])
    scores = cosine_similarity(q_vec, _matrix)[0]

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    top_indices = [i for i in ranked[:top_k] if scores[i] >= min_score]

    if not top_indices:
        return "", []

    context = "\n\n".join(_chunks[i] for i in top_indices)
    sources = list(dict.fromkeys(_sources[i] for i in top_indices))  # dedup, keep order
    return context, sources
