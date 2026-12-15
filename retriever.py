"""PadhaiMitra retrieval core: load notes -> chunk -> embed -> FAISS search.

Answers are extractive by default (return the most relevant passage with its
source). If GEMINI_API_KEY is set in the environment, answers are generated
with Gemini grounded on the retrieved passages instead.
"""

import os

_MODEL = None
_DIM = None


_ocr_reader = None


def _load_image_text(path):
    """OCR a photo/screenshot of notes (for scanned pages exported as images)."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr

        _ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    results = _ocr_reader.readtext(str(path))
    return " ".join(text for _bbox, text, _prob in results)


def load_text_pages(path):
    """Return [{'page': int, 'text': str}] for a .txt, .pdf, or image file."""
    lower = str(path).lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(path)
        return [{"page": i + 1, "text": (page.extract_text() or "")}
                for i, page in enumerate(reader.pages)]
    if lower.endswith((".png", ".jpg", ".jpeg")):
        return [{"page": 1, "text": _load_image_text(path)}]
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [{"page": 1, "text": f.read()}]


RELEVANCE_THRESHOLD = 0.25


def is_relevant(hits, threshold=RELEVANCE_THRESHOLD):
    """True if the best hit is similar enough to be treated as an answer source.

    Measured on sample notes: relevant questions scored 0.64-0.72,
    an out-of-scope question scored 0.05.
    """
    return bool(hits) and float(hits[0].get("score", 0)) >= threshold


def split_text(text, page, chunk_size=800, overlap=120):
    """Split one page into overlapping chunks, preferring sentence boundaries."""
    text = " ".join(str(text).split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + chunk_size // 2, end)
            if cut != -1:
                end = cut + 1  # end chunk at a sentence boundary when possible
        chunks.append({"page": page, "text": text[start:end]})
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages, chunk_size=800, overlap=120):
    chunks = []
    for p in pages:
        chunks.extend(split_text(p["text"], p["page"], chunk_size, overlap))
    return chunks


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")  # ~90 MB, downloads once
    return _MODEL


class NoteIndex:
    """FAISS index over note chunks (cosine similarity via normalized vectors)."""

    def __init__(self, chunks):
        import faiss
        import numpy as np

        if not chunks:
            raise ValueError("No text chunks found. Is the document empty or scanned images only?")
        self.chunks = chunks
        model = _get_model()
        embeddings = model.encode([c["text"] for c in chunks],
                                  normalize_embeddings=True, show_progress_bar=False)
        self._model = model
        self._index = faiss.IndexFlatIP(embeddings.shape[1])
        self._index.add(np.asarray(embeddings, dtype="float32"))

    def search(self, query, top_k=3):
        import numpy as np

        q = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        scores, ids = self._index.search(np.asarray(q, dtype="float32"), min(top_k, len(self.chunks)))
        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            chunk = dict(self.chunks[int(idx)])
            chunk["score"] = round(float(score), 3)
            results.append(chunk)
        return results


def generated_answer(question, passages):
    """Optional LLM answer via Gemini REST API. Returns None if no key/fails."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        import requests

        context = "\n\n".join(f"[page {p['page']}] {p['text']}" for p in passages)
        prompt = (
            "Answer the student's question using ONLY the notes below. "
            "If the answer is not in the notes, say so clearly.\n\n"
            f"Notes:\n{context}\n\nQuestion: {question}"
        )
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               "gemini-2.5-flash:generateContent?key=" + api_key)
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        resp.raise_for_status()
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip() or None
    except Exception:
        return None
