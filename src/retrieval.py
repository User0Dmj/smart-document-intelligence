"""Local, source-grounded PDF passage retrieval.

The module intentionally performs retrieval rather than free-form generation.
Every result retains its source filename and 1-based PDF page number.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class DocumentChunk:
    """A text chunk and its origin in the source document."""

    text: str
    source: str
    page: int
    chunk_id: int


@dataclass(frozen=True)
class SearchHit:
    """A retrieved chunk with its cosine-similarity ranking score."""

    chunk: DocumentChunk
    score: float


def split_text(
    text: str,
    chunk_words: int = 180,
    overlap_words: int = 35,
) -> list[str]:
    """Split text into overlapping chunks measured in whitespace tokens."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be greater than zero.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be between zero and chunk_words - 1.")

    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if piece:
            chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


def make_chunks(
    pages: Iterable[str],
    source: str,
    chunk_words: int = 180,
    overlap_words: int = 35,
) -> list[DocumentChunk]:
    """Create chunks from page texts while preserving 1-based page numbers."""
    result: list[DocumentChunk] = []
    next_id = 0

    for page_number, page_text in enumerate(pages, start=1):
        for chunk in split_text(page_text or "", chunk_words, overlap_words):
            result.append(
                DocumentChunk(
                    text=chunk,
                    source=source,
                    page=page_number,
                    chunk_id=next_id,
                )
            )
            next_id += 1

    return result


class DocumentIndex:
    """A fitted TF-IDF index over document chunks."""

    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build an index without non-empty document chunks.")

        self.chunks = list(chunks)
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=50000,
        )

        try:
            self.matrix = self.vectorizer.fit_transform(
                [chunk.text for chunk in self.chunks]
            )
        except ValueError as exc:
            raise ValueError(
                "The document does not contain enough searchable text."
            ) from exc

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Return the highest-scoring chunks for a non-empty query."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")
        if not query or not query.strip():
            return []

        query_vector = self.vectorizer.transform([query.strip()])
        scores = cosine_similarity(self.matrix, query_vector).ravel()

        ranked_indices = scores.argsort()[::-1][:top_k]
        return [
            SearchHit(chunk=self.chunks[int(index)], score=float(scores[index]))
            for index in ranked_indices
            if scores[index] > 0
        ]
