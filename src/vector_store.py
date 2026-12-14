"""Sentence Transformers embedding generation and hybrid FAISS vector search."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_EMBEDDING_MODEL
from src.data_loader import DocumentChunk

_EMBEDDER_CACHE: Dict[str, SentenceTransformer] = {}

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "many", "much", "my",
    "of", "on", "or", "per", "the", "to", "what", "when", "where", "which",
    "who", "with", "you", "your",
}


def _normalize_token(token: str) -> str:
    """Lightweight suffix normalization so singular/plural variants match cleanly."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and not token.endswith("ses"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize_content(text: str) -> List[str]:
    """Extract normalized non-stopword alphanumeric tokens from text."""
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [
        _normalize_token(tok)
        for tok in raw_tokens
        if len(tok) > 1 and tok not in _STOPWORDS
    ]


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model."""
    if model_name not in _EMBEDDER_CACHE:
        _EMBEDDER_CACHE[model_name] = SentenceTransformer(model_name)
    return _EMBEDDER_CACHE[model_name]


@dataclass
class RetrievedChunk:
    """A retrieved document chunk along with its cosine similarity score and rank."""

    chunk: DocumentChunk
    score: float
    rank: int
    hybrid_score: float = 0.0
    lexical_score: float = 0.0


class FAISSVectorStore:
    """In-memory FAISS cosine-similarity index with IDF-weighted lexical reranking."""

    def __init__(self, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.embedding_model_name = embedding_model_name
        self.model = get_embedding_model(embedding_model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.documents: List[DocumentChunk] = []
        self._doc_tokens: List[Set[str]] = []
        self._idf: Dict[str, float] = {}

    def build_index(self, documents: List[DocumentChunk]) -> int:
        """Encode documents into normalized vectors and build a FAISS IndexFlatIP."""
        if not documents:
            raise ValueError("Cannot build vector index from an empty document list.")

        texts = [doc.text for doc in documents]
        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)

        doc_tokens: List[Set[str]] = []
        df_counts: Counter[str] = Counter()
        for doc in documents:
            tokens = set(tokenize_content(doc.text))
            doc_tokens.append(tokens)
            for tok in tokens:
                df_counts[tok] += 1

        num_docs = len(documents)
        idf = {
            tok: math.log((num_docs + 1.0) / (freq + 1.0)) + 1.0
            for tok, freq in df_counts.items()
        }

        self.index = index
        self.documents = list(documents)
        self._doc_tokens = doc_tokens
        self._idf = idf
        return len(self.documents)

    def _compute_lexical_overlap(self, query_tokens: List[str], doc_idx: int) -> float:
        """Compute IDF-weighted fraction of query tokens present in the document."""
        if not query_tokens:
            return 0.0
        doc_tok_set = self._doc_tokens[doc_idx]
        total_weight = 0.0
        matched_weight = 0.0
        default_idf = math.log((len(self.documents) + 1.0) / 1.0) + 1.0
        for tok in set(query_tokens):
            weight = self._idf.get(tok, default_idf)
            total_weight += weight
            if tok in doc_tok_set:
                matched_weight += weight
        return matched_weight / total_weight if total_weight > 0 else 0.0

    def search(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks using dense cosine + lexical reranking."""
        if self.index is None or not self.documents:
            raise RuntimeError("Vector index has not been built yet.")

        clean_query = query.strip()
        if not clean_query:
            return []

        k = min(max(1, top_k), len(self.documents))
        candidate_k = min(len(self.documents), max(k * 4, 16))

        query_vec = self.model.encode(
            [clean_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        scores, indices = self.index.search(query_vec, candidate_k)
        query_tokens = tokenize_content(clean_query)

        candidates: List[RetrievedChunk] = []
        for doc_idx, dense_score in zip(indices[0], scores[0]):
            if doc_idx < 0 or doc_idx >= len(self.documents):
                continue
            cos_score = float(dense_score)
            lex_score = self._compute_lexical_overlap(query_tokens, int(doc_idx))
            hybrid = 0.80 * cos_score + 0.20 * lex_score
            candidates.append(
                RetrievedChunk(
                    chunk=self.documents[doc_idx],
                    score=cos_score,
                    rank=0,
                    hybrid_score=hybrid,
                    lexical_score=lex_score,
                )
            )

        candidates.sort(key=lambda item: (item.hybrid_score, item.score), reverse=True)
        top_results = candidates[:k]
        for rank_idx, item in enumerate(top_results, start=1):
            item.rank = rank_idx
        return top_results
