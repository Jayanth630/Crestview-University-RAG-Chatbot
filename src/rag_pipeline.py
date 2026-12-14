"""End-to-end Retrieval-Augmented Generation (RAG) pipeline."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    GROUNDING_RECOVERY_TEMPLATE,
    REFUSAL_MESSAGE,
)
from src.data_loader import DatasetStats, DocumentChunk, load_and_clean_dataset, prepare_documents
from src.llm_client import generate_grounded_answer
from src.vector_store import FAISSVectorStore, RetrievedChunk, tokenize_content

_META_FILLER_TOKENS = {
    "crestview",
    "university",
    "dataset",
    "provided",
    "context",
    "retrieved",
    "record",
    "source",
    "faq",
    "following",
    "based",
    "according",
    "process",
    "step",
    "steps",
    "include",
    "includes",
    "involve",
    "involves",
    "detail",
    "details",
    "information",
}


@dataclass
class RAGResponse:
    """Complete output of a single RAG query, including sources and timing."""

    question: str
    answer: str
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    top_similarity: float = 0.0
    latency_seconds: float = 0.0
    provider: str = ""
    model: str = ""
    grounding_passed: bool = True
    grounding_notes: str = ""
    recovery_triggered: bool = False


@dataclass
class GroundingValidationResult:
    """Outcome of post-generation grounding validation against retrieved chunks."""

    is_grounded: bool
    filtered_answer: str
    supported_statements: List[str] = field(default_factory=list)
    unsupported_statements: List[str] = field(default_factory=list)


def _split_statements(text: str) -> List[str]:
    """Split an answer into non-empty line/sentence units while preserving decimals."""
    statements: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Keep numbered/bulleted lines intact; split prose paragraphs into sentences.
        if re.match(r"^(?:\d+[.)]|[-*])\s+", line):
            statements.append(line)
        else:
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", line)
            statements.extend(p.strip() for p in parts if p.strip())
    return statements


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric literals (ignoring list prefixes)."""
    cleaned = re.sub(r"^\s*\d+[.)]\s+", "", text)
    return set(re.findall(r"\d+(?:\.\d+)?", cleaned))


def _token_supported(token: str, context_tokens: set[str]) -> bool:
    if token in context_tokens:
        return True
    if len(token) >= 5:
        prefix = token[:5]
        return any(ct.startswith(prefix) or token.startswith(ct[:5]) for ct in context_tokens if len(ct) >= 5)
    return False


def validate_answer_grounding(
    answer: str,
    retrieved: Sequence[RetrievedChunk],
) -> GroundingValidationResult:
    """Verify that answer statements and numeric values are supported by retrieved context."""
    clean_answer = answer.strip()
    if not clean_answer:
        return GroundingValidationResult(is_grounded=False, filtered_answer=REFUSAL_MESSAGE)

    context_text = "\n".join(item.chunk.text for item in retrieved)
    context_tokens = set(tokenize_content(context_text))
    context_numbers = set(re.findall(r"\d+(?:\.\d+)?", context_text))

    statements = _split_statements(clean_answer)
    supported: List[str] = []
    unsupported: List[str] = []

    for stmt in statements:
        # Allow short conversational intro lines such as "Based on the retrieved records:"
        stripped = re.sub(r"^(?:\d+[.)]|[-*])\s+", "", stmt).strip()
        stmt_numbers = _extract_numbers(stmt)
        if not stmt_numbers.issubset(context_numbers):
            unsupported.append(stmt)
            continue

        content_tokens = [
            tok for tok in tokenize_content(stripped) if tok not in _META_FILLER_TOKENS
        ]
        if not content_tokens:
            # Pure header/filler sentence without factual claims
            if stmt.endswith(":"):
                supported.append(stmt)
            continue

        matched_count = sum(1 for tok in content_tokens if _token_supported(tok, context_tokens))
        overlap_ratio = matched_count / len(content_tokens)

        if overlap_ratio >= 0.40 or (len(content_tokens) <= 2 and matched_count >= 1):
            supported.append(stmt)
        else:
            unsupported.append(stmt)

    # Filter out trailing orphan headers if all subsequent bullets were stripped
    while supported and supported[-1].endswith(":"):
        supported.pop()

    if not supported:
        return GroundingValidationResult(
            is_grounded=False,
            filtered_answer=REFUSAL_MESSAGE,
            supported_statements=[],
            unsupported_statements=unsupported,
        )

    filtered_text = "\n".join(supported) if "\n" in clean_answer else " ".join(supported)
    return GroundingValidationResult(
        is_grounded=(len(unsupported) == 0),
        filtered_answer=filtered_text.strip(),
        supported_statements=supported,
        unsupported_statements=unsupported,
    )


def compute_evaluation_metrics(records: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """Compute Retrieval Hit@K, Grounding Accuracy, Refusal Accuracy, and Overall Accuracy."""
    answerable = [r for r in records if not bool(r.get("should_refuse", False))]
    unanswerable = [r for r in records if bool(r.get("should_refuse", False))]

    retrieval_hit_k = (
        sum(1 for r in answerable if bool(r.get("retrieval_hit", False))) / len(answerable) * 100.0
        if answerable
        else 0.0
    )
    grounding_acc = (
        sum(1 for r in answerable if bool(r.get("grounded_pass", False))) / len(answerable) * 100.0
        if answerable
        else 0.0
    )
    refusal_acc = (
        sum(1 for r in unanswerable if bool(r.get("refusal_pass", False))) / len(unanswerable) * 100.0
        if unanswerable
        else 0.0
    )
    total = len(records)
    overall_acc = (
        (
            sum(1 for r in answerable if bool(r.get("grounded_pass", False)))
            + sum(1 for r in unanswerable if bool(r.get("refusal_pass", False)))
        )
        / total
        * 100.0
        if total
        else 0.0
    )
    avg_sim_answerable = (
        sum(float(r.get("top_score", 0.0)) for r in answerable) / len(answerable)
        if answerable
        else 0.0
    )
    return {
        "retrieval_hit_at_k": retrieval_hit_k,
        "grounding_accuracy": grounding_acc,
        "refusal_accuracy": refusal_acc,
        "overall_accuracy": overall_acc,
        "avg_top_similarity_answerable": avg_sim_answerable,
    }


class RAGPipeline:
    """Coordinates dataset loading, embedding/FAISS indexing, retrieval, and grounded generation."""

    def __init__(self, embedding_model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.embedding_model_name = embedding_model_name
        self.vector_store = FAISSVectorStore(embedding_model_name=embedding_model_name)
        self.df: Optional[pd.DataFrame] = None
        self.stats: Optional[DatasetStats] = None
        self.documents: List[DocumentChunk] = []

    def ingest(
        self,
        source: Union[str, Path, BinaryIO] = DEFAULT_DATASET_PATH,
        source_name: Optional[str] = None,
    ) -> DatasetStats:
        """Load, clean, chunk, embed, and index a CSV/JSON dataset."""
        df, stats = load_and_clean_dataset(source, source_name=source_name)
        documents = prepare_documents(df)
        self.vector_store.build_index(documents)
        self.df = df
        self.stats = stats
        self.documents = documents
        return stats

    @staticmethod
    def format_context(retrieved: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a clean numbered context block for the LLM."""
        sections = []
        for item in retrieved:
            sections.append(
                f"[Source {item.rank} | Similarity: {item.score:.4f}]\n{item.chunk.text}"
            )
        return "\n\n".join(sections)

    @staticmethod
    def is_refusal(answer: str) -> bool:
        """Check whether the model response refuses to answer from outside knowledge."""
        lowered = answer.lower()
        return (
            REFUSAL_MESSAGE.lower() in lowered
            or "could not find this information in the provided dataset" in lowered
            or "not available in the provided dataset" in lowered
        )

    @staticmethod
    def _should_retry_false_refusal(
        question: str,
        retrieved: Sequence[RetrievedChunk],
        top_score: float,
    ) -> bool:
        """Detect likely false refusals where retrieved records strongly match the query topic."""
        if not retrieved or top_score < 0.62:
            return False
        strong_hits = [item for item in retrieved if item.score >= 0.60]
        if not strong_hits:
            return False

        # Require meaningful lexical/topic alignment in addition to high semantic similarity,
        # so out-of-dataset queries on familiar entities (e.g. university president salary) do not trigger.
        query_tokens = [
            tok for tok in tokenize_content(question) if tok not in _META_FILLER_TOKENS
        ]
        if not query_tokens:
            return len(strong_hits) >= 2

        top_lex = max(item.lexical_score for item in strong_hits)
        return top_lex >= 0.30 or top_score >= 0.70

    def ask(
        self,
        question: str,
        provider: str,
        model: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
    ) -> RAGResponse:
        """Retrieve relevant context and generate a strictly grounded answer."""
        if self.df is None or not self.documents:
            raise RuntimeError("No dataset is loaded. Call ingest() first.")

        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question cannot be empty.")

        start_time = time.perf_counter()
        retrieved = self.vector_store.search(clean_q, top_k=top_k)
        top_score = max((item.score for item in retrieved), default=0.0)

        # Guardrail 1: If no chunk exceeds the minimum semantic similarity threshold, refuse directly.
        if not retrieved or top_score < min_similarity:
            elapsed = time.perf_counter() - start_time
            return RAGResponse(
                question=clean_q,
                answer=REFUSAL_MESSAGE,
                retrieved_chunks=retrieved,
                citations=[],
                refused=True,
                refusal_reason=f"Top similarity ({top_score:.3f}) is below threshold ({min_similarity:.2f}).",
                top_similarity=top_score,
                latency_seconds=elapsed,
                provider=provider,
                model=model,
                grounding_passed=True,
                grounding_notes="Pre-generation similarity threshold refused out-of-dataset query.",
            )

        context_text = self.format_context(retrieved)
        answer = generate_grounded_answer(
            provider=provider,
            model=model,
            question=clean_q,
            context=context_text,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
        )

        recovery_triggered = False
        if self.is_refusal(answer) and self._should_retry_false_refusal(clean_q, retrieved, top_score):
            recovery_triggered = True
            recovery_answer = generate_grounded_answer(
                provider=provider,
                model=model,
                question=clean_q,
                context=context_text,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
                user_template=GROUNDING_RECOVERY_TEMPLATE,
            )
            if recovery_answer and not self.is_refusal(recovery_answer):
                answer = recovery_answer

        elapsed = time.perf_counter() - start_time
        refused = self.is_refusal(answer)

        if refused:
            return RAGResponse(
                question=clean_q,
                answer=answer or REFUSAL_MESSAGE,
                retrieved_chunks=retrieved,
                citations=[],
                refused=True,
                refusal_reason="LLM determined the retrieved context did not answer the question.",
                top_similarity=top_score,
                latency_seconds=elapsed,
                provider=provider,
                model=model,
                grounding_passed=True,
                grounding_notes="Refusal verified.",
                recovery_triggered=recovery_triggered,
            )

        # Guardrail 2: Post-generation grounding check to strip/reject unsupported claims.
        validation = validate_answer_grounding(answer, retrieved)
        final_answer = validation.filtered_answer
        if self.is_refusal(final_answer):
            return RAGResponse(
                question=clean_q,
                answer=REFUSAL_MESSAGE,
                retrieved_chunks=retrieved,
                citations=[],
                refused=True,
                refusal_reason="Generated response failed post-generation grounding validation.",
                top_similarity=top_score,
                latency_seconds=elapsed,
                provider=provider,
                model=model,
                grounding_passed=False,
                grounding_notes="All generated statements lacked sufficient support in retrieved context.",
                recovery_triggered=recovery_triggered,
            )

        cited = [
            item.chunk.record_id
            for item in retrieved
            if item.chunk.record_id in final_answer
        ]
        citations = cited if cited else [item.chunk.record_id for item in retrieved[:2]]
        notes = (
            "All statements grounded in retrieved context."
            if validation.is_grounded
            else f"Filtered {len(validation.unsupported_statements)} unsupported statement(s)."
        )

        return RAGResponse(
            question=clean_q,
            answer=final_answer,
            retrieved_chunks=retrieved,
            citations=citations,
            refused=False,
            refusal_reason="",
            top_similarity=top_score,
            latency_seconds=elapsed,
            provider=provider,
            model=model,
            grounding_passed=True,
            grounding_notes=notes,
            recovery_triggered=recovery_triggered,
        )
