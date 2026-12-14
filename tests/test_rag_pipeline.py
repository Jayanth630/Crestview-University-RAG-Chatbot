"""Unit and integration tests for the Dataset-Grounded RAG pipeline."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest

from src.config import DEFAULT_DATASET_PATH, GROUNDING_SYSTEM_PROMPT, REFUSAL_MESSAGE
from src.data_loader import load_and_clean_dataset, prepare_documents
from src.rag_pipeline import RAGPipeline, compute_evaluation_metrics, validate_answer_grounding


def test_default_dataset_loads_cleanly() -> None:
    df, stats = load_and_clean_dataset(DEFAULT_DATASET_PATH)
    assert stats.cleaned_rows >= 40
    assert stats.missing_rows_removed == 0
    assert stats.duplicate_rows_removed == 0
    assert {"id", "category", "question", "answer"}.issubset(set(df.columns))


def test_csv_cleaning_removes_missing_and_duplicates() -> None:
    raw_csv = (
        "id,question,answer,category\n"
        "1,What is the deadline?,Nov 15,Admissions\n"
        "2,What is the deadline?,Nov 15 duplicate,Admissions\n"
        "3,Missing answer row,,General\n"
        "4,N/A,Some answer,General\n"
        ",,,\n"
        "5,Where is the library?,Main Quad,Campus\n"
    )
    bio = io.BytesIO(raw_csv.encode("utf-8"))
    bio.name = "dirty_sample.csv"

    df, stats = load_and_clean_dataset(bio)
    assert stats.raw_rows == 6
    assert stats.missing_rows_removed == 3  # rows 3, 4, and blank row
    assert stats.duplicate_rows_removed == 1  # duplicate question in row 2
    assert stats.cleaned_rows == 2
    assert list(df["id"]) == ["1", "5"]


def test_json_dataset_loading_and_chunking() -> None:
    payload = {
        "faqs": [
            {"id": "B-1", "question": "What is the Wi-Fi name?", "answer": "Crestview-Secure"},
            {"id": "B-2", "question": "Is parking free?", "answer": "No, permits cost $240/year."},
        ]
    }
    bio = io.BytesIO(json.dumps(payload).encode("utf-8"))
    bio.name = "sample.json"

    df, stats = load_and_clean_dataset(bio)
    assert stats.cleaned_rows == 2

    docs = prepare_documents(df)
    assert len(docs) == 2
    assert "Record ID: B-1" in docs[0].text
    assert "Crestview-Secure" in docs[0].text


def test_grounding_prompt_contains_required_rule() -> None:
    required_phrase = (
        'Answer using only the retrieved context. If the context does not contain the answer, '
        'say: "I could not find this information in the provided dataset." Do not invent facts.'
    )
    assert required_phrase in GROUNDING_SYSTEM_PROMPT


def test_faiss_retrieval_factual_and_paraphrased() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)

    factual_hits = pipeline.vector_store.search(
        "What is the Early Action deadline for Fall undergraduate admission?", top_k=3
    )
    assert factual_hits[0].chunk.record_id == "FAQ-001"
    assert factual_hits[0].score > 0.5

    paraphrase_hits = pipeline.vector_store.search(
        "Can I bring my pet dog or cat into the student dorms?", top_k=3
    )
    retrieved_ids = [h.chunk.record_id for h in paraphrase_hits]
    assert "FAQ-026" in retrieved_ids


def test_out_of_dataset_refusal_by_similarity_threshold() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)

    resp = pipeline.ask(
        question="What is the boiling point of liquid nitrogen in Kelvin?",
        provider="Groq API",
        model="llama-3.3-70b-versatile",
        min_similarity=0.30,
    )
    assert resp.refused is True
    assert resp.answer == REFUSAL_MESSAGE


def test_rag_pipeline_grounded_generation_with_mock_llm() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)

    with patch(
        "src.rag_pipeline.generate_grounded_answer",
        return_value="The Early Action deadline is November 15 [FAQ-001].",
    ) as mock_gen:
        resp = pipeline.ask(
            question="When is Early Action due?",
            provider="Groq API",
            model="llama-3.3-70b-versatile",
            api_key="dummy-key",
        )
        assert mock_gen.called
        assert resp.refused is False
        assert "November 15" in resp.answer
        assert "FAQ-001" in resp.citations


def test_admission_process_retrieval_and_false_refusal_recovery() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)

    query = "What is the admission process at Crestview University"
    hits = pipeline.vector_store.search(query, top_k=4)
    hit_ids = [h.chunk.record_id for h in hits]
    assert {"FAQ-001", "FAQ-003", "FAQ-004"}.issubset(set(hit_ids))
    assert hits[0].score >= 0.68

    synthesized = (
        "Based on the retrieved admission records, Early Action applications are due November 15 "
        "and Regular Decision is February 1 [FAQ-001]. General admission requires a minimum 3.0 GPA "
        "(3.4 for Engineering and Nursing) [FAQ-003], and most programs are test-optional through Fall 2027 "
        "except Honors College and Presidential Scholarship applicants (SAT 1350+ or ACT 29+) [FAQ-004]."
    )

    # First call falsely refuses; recovery call returns grounded multi-record synthesis
    with patch(
        "src.rag_pipeline.generate_grounded_answer",
        side_effect=[REFUSAL_MESSAGE, synthesized],
    ) as mock_gen:
        resp = pipeline.ask(
            question=query,
            provider="Groq API",
            model="llama-3.3-70b-versatile",
            api_key="dummy-key",
        )
        assert mock_gen.call_count == 2
        assert resp.recovery_triggered is True
        assert resp.refused is False
        assert resp.grounding_passed is True
        assert "November 15" in resp.answer
        assert "FAQ-001" in resp.citations


def test_grounding_validation_filters_and_rejects_hallucinations() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)
    hits = pipeline.vector_store.search("What is the application deadline for Fall admission?", top_k=4)

    mixed_answer = (
        "The Early Action deadline is November 15 and Regular Decision is February 1 [FAQ-001].\n"
        "All applicants must also pay a mandatory $999 campus interview fee."
    )
    validation = validate_answer_grounding(mixed_answer, hits)
    assert validation.is_grounded is False
    assert "November 15" in validation.filtered_answer
    assert "$999" not in validation.filtered_answer

    # Purely fabricated answer should trigger refusal rather than leaking hallucinations
    with patch(
        "src.rag_pipeline.generate_grounded_answer",
        return_value="Applicants must complete a $999 interview and submit 5 portfolio essays.",
    ):
        resp = pipeline.ask(
            question="What is the Early Action deadline for Fall undergraduate admission?",
            provider="Groq API",
            model="llama-3.3-70b-versatile",
            api_key="dummy-key",
        )
        assert resp.refused is True
        assert resp.answer == REFUSAL_MESSAGE
        assert resp.grounding_passed is False


def test_unanswerable_university_adjacent_queries_stay_refused() -> None:
    pipeline = RAGPipeline()
    pipeline.ingest(DEFAULT_DATASET_PATH)

    unanswerable_questions = [
        "What is the current annual salary of the Crestview University President?",
        "Does Crestview University offer a PhD program in Quantum Astrophysics?",
        "Who won the 2022 FIFA World Cup?",
    ]
    for q in unanswerable_questions:
        with patch(
            "src.rag_pipeline.generate_grounded_answer",
            return_value=REFUSAL_MESSAGE,
        ) as mock_gen:
            resp = pipeline.ask(
                question=q,
                provider="Groq API",
                model="llama-3.3-70b-versatile",
                api_key="dummy-key",
            )
            assert resp.refused is True
            assert resp.answer == REFUSAL_MESSAGE
            # Ensure recovery was NOT triggered on out-of-dataset questions
            assert resp.recovery_triggered is False
            assert mock_gen.call_count <= 1


def test_compute_evaluation_metrics() -> None:
    records = [
        {"should_refuse": False, "retrieval_hit": True, "grounded_pass": True, "refusal_pass": False, "top_score": 0.72},
        {"should_refuse": False, "retrieval_hit": True, "grounded_pass": False, "refusal_pass": False, "top_score": 0.65},
        {"should_refuse": True, "retrieval_hit": True, "grounded_pass": False, "refusal_pass": True, "top_score": 0.14},
        {"should_refuse": True, "retrieval_hit": False, "grounded_pass": False, "refusal_pass": True, "top_score": 0.55},
    ]
    metrics = compute_evaluation_metrics(records)
    assert metrics["retrieval_hit_at_k"] == pytest.approx(100.0)
    assert metrics["grounding_accuracy"] == pytest.approx(50.0)
    assert metrics["refusal_accuracy"] == pytest.approx(100.0)
    assert metrics["overall_accuracy"] == pytest.approx(75.0)
    assert metrics["avg_top_similarity_answerable"] == pytest.approx(0.685)
