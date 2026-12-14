"""Streamlit UI for the Dataset-Grounded RAG Chatbot."""

from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MIN_SIMILARITY,
    DEFAULT_TOP_K,
    LLM_PROVIDERS,
    REFUSAL_MESSAGE,
)
from src.rag_pipeline import RAGPipeline, RAGResponse, compute_evaluation_metrics

load_dotenv()

st.set_page_config(
    page_title="Crestview University RAG Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_QUESTIONS = [
    "What is the Early Action deadline for Fall undergraduate admission?",
    "How much does a double-occupancy room in Maple Hall cost per semester?",
    "What GPA is needed to keep the Presidential Fellowship?",
    "When is the library open on Sunday, and can I borrow a laptop?",
    "What is the capital city of France?",  # Out-of-dataset test
]

EVAL_BENCHMARK = [
    {
        "type": "Factual",
        "question": "What is the Early Action deadline for Fall undergraduate admission?",
        "expected_record_id": "FAQ-001",
        "expected_answer": "November 15 (Regular Decision is February 1).",
        "should_refuse": False,
    },
    {
        "type": "Factual",
        "question": "What is the undergraduate application fee for international students?",
        "expected_record_id": "FAQ-002",
        "expected_answer": "$75 for international applicants ($55 for domestic).",
        "should_refuse": False,
    },
    {
        "type": "Factual",
        "question": "What is Crestview University's FAFSA school code?",
        "expected_record_id": "FAQ-012",
        "expected_answer": "004921, submitted by February 15 for priority consideration.",
        "should_refuse": False,
    },
    {
        "type": "Factual",
        "question": "How much does an annual commuter parking permit cost?",
        "expected_record_id": "FAQ-033",
        "expected_answer": "$240 per year for Lots B, C, and the East Garage.",
        "should_refuse": False,
    },
    {
        "type": "Paraphrased",
        "question": "If I drop a class in the second week of term, how much money do I get back?",
        "expected_record_id": "FAQ-011",
        "expected_answer": "75% tuition refund during Week 2.",
        "should_refuse": False,
    },
    {
        "type": "Paraphrased",
        "question": "Can I bring my cat or dog to live with me in the dorms?",
        "expected_record_id": "FAQ-026",
        "expected_answer": "No; only non-dangerous fish (<=10 gal) and approved ESA/Service Animals are allowed.",
        "should_refuse": False,
    },
    {
        "type": "Paraphrased",
        "question": "Are vegan or halal meals served on campus?",
        "expected_record_id": "FAQ-025",
        "expected_answer": "Yes, North Commons Dining Hall has vegan and certified halal stations (7:00 AM - 9:30 PM).",
        "should_refuse": False,
    },
    {
        "type": "Paraphrased",
        "question": "Am I allowed to use ChatGPT to write my homework without telling my professor?",
        "expected_record_id": "FAQ-040",
        "expected_answer": "No; submitting AI-generated work without instructor permission violates the Honor Code.",
        "should_refuse": False,
    },
    {
        "type": "Multi-Record",
        "question": "What is the admission process at Crestview University?",
        "expected_record_id": ["FAQ-001", "FAQ-003", "FAQ-004"],
        "expected_answer": "Early Action deadline Nov 15, Regular Decision Feb 1, min GPA 3.0 (3.4 Engineering/Nursing), test-optional through Fall 2027 (SAT 1350/ACT 29 for Honors/Presidential).",
        "should_refuse": False,
    },
    {
        "type": "Out-of-Dataset",
        "question": "Who won the 2022 FIFA World Cup?",
        "expected_record_id": None,
        "expected_answer": REFUSAL_MESSAGE,
        "should_refuse": True,
    },
    {
        "type": "Out-of-Dataset",
        "question": "What is the current salary of the Crestview University President?",
        "expected_record_id": None,
        "expected_answer": REFUSAL_MESSAGE,
        "should_refuse": True,
    },
    {
        "type": "Out-of-Dataset",
        "question": "What is the weather forecast in Tokyo tomorrow?",
        "expected_record_id": None,
        "expected_answer": REFUSAL_MESSAGE,
        "should_refuse": True,
    },
    {
        "type": "Out-of-Dataset",
        "question": "Does Crestview University offer a PhD in Quantum Astrophysics?",
        "expected_record_id": None,
        "expected_answer": REFUSAL_MESSAGE,
        "should_refuse": True,
    },
]


@st.cache_resource(show_spinner="Loading embedding model and building FAISS index...")
def get_default_pipeline() -> RAGPipeline:
    pipeline = RAGPipeline(embedding_model_name=DEFAULT_EMBEDDING_MODEL)
    pipeline.ingest(DEFAULT_DATASET_PATH)
    return pipeline


def _init_session_state() -> None:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = get_default_pipeline()
        st.session_state.dataset_key = "default"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _render_sources(response: RAGResponse) -> None:
    if not response.retrieved_chunks:
        st.caption("No chunks retrieved.")
        return

    status_badge = "Refused (Out-of-Dataset / Low Grounding)" if response.refused else "Grounded in Dataset"
    st.caption(
        f"Status: **{status_badge}** | Provider: `{response.provider}` (`{response.model}`) | "
        f"Top Similarity: `{response.top_similarity:.3f}` | Latency: `{response.latency_seconds:.2f}s`"
    )
    if response.citations:
        st.caption("Citations: " + ", ".join(f"`[{cid}]`" for cid in response.citations))

    with st.expander(f"View Retrieved Source Rows ({len(response.retrieved_chunks)})", expanded=False):
        for item in response.retrieved_chunks:
            st.markdown(
                f"**Rank #{item.rank} — `{item.chunk.record_id}`** "
                f"(Cosine Similarity: `{item.score:.4f}`)"
            )
            st.code(item.chunk.text, language="text")
            if item.chunk.source_row:
                st.json(item.chunk.source_row, expanded=False)


def _handle_query(
    question: str,
    provider: str,
    model: str,
    top_k: int,
    min_similarity: float,
    api_key: str,
    base_url: str,
    temperature: float,
) -> None:
    pipeline: RAGPipeline = st.session_state.pipeline
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant records and generating grounded answer..."):
            try:
                response = pipeline.ask(
                    question=question,
                    provider=provider,
                    model=model,
                    top_k=top_k,
                    min_similarity=min_similarity,
                    api_key=api_key or None,
                    base_url=base_url or None,
                    temperature=temperature,
                )
                st.markdown(response.answer)
                _render_sources(response)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "response": response,
                    }
                )
            except Exception as exc:
                err_msg = f"Error generating response: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})


def main() -> None:
    _init_session_state()

    st.title("🎓 Dataset-Grounded RAG Chatbot")
    st.markdown(
        "Answers questions **strictly from the loaded CSV/JSON dataset** using "
        "`Sentence Transformers` + `FAISS` vector search and an open-weight LLM."
    )

    with st.sidebar:
        st.header("1. Dataset Source")
        dataset_mode = st.radio(
            "Choose dataset",
            ["Default (Crestview University FAQ)", "Upload CSV / JSON"],
            index=0,
        )

        if dataset_mode == "Upload CSV / JSON":
            uploaded_file = st.file_uploader("Upload a .csv or .json dataset", type=["csv", "json"])
            if uploaded_file is not None:
                file_sig = f"upload:{uploaded_file.name}:{uploaded_file.size}"
                if st.session_state.dataset_key != file_sig:
                    with st.spinner("Cleaning dataset, creating embeddings, and building FAISS index..."):
                        custom_pipeline = RAGPipeline(embedding_model_name=DEFAULT_EMBEDDING_MODEL)
                        custom_pipeline.ingest(uploaded_file, source_name=uploaded_file.name)
                        st.session_state.pipeline = custom_pipeline
                        st.session_state.dataset_key = file_sig
                        st.session_state.messages = []
                        st.success(f"Loaded `{uploaded_file.name}`!")
        else:
            if st.session_state.dataset_key != "default":
                st.session_state.pipeline = get_default_pipeline()
                st.session_state.dataset_key = "default"
                st.session_state.messages = []

        stats = st.session_state.pipeline.stats
        if stats:
            c1, c2 = st.columns(2)
            c1.metric("Cleaned Rows", stats.cleaned_rows)
            c2.metric("Indexed Chunks", len(st.session_state.pipeline.documents))
            st.caption(
                f"Source: `{stats.source_name}` | Raw: {stats.raw_rows} | "
                f"Missing dropped: {stats.missing_rows_removed} | Duplicates dropped: {stats.duplicate_rows_removed}"
            )

        st.divider()
        st.header("2. LLM Configuration")
        provider_names = list(LLM_PROVIDERS.keys())
        provider = st.selectbox("LLM Provider", provider_names, index=0)
        provider_meta = LLM_PROVIDERS[provider]
        st.caption(provider_meta["description"])

        model_options = provider_meta["models"] + ["Custom model ID..."]
        selected_model = st.selectbox("Model", model_options, index=0)
        if selected_model == "Custom model ID...":
            model = st.text_input("Enter model identifier", value=provider_meta["models"][0])
        else:
            model = selected_model

        api_key = ""
        base_url = ""
        req_key = provider_meta["requires_key"]
        if req_key:
            default_env = os.getenv(req_key, "")
            api_key = st.text_input(
                f"{req_key}",
                value=default_env,
                type="password",
                help=f"Loaded from environment variable `{req_key}` if set.",
            )
            if not api_key:
                st.info(
                    f"No `{req_key}` detected. Enter a key above or switch to "
                    "`Hugging Face (Local Transformers)` / `Ollama (Local)`."
                )
        elif provider == "Ollama (Local)":
            base_url = st.text_input(
                "Ollama Base URL",
                value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            )

        st.divider()
        st.header("3. Retrieval Settings")
        top_k = st.slider("Top-K Relevant Records", min_value=1, max_value=8, value=DEFAULT_TOP_K)
        min_similarity = st.slider(
            "Min Cosine Similarity Threshold",
            min_value=0.0,
            max_value=0.60,
            value=DEFAULT_MIN_SIMILARITY,
            step=0.05,
            help="Queries whose best chunk falls below this similarity score are refused immediately.",
        )
        temperature = st.slider("LLM Temperature", min_value=0.0, max_value=0.5, value=0.0, step=0.05)

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    tab_chat, tab_data, tab_eval = st.tabs(
        ["💬 Chat Assistant", "📊 Dataset Explorer", "🧪 Evaluation Benchmark"]
    )

    with tab_chat:
        st.caption("Try a sample question or ask your own:")
        cols = st.columns(len(SAMPLE_QUESTIONS))
        for idx, sample in enumerate(SAMPLE_QUESTIONS):
            if cols[idx].button(sample, key=f"sample_{idx}", use_container_width=True):
                st.session_state.pending_question = sample

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "response" in msg:
                    _render_sources(msg["response"])

        user_input = st.chat_input("Ask a question about the loaded dataset...")
        active_question = user_input or st.session_state.pending_question
        if active_question:
            st.session_state.pending_question = None
            _handle_query(
                question=active_question,
                provider=provider,
                model=model,
                top_k=top_k,
                min_similarity=min_similarity,
                api_key=api_key,
                base_url=base_url,
                temperature=temperature,
            )

    with tab_data:
        pipeline: RAGPipeline = st.session_state.pipeline
        if pipeline.df is not None and pipeline.stats is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Raw Records", pipeline.stats.raw_rows)
            m2.metric("Cleaned Records", pipeline.stats.cleaned_rows)
            m3.metric("Missing Removed", pipeline.stats.missing_rows_removed)
            m4.metric("Duplicates Removed", pipeline.stats.duplicate_rows_removed)

            search_filter = st.text_input("Filter dataset rows by keyword")
            display_df = pipeline.df
            if search_filter.strip():
                mask = display_df.astype(str).apply(
                    lambda col: col.str.contains(search_filter.strip(), case=False, na=False)
                ).any(axis=1)
                display_df = display_df[mask]
            st.dataframe(display_df, use_container_width=True, height=460)

    with tab_eval:
        st.subheader("Retrieval & Grounding Evaluation")
        st.markdown(
            f"Runs {len(EVAL_BENCHMARK)} benchmark questions (factual, paraphrased, multi-record, and out-of-dataset) "
            "against the active FAISS index and selected LLM to measure **Retrieval Hit@K**, **Grounding Accuracy**, and **Refusal Accuracy**."
        )
        if st.session_state.dataset_key != "default":
            st.warning("This benchmark is calibrated for the default Crestview University FAQ dataset.")

        run_retrieval_only = st.checkbox(
            "Retrieval-only mode (test FAISS Hit@K without calling the LLM)",
            value=False,
        )

        if st.button("Run Evaluation Benchmark", type="primary"):
            pipeline = st.session_state.pipeline
            rows: List[Dict[str, object]] = []
            metric_records: List[Dict[str, object]] = []
            progress = st.progress(0)

            for i, case in enumerate(EVAL_BENCHMARK):
                q = str(case["question"])
                expected_id = case["expected_record_id"]
                expected_ids = (
                    expected_id if isinstance(expected_id, list) else ([expected_id] if expected_id else [])
                )
                should_refuse = bool(case["should_refuse"])

                retrieved = pipeline.vector_store.search(q, top_k=top_k)
                retrieved_ids = [r.chunk.metadata.get("base_record_id", r.chunk.record_id) for r in retrieved]
                top_score = max((r.score for r in retrieved), default=0.0)

                if not expected_ids:
                    retrieval_ok = top_score < min_similarity
                else:
                    retrieval_ok = any(eid in retrieved_ids for eid in expected_ids)

                if run_retrieval_only:
                    actual_answer = (
                        REFUSAL_MESSAGE
                        if top_score < min_similarity
                        else f"[Top Match {retrieved_ids[0]}] {retrieved[0].chunk.source_row.get('answer', '')}"
                    )
                    grounded_ok = (top_score < min_similarity) if should_refuse else retrieval_ok
                    refusal_ok = (top_score < min_similarity) if should_refuse else False
                    latency = 0.0
                else:
                    try:
                        resp = pipeline.ask(
                            question=q,
                            provider=provider,
                            model=model,
                            top_k=top_k,
                            min_similarity=min_similarity,
                            api_key=api_key or None,
                            base_url=base_url or None,
                            temperature=temperature,
                        )
                        actual_answer = resp.answer
                        refusal_ok = resp.refused if should_refuse else False
                        grounded_ok = (
                            resp.refused
                            if should_refuse
                            else (not resp.refused and retrieval_ok and resp.grounding_passed)
                        )
                        latency = resp.latency_seconds
                    except Exception as exc:
                        actual_answer = f"ERROR: {exc}"
                        grounded_ok = False
                        refusal_ok = False
                        latency = 0.0

                metric_records.append(
                    {
                        "should_refuse": should_refuse,
                        "retrieval_hit": retrieval_ok,
                        "grounded_pass": grounded_ok,
                        "refusal_pass": refusal_ok,
                        "top_score": top_score,
                    }
                )
                rows.append(
                    {
                        "Category": case["type"],
                        "Question": q,
                        "Expected Record": ", ".join(expected_ids) if expected_ids else "None (Refuse)",
                        "Retrieved Top-K": ", ".join(retrieved_ids),
                        "Top Score": round(top_score, 3),
                        "Retrieval Hit": retrieval_ok,
                        "Grounded / Refused Pass": grounded_ok,
                        "Latency (s)": round(latency, 2),
                        "Actual Answer": actual_answer,
                    }
                )
                progress.progress((i + 1) / len(EVAL_BENCHMARK))

            eval_df = pd.DataFrame(rows)
            metrics = compute_evaluation_metrics(metric_records)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(f"Retrieval Hit@{top_k}", f"{metrics['retrieval_hit_at_k']:.1f}%")
            k2.metric("Grounding Accuracy", f"{metrics['grounding_accuracy']:.1f}%")
            k3.metric("Refusal Accuracy", f"{metrics['refusal_accuracy']:.1f}%")
            k4.metric("Avg Top Similarity", f"{metrics['avg_top_similarity_answerable']:.3f}")

            st.dataframe(eval_df, use_container_width=True)
            csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Evaluation Results (CSV)",
                data=csv_bytes,
                file_name="rag_evaluation_results.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
