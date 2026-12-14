# Crestview University RAG-Based Dataset Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with **Python**, **Pandas**, **Sentence Transformers**, **FAISS**, **Streamlit**, and open/open-weight LLMs (**Groq**, **Hugging Face**, and **Ollama**). The chatbot answers user questions **strictly from the supplied CSV/JSON dataset** and refuses unsupported or out-of-dataset questions without hallucinating.

---

## Architecture

```text
User Question
   │
   ▼
Embedding Model (SentenceTransformers: all-MiniLM-L6-v2)
   │
   ▼
Vector Database (FAISS IndexFlatIP / Cosine Similarity)
   │
   ▼
Top-k Relevant Records + Similarity Scores
   │
   ▼
LLM Prompt with Strict Grounding Rule
("Answer using only the retrieved context. If the context does not contain
 the answer, say: 'I could not find this information in the provided dataset.'")
   │
   ▼
Grounded Answer + Record Citations
   │
   ▼
Streamlit Chat & Evaluation UI
```

---

## Key Features

### Core Requirements
- **Dataset Loading & Cleaning (`src/data_loader.py`)**: Reads `.csv` and `.json` files with Pandas, normalizes whitespace and empty markers, drops missing/incomplete rows, deduplicates records, and reports cleaning stats.
- **Document Chunking**: Converts each record into structured searchable text (`[Record ID | Category | Department]\nQuestion: ...\nAnswer: ...`) with automatic word-boundary chunking for long fields.
- **Embeddings & FAISS Index (`src/vector_store.py`)**: Generates normalized embeddings with `all-MiniLM-L6-v2` and stores them in `faiss.IndexFlatIP` with IDF-weighted lexical reranking (`0.80 * cosine + 0.20 * lexical`) for accurate semantic and keyword retrieval.
- **Strict Grounded Generation & Validation (`src/llm_client.py`, `src/rag_pipeline.py`)**: Sends only the retrieved top-k context and question to the LLM with `temperature=0.0`, enforced by a semantic similarity threshold, multi-record synthesis guidance, false-refusal recovery for high-overlap queries, and post-generation grounding validation.

### Bonus Features Implemented
- **Retrieved Source Rows & Similarity Scores**: Expandable source viewer under every response displaying rank, cosine similarity score, formatted chunk text, and raw JSON row.
- **Source Citations & Conversation History**: Inline record citations (e.g., `[FAQ-001]`) and multi-turn chat history in Streamlit.
- **Upload-Your-Own-Dataset Support**: Upload any `.csv` or `.json` file from the sidebar to automatically clean, embed, and index it on the fly.
- **Multiple LLM Providers**:
  - **Groq API**: `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `openai/gpt-oss-120b`, `openai/gpt-oss-20b`
  - **Hugging Face (Inference API)**: `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`
  - **Hugging Face (Local Transformers)**: `Qwen/Qwen2.5-0.5B-Instruct`, `google/flan-t5-base` (runs locally with no API key)
  - **Ollama (Local)**: `llama3.2`, `llama3.1:8b`, `qwen2.5:7b`, `mistral`
- **Dataset Explorer & Evaluation Benchmark Tabs**: Searchable dataset viewer and an interactive 13-question evaluation page measuring **Retrieval Hit@K**, **Grounding Accuracy**, **Refusal Accuracy**, and latency.

---

## Project Structure

```text
SimplyFI_RAG_Chatbot/
├── app.py                      # Streamlit UI (Chat, Dataset Explorer, Evaluation)
├── data/
│   └── university_faq.csv      # 42 Crestview University FAQ records
├── docs/
│   ├── TEST_REPORT.md          # 12-question test & grounding verification report
│   └── screenshots/            # Working chatbot UI screenshots
├── src/
│   ├── __init__.py
│   ├── config.py               # Prompts, constants, and LLM provider catalog
│   ├── data_loader.py          # CSV/JSON loading, cleaning, and chunking
│   ├── vector_store.py         # SentenceTransformers + FAISS cosine index
│   ├── llm_client.py           # Groq, Hugging Face (API/Local), and Ollama client
│   └── rag_pipeline.py         # End-to-end RAG orchestration
├── tests/
│   ├── test_rag_pipeline.py    # Unit & integration tests (pytest)
│   └── run_evaluation.py       # 12-question CLI benchmark & report generator
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run Instructions

### 1. Create a Python Environment (Python 3.10–3.12 recommended)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Keys (Optional if using Local Hugging Face or Ollama)

Copy `.env.example` to `.env` and add your key(s):

```bash
cp .env.example .env
```

- **Groq API (recommended for fastest responses)**: Get a free key at [console.groq.com](https://console.groq.com/) and set `GROQ_API_KEY=...`. You can also paste the key directly into the Streamlit sidebar.
- **Hugging Face Inference API**: Set `HF_TOKEN=...` in `.env` or the sidebar.
- **No API Key Option**: Select **Hugging Face (Local Transformers)** (`Qwen/Qwen2.5-0.5B-Instruct`) or **Ollama (Local)** directly in the Streamlit sidebar.

### 4. Run the Streamlit Chatbot

```bash
streamlit run app.py
```

Open the URL printed by Streamlit (typically `http://localhost:8501`).

### 5. Run Tests & Evaluation

```bash
# Unit & pipeline tests
pytest -v

# 13-question end-to-end RAG evaluation (updates docs/TEST_REPORT.md)
python tests/run_evaluation.py --write-report
```

---

## Evaluation Metrics

Measured on the 13-question benchmark (`Q01`–`Q13`: 4 factual, 4 paraphrased, 1 multi-record broad query, and 4 out-of-dataset queries) using `all-MiniLM-L6-v2` + FAISS (`top_k=4`, `min_similarity=0.25`) and `Hugging Face (Local Transformers)` (`Qwen/Qwen2.5-0.5B-Instruct`):

| Metric | Result | Description |
|---|---|---|
| **Retrieval Hit@4** | **100.0% (9/9)** | Target supporting record retrieved in top-4 for all answerable queries |
| **Grounding Accuracy** | **88.9% (8/9)** | Answerable queries answered without refusal or unsupported claims |
| **Refusal Accuracy** | **100.0% (4/4)** | Out-of-dataset & university-adjacent unanswerable queries properly refused |
| **Overall Accuracy** | **92.3% (12/13)** | Combined answerable grounding + unanswerable refusal accuracy |

Automated unit/integration tests (`pytest -v`): **11/11 passed**. See [TEST_REPORT.md](docs/TEST_REPORT.md) for per-question results.

---

## Deliverables

1. **Source Dataset**: `data/university_faq.csv`
2. **Python Source Code**: `app.py`, `src/*.py`, `tests/*.py`
3. **Dependencies**: `requirements.txt`
4. **Setup & Run Instructions**: `README.md`
5. **Working Chatbot Screenshots**: `docs/screenshots/`
6. **Test Report (13 Questions)**: `docs/TEST_REPORT.md`
