"""Configuration, model catalogs, and strict RAG grounding prompts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "university_faq.csv"

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4
DEFAULT_MIN_SIMILARITY = 0.25

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

GROUNDING_SYSTEM_PROMPT = (
    "You are a strict dataset-grounded assistant. "
    "Answer using only the retrieved context. "
    'If the context does not contain the answer, say: "I could not find this information in the provided dataset." '
    "Do not invent facts. "
    "Do not invent form names, steps, or outside knowledge. "
    "When retrieved records contain relevant facts (even partial details for a broad question), "
    "answer directly in clear, complete sentences using ONLY those facts and cite the Record ID(s) shown in the context. "
    "Do not refuse when relevant facts exist in the retrieved context."
)

GROUNDING_USER_TEMPLATE = (
    "Retrieved Context:\n"
    "{context}\n\n"
    "User Question: {question}\n\n"
    "Instructions: Answer using only the retrieved context in clear, complete sentences "
    "(preserving exact conditions such as applicant type, dates, or thresholds). "
    'If the context does not contain the answer, say: "I could not find this information in the provided dataset." '
    "Do not invent facts."
)

GROUNDING_RECOVERY_TEMPLATE = (
    "Retrieved Context:\n"
    "{context}\n\n"
    "User Question: {question}\n\n"
    "Important Clarification: The retrieved context above contains records directly related to the topic of the question. "
    "Synthesize a concise, factual answer using ONLY the facts explicitly stated in the retrieved records and cite their Record IDs. "
    "If the question is broad, state what the dataset specifies (such as deadlines, requirements, fees, or procedures explicitly listed) without inventing unstated steps. "
    'Only say "I could not find this information in the provided dataset." if none of the retrieved records contain any relevant facts for the question.'
)

LLM_PROVIDERS = {
    "Groq API": {
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
        "requires_key": "GROQ_API_KEY",
        "description": "Fast cloud inference via Groq Chat Completions (Llama & GPT-OSS).",
    },
    "Hugging Face (Inference API)": {
        "models": [
            "Qwen/Qwen2.5-7B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
        ],
        "requires_key": "HF_TOKEN",
        "description": "Serverless open-weight models via Hugging Face Inference API.",
    },
    "Hugging Face (Local Transformers)": {
        "models": [
            "Qwen/Qwen2.5-0.5B-Instruct",
            "google/flan-t5-base",
        ],
        "requires_key": None,
        "description": "Runs locally via Hugging Face Transformers (no API key required).",
    },
    "Ollama (Local)": {
        "models": [
            "llama3.2",
            "llama3.1:8b",
            "qwen2.5:7b",
            "mistral",
        ],
        "requires_key": None,
        "description": "Runs locally against a running Ollama daemon (http://localhost:11434).",
    },
}
