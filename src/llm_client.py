"""Unified LLM client supporting Groq, Hugging Face (API & Local), and Ollama."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import requests

from src.config import GROUNDING_SYSTEM_PROMPT, GROUNDING_USER_TEMPLATE

_LOCAL_HF_CACHE: Dict[str, Tuple[Any, Any, str]] = {}


def _build_user_prompt(
    question: str,
    context: str,
    user_template: str = GROUNDING_USER_TEMPLATE,
) -> str:
    return user_template.format(context=context, question=question)


def _call_groq(
    model: str,
    question: str,
    context: str,
    api_key: Optional[str],
    temperature: float,
    max_tokens: int,
    user_template: str,
) -> str:
    from groq import Groq

    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "Groq API key is missing. Enter your GROQ_API_KEY in the sidebar or .env file."
        )

    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, context, user_template)},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content
    return (content or "").strip()


def _call_huggingface_api(
    model: str,
    question: str,
    context: str,
    api_key: Optional[str],
    temperature: float,
    max_tokens: int,
    user_template: str,
) -> str:
    from huggingface_hub import InferenceClient

    token = (api_key or os.getenv("HF_TOKEN", "")).strip()
    if not token:
        raise ValueError(
            "Hugging Face token is missing. Enter your HF_TOKEN in the sidebar or switch to 'Hugging Face (Local Transformers)'."
        )

    client = InferenceClient(model=model, token=token)
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, context, user_template)},
        ],
        temperature=max(temperature, 0.01),
        max_tokens=max_tokens,
    )
    content = response.choices[0].message.content
    return (content or "").strip()


def _load_local_hf_model(model_name: str) -> Tuple[Any, Any, str]:
    if model_name in _LOCAL_HF_CACHE:
        return _LOCAL_HF_CACHE[model_name]

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

    config = AutoConfig.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float32

    if getattr(config, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype)
        arch = "seq2seq"
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        arch = "causal"

    model.eval()
    _LOCAL_HF_CACHE[model_name] = (tokenizer, model, arch)
    return tokenizer, model, arch


def _call_huggingface_local(
    model_name: str,
    question: str,
    context: str,
    temperature: float,
    max_tokens: int,
    user_template: str,
) -> str:
    import torch

    tokenizer, model, arch = _load_local_hf_model(model_name)
    user_prompt = _build_user_prompt(question, context, user_template)

    if arch == "seq2seq":
        full_prompt = f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_prompt}"
        inputs = tokenizer(full_prompt, return_tensors="pt", truncation=True, max_length=1536)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5) if temperature > 0 else 1.0,
            )
        return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

    messages = [
        {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = f"{GROUNDING_SYSTEM_PROMPT}\n\n{user_prompt}\nAssistant:"

    inputs = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=2048)
    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5) if temperature > 0 else 1.0,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_tokens = outputs[0][input_len:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def _call_ollama(
    model: str,
    question: str,
    context: str,
    base_url: Optional[str],
    temperature: float,
    max_tokens: int,
    user_template: str,
) -> str:
    url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": GROUNDING_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(question, context, user_template)},
        ],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    try:
        resp = requests.post(f"{url}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not connect to Ollama at {url}. Ensure Ollama is running (`ollama serve`) and model '{model}' is pulled."
        ) from exc

    data = resp.json()
    return str(data.get("message", {}).get("content", "")).strip()


def generate_grounded_answer(
    provider: str,
    model: str,
    question: str,
    context: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 512,
    user_template: str = GROUNDING_USER_TEMPLATE,
) -> str:
    """Route a grounded RAG prompt to the selected LLM provider."""
    if provider == "Groq API":
        return _call_groq(model, question, context, api_key, temperature, max_tokens, user_template)
    if provider == "Hugging Face (Inference API)":
        return _call_huggingface_api(model, question, context, api_key, temperature, max_tokens, user_template)
    if provider == "Hugging Face (Local Transformers)":
        return _call_huggingface_local(model, question, context, temperature, max_tokens, user_template)
    if provider == "Ollama (Local)":
        return _call_ollama(model, question, context, base_url, temperature, max_tokens, user_template)
    raise ValueError(f"Unknown LLM provider: {provider}")
