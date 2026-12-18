import json
import logging
import time
from collections.abc import Iterator
from functools import lru_cache

import httpx
import ollama

from researchpilot import config

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_ollama_client() -> ollama.Client:
    """Lazily initialize and cache the Ollama client."""
    return ollama.Client(host=config.OLLAMA_HOST)


def _normalize_base_url(raw_url: str, default_url: str) -> str:
    cleaned = (raw_url or default_url).strip().rstrip("/")
    if not cleaned:
        cleaned = default_url.rstrip("/")
    return cleaned


def _resolve_cloud_settings(provider: str) -> tuple[str, str, str]:
    """Return (base_url, api_key, model) for the selected cloud provider."""
    provider = provider.strip().lower()
    if provider == "groq":
        api_key = config.GROQ_API_KEY.strip()
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment or .env.")
        base_url = _normalize_base_url(config.GROQ_BASE_URL, "https://api.groq.com/openai/v1")
        model = (config.GROQ_MODEL or "llama-3.3-70b-versatile").strip()
        return base_url, api_key, model

    if provider == "openrouter":
        api_key = config.OPENROUTER_API_KEY.strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in environment or .env.")
        base_url = _normalize_base_url(
            config.OPENROUTER_BASE_URL, "https://openrouter.ai/api/v1"
        )
        model = (config.OPENROUTER_MODEL or "openrouter/free").strip()
        return base_url, api_key, model

    if provider == "gemini":
        api_key = config.GEMINI_API_KEY.strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env.")
        base_url = _normalize_base_url(
            config.GEMINI_BASE_URL,
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        model = (config.GEMINI_MODEL or "gemini-3.8-flash").strip()
        return base_url, api_key, model

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Use 'ollama', 'groq', 'openrouter', or 'gemini'."
    )


def _build_messages(
    prompt: str,
    system_prompt: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        for turn in history:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})
    return messages


def _cloud_chat_completion(
    provider: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    json_mode: bool,
    max_retries: int = 2,
) -> str:
    base_url, api_key, model = _resolve_cloud_settings(provider)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    url = f"{base_url}/chat/completions"
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            with httpx.Client(timeout=config.LLM_TIMEOUT_SECONDS) as client:
                resp = client.post(url, headers=headers, json=payload)

            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = float(resp.headers.get("retry-after", 2**attempt))
                if attempt < max_retries:
                    logger.warning(
                        "%s returned HTTP %d; retrying in %.1fs...",
                        provider,
                        resp.status_code,
                        retry_after,
                    )
                    time.sleep(min(retry_after, 10.0))
                    continue

            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2**attempt)
                continue
            break

    raise RuntimeError(f"Cloud LLM request ({provider}) failed: {last_error}") from last_error


def _cloud_stream_completion(
    provider: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> Iterator[str]:
    base_url, api_key, model = _resolve_cloud_settings(provider)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    url = f"{base_url}/chat/completions"

    with (
        httpx.Client(timeout=config.LLM_TIMEOUT_SECONDS) as client,
        client.stream("POST", url, headers=headers, json=payload) as resp,
    ):
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[len("data:") :].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
                delta = chunk["choices"][0].get("delta", {}).get("content", "")
                if delta:
                    yield delta
            except (json.JSONDecodeError, KeyError, IndexError):
                continue


def generate_text(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 800,
    num_ctx: int = 8192,
    temperature: float | None = None,
    json_mode: bool = False,
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
) -> str:
    """Generate text using either local Ollama or a configured cloud provider (Groq/OpenRouter)."""
    active_provider = (provider or config.LLM_PROVIDER).strip().lower()
    temp = config.TEMPERATURE if temperature is None else temperature
    messages = _build_messages(prompt, system_prompt=system_prompt, history=history)

    if active_provider == "ollama":
        client = get_ollama_client()
        chat_kwargs: dict = {
            "model": config.OLLAMA_MODEL,
            "messages": messages,
            "options": {
                "temperature": temp,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        if json_mode:
            chat_kwargs["format"] = "json"

        response = client.chat(**chat_kwargs)
        return response["message"]["content"].strip()

    return _cloud_chat_completion(
        provider=active_provider,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temp,
        json_mode=json_mode,
    )


def stream_text(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 800,
    num_ctx: int = 8192,
    temperature: float | None = None,
    history: list[dict[str, str]] | None = None,
    provider: str | None = None,
) -> Iterator[str]:
    """Yield generated text tokens incrementally from Ollama or Groq/OpenRouter."""
    active_provider = (provider or config.LLM_PROVIDER).strip().lower()
    temp = config.TEMPERATURE if temperature is None else temperature
    messages = _build_messages(prompt, system_prompt=system_prompt, history=history)

    if active_provider == "ollama":
        client = get_ollama_client()
        stream = client.chat(
            model=config.OLLAMA_MODEL,
            messages=messages,
            stream=True,
            options={
                "temperature": temp,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        )
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
        return

    yield from _cloud_stream_completion(
        provider=active_provider,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temp,
    )