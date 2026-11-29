from functools import lru_cache

import ollama

from researchpilot.config import OLLAMA_HOST, OLLAMA_MODEL, TEMPERATURE


@lru_cache(maxsize=1)
def get_ollama_client() -> ollama.Client:
    """Lazily initialize and cache the Ollama client."""
    return ollama.Client(host=OLLAMA_HOST)


def generate_text(
    prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 800,
    num_ctx: int = 8192,
    temperature: float | None = None,
) -> str:
    """
    Generate text using the configured local LLM.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": prompt})

    client = get_ollama_client()
    response = client.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        options={
            "temperature": TEMPERATURE if temperature is None else temperature,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        },
    )

    return response["message"]["content"].strip()