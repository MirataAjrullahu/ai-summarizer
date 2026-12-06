"""Minimal Groq client (OpenAI-compatible Chat Completions API) using `requests`."""

from __future__ import annotations

import os
import time

import requests

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
MAX_RETRIES = 3


class LLMError(Exception):
    """Raised when the LLM call fails."""


class GroqClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: int = 60):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise LLMError(
                "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
                "and put it in a .env file (see .env.example)."
            )
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        self.timeout = timeout

    def complete(self, system: str, user: str, max_tokens: int = 1024, temperature: float = 0.2) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if self.model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = requests.post(GROQ_URL, json=payload, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt == MAX_RETRIES:
                    raise LLMError(f"Network error talking to Groq: {exc}") from exc
                time.sleep(2 * attempt)
                continue

        
            if resp.status_code == 429 and attempt < MAX_RETRIES:
                time.sleep(_retry_after(resp, default=5 * attempt))
                continue
            if resp.status_code >= 500 and attempt < MAX_RETRIES:
                time.sleep(2 * attempt)
                continue
            if not resp.ok:
                raise LLMError(f"Groq API error {resp.status_code}: {_error_message(resp)}")

            try:
                return resp.json()["choices"][0]["message"]["content"].strip()
            except (KeyError, IndexError, ValueError) as exc:
                raise LLMError(f"Unexpected response from Groq: {resp.text[:300]}") from exc

        raise LLMError("Groq request failed after retries") 


def _retry_after(resp: requests.Response, default: float) -> float:
    value = resp.headers.get("retry-after")
    try:
        return min(float(value), 60.0) if value else default
    except ValueError:
        return default


def _error_message(resp: requests.Response) -> str:
    try:
        return resp.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return resp.text[:300]
