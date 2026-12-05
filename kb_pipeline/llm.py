"""Optional zero-dependency OpenAI-compatible / HTTP LLM synthesis adapter with strict claim guardrails."""

from __future__ import annotations

import json
import os
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen


class LLMGenerator(Protocol):
    """Protocol for optional LLM response synthesis constrained to verified KB snippets."""

    def synthesize(self, query: str, snippets: list[str]) -> str | None:
        """Return a natural-language reply grounded solely in `snippets`, or None to fall back."""
        ...


class OptionalHTTPLLMGenerator:
    """Zero-dependency HTTP adapter (OpenAI-compatible /chat/completions) enabled only via env vars."""

    def __init__(
        self,
        *,
        api_key: str = "",
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.endpoint = endpoint.strip()
        self.model = model.strip()
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(cls) -> "OptionalHTTPLLMGenerator":
        return cls(
            api_key=os.environ.get("RUDRA_LLM_API_KEY", ""),
            endpoint=os.environ.get(
                "RUDRA_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions"
            ),
            model=os.environ.get("RUDRA_LLM_MODEL", "gpt-4o-mini"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.endpoint)

    def synthesize(self, query: str, snippets: list[str]) -> str | None:
        """Synthesize a concise reply strictly from verified `snippets`; returns None if disabled or errored."""
        if not self.enabled or not snippets:
            return None

        system_prompt = (
            "You are Rudra, an enterprise customer support assistant. "
            "Answer the user concisely and politely using ONLY facts, numbers, and rules explicitly present "
            "in the provided Verified Sources. Do not invent numbers, dates, exceptions, or promises."
        )
        context_block = "\n\n".join(f"[{idx}] {txt}" for idx, txt in enumerate(snippets, start=1))
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"Verified Sources:\n{context_block}\n\nCustomer Question: {query}",
                },
            ],
        }
        req = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                return None
            content = str((choices[0].get("message") or {}).get("content", "")).strip()
            return content or None
        except (URLError, TimeoutError, ValueError, KeyError, OSError):
            return None
