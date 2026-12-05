"""Zero-dependency Google Gemini AI & OpenAI-compatible REST adapter with grounded claim guardrails."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen


class LLMGenerator(Protocol):
    """Protocol for optional AI synthesis, query understanding, and image OCR."""

    def synthesize(self, query: str, snippets: list[str]) -> str | None:
        """Return a natural-language reply grounded solely in `snippets`, or None to fall back."""
        ...


class OptionalHTTPLLMGenerator:
    """Zero-dependency AI adapter supporting native Google Gemini API and OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        api_key: str = "",
        endpoint: str = "",
        model: str = "gemini-2.0-flash",
        provider: str = "gemini",
        timeout_seconds: float = 12.0,
    ) -> None:
        self.api_key = api_key.strip()
        self.provider = provider.strip().lower() or "gemini"
        self.model = model.strip() or "gemini-2.0-flash"
        self.endpoint = endpoint.strip()
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_env(cls) -> "OptionalHTTPLLMGenerator":
        gemini_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        openai_key = os.environ.get("RUDRA_LLM_API_KEY", "").strip()
        if gemini_key:
            return cls(
                api_key=gemini_key,
                model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
                provider="gemini",
            )
        if openai_key:
            return cls(
                api_key=openai_key,
                endpoint=os.environ.get(
                    "RUDRA_LLM_ENDPOINT", "https://api.openai.com/v1/chat/completions"
                ),
                model=os.environ.get("RUDRA_LLM_MODEL", "gpt-4o-mini"),
                provider="openai",
            )
        return cls(
            api_key="",
            model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
            provider="gemini",
        )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def configure(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        provider: str | None = None,
    ) -> None:
        """Dynamically configure API key, model, or provider at runtime."""
        if api_key is not None:
            self.api_key = api_key.strip()
        if model is not None and model.strip():
            self.model = model.strip()
        if provider is not None and provider.strip():
            self.provider = provider.strip().lower()

    def status_dict(self) -> dict[str, Any]:
        """Return safe UI status metadata without leaking the full API secret."""
        hint = ""
        if self.api_key:
            hint = (
                f"{self.api_key[:4]}...{self.api_key[-4:]}"
                if len(self.api_key) >= 10
                else "***configured***"
            )
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "model": self.model,
            "key_hint": hint,
        }

    def _call_text_llm(
        self, system_prompt: str, user_prompt: str, *, temperature: float = 0.1
    ) -> str | None:
        if not self.enabled:
            return None

        if self.provider == "gemini" or (
            not self.endpoint and self.api_key.startswith("AIza")
        ):
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 512},
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.endpoint or "https://api.openai.com/v1/chat/completions"
            payload = {
                "model": self.model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if "candidates" in data:
                cands = data.get("candidates") or []
                if not cands:
                    return None
                parts = ((cands[0].get("content") or {}).get("parts")) or []
                txt = " ".join(str(p.get("text", "")) for p in parts).strip()
                return txt or None
            choices = data.get("choices") or []
            if not choices:
                return None
            content = str((choices[0].get("message") or {}).get("content", "")).strip()
            return content or None
        except (URLError, TimeoutError, ValueError, KeyError, OSError):
            return None

    def understand_query(self, query: str, language: str = "en") -> str | None:
        """Use Gemini AI to normalize typos, slang, or non-English phrasing into clean search terms."""
        if not self.enabled or not query.strip():
            return None
        sys_p = (
            "Rewrite the customer support query into concise English search keywords for "
            "searching a FAQ and policy knowledge base. Keep ALL exact order IDs (ORD-...), "
            "product SKUs (SKU-...), dates, amounts, and error codes (ERR_...) untouched. "
            "Output ONLY the rewritten search query on one line."
        )
        return self._call_text_llm(
            sys_p, f"Language hint: {language}\nCustomer query: {query}", temperature=0.0
        )

    def synthesize(self, query: str, snippets: list[str]) -> str | None:
        """Synthesize a friendly, concise reply strictly from verified `snippets`."""
        if not self.enabled or not snippets:
            return None

        system_prompt = (
            "You are Rudra, a helpful and polite customer support assistant. "
            "Write a clear, easy-to-understand answer using ONLY facts, numbers, URLs, and policies "
            "explicitly present in the Verified Sources. Keep every number, timeframe, and URL accurate, "
            "and never invent promises or numbers."
        )
        context_block = "\n\n".join(
            f"[{idx}] {txt}" for idx, txt in enumerate(snippets, start=1)
        )
        return self._call_text_llm(
            system_prompt,
            f"Verified Sources:\n{context_block}\n\nCustomer Question: {query}",
            temperature=0.1,
        )

    def extract_image_text(self, content: bytes, mime_type: str = "image/png") -> str | None:
        """Use Gemini Vision multimodal API to extract text/entities from screenshots & invoices."""
        if not self.enabled or not content:
            return None
        if self.provider != "gemini" and not self.api_key.startswith("AIza"):
            return None
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
        b64 = base64.b64encode(content).decode("ascii")
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                "Transcribe all visible text, order IDs, invoice numbers, dates, "
                                "amounts, product SKUs/names, and error codes from this customer "
                                "support image accurately. Return plain text only."
                            )
                        },
                        {"inlineData": {"mimeType": mime_type, "data": b64}},
                    ],
                }
            ],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 512},
        }
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cands = data.get("candidates") or []
            if not cands:
                return None
            parts = ((cands[0].get("content") or {}).get("parts")) or []
            txt = "\n".join(str(p.get("text", "")) for p in parts).strip()
            return txt or None
        except (URLError, TimeoutError, ValueError, KeyError, OSError):
            return None
