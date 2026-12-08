"""Provider-agnostic text-only LLM client with deterministic offline template fallback."""

from __future__ import annotations

import dataclasses
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests

from engine.telemetry import has_active_span, record_llm_usage, traced_span

OFFLINE_MODEL_ID = "offline-template-v1"
SUPPORTED_PROVIDERS = frozenset({"none", "openai", "gemini", "anthropic", "groq"})

_DEFAULT_MODELS: dict[str, str] = {
    "none": OFFLINE_MODEL_ID,
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-3-5-haiku-latest",
}

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_DOTENV_LOADED = False


def strip_reasoning_tags(text: str) -> str:
    """Remove model scratchpad `<think>...</think>` tags while preserving visible text."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def load_dotenv_defaults(dotenv_path: Path | None = None) -> None:
    """Load root `.env` variables via `os.environ.setdefault` (case-insensitive keys)."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED and dotenv_path is None:
        return
    path = dotenv_path or (Path(__file__).resolve().parents[2] / ".env")
    if dotenv_path is None:
        _DOTENV_LOADED = True
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip().upper()
        val = v.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def _read_env_ci(name: str, default: str = "") -> str:
    """Read an environment variable checking exact uppercase first, then lowercase alias."""
    val = os.environ.get(name)
    if val is None:
        val = os.environ.get(name.lower())
    return (val if val is not None else default).strip()


def estimate_token_count(text: str) -> int:
    """Deterministic whitespace/char token approximation for offline usage logging."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(len(stripped.split()), int(math.ceil(len(stripped) / 4.0)))


@dataclasses.dataclass(frozen=True)
class LLMConfig:
    """Environment-driven LLM client configuration."""

    provider: str = "none"
    api_key: str = ""
    base_url: str = ""
    model_id: str = OFFLINE_MODEL_ID
    timeout_s: float = 10.0

    @classmethod
    def from_env(cls) -> LLMConfig:
        if "pytest" not in sys.modules and "PYTEST_CURRENT_TEST" not in os.environ:
            load_dotenv_defaults()
        provider = _read_env_ci("LLM_PROVIDER", "none").lower()
        if provider not in SUPPORTED_PROVIDERS:
            provider = "none"
        api_key = _read_env_ci("LLM_API_KEY", "")
        base_url = _read_env_ci("LLM_BASE_URL", "")
        if provider == "groq" and not base_url:
            base_url = "https://api.groq.com/openai/v1/chat/completions"
        default_model = (
            _DEFAULT_MODELS[provider] if api_key and provider != "none" else OFFLINE_MODEL_ID
        )
        model_id = _read_env_ci("LLM_MODEL", "") or default_model
        return cls(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model_id=model_id,
        )


@dataclasses.dataclass(frozen=True)
class LLMResponse:
    """Text response from either a configured LLM provider or offline template fallback."""

    text: str
    model_id: str
    tokens_in: int
    tokens_out: int
    wall_ms: float
    provider: str
    used_fallback: bool
    error: str | None = None


class LLMClient:
    """Text-only LLM client (zero causal/decision authority; automatic offline fallback)."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()

    def _call_openai(self, prompt: str, system_prompt: str) -> tuple[str, int, int, str]:
        default_url = (
            "https://api.groq.com/openai/v1/chat/completions"
            if self.config.provider == "groq"
            else "https://api.openai.com/v1/chat/completions"
        )
        url = self.config.base_url or default_url
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.config.model_id, "temperature": 0.0, "messages": messages},
            timeout=self.config.timeout_s,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        text = strip_reasoning_tags(str(data["choices"][0]["message"]["content"]))
        usage = data.get("usage")
        if (
            not isinstance(usage, dict)
            or usage.get("prompt_tokens") is None
            or usage.get("completion_tokens") is None
        ):
            raise ValueError("OpenAI-compatible response omitted usage token counts")
        tok_in = int(usage["prompt_tokens"])
        tok_out = int(usage["completion_tokens"])
        model = str(data.get("model", self.config.model_id))
        return text, tok_in, tok_out, model

    def _call_gemini(self, prompt: str, system_prompt: str) -> tuple[str, int, int, str]:
        base = self.config.base_url or "https://generativelanguage.googleapis.com/v1beta/models"
        url = f"{base.rstrip('/')}/{self.config.model_id}:generateContent?key={self.config.api_key}"
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": full_prompt}]}],
                "generationConfig": {"temperature": 0.0},
            },
            timeout=self.config.timeout_s,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        text = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        meta = data.get("usageMetadata")
        if (
            not isinstance(meta, dict)
            or meta.get("promptTokenCount") is None
            or meta.get("candidatesTokenCount") is None
        ):
            raise ValueError("Gemini response omitted usageMetadata token counts")
        tok_in = int(meta["promptTokenCount"])
        tok_out = int(meta["candidatesTokenCount"])
        return text, tok_in, tok_out, self.config.model_id

    def _call_anthropic(self, prompt: str, system_prompt: str) -> tuple[str, int, int, str]:
        url = self.config.base_url or "https://api.anthropic.com/v1/messages"
        payload: dict[str, Any] = {
            "model": self.config.model_id,
            "max_tokens": 512,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt
        resp = requests.post(
            url,
            headers={
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.config.timeout_s,
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        text = str(data["content"][0]["text"]).strip()
        usage = data.get("usage")
        if (
            not isinstance(usage, dict)
            or usage.get("input_tokens") is None
            or usage.get("output_tokens") is None
        ):
            raise ValueError("Anthropic response omitted usage token counts")
        tok_in = int(usage["input_tokens"])
        tok_out = int(usage["output_tokens"])
        model = str(data.get("model", self.config.model_id))
        return text, tok_in, tok_out, model

    def complete(
        self,
        prompt: str,
        fallback_text: str,
        system_prompt: str = "",
    ) -> LLMResponse:
        """Complete prompt via configured provider or deterministic offline template."""

        def _execute() -> LLMResponse:
            t0 = time.perf_counter()
            if self.config.provider == "none" or not self.config.api_key:
                # Zero tokens billed or estimated when using deterministic offline template.
                model_id = OFFLINE_MODEL_ID
                record_llm_usage(0, 0, model_id)
                return LLMResponse(
                    text=fallback_text,
                    model_id=model_id,
                    tokens_in=0,
                    tokens_out=0,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    provider="none",
                    used_fallback=True,
                )

            try:
                if self.config.provider in {"openai", "groq"}:
                    text, tok_in, tok_out, model = self._call_openai(prompt, system_prompt)
                elif self.config.provider == "gemini":
                    text, tok_in, tok_out, model = self._call_gemini(prompt, system_prompt)
                else:
                    text, tok_in, tok_out, model = self._call_anthropic(prompt, system_prompt)
                record_llm_usage(tok_in, tok_out, model)
                return LLMResponse(
                    text=text,
                    model_id=model,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    provider=self.config.provider,
                    used_fallback=False,
                )
            except Exception as exc:  # noqa: BLE001
                record_llm_usage(0, 0, OFFLINE_MODEL_ID)
                return LLMResponse(
                    text=fallback_text,
                    model_id=OFFLINE_MODEL_ID,
                    tokens_in=0,
                    tokens_out=0,
                    wall_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    provider=self.config.provider,
                    used_fallback=True,
                    error=f"{type(exc).__name__}: {exc}",
                )

        if has_active_span("llm"):
            return _execute()
        with traced_span("llm", "engine.llm.client.LLMClient.complete"):
            return _execute()
