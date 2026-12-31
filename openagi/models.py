"""Model adapters for OpenAI-compatible chat-completions endpoints.

The adapter uses only the Python standard library, so it works with hosted
providers and local servers that expose the OpenAI chat-completions schema.
"""
from __future__ import annotations

import json
import os
import math
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


@dataclass
class ModelResponse:
    text: str
    confidence: float = 0.25


class LanguageModel(Protocol):
    def generate(self, system: str, prompt: str) -> ModelResponse: ...


class OpenAICompatibleModel:
    """Call a chat-completions API (hosted or local) using urllib."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ) -> None:
        if not api_key:
            raise ValueError("An API key or local-server token is required")
        if not model.strip():
            raise ValueError("Model name must not be empty")
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be a finite positive number")
        if not isinstance(base_url, str):
            raise ValueError("Base URL must be an HTTP(S) URL")
        parsed = urlsplit(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Base URL must be an HTTP(S) URL with a host")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Base URL must not contain credentials, query, or fragment")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)

    def generate(self, system: str, prompt: str) -> ModelResponse:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        request = Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"Model API returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach model API: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Model API returned invalid JSON") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("Model API response is missing choices[0].message.content") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned empty or unsupported message content")
        # API confidence is not a calibrated probability. Keep a conservative
        # fixed value until a separate calibration experiment is implemented.
        return ModelResponse(text=content.strip(), confidence=0.5)


class OfflineModel:
    """Transparent baseline for running without a configured model endpoint."""

    def generate(self, system: str, prompt: str) -> ModelResponse:
        return ModelResponse(
            text=(
                "The offline baseline cannot supply domain expertise. Configure "
                "an OpenAI-compatible model endpoint and evaluate its answers "
                "against independent evidence.\n\n"
                f"Task received: {prompt.strip()}"
            ),
            confidence=0.1,
        )


def model_from_env() -> LanguageModel:
    """Use a real endpoint when configured; otherwise retain the offline baseline.

    Environment:
      OPENAGI_API_KEY (or OPENAI_API_KEY)
      OPENAGI_MODEL (required to activate the endpoint)
      OPENAGI_BASE_URL (optional; defaults to OpenAI's v1 API)
      OPENAGI_TIMEOUT (optional seconds; defaults to 60)
    """
    api_key = os.getenv("OPENAGI_API_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAGI_MODEL")
    if not api_key or not model:
        return OfflineModel()
    return OpenAICompatibleModel(
        api_key=api_key,
        model=model,
        base_url=os.getenv("OPENAGI_BASE_URL", "https://api.openai.com/v1"),
        timeout=float(os.getenv("OPENAGI_TIMEOUT", "60")),
    )
