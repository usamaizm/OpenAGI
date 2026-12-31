"""Model interfaces and a deterministic offline baseline.

A model is deliberately an adapter: the cognitive loop does not depend on a
particular vendor, checkpoint, or hosted API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class ModelResponse:
    text: str
    confidence: float = 0.25


class LanguageModel(Protocol):
    def generate(self, system: str, prompt: str) -> ModelResponse: ...


class OfflineModel:
    """A transparent baseline so the project runs without credentials.

    This is not presented as an intelligent foundation model. Replace it with
    a locally hosted or remote model adapter for meaningful experiments.
    """

    def generate(self, system: str, prompt: str) -> ModelResponse:
        return ModelResponse(
            text=(
                "I can structure this task, but the offline baseline cannot "
                "supply domain expertise. Connect a capable model adapter, "
                "then evaluate its answer against independent evidence.\n\n"
                f"Task received: {prompt.strip()}"
            ),
            confidence=0.1,
        )
