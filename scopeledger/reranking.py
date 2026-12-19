from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RerankResult:
    indices: list[int]
    scores: dict[int, float]
    latency_ms: float


@dataclass(frozen=True)
class TextRerankResult:
    order: list[int]
    scores: list[float]
    latency_ms: float


class LocalCrossEncoderReranker:
    """Shared local cross encoder used by every reranked comparison arm."""

    def __init__(
        self,
        model_name: str,
        *,
        revision: str,
        device: str | None,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.revision = revision
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_name,
            revision=revision,
            device=device,
            max_length=max_length,
            trust_remote_code=True,
        )

    def rerank(
        self,
        question: str,
        messages: list[dict[str, Any]],
        candidates: list[int],
    ) -> RerankResult:
        unique_candidates = list(dict.fromkeys(int(value) for value in candidates))
        if not unique_candidates:
            return RerankResult([], {}, 0.0)
        pairs = [
            (question, str(messages[index].get("content") or ""))
            for index in unique_candidates
        ]
        started = time.perf_counter()
        values = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        scores = {
            index: float(value) for index, value in zip(unique_candidates, values)
        }
        order = sorted(unique_candidates, key=lambda index: (-scores[index], index))
        return RerankResult(order, scores, latency_ms)

    def rerank_texts(self, question: str, texts: list[str]) -> TextRerankResult:
        """Score arbitrary source spans with the same frozen cross encoder.

        This is used by query-time memory compilation after turn retrieval.  It
        deliberately exposes only text positions and scores so callers retain
        the original source identifiers and provenance.
        """

        if not texts:
            return TextRerankResult([], [], 0.0)
        pairs = [(question, str(value)) for value in texts]
        started = time.perf_counter()
        values = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        scores = [float(value) for value in values]
        order = sorted(range(len(texts)), key=lambda index: (-scores[index], index))
        return TextRerankResult(order, scores, latency_ms)
