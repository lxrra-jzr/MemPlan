from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .retrieval import CorpusIndex
from .text import tokens, top_indices


CANDIDATE_BACKENDS = ("content_bm25", "dense_bge", "hybrid_rrf")


@dataclass(frozen=True)
class CandidateOrder:
    indices: list[int]
    latency_ms: float
    dense_query_calls: int


def program_candidate_order(
    index: CorpusIndex,
    query: str,
    asking_user: str,
    backend: str,
) -> CandidateOrder:
    """Return the frozen operand candidate stream for one physical backend."""
    if backend not in CANDIDATE_BACKENDS:
        raise ValueError(f"Unknown program candidate backend: {backend}")
    started = time.perf_counter()
    if backend == "content_bm25":
        scores = np.asarray(
            index.content_index.get_scores(tokens(query)), dtype=np.float32
        )
        order = top_indices(scores, index.candidate_k)
        dense_calls = 0
    elif backend == "dense_bge":
        scores = index.dense_scores_for(query)
        order = top_indices(scores, index.candidate_k)
        dense_calls = 1
    else:
        order = index.prepare_query(query, asking_user).hybrid_order
        dense_calls = 1
    return CandidateOrder(
        indices=order,
        latency_ms=(time.perf_counter() - started) * 1000.0,
        dense_query_calls=dense_calls,
    )
