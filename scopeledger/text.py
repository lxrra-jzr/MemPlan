from __future__ import annotations

import html
import re
from collections import Counter
from typing import Iterable, Sequence


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
FIRST_PERSON_SINGULAR_RE = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.I)
FIRST_PERSON_GROUP_RE = re.compile(r"\b(?:we|our|ours|ourselves|team(?:'s)?)\b", re.I)
USER_ID_RE = re.compile(r"\bUser_\d+\b", re.I)
DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
URL_RE = re.compile(r"https?://\S+", re.I)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him",
    "his", "i", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "ours", "she", "that", "the", "their", "theirs", "them", "they",
    "this", "to", "was", "we", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "you", "your", "there", "no",
}


def tokens(text: str) -> list[str]:
    return [item.lower() for item in TOKEN_RE.findall(html.unescape(text or ""))]


def content_tokens(text: str) -> list[str]:
    return [item for item in tokens(text) if item not in STOPWORDS]


def normalized(text: str) -> str:
    return " ".join(tokens(text))


def token_f1(prediction: str, reference: str) -> float:
    pred = tokens(prediction)
    ref = tokens(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def token_recall_in_union(reference: str, passages: Sequence[str]) -> float:
    reference_tokens = set(content_tokens(reference))
    if not reference_tokens:
        return 0.0
    available: set[str] = set()
    for passage in passages:
        available.update(content_tokens(passage))
    return len(reference_tokens & available) / len(reference_tokens)


def reciprocal_rank_fusion(rankings: Iterable[Sequence[int]], k0: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[int(item)] = scores.get(int(item), 0.0) + 1.0 / (k0 + rank)
    return scores


def weighted_reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    weights: Sequence[float],
    k0: int = 60,
) -> dict[int, float]:
    if len(rankings) != len(weights):
        raise ValueError("rankings and weights must have the same length")
    scores: dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        if weight <= 0:
            continue
        for rank, item in enumerate(ranking, start=1):
            scores[int(item)] = scores.get(int(item), 0.0) + float(weight) / (k0 + rank)
    return scores


def top_indices(scores, k: int, subset=None) -> list[int]:
    """Return deterministic descending indices without a full Python sort."""
    import numpy as np

    values = np.asarray(scores)
    if subset is None:
        candidates = np.arange(len(values), dtype=np.int64)
    else:
        candidates = np.asarray(subset, dtype=np.int64)
    if len(candidates) == 0 or k <= 0:
        return []
    candidate_scores = values[candidates]
    take = min(k, len(candidates))
    if take == len(candidates):
        local = np.argsort(-candidate_scores, kind="stable")
    else:
        local = np.argpartition(-candidate_scores, take - 1)[:take]
        local = local[np.argsort(-candidate_scores[local], kind="stable")]
    return [int(candidates[i]) for i in local]
