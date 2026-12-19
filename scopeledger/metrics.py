from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Sequence

import numpy as np

from .text import DATE_RE, URL_RE, normalized, token_f1, tokens


ABSTENTION_RE = re.compile(
    r"(?:no information|not enough information|information (?:provided )?is not enough|insufficient information|"
    r"cannot (?:be )?(?:answer|determine|identify|infer)|can't (?:answer|determine)|"
    r"not (?:provided|specified|stated|available|mentioned)|conversation does not|"
    r"passages do not|unknown from|unable to determine)",
    re.I,
)

PROGRAMMATIC_METRIC_REVISION = 2


def is_abstention_reference(text: str) -> bool:
    value = normalized(text)
    return (
        "no information available" in value
        or "cannot answer" in value
        or bool(ABSTENTION_RE.search(text or ""))
    )


def is_abstention_prediction(text: str) -> bool:
    return bool(ABSTENTION_RE.search(text or ""))


def programmatic_metrics(
    prediction: str,
    reference: str,
    *,
    f1_threshold: float = 0.72,
) -> dict[str, Any]:
    pred_norm = normalized(prediction)
    ref_norm = normalized(reference)
    exact = float(bool(ref_norm) and pred_norm == ref_norm)
    f1 = token_f1(prediction, reference)
    abstention_gold = is_abstention_reference(reference)
    abstention_pred = is_abstention_prediction(prediction)

    ref_dates = DATE_RE.findall(reference)
    pred_dates = DATE_RE.findall(prediction)
    ref_urls = [item.rstrip(".,;)") for item in URL_RE.findall(reference)]
    pred_urls = [item.rstrip(".,;)") for item in URL_RE.findall(prediction)]
    short_reference = len(tokens(reference)) <= 8

    if abstention_gold:
        correct = abstention_pred
        rule = "abstention"
    elif ref_dates:
        correct = set(ref_dates).issubset(set(pred_dates))
        rule = "date_exact"
    elif ref_urls:
        correct = set(ref_urls).issubset(set(pred_urls))
        rule = "url_exact"
    elif short_reference:
        correct = bool(ref_norm) and bool(pred_norm) and (
            ref_norm in pred_norm
            or (len(tokens(prediction)) <= 8 and pred_norm in ref_norm)
        )
        rule = "short_answer_inclusion"
    else:
        correct = bool(exact or f1 >= f1_threshold)
        rule = f"exact_or_token_f1_ge_{f1_threshold:.2f}"

    return {
        "normalized_exact_match": exact,
        "token_f1": f1,
        "programmatic_correct": float(correct),
        "programmatic_rule": rule,
        "reference_is_abstention": abstention_gold,
        "prediction_is_abstention": abstention_pred,
    }


def bootstrap_paired_difference(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    samples: int = 10_000,
    seed: int = 20260812,
) -> dict[str, Any]:
    left = np.asarray(baseline, dtype=float)
    right = np.asarray(candidate, dtype=float)
    if len(left) != len(right) or len(left) == 0:
        raise ValueError("Paired bootstrap needs two non-empty vectors of equal length")
    diff = right - left
    rng = np.random.default_rng(seed)
    chunk = min(1000, samples)
    means: list[np.ndarray] = []
    for start in range(0, samples, chunk):
        size = min(chunk, samples - start)
        indices = rng.integers(0, len(diff), size=(size, len(diff)))
        means.append(diff[indices].mean(axis=1))
    distribution = np.concatenate(means)
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    return {
        "queries": len(diff),
        "baseline_mean": float(left.mean()),
        "candidate_mean": float(right.mean()),
        "absolute_difference": float(diff.mean()),
        "wins": wins,
        "losses": losses,
        "ties": int(len(diff) - wins - losses),
        "paired_bootstrap_95pct_ci": [
            float(np.quantile(distribution, 0.025)),
            float(np.quantile(distribution, 0.975)),
        ],
    }


def exact_mcnemar(baseline: Sequence[float], candidate: Sequence[float]) -> dict[str, Any]:
    from scipy.stats import binomtest

    left = np.asarray(baseline, dtype=int)
    right = np.asarray(candidate, dtype=int)
    candidate_only = int(((left == 0) & (right == 1)).sum())
    baseline_only = int(((left == 1) & (right == 0)).sum())
    discordant = candidate_only + baseline_only
    p_value = 1.0 if discordant == 0 else float(
        binomtest(candidate_only, discordant, p=0.5, alternative="two-sided").pvalue
    )
    return {
        "candidate_only_correct": candidate_only,
        "baseline_only_correct": baseline_only,
        "discordant": discordant,
        "exact_two_sided_p": p_value,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda pair: pair[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        corrected = min(1.0, (count - rank) * value)
        running = max(running, corrected)
        adjusted[name] = running
    return adjusted


def mean_or_nan(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else math.nan
