from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from .path_compiler import (
    resolved_time_mentions,
    serialize_resolved_time,
    split_clauses,
)


SOURCE_PREFIX_RE = re.compile(
    r"^\[(?:Conversation|Session) date:[^\]]+\]\s*", re.I
)
SPEAKER_PREFIX_RE = re.compile(r"^[^:\n]{1,80}:\s*")


@dataclass(frozen=True)
class CellCandidate:
    source_index: int
    source_rank: int
    span_index: int
    text: str


def leading_answer_field(question: str) -> str | None:
    lower = re.sub(
        r"^\s*as of\s+\d{4}-\d{2}-\d{2},\s*", "", str(question), flags=re.I
    ).strip().lower()
    # The main interrogative defines the answer slot.  A type cue in a later
    # subordinate clause is an operand constraint, not the requested answer.
    leading_fields = (
        (r"^(?:who|whose)\b", "person"),
        (r"^(?:where|(?:what|which)\s+(?:place|location|city))\b", "location"),
        (r"^(?:what|which)\s+person\b", "person"),
        (
            r"^(?:how many|after how many)\s+"
            r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b",
            "duration",
        ),
        (r"^(?:how long|for how long|how old|how much time)\b", "duration"),
        (r"^(?:how much|what percentage)\b", "quantity"),
        (
            r"^what\s+(?:is|was|are|were)\s+(?:the\s+)?amount\b",
            "quantity",
        ),
        (r"^how many\b", "count"),
        (
            r"^what\s+(?:is|was|are|were)\s+(?:the\s+)?"
            r"(?:total\s+)?(?:number|count)\b",
            "count",
        ),
        (
            r"^(?:when|what date|which date|what day|which day|what month|"
            r"which month|what year|which year|what time|which time)\b",
            "time",
        ),
        (r"^(?:why|what (?:reason|caused|led|sparked))\b", "reason"),
    )
    for pattern, field in leading_fields:
        if re.search(pattern, lower):
            return field
    if re.search(r"\bhow much time\b", lower):
        return "duration"
    if re.search(r"\bhow much\b", lower) and re.search(
        r"^(?:for\b|i(?:'m|’m| am| was| wanted)\b)", lower
    ):
        return "quantity"
    if re.search(r"^(?:what|which|how)\b", lower):
        return "content"
    if re.search(
        r"^(?:can|could|would|should|do|does|did|is|are|was|were|has|have|had|will)\b",
        lower,
    ):
        return "content"
    return None


def answer_field(question: str) -> str:
    lower = re.sub(
        r"^\s*as of\s+\d{4}-\d{2}-\d{2},\s*", "", str(question), flags=re.I
    ).strip().lower()
    leading = leading_answer_field(question)
    if leading is not None:
        return leading
    if re.search(r"\b(?:when|what date|which date|what day|what month|what year)\b", lower):
        return "time"
    if re.search(
        r"\bhow many\s+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b",
        lower,
    ):
        return "duration"
    if re.search(r"\b(?:how many|number of|count)\b", lower):
        return "count"
    if re.search(r"\b(?:where|what place|which place|what location)\b", lower):
        return "location"
    if re.search(r"\b(?:who|whose|which person)\b", lower):
        return "person"
    if re.search(r"\b(?:why|what reason)\b", lower):
        return "reason"
    if re.search(r"\b(?:how long|duration)\b", lower):
        return "duration"
    return "content"


def source_spans(message: dict[str, Any]) -> list[str]:
    """Return exact source spans without synthetic date or speaker prefixes."""

    text = str(message.get("content") or "").strip()
    text = SOURCE_PREFIX_RE.sub("", text, count=1)
    text = SPEAKER_PREFIX_RE.sub("", text, count=1)
    spans: list[str] = []
    seen: set[str] = set()
    for clause in split_clauses(text):
        value = clause.strip()
        key = re.sub(r"\s+", " ", value).casefold()
        if len(value) < 3 or not key or key in seen:
            continue
        seen.add(key)
        spans.append(value)
    return spans or ([text] if text else [])


def cell_candidates(
    messages: list[dict[str, Any]], turn_indices: list[int]
) -> list[CellCandidate]:
    output: list[CellCandidate] = []
    for source_rank, source_index in enumerate(turn_indices):
        for span_index, text in enumerate(source_spans(messages[source_index])):
            output.append(
                CellCandidate(
                    source_index=int(source_index),
                    source_rank=source_rank,
                    span_index=span_index,
                    text=text,
                )
            )
    return output


def select_cells(
    candidates: list[CellCandidate],
    score_order: list[int],
    *,
    maximum: int = 18,
    maximum_per_source: int = 2,
) -> list[tuple[CellCandidate, int]]:
    """Select high-scoring spans while limiting domination by one source turn."""

    selected: list[tuple[CellCandidate, int]] = []
    per_source: dict[int, int] = {}
    for score_rank, candidate_position in enumerate(score_order):
        candidate = candidates[candidate_position]
        if per_source.get(candidate.source_index, 0) >= maximum_per_source:
            continue
        selected.append((candidate, candidate_position))
        per_source[candidate.source_index] = per_source.get(candidate.source_index, 0) + 1
        if len(selected) >= maximum:
            break
    return selected


def compile_evidence_cells(
    *,
    question: str,
    messages: list[dict[str, Any]],
    turn_indices: list[int],
    reranker: Any,
    maximum_cells: int = 18,
    maximum_per_source: int = 2,
    maximum_words: int = 900,
) -> tuple[list[int], list[str], int, list[dict[str, Any]], dict[str, float]]:
    """Compile query-ranked source spans into typed, provenance-preserving cells."""

    started = time.perf_counter()
    candidates = cell_candidates(messages, turn_indices)
    reranked = reranker.rerank_texts(question, [item.text for item in candidates])
    selected = select_cells(
        candidates,
        reranked.order,
        maximum=maximum_cells,
        maximum_per_source=maximum_per_source,
    )
    field = answer_field(question)
    indices: list[int] = []
    passages: list[str] = []
    trace: list[dict[str, Any]] = []
    words_used = 0
    for cell_number, (candidate, candidate_position) in enumerate(selected, start=1):
        message = messages[candidate.source_index]
        timestamp = str(message.get("timestamp") or "?")
        header = (
            f"[evidence_cell={cell_number} / answer_field={field} / "
            f"source_event={message.get('msg_node') or '?'} / "
            f"speaker={message.get('author') or '?'} / source_time={timestamp}]"
        )
        time_mappings = resolved_time_mentions(candidate.text, timestamp)
        time_line = ""
        if time_mappings:
            values = "; ".join(
                f'"{expression}" = {serialize_resolved_time(expression, date)}'
                for expression, date in time_mappings
            )
            time_line = f"\nNormalized source time: {values}."
        body = f"{header}\nExact source span: {candidate.text}{time_line}"
        remaining = maximum_words - words_used
        if remaining <= 0:
            break
        body_words = body.split()
        body = " ".join(body_words[:remaining])
        used = len(body.split())
        indices.append(candidate.source_index)
        passages.append(body)
        words_used += used
        trace.append(
            {
                "cell": cell_number,
                "source_index": candidate.source_index,
                "source_rank": candidate.source_rank,
                "span_index": candidate.span_index,
                "answer_field": field,
                "cross_encoder_score": reranked.scores[candidate_position],
                "compiled_words": used,
                "resolved_times": [
                    {"expression": expression, "date": date}
                    for expression, date in time_mappings
                ],
            }
        )
    total_latency_ms = (time.perf_counter() - started) * 1000.0
    return indices, passages, words_used, trace, {
        "cell_reranker_ms": reranked.latency_ms,
        "cell_compiler_ms": max(0.0, total_latency_ms - reranked.latency_ms),
    }


def compile_program_cells(
    *,
    atoms: list[str],
    operator: str,
    target: str,
    messages: list[dict[str, Any]],
    atom_turn_indices: list[list[int]],
    reranker: Any,
    maximum_cells: int = 36,
    maximum_per_source: int = 2,
    maximum_words: int = 900,
) -> tuple[list[int], list[str], int, list[dict[str, Any]], dict[str, float]]:
    """Execute a typed query program over exact source spans.

    Each retrieval atom gets its own cross-encoder ordering.  The executor then
    applies balanced atom allocation, with shared high-ranked cells executed
    first for relational operators.  The output remains an ordered sequence of
    immutable source spans plus deterministic metadata.
    """

    started = time.perf_counter()
    source_order = list(
        dict.fromkeys(
            index for indices in atom_turn_indices for index in indices
        )
    )
    candidates = cell_candidates(messages, source_order)
    if not candidates:
        return [], [], 0, [], {
            "cell_reranker_ms": 0.0,
            "cell_compiler_ms": 0.0,
        }
    reranked_by_atom = [
        reranker.rerank_texts(atom, [candidate.text for candidate in candidates])
        for atom in atoms
    ]
    total_reranker_ms = sum(result.latency_ms for result in reranked_by_atom)
    ranks: list[dict[int, int]] = []
    for result in reranked_by_atom:
        ranks.append({position: rank for rank, position in enumerate(result.order)})

    ordered: list[tuple[int, int]] = []
    seen_positions: set[int] = set()
    per_source: dict[int, int] = {}

    def accept(atom_index: int, candidate_position: int) -> bool:
        candidate = candidates[candidate_position]
        if candidate_position in seen_positions:
            return False
        if per_source.get(candidate.source_index, 0) >= maximum_per_source:
            return False
        seen_positions.add(candidate_position)
        per_source[candidate.source_index] = per_source.get(candidate.source_index, 0) + 1
        ordered.append((atom_index, candidate_position))
        return True

    if operator in {"join", "intersection", "difference", "sum", "compare"} and len(atoms) > 1:
        shared = sorted(
            range(len(candidates)),
            key=lambda position: (
                sum(ranks[atom].get(position, len(candidates)) for atom in range(len(atoms))),
                max(ranks[atom].get(position, len(candidates)) for atom in range(len(atoms))),
                position,
            ),
        )
        for position in shared:
            if all(ranks[atom].get(position, len(candidates)) < 30 for atom in range(len(atoms))):
                accept(-1, position)
            if len(ordered) >= min(3, maximum_cells):
                break

    cursors = [0 for _ in atoms]
    while len(ordered) < maximum_cells:
        progress = False
        for atom_index, result in enumerate(reranked_by_atom):
            while cursors[atom_index] < len(result.order):
                position = result.order[cursors[atom_index]]
                cursors[atom_index] += 1
                if accept(atom_index, position):
                    progress = True
                    break
            if len(ordered) >= maximum_cells:
                break
        if not progress:
            break

    indices: list[int] = []
    passages: list[str] = []
    trace: list[dict[str, Any]] = []
    words_used = 0
    for cell_number, (atom_index, candidate_position) in enumerate(ordered, start=1):
        candidate = candidates[candidate_position]
        message = messages[candidate.source_index]
        timestamp = str(message.get("timestamp") or "?")
        atom_label = "shared" if atom_index < 0 else str(atom_index + 1)
        header = (
            f"[memory_cell={cell_number} / operator={operator} / atom={atom_label} / "
            f"target={target} / source_event={message.get('msg_node') or '?'} / "
            f"speaker={message.get('author') or '?'} / source_time={timestamp}]"
        )
        time_mappings = resolved_time_mentions(candidate.text, timestamp)
        time_line = ""
        if time_mappings:
            values = "; ".join(
                f'"{expression}" = {serialize_resolved_time(expression, date)}'
                for expression, date in time_mappings
            )
            time_line = f"\nNormalized source time: {values}."
        body = f"{header}\nExact source span: {candidate.text}{time_line}"
        remaining = maximum_words - words_used
        if remaining <= 0:
            break
        body = " ".join(body.split()[:remaining])
        used = len(body.split())
        indices.append(candidate.source_index)
        passages.append(body)
        words_used += used
        atom_scores = [
            result.scores[candidate_position] for result in reranked_by_atom
        ]
        trace.append(
            {
                "cell": cell_number,
                "source_index": candidate.source_index,
                "source_rank": candidate.source_rank,
                "span_index": candidate.span_index,
                "operator": operator,
                "target": target,
                "executed_atom": atom_label,
                "atom_scores": atom_scores,
                "compiled_words": used,
                "resolved_times": [
                    {"expression": expression, "date": date}
                    for expression, date in time_mappings
                ],
            }
        )
    total_latency_ms = (time.perf_counter() - started) * 1000.0
    return indices, passages, words_used, trace, {
        "cell_reranker_ms": total_reranker_ms,
        "cell_compiler_ms": max(0.0, total_latency_ms - total_reranker_ms),
    }
