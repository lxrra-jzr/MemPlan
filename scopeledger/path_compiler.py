from __future__ import annotations

import re
from calendar import monthrange
from datetime import datetime, timedelta
from typing import Any, Iterable

from .dual_state_memory import NUMBER_WORDS, WEEKDAY_TO_INDEX
from .text import DATE_RE, URL_RE, content_tokens


TMC_METHODS = (
    "tmc_endpoint",
    "tmc_without_time",
    "tmc_complete",
    "tmc_typed",
    "tmc_retrieval",
    "tmc_nec",
    "tmc",
)

# Legacy experiment identifiers remain readable so that development artifacts
# produced before the paper terminology was fixed stay reproducible.
LEGACY_COMPILED_METHODS = (
    "pcm_endpoint_only",
    "pcm_no_time",
    "pcm_full",
    "pcm_typed",
    "pcm_routed",
)

COMPILED_METHODS = TMC_METHODS + LEGACY_COMPILED_METHODS


def compiler_variant(method: str) -> str:
    aliases = {
        "tmc_endpoint": "endpoint",
        "tmc_without_time": "without_time",
        "tmc_complete": "complete",
        "tmc_typed": "typed",
        "tmc_retrieval": "routed",
        "tmc": "routed",
        "pcm_endpoint_only": "endpoint",
        "pcm_no_time": "without_time",
        "pcm_full": "complete",
        "pcm_typed": "typed",
        "pcm_routed": "routed",
    }
    return aliases[method]

TEMPORAL_QUESTION_RE = re.compile(
    r"\b(?:when|date|deadline|due|by what date|on what date|yyyy-mm-dd|"
    r"how long|how many (?:days?|weeks?|months?|years?)|"
    r"(?:what|which) (?:day|week|month|year)|as of|before|after|between|during|"
    r"first|earlier|later|more recently|how old|ago)\b",
    re.I,
)
TEMPORAL_CONSTRAINT_RE = re.compile(
    r"\b(?:when|date|deadline|due|by what date|on what date|yyyy-mm-dd|"
    r"how long|how many (?:days?|weeks?|months?|years?)|"
    r"(?:what|which) (?:day|week|month|year)|as of|before|after|between|during|"
    r"first|earlier|later|more recently|how old|ago|"
    r"january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|"
    r"(?:19|20)\d{2})\b",
    re.I,
)
CURRENT_QUESTION_RE = re.compile(
    r"\b(?:current|currently|latest|updated|new plan|still|now|most recent|"
    r"changed|change to|replaced|final)\b", re.I
)
WHO_QUESTION_RE = re.compile(r"\b(?:who|whose|which team|which role)\b", re.I)
FIRST_PERSON_QUESTION_RE = re.compile(r"\b(?:i|my|me)\b", re.I)
RELATIVE_TIME_RE = re.compile(
    r"\b(?:today|tonight|last night|yesterday|day before yesterday|tomorrow|day after tomorrow|"
    r"(?:(?:(?:next|this|last)\s+)?(?:monday|tuesday|wednesday|thursday|friday|"
    r"saturday|sunday)|(?:next|this|last)\s+(?:mon|tues?|wed|thurs?|fri|sat|sun)\.?|"
    r"(?:mon|tues?|wed|thurs?|fri|sat|sun)\.)|"
    r"(?:last|this|next)\s+weekend|"
    r"(?:last|this|next)\s+(?:week|month|year)|"
    r"(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"(?:in|within|by)\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"(?:days?|weeks?|months?|years?)|"
    r"end of (?:the )?week)(?=\W|$)(?:\s+(?:eod|noon|morning|afternoon|evening))?",
    re.I,
)
CLAUSE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+|\s+[•▪]\s+)")
DECISION_RE = re.compile(
    r"\b(?:instead|new plan|updated|move|defer|freeze|lock|keep|approve|confirm|"
    r"must|should|need|owns?|belongs|deadline|by|due)\b",
    re.I,
)


def uses_typed_operations(question: str) -> bool:
    """Route compiler operators from deployable query text only."""
    return bool(
        CURRENT_QUESTION_RE.search(str(question))
        or FIRST_PERSON_QUESTION_RE.search(str(question))
    )


def uses_compiler_operations(question: str) -> bool:
    """Select typed execution from deployable query text only."""
    return bool(TEMPORAL_QUESTION_RE.search(str(question)) or uses_typed_operations(question))


def has_temporal_constraint(question: str) -> bool:
    """Detect time constraints used to rank source dependencies."""
    return bool(TEMPORAL_CONSTRAINT_RE.search(str(question)))


def _base_date(timestamp: str):
    try:
        return datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return None


TIME_NUMBER_WORDS = {
    **NUMBER_WORDS,
    "a": 1,
    "an": 1,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}

WEEKDAY_ALIASES = {
    "mon": "monday",
    "monday": "monday",
    "tue": "tuesday",
    "tues": "tuesday",
    "tuesday": "tuesday",
    "wed": "wednesday",
    "wednesday": "wednesday",
    "thu": "thursday",
    "thur": "thursday",
    "thurs": "thursday",
    "thursday": "thursday",
    "fri": "friday",
    "friday": "friday",
    "sat": "saturday",
    "saturday": "saturday",
    "sun": "sunday",
    "sunday": "sunday",
}


def _shift_months(value, months: int):
    absolute = value.year * 12 + value.month - 1 + months
    year, month_zero = divmod(absolute, 12)
    month = month_zero + 1
    return value.replace(year=year, month=month, day=min(value.day, monthrange(year, month)[1]))


def resolve_time_expression(expression: str, timestamp: str) -> str | None:
    base = _base_date(timestamp)
    if base is None:
        return None
    lower = expression.lower().strip()
    if "day after tomorrow" in lower:
        return (base + timedelta(days=2)).isoformat()
    if "day before yesterday" in lower:
        return (base - timedelta(days=2)).isoformat()
    if "last night" in lower:
        return (base - timedelta(days=1)).isoformat()
    if "tomorrow" in lower:
        return (base + timedelta(days=1)).isoformat()
    if "yesterday" in lower:
        return (base - timedelta(days=1)).isoformat()
    if re.search(r"\b(?:today|tonight)\b", lower):
        return base.isoformat()
    weekend_match = re.search(r"\b(last|this|next)\s+weekend\b", lower)
    if weekend_match:
        direction = weekend_match.group(1)
        saturday = base + timedelta(days=(5 - base.weekday()) % 7)
        if direction == "last":
            saturday -= timedelta(days=7)
        elif direction == "this":
            saturday = base + timedelta(days=5 - base.weekday())
        elif direction == "next" and saturday == base:
            saturday += timedelta(days=7)
        return saturday.isoformat()
    weekday_match = re.search(
        r"\b(?:(next|this|last)\s+)?"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        lower,
    )
    if weekday_match is None:
        weekday_match = re.search(
            r"\b(next|this|last)\s+"
            r"(mon|tues?|wed|thurs?|fri|sat|sun)\.?(?=\W|$)",
            lower,
        )
    if weekday_match is None:
        bare_abbreviation = re.search(
            r"\b(mon|tues?|wed|thurs?|fri|sat|sun)\.(?=\W|$)", lower
        )
        if bare_abbreviation:
            weekday_match = (None, bare_abbreviation.group(1))
    if weekday_match:
        if isinstance(weekday_match, tuple):
            modifier, weekday = weekday_match
        else:
            modifier, weekday = weekday_match.groups()
        weekday = WEEKDAY_ALIASES[weekday]
        target = WEEKDAY_TO_INDEX[weekday]
        if modifier == "last":
            delta = -((base.weekday() - target) % 7 or 7)
        elif modifier == "next":
            delta = (target - base.weekday()) % 7 or 7
        elif modifier == "this":
            delta = target - base.weekday()
        else:
            delta = (target - base.weekday()) % 7
        return (base + timedelta(days=delta)).isoformat()
    if "end of" in lower and "week" in lower:
        return (base + timedelta(days=(4 - base.weekday()) % 7)).isoformat()
    calendar_match = re.search(r"\b(last|this|next)\s+(week|month|year)\b", lower)
    if calendar_match:
        direction, unit = calendar_match.groups()
        sign = {"last": -1, "this": 0, "next": 1}[direction]
        if unit == "week":
            return (base + timedelta(weeks=sign)).isoformat()
        if unit == "month":
            return _shift_months(base, sign).isoformat()
        return base.replace(year=base.year + sign).isoformat()
    offset_match = re.search(
        r"\b(?:(in|within|by)\s+)?"
        r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
        r"(days?|weeks?|months?|years?)(?:\s+(ago))?\b",
        lower,
    )
    if offset_match:
        _prefix, raw, unit, ago = offset_match.groups()
        amount = int(raw) if raw.isdigit() else TIME_NUMBER_WORDS[raw]
        sign = -1 if ago else 1
        if unit.startswith("day"):
            return (base + timedelta(days=sign * amount)).isoformat()
        if unit.startswith("week"):
            return (base + timedelta(weeks=sign * amount)).isoformat()
        if unit.startswith("month"):
            return _shift_months(base, sign * amount).isoformat()
        target_year = base.year + sign * amount
        return base.replace(
            year=target_year,
            day=min(base.day, monthrange(target_year, base.month)[1]),
        ).isoformat()
    return None


def resolved_time_mentions(text: str, timestamp: str) -> list[tuple[str, str]]:
    output: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for match in RELATIVE_TIME_RE.finditer(str(text)):
        expression = match.group(0).strip()
        resolved = resolve_time_expression(expression, timestamp)
        pair = (expression, resolved or "")
        if resolved and pair not in seen:
            seen.add(pair)
            output.append(pair)
    for date in DATE_RE.findall(str(text)):
        pair = (date, date)
        if pair not in seen:
            seen.add(pair)
            output.append(pair)
    return output


def time_granularity(expression: str) -> str:
    lower = expression.lower().strip()
    if re.search(r"\byears?\b", lower):
        return "year"
    if re.search(r"\bmonths?\b", lower):
        return "month"
    if re.search(r"\bweeks?\b|\bweekend\b", lower):
        return "week"
    return "day"


def serialize_resolved_time(expression: str, date: str) -> str:
    value = datetime.fromisoformat(date).date()
    granularity = time_granularity(expression)
    if granularity == "year":
        return f"calendar year {value.year}"
    if granularity == "month":
        return value.strftime("%B %Y")
    if granularity == "week":
        if "weekend" in expression.lower():
            start = value
            end = value + timedelta(days=1)
            return f"weekend {start.isoformat()} to {end.isoformat()}"
        start = value - timedelta(days=value.weekday())
        end = start + timedelta(days=6)
        return f"week {start.isoformat()} to {end.isoformat()}"
    return f"{value.isoformat()} ({value.day} {value.strftime('%B %Y')})"


def split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for item in CLAUSE_SPLIT_RE.split(str(text)):
        cleaned = re.sub(r"^\s*[-*]+\s*", "", item).strip()
        if cleaned:
            clauses.append(cleaned)
    return clauses or [str(text).strip()]


def clause_score(
    question: str,
    asking_user: str,
    message: dict[str, Any],
    clause: str,
) -> float:
    query_terms = set(content_tokens(question))
    clause_terms = set(content_tokens(clause))
    overlap = len(query_terms & clause_terms) / max(1, len(query_terms))
    score = 6.0 * overlap
    if has_temporal_constraint(question):
        score += 3.0 * float(bool(RELATIVE_TIME_RE.search(clause) or DATE_RE.search(clause)))
    if CURRENT_QUESTION_RE.search(question):
        score += 1.5 * float(bool(DECISION_RE.search(clause)))
    if WHO_QUESTION_RE.search(question):
        score += 1.5 * float(bool(re.search(r"@[A-Za-z][A-Za-z0-9_/-]*", clause)))
    if asking_user and re.search(r"\b(?:i|my|me)\b", question, re.I):
        score += 2.0 * float(str(message.get("author") or "") == asking_user)
    query_urls = set(URL_RE.findall(question))
    clause_urls = set(URL_RE.findall(clause))
    if query_urls:
        score += 2.0 * len(query_urls & clause_urls)
    score += 0.5 * float(bool(DECISION_RE.search(clause)))
    score -= 0.001 * len(clause.split())
    return score


def project_clauses(
    question: str,
    asking_user: str,
    message: dict[str, Any],
    *,
    maximum: int = 2,
    maximum_words: int = 100,
) -> list[str]:
    clauses = split_clauses(str(message.get("content") or ""))
    ranked = sorted(
        enumerate(clauses),
        key=lambda pair: (
            -clause_score(question, asking_user, message, pair[1]),
            pair[0],
        ),
    )
    selected_positions = {position for position, _ in ranked[:maximum]}
    # Operational updates often introduce a labeled contract/list after the
    # first matching clause.  Preserve those immediately following items as a
    # single typed update rather than dropping the payload after its heading.
    if CURRENT_QUESTION_RE.search(question):
        update_heading_re = re.compile(
            r"(?:new|updated|revised|current)\s+(?:v\d+\s+)?(?:plan|contract|approach|rule)|instead",
            re.I,
        )
        update_windows: list[tuple[float, int, int]] = []
        question_terms = set(content_tokens(question))
        for position, clause in enumerate(clauses):
            if not update_heading_re.search(clause):
                continue
            stop = min(len(clauses), position + 5)
            window = " ".join(clauses[position:stop])
            overlap = len(question_terms & set(content_tokens(window)))
            update_windows.append((overlap + clause_score(question, asking_user, message, window), position, stop))
        if update_windows:
            _score, start, stop = max(update_windows, key=lambda item: (item[0], -item[1]))
            selected_positions.update(range(start, stop))
        for position in list(selected_positions):
            if update_heading_re.search(clauses[position]):
                selected_positions.update(range(position + 1, min(len(clauses), position + 5)))
    selected_positions = sorted(selected_positions)
    output: list[str] = []
    words = 0
    for position in selected_positions:
        clause_words = clauses[position].split()
        remaining = maximum_words - words
        if remaining <= 0:
            break
        clipped = " ".join(clause_words[:remaining])
        if clipped:
            output.append(clipped)
            words += len(clipped.split())
    return output


def inferred_phase_labels(message: dict[str, Any]) -> list[str]:
    text = str(message.get("content") or "")
    output: list[str] = []
    for url in URL_RE.findall(text):
        tail = url.rstrip("?.,;):]}'\"").rsplit("/", 1)[-1]
        tail = re.sub(r"_(?:revision_)?spec$", "", tail)
        if tail.startswith("risk:_") or not tail:
            continue
        label = " ".join(word.capitalize() for word in tail.split("_") if word)
        if label and label not in output:
            output.append(label)
    phase_match = re.search(
        r"\b(?:kicking off|kickoff(?: update)?|starting)\s+(?:the\s+)?([A-Za-z][A-Za-z ]{2,55}?)\s+(?:phase|work)\b",
        text,
        re.I,
    )
    if phase_match:
        label = " ".join(word.capitalize() for word in phase_match.group(1).split())
        if label not in output:
            output.append(label)
    return output


def trajectory_order(row: dict[str, Any], *, include_navigation: bool) -> list[tuple[int, str, int]]:
    evidence = {int(value) for value in row.get("retrieved_indices") or []}
    navigation = {int(value) for value in row.get("navigation_indices") or []}
    output: list[tuple[int, str, int]] = []
    seen: set[int] = set()
    for trace_position, trace in enumerate(row.get("selected_views") or []):
        if trace.get("action") not in {"EXPLORE", "COMMIT"}:
            continue
        node = int(trace["node"])
        if node in seen:
            continue
        if node in evidence:
            role = "evidence"
        elif include_navigation and node in navigation:
            role = "path"
        else:
            continue
        seen.add(node)
        output.append((node, role, trace_position))
    for node in row.get("retrieved_indices") or []:
        node = int(node)
        if node not in seen:
            seen.add(node)
            output.append((node, "evidence", len(output)))
    return output


def recover_source_dependencies(
    question: str,
    messages: list[dict[str, Any]],
    evidence_indices: list[int],
    *,
    asking_user: str = "",
    radius: int = 2,
    maximum: int = 8,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Recover bounded source context around immutable evidence endpoints.

    Dependencies are derived only from observable source membership and turn
    order. Ranking uses query to clause relevance, evidence rank, and source
    distance. The returned nodes are navigation state, so the compiler may
    project them while preserving evidence nodes verbatim.
    """

    groups: dict[str, list[int]] = {}
    for index, message in enumerate(messages):
        group = str(
            message.get("raw_session_id")
            or message.get("_channel")
            or "global"
        )
        groups.setdefault(group, []).append(index)
    locations = {
        node: (group, position)
        for group, nodes in groups.items()
        for position, node in enumerate(nodes)
    }
    evidence = {int(value) for value in evidence_indices}
    candidates: dict[int, tuple[float, int, int]] = {}
    for evidence_rank, anchor in enumerate(evidence_indices):
        location = locations.get(int(anchor))
        if location is None:
            continue
        group, position = location
        nodes = groups[group]
        for offset in range(-radius, radius + 1):
            if offset == 0:
                continue
            neighbor_position = position + offset
            if not 0 <= neighbor_position < len(nodes):
                continue
            node = nodes[neighbor_position]
            if node in evidence:
                continue
            clauses = split_clauses(str(messages[node].get("content") or ""))
            relevance = max(
                clause_score(question, asking_user, messages[node], clause)
                for clause in clauses
            )
            score = relevance + 0.4 / (evidence_rank + 1) + 0.2 / abs(offset)
            previous = candidates.get(node)
            value = (score, int(anchor), abs(offset))
            if previous is None or value[0] > previous[0]:
                candidates[node] = value
    selected = sorted(
        candidates,
        key=lambda node: (
            -candidates[node][0],
            candidates[node][2],
            node,
        ),
    )[:maximum]
    selected_set = set(selected)
    trace: list[dict[str, Any]] = []
    step = 0
    children_by_parent: dict[int, list[int]] = {}
    for node in selected:
        _score, parent, _distance = candidates[node]
        children_by_parent.setdefault(parent, []).append(node)
    for anchor in evidence_indices:
        trace.append({"step": step, "action": "COMMIT", "node": int(anchor)})
        step += 1
        for node in children_by_parent.get(int(anchor), []):
            score, parent, distance = candidates[node]
            trace.append(
                {
                    "step": step,
                    "action": "EXPLORE",
                    "node": node,
                    "parent": parent,
                    "relation": "source_dependency",
                    "source_distance": distance,
                    "value": score,
                    "exposed_to_reader": True,
                }
            )
            step += 1
    # A node can be selected through an anchor that appears later in the
    # evidence order; the parent grouping above still emits every node once.
    emitted = {int(item["node"]) for item in trace if item["action"] == "EXPLORE"}
    for node in selected:
        if node in selected_set and node not in emitted:
            score, parent, distance = candidates[node]
            trace.append(
                {
                    "step": step,
                    "action": "EXPLORE",
                    "node": node,
                    "parent": parent,
                    "relation": "source_dependency",
                    "source_distance": distance,
                    "value": score,
                    "exposed_to_reader": True,
                }
            )
            step += 1
    return selected, trace


def compile_path_passages(
    *,
    row: dict[str, Any],
    messages: list[dict[str, Any]],
    include_navigation: bool,
    resolve_time: bool,
    typed_operations: bool = False,
    max_messages: int = 10,
    max_words: int = 900,
    max_source_words: int = 120,
    max_navigation_messages: int = 0,
) -> tuple[list[int], list[str], int, list[dict[str, Any]]]:
    question = str(row["question"])
    asking_user = str(row.get("asking_user_id") or "")
    ordered = trajectory_order(row, include_navigation=include_navigation)
    compiled: list[
        tuple[
            float,
            int,
            str,
            int,
            str,
            list[tuple[str, str]],
            str,
            int,
        ]
    ] = []
    for node, role, trajectory_position in ordered:
        message = messages[node]
        clauses = project_clauses(question, asking_user, message)
        if not clauses:
            continue
        projected = " ".join(clauses)
        source_text = str(message.get("content") or "").strip()
        source_words = source_text.split()
        if role == "evidence":
            # Evidence state obeys a source-preservation invariant. Derived
            # compiler fields enrich the original source span without replacing
            # it. Navigation state is control information and remains projected.
            payload = " ".join(source_words[:max_source_words])
            representation = "source_evidence"
        else:
            payload = projected
            representation = "navigation_projection"
        times = (
            resolved_time_mentions(source_text, str(message.get("timestamp") or ""))
            if resolve_time and TEMPORAL_QUESTION_RE.search(question)
            else []
        )
        score = max(
            clause_score(question, asking_user, message, clause) for clause in clauses
        )
        # Evidence and path clauses share the same reader budget.  The score
        # chooses relevant trajectory steps; the trajectory position preserves
        # causal order among similarly relevant steps.
        compiled.append(
            (
                score,
                node,
                role,
                trajectory_position,
                payload,
                times,
                representation,
                len(source_words),
            )
        )

    evidence_nodes = [item for item in compiled if item[2] == "evidence"]
    navigation_nodes = [item for item in compiled if item[2] == "path"]
    selected = sorted(
        evidence_nodes, key=lambda item: (-item[0], item[3], item[1])
    )[:max_messages]
    selected.extend(
        sorted(
            navigation_nodes, key=lambda item: (-item[0], item[3], item[1])
        )[:max_navigation_messages]
    )
    if typed_operations and CURRENT_QUESTION_RE.search(question):
        selected.sort(
            key=lambda item: (
                _base_date(str(messages[item[1]].get("timestamp") or ""))
                or datetime.min.date(),
                item[3],
                item[1],
            )
        )
    else:
        selected.sort(key=lambda item: (item[3], item[1]))
    indices: list[int] = []
    passages: list[str] = []
    trace: list[dict[str, Any]] = []
    words_used = 0
    for (
        score,
        node,
        role,
        trajectory_position,
        payload,
        times,
        representation,
        source_word_count,
    ) in selected:
        message = messages[node]
        typed_fields: list[str] = []
        if typed_operations:
            if asking_user and re.search(r"\b(?:i|my|me)\b", question, re.I):
                typed_fields.append(
                    "owner_relation=self"
                    if str(message.get("author") or "") == asking_user
                    else "owner_relation=other"
                )
            if CURRENT_QUESTION_RE.search(question):
                typed_fields.append("state_order=source_time")
        typed_header = "".join(f" / {field}" for field in typed_fields)
        header = (
            f"[compiled_path_step={trajectory_position + 1} / role={role} / "
            f"event={message.get('msg_node') or '?'} / author={message.get('author') or '?'} / "
            f"channel={message.get('_channel') or '?'} / "
            f"timestamp={message.get('timestamp') or '?'}{typed_header}]"
        )
        time_line = ""
        if times:
            mappings = "; ".join(
                f'"{expression}" = {serialize_resolved_time(expression, date)}'
                for expression, date in times
            )
            time_line = f"\nResolved time using the source timestamp: {mappings}."
        typed_lines: list[str] = []
        if typed_operations:
            phase_labels = inferred_phase_labels(message)
            if phase_labels:
                typed_lines.append(f"Phase label from the source path: {phase_labels[0]}.")
        typed_text = "".join(f"\n{line}" for line in typed_lines)
        source_label = (
            "Source evidence" if representation == "source_evidence" else "Navigation cue"
        )
        body = f"{header}\n{source_label}: {payload}{time_line}{typed_text}"
        remaining = max_words - words_used
        body_words = body.split()
        if remaining <= 0:
            break
        body = " ".join(body_words[:remaining])
        indices.append(node)
        passages.append(body)
        used = len(body.split())
        words_used += used
        trace.append(
            {
                "node": node,
                "role": role,
                "trajectory_position": trajectory_position,
                "representation": representation,
                "clause_score": score,
                "source_words": source_word_count,
                "source_truncated": bool(
                    representation == "source_evidence"
                    and source_word_count > max_source_words
                ),
                "resolved_times": [
                    {"expression": expression, "date": date}
                    for expression, date in times
                ],
                "compiled_words": used,
            }
        )
    return indices, passages, words_used, trace
