from __future__ import annotations

import argparse
import json
import os
import re
import resource
import time
from collections import Counter
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .evidence_cells import leading_answer_field
from .local_llm import LocalGenerator
from .metrics import PROGRAMMATIC_METRIC_REVISION, programmatic_metrics
from .path_compiler import resolved_time_mentions, serialize_resolved_time
from .run_qa import (
    JUDGE_SYSTEM,
    generate_with_cache,
    judge_prompt,
    parse_judge,
)


METHOD = "memory_query_compiler_operand_binding"
REVISION = "mqc_operand_binding_v1"
ELIGIBLE_TARGETS = {
    "time",
    "count",
    "duration",
    "location",
    "person",
    "quantity",
}
JSON_OBJECT_RE = re.compile(r"\{.*\}", re.S)
SPACE_RE = re.compile(r"\s+")
NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
DATE_RE = re.compile(r"\b((?:19|20)\d{2})-(\d{2})-(\d{2})\b")
CLOCK_RE = re.compile(
    r"\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)\b", re.I
)
TYPE_PATTERNS = {
    "time": re.compile(
        r"\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:a\.?m\.?|p\.?m\.?)\b|"
        r"\b(?:19|20)\d{2}\b|\b(?:january|february|march|april|may|june|"
        r"july|august|september|october|november|december)\b|"
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|"
        r"\b(?:yesterday|tomorrow|last|next)\b",
        re.I,
    ),
    "duration": re.compile(
        r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve)\s+(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b|"
        r"\bsince\s+(?:19|20)\d{2}\b",
        re.I,
    ),
    "count": re.compile(
        r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty)\b",
        re.I,
    ),
    "quantity": re.compile(
        r"(?:[$£€]\s*)?[-+]?\d+(?:,\d{3})*(?:\.\d+)?\s*(?:%|percent|"
        r"dollars?|usd|gb|mb|tb|minutes?|hours?|days?|weeks?|months?|years?|"
        r"pounds?|miles?|mpg)?\b|"
        r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
        r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty)\b",
        re.I,
    ),
}
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}


BINDER_SYSTEM = """Bind a typed long term memory query to exact operands in the supplied evidence.
Return one JSON object with exactly this schema:
{"status":"bound|insufficient","target":"time|count|location|person|duration",
 "operator":"lookup|join|order|cardinality|sum|difference|compare|union|intersection|count",
 "supports":[{"evidence_id":1,"quote":"an exact contiguous quote from that evidence"}],
 "operands":[{"role":"answer|item|start|end|addend","value":"concise value",
               "unit":"unit or empty","evidence_id":1,"candidate_id":"T1 or empty"}],
 "result":"concise final value"}

Binding rules:
- Use only the supplied evidence. The question subject, event, ownership, and requested type must all match.
- Every selected evidence item needs a short exact contiguous quote. Never paraphrase a quote.
- Prefer a direct user statement over assistant suggestions or examples when the question asks about the user.
- Respect the query date. For current or latest state, bind the latest relevant update at or before that date.
- For time, use an explicit resolved time in the evidence when available and preserve the requested granularity.
- For a time target, select exactly one supplied typed candidate_id. Prefer a resolved candidate to a source date. A source date is valid only when the statement reports the queried event at that time. Never shorten a week, weekend, month, or year candidate to one day.
- For location or person, return only the requested entity or concise entity list.
- For cardinality or count, bind an explicit cumulative count as role answer when available. Otherwise emit one item operand for each distinct supported event or entity. Exclude plans, hypotheticals, recommendations, and repeated descriptions of the same item.
- For sum, emit addends with compatible units. For difference, emit start and end operands. Do not perform unsupported arithmetic.
- Use status insufficient when a required operand is absent. Return JSON only, without markdown or reasoning."""

QUANTITY_BINDER_SYSTEM = (
    BINDER_SYSTEM.replace(
        '"target":"time|count|location|person|duration",',
        '"target":"time|count|location|person|duration|quantity",',
    )
    .replace(
        '"operator":"lookup|join|order|cardinality|sum|difference|compare|union|intersection|count",',
        '"operator":"lookup|join|order|cardinality|sum|difference|product|ratio|quotient|compare|union|intersection|count",',
    )
    .replace(
        '"operands":[{"role":"answer|item|start|end|addend",',
        '"operands":[{"role":"answer|item|start|end|addend|factor|numerator|denominator",',
    )
    + """
- For quantity, preserve the requested unit. Use addends for a total, start and end for a difference, factors for a product, and numerator and denominator for a ratio or quotient.
- When a quantity is stated directly, use one answer operand. For latest or current quantities, select the latest relevant statement at or before the query date."""
)

RECOVERY_BINDER_RULES = """
Source recovery rules:
- Guidance is a prior memory program trace. Use it only to locate the requested operands.
- Guidance is not evidence. Never quote it and never assign it an evidence_id.
- Every support and every operand evidence_id must refer to SOURCE EVIDENCE.
- Reconstruct the result from source evidence even when it differs from the guidance.
- Use the smallest complete support set and never return more than four supports.
- When one quote enumerates all requested count items, bind that quote and emit one item operand per distinct item.
- Keep the complete JSON object below 180 output tokens.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bind typed operands, validate their provenance, and evaluate direct execution"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--domain",
        choices=("LoCoMo", "LongMemEvalS", "LongMTBenchPlus"),
        required=True,
    )
    parser.add_argument("--targets", nargs="+", default=sorted(ELIGIBLE_TARGETS))
    parser.add_argument("--limit-eligible", type=int, default=None)
    parser.add_argument(
        "--per-target-limit",
        type=int,
        default=None,
        help="Select up to this many rows per target in input order for a balanced development run.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--recovery-from",
        type=Path,
        default=None,
        help=(
            "Run only rows rejected because a control passage was selected, using "
            "the control trace as non-citable guidance and source passages as evidence."
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_text(value: str) -> str:
    return SPACE_RE.sub(" ", str(value)).strip().casefold()


def canonical_answer(value: str) -> str:
    normalized = normalize_text(value)
    normalized = re.sub(
        r"^(?:week|weekend)\s+(?=\d{4}-\d{2}-\d{2}\s+to\s+\d{4}-\d{2}-\d{2}$)",
        "",
        normalized,
    )
    return normalized


def equivalent_answer(left: str, right: str) -> bool:
    return canonical_answer(left) == canonical_answer(right)


def scoped_target(question: str, fallback: str) -> str:
    return leading_answer_field(question) or fallback


def scoped_operator(question: str, target: str, fallback: str) -> str:
    value = str(question)
    if target == "duration" and re.search(
        r"\b(?:between\b.+\band\b|passed\s+since|had\s+passed|"
        r"had\b.{0,40}\bbeen\b.+\bwhen|have\b.{0,40}\bbeen\b.+\bwhen|"
        r"older\b.+\bwhen|days?\s+ago\b.+\bwhen|weeks?\s+ago\b.+\bwhen|"
        r"how many\s+(?:days?|weeks?|months?|years?)\s+did\s+it\s+take\b.+\bafter)",
        value,
        re.I,
    ):
        return "difference"
    if target == "quantity":
        if re.search(r"\b(?:percentage|percent|what fraction|what ratio)\b", value, re.I):
            return "ratio"
        if re.search(
            r"\b(?:how much more|how much less|older|faster|earlier|"
            r"compared to|difference between|save by)\b",
            value,
            re.I,
        ):
            return "difference"
        if re.search(
            r"\b(?:total|in total|all the|expenses|gifts for)\b", value, re.I
        ):
            return "sum"
        if fallback in {"lookup", "sum", "difference", "product", "ratio", "quotient", "order"}:
            return fallback
        return "lookup"
    return fallback


def program(row: dict[str, Any]) -> dict[str, Any]:
    value = dict(row.get("memory_program") or {})
    target = scoped_target(
        str(row.get("question") or ""), str(value.get("target") or "content")
    )
    value["target"] = target
    value["operator"] = scoped_operator(
        str(row.get("question") or ""), target, str(value.get("operator") or "lookup")
    )
    return value


def is_eligible(row: dict[str, Any], targets: set[str]) -> bool:
    return str(program(row).get("target") or "") in targets


def typed_candidates(
    target: str, passages: list[str], question: str = ""
) -> list[dict[str, Any]]:
    if target != "time":
        return []
    output: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()

    def append(evidence_id: int, value: str, kind: str) -> None:
        clean = str(value).strip().strip(" .")
        key = (evidence_id, normalize_text(clean))
        if not clean or key in seen:
            return
        seen.add(key)
        output.append(
            {
                "candidate_id": f"T{len(output) + 1}",
                "evidence_id": evidence_id,
                "value": clean,
                "kind": kind,
            }
        )

    for evidence_id, passage in enumerate(passages, start=1):
        text = str(passage)
        if re.search(r"\bwhat time\b", question, re.I):
            for match in CLOCK_RE.finditer(text):
                append(evidence_id, match.group(0), "explicit_clock")
        timestamp_value = re.search(
            r"timestamp=((?:19|20)\d{2}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?)",
            text,
            re.I,
        )
        if timestamp_value:
            source_text = text.split("Resolved time using the source timestamp:", 1)[0]
            if "Source evidence:" in source_text:
                source_text = source_text.split("Source evidence:", 1)[1]
            else:
                source_text = re.sub(r"^\s*\[[^\n]+\]\s*", "", source_text, count=1)
            source_text = re.sub(
                r"^\s*\[(?:Conversation|Session) date:[^\]]+\]\s*",
                "",
                source_text,
                count=1,
                flags=re.I,
            )
            for expression, resolved in resolved_time_mentions(
                source_text, timestamp_value.group(1)
            ):
                append(
                    evidence_id,
                    serialize_resolved_time(expression, resolved),
                    "resolved",
                )
        marker = "Resolved time using the source timestamp:"
        if marker in text:
            resolved = text.split(marker, 1)[1]
            for clause in resolved.split(";"):
                if "=" not in clause:
                    continue
                append(evidence_id, clause.split("=", 1)[1], "resolved")
        timestamp = re.search(r"timestamp=((?:19|20)\d{2}-\d{2}-\d{2})", text, re.I)
        if timestamp:
            append(evidence_id, timestamp.group(1), "source_date")
    return output


def binding_prompt(
    row: dict[str, Any],
    passages: list[str] | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> str:
    query_program = program(row)
    evidence = list(passages if passages is not None else row.get("retrieved_passages") or [])
    evidence_text = "\n\n".join(
        f"EVIDENCE {number}:\n{passage}"
        for number, passage in enumerate(evidence, start=1)
    )
    candidate_text = "none"
    if candidates:
        candidate_text = "\n".join(
            f"{value['candidate_id']}: evidence={value['evidence_id']}; "
            f"kind={value['kind']}; value={value['value']}"
            for value in candidates
        )
    return (
        f"Question: {row['question']}\n"
        f"Target: {query_program.get('target')}\n"
        f"Operator: {query_program.get('operator')}\n"
        f"Operands requested: {json.dumps(query_program.get('atoms') or [], ensure_ascii=False)}\n"
        f"Typed candidates:\n{candidate_text}\n\n"
        f"{evidence_text}\n\nBinding:"
    )


def recovery_binding_prompt(
    row: dict[str, Any],
    source_passages: list[str],
    guidance_passages: list[str],
    candidates: list[dict[str, Any]] | None = None,
) -> str:
    query_program = program(row)
    guidance_text = "none"
    if guidance_passages:
        guidance_text = "\n\n".join(
            f"GUIDANCE {number}:\n{passage}"
            for number, passage in enumerate(guidance_passages, start=1)
        )
    evidence_text = "\n\n".join(
        f"SOURCE EVIDENCE {number}:\n{passage}"
        for number, passage in enumerate(source_passages, start=1)
    )
    candidate_text = "none"
    if candidates:
        candidate_text = "\n".join(
            f"{value['candidate_id']}: evidence={value['evidence_id']}; "
            f"kind={value['kind']}; value={value['value']}"
            for value in candidates
        )
    return (
        f"Question: {row['question']}\n"
        f"Target: {query_program.get('target')}\n"
        f"Operator: {query_program.get('operator')}\n"
        f"Operands requested: {json.dumps(query_program.get('atoms') or [], ensure_ascii=False)}\n"
        f"Typed candidates over source evidence:\n{candidate_text}\n\n"
        f"Non-citable guidance:\n{guidance_text}\n\n"
        f"Citable source evidence:\n{evidence_text}\n\nBinding:"
    )


def is_control_passage(passage: str) -> bool:
    return str(passage).lstrip().startswith(
        ("[memory_program_execution", "[memory_query_program")
    )


def is_recovery_guidance_passage(passage: str) -> bool:
    return str(passage).lstrip().startswith(
        ("[memory_program_execution", "[memory_query_program", "[memory_cell")
    )


def fit_binding_prompt(
    generator: LocalGenerator,
    row: dict[str, Any],
    maximum: int,
    system_prompt: str = BINDER_SYSTEM,
) -> tuple[str, list[str], list[dict[str, Any]], int]:
    passages = [str(value) for value in row.get("retrieved_passages") or []]
    dropped = 0
    while passages:
        candidates = typed_candidates(
            str(program(row).get("target") or ""),
            passages,
            str(row.get("question") or ""),
        )
        prompt = binding_prompt(row, passages, candidates)
        rendered = generator.render(system_prompt, prompt)
        tokens = len(generator.tokenizer.encode(rendered, add_special_tokens=False))
        if tokens <= maximum:
            return prompt, passages, candidates, dropped
        passages.pop()
        dropped += 1
    raise ValueError(f"Unable to fit binding prompt for {row['instance_id']}")


def fit_recovery_binding_prompt(
    generator: LocalGenerator,
    row: dict[str, Any],
    maximum: int,
    system_prompt: str,
) -> tuple[str, list[str], list[dict[str, Any]], int, int]:
    all_passages = [str(value) for value in row.get("retrieved_passages") or []]
    guidance = [value for value in all_passages if is_recovery_guidance_passage(value)]
    source_passages = [
        value for value in all_passages if not is_recovery_guidance_passage(value)
    ]
    dropped = 0
    while source_passages:
        candidates = typed_candidates(
            str(program(row).get("target") or ""),
            source_passages,
            str(row.get("question") or ""),
        )
        prompt = recovery_binding_prompt(row, source_passages, guidance, candidates)
        rendered = generator.render(system_prompt, prompt)
        tokens = len(generator.tokenizer.encode(rendered, add_special_tokens=False))
        if tokens <= maximum:
            return prompt, source_passages, candidates, dropped, len(guidance)
        source_passages.pop()
        dropped += 1
    raise ValueError(f"Unable to fit recovery binding prompt for {row['instance_id']}")


def parse_binding(text: str) -> tuple[dict[str, Any] | None, str | None]:
    match = JSON_OBJECT_RE.search(str(text))
    if match is None:
        return None, "missing_json"
    try:
        value = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return None, "invalid_json"
    if not isinstance(value, dict):
        return None, "json_not_object"
    return value, None


def _parse_decimal(value: Any) -> Decimal | None:
    text = normalize_text(str(value)).replace(",", "")
    if text in NUMBER_WORDS:
        return Decimal(NUMBER_WORDS[text])
    match = NUMBER_RE.search(text)
    if match is None:
        return None
    try:
        return Decimal(match.group(0))
    except InvalidOperation:
        return None


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(int(value))
    return format(value.normalize(), "f")


def _format_quantity(value: Decimal, unit: str) -> str:
    rendered = _format_decimal(value)
    normalized_unit = normalize_text(unit)
    if normalized_unit in {"$", "usd"}:
        return f"${rendered}"
    if normalized_unit in {"%", "percent", "percentage"}:
        return f"{rendered}%"
    return f"{rendered}{(' ' + normalized_unit) if normalized_unit else ''}"


def execute_bound_operands(
    binding: dict[str, Any], question: str = ""
) -> tuple[str | None, str]:
    operator = str(binding.get("operator") or "")
    operands = [value for value in binding.get("operands") or [] if isinstance(value, dict)]
    supplied_result = str(binding.get("result") or "").strip()
    if operator in {"cardinality", "count"}:
        explicit = [
            value for value in operands if str(value.get("role") or "") in {"answer", "count"}
        ]
        if len(explicit) == 1:
            number = _parse_decimal(explicit[0].get("value"))
            if number is not None and number >= 0 and number == number.to_integral():
                if str(binding.get("target") or "") == "duration":
                    unit = normalize_text(str(explicit[0].get("unit") or ""))
                    if unit:
                        return f"{_format_decimal(number)} {unit}", "explicit_duration"
                return _format_decimal(number), "explicit_count"
        items = {
            normalize_text(str(value.get("value") or ""))
            for value in operands
            if str(value.get("role") or "") == "item" and str(value.get("value") or "").strip()
        }
        if items:
            return str(len(items)), "distinct_items"
    if operator == "sum":
        addends = [
            value
            for value in operands
            if str(value.get("role") or "") in {"addend", "answer"}
        ]
        numbers = [_parse_decimal(value.get("value")) for value in addends]
        units = {normalize_text(str(value.get("unit") or "")) for value in addends}
        if addends and all(value is not None for value in numbers) and len(units) == 1:
            total = sum((value for value in numbers if value is not None), Decimal(0))
            unit = next(iter(units))
            return _format_quantity(total, unit), "sum"
    if operator == "product":
        factors = [value for value in operands if str(value.get("role") or "") == "factor"]
        numbers = [_parse_decimal(value.get("value")) for value in factors]
        if len(factors) >= 2 and all(value is not None for value in numbers):
            product = Decimal(1)
            output_unit = ""
            for operand, number in zip(factors, numbers):
                if number is None:
                    continue
                unit = normalize_text(str(operand.get("unit") or ""))
                if unit in {"%", "percent", "percentage"} or "%" in str(
                    operand.get("value") or ""
                ):
                    number /= Decimal(100)
                elif unit:
                    output_unit = unit
                product *= number
            return _format_quantity(product, output_unit), "product"
    if operator in {"ratio", "quotient"}:
        numerators = [
            value for value in operands if str(value.get("role") or "") == "numerator"
        ]
        denominators = [
            value for value in operands if str(value.get("role") or "") == "denominator"
        ]
        if len(numerators) == 1 and len(denominators) == 1:
            numerator = _parse_decimal(numerators[0].get("value"))
            denominator = _parse_decimal(denominators[0].get("value"))
            if numerator is not None and denominator not in {None, Decimal(0)}:
                value = numerator / denominator
                if operator == "ratio" or re.search(
                    r"\b(?:percentage|percent)\b", question, re.I
                ):
                    return _format_quantity(value * Decimal(100), "%"), "ratio"
                unit = normalize_text(str(numerators[0].get("unit") or ""))
                return _format_quantity(value, unit), "quotient"
    if operator == "difference":
        starts = [value for value in operands if str(value.get("role") or "") == "start"]
        ends = [value for value in operands if str(value.get("role") or "") == "end"]
        if len(starts) == 1 and len(ends) == 1:
            start_text = str(starts[0].get("value") or "")
            end_text = str(ends[0].get("value") or "")
            start_date = DATE_RE.search(start_text)
            end_date = DATE_RE.search(end_text)
            if start_date and end_date:
                first = date(*(int(value) for value in start_date.groups()))
                second = date(*(int(value) for value in end_date.groups()))
                days = abs((second - first).days)
                requested = re.search(
                    r"\b(?:how many\s+)?(days?|weeks?|months?|years?)\b",
                    str(question),
                    re.I,
                )
                unit = requested.group(1).lower() if requested else "days"
                unit = unit[:-1] if unit.endswith("s") else unit
                if unit == "week":
                    value = Decimal(days) / Decimal(7)
                elif unit == "month":
                    value = (Decimal(days) / Decimal("30.4375")).quantize(
                        Decimal("1"), rounding=ROUND_HALF_UP
                    )
                elif unit == "year":
                    earlier, later = sorted((first, second))
                    value = Decimal(
                        later.year
                        - earlier.year
                        - int((later.month, later.day) < (earlier.month, earlier.day))
                    )
                else:
                    value = Decimal(days)
                return f"{_format_decimal(value)} {unit}{'' if value == 1 else 's'}", "date_difference"
            start_number = _parse_decimal(start_text)
            end_number = _parse_decimal(end_text)
            start_unit = normalize_text(str(starts[0].get("unit") or ""))
            end_unit = normalize_text(str(ends[0].get("unit") or ""))
            if start_number is not None and end_number is not None and start_unit == end_unit:
                result = abs(end_number - start_number)
                return f"{_format_decimal(result)}{(' ' + start_unit) if start_unit else ''}", "numeric_difference"
    return (supplied_result or None), "bound_projection"


def selected_time_candidate(
    binding_record: dict[str, Any],
) -> dict[str, Any] | None:
    binding = dict(binding_record.get("binding") or {})
    candidates = {
        str(value.get("candidate_id")): value
        for value in binding_record.get("typed_candidates") or []
        if isinstance(value, dict)
    }
    selected_ids = {
        str(value.get("candidate_id") or "")
        for value in binding.get("operands") or []
        if isinstance(value, dict) and str(value.get("role") or "") == "answer"
    }
    selected_ids.discard("")
    if len(selected_ids) != 1:
        return None
    return candidates.get(next(iter(selected_ids)))


def promotable_binding(
    binding_record: dict[str, Any], source_row: dict[str, Any] | None = None
) -> bool:
    if not binding_record.get("binding_valid"):
        return False
    bound_program = dict(binding_record.get("memory_program") or {})
    if source_row is not None:
        current_program = program(source_row)
        if any(
            str(bound_program.get(field) or "")
            != str(current_program.get(field) or "")
            for field in ("target", "operator")
        ):
            return False
    target = str(bound_program.get("target") or "")
    if target != "time":
        return True
    selected = selected_time_candidate(binding_record)
    return bool(
        selected
        and str(selected.get("kind") or "") in {"resolved", "explicit_clock"}
    )


STATE_STOPWORDS = {
    "also",
    "about",
    "accumulated",
    "after",
    "been",
    "before",
    "can",
    "could",
    "currently",
    "does",
    "each",
    "from",
    "going",
    "have",
    "many",
    "more",
    "much",
    "should",
    "than",
    "that",
    "the",
    "this",
    "what",
    "when",
    "where",
    "which",
    "will",
    "with",
    "would",
}
PASSAGE_TIME_RE = re.compile(
    r"(?:source_time|timestamp)=((?:19|20)\d{2}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?)?)"
)
COUNT_VALUE_RE = re.compile(
    r"\b(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty)\b",
    re.I,
)
MONTH_INDEX = {
    name: index
    for index, name in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        ),
        start=1,
    )
}


def stale_state_binding(
    question: str,
    target: str,
    operator: str,
    supported_ids: set[int],
    passages: list[str],
) -> bool:
    if target != "count" or operator not in {"cardinality", "count"}:
        return False
    if not re.search(
        r"\b(?:do i have|have i|can i|are currently|is currently|currently on|accumulated)\b",
        question,
        re.I,
    ):
        return False
    support_times = [
        match.group(1)
        for evidence_id in supported_ids
        if (match := PASSAGE_TIME_RE.search(passages[evidence_id - 1])) is not None
    ]
    if not support_times:
        return False
    latest_support = max(support_times)
    question_terms = {
        value
        for value in re.findall(r"[a-z]+", question.casefold())
        if len(value) >= 4 and value not in STATE_STOPWORDS
    }
    for passage in passages:
        timestamp = PASSAGE_TIME_RE.search(passage)
        if timestamp is None or timestamp.group(1) <= latest_support:
            continue
        if not re.search(r"(?:speaker=User|role=user|\]\s*user:)", passage, re.I):
            continue
        passage_terms = set(re.findall(r"[a-z]+", passage.casefold()))
        if len(question_terms & passage_terms) < 3:
            continue
        if COUNT_VALUE_RE.search(passage) or re.search(
            r"\b(?:added|accumulated|another|now|updated)\b", passage, re.I
        ):
            return True
    return False


def date_operand_supported(value: str, passage: str) -> bool:
    requested = DATE_RE.search(value)
    timestamp = PASSAGE_TIME_RE.search(passage)
    if requested is None or timestamp is None:
        return False
    for expression, resolved in resolved_time_mentions(passage, timestamp.group(1)):
        if requested.group(0) in serialize_resolved_time(expression, resolved):
            return True
    natural = re.search(
        r"\b(" + "|".join(MONTH_INDEX) + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
        r"(?:,?\s+((?:19|20)\d{2}))?\b",
        passage,
        re.I,
    )
    if natural is not None:
        year, month, day = (int(part) for part in requested.groups())
        natural_year = int(natural.group(3) or timestamp.group(1)[:4])
        return (
            natural_year == year
            and MONTH_INDEX[natural.group(1).casefold()] == month
            and int(natural.group(2)) == day
        )
    return False


def query_date_difference(
    question: str,
    target: str,
    operator: str,
    supports: list[dict[str, Any]],
    passages: list[str],
) -> tuple[str, str] | None:
    if target != "duration" or operator != "difference":
        return None
    query_date_match = re.search(
        r"\bas of\s+((?:19|20)\d{2}-\d{2}-\d{2})\b", question, re.I
    )
    if query_date_match is None or not re.search(r"\bdays? ago\b", question, re.I):
        return None
    event_dates: set[str] = set()
    for support in supports:
        if not isinstance(support, dict):
            continue
        quote = str(support.get("quote") or "")
        if not re.search(r"\b(?:today|tonight)\b", quote, re.I):
            continue
        try:
            evidence_id = int(support.get("evidence_id"))
        except (TypeError, ValueError):
            continue
        if evidence_id < 1 or evidence_id > len(passages):
            continue
        timestamp = PASSAGE_TIME_RE.search(passages[evidence_id - 1])
        if timestamp is not None:
            event_dates.add(timestamp.group(1)[:10])
    if len(event_dates) != 1:
        return None
    query_date = date.fromisoformat(query_date_match.group(1))
    event_date = date.fromisoformat(next(iter(event_dates)))
    return f"{abs((query_date - event_date).days)} days", "query_date_difference"


def recoverable_incomplete_binding(
    binding: dict[str, Any], expected: dict[str, Any], question: str
) -> bool:
    if str(binding.get("status") or "") != "insufficient":
        return False
    operands = [value for value in binding.get("operands") or [] if isinstance(value, dict)]
    supports = [value for value in binding.get("supports") or [] if isinstance(value, dict)]
    target = str(expected.get("target") or "")
    operator = str(expected.get("operator") or "")
    roles = [str(value.get("role") or "") for value in operands]
    if target == "quantity" and operator == "lookup":
        return len(operands) == 1 and roles == ["answer"]
    if target == "duration" and operator == "difference":
        return roles.count("start") == 1 and roles.count("end") == 1
    atoms = [value for value in expected.get("atoms") or [] if str(value).strip()]
    if target == "count" and operator == "sum":
        return bool(
            len(atoms) >= 2
            and len(operands) == len(atoms)
            and all(role in {"answer", "addend"} for role in roles)
            and all(_parse_decimal(value.get("value")) is not None for value in operands)
        )
    if target == "count" and operator in {"cardinality", "count"}:
        if (
            len(operands) != 1
            or roles != ["answer"]
            or not re.search(r"\bhow many different (?:types|kinds|categories)\b", question, re.I)
        ):
            return False
        count = _parse_decimal(operands[0].get("value"))
        if count is None or count < 3 or count != count.to_integral():
            return False
        required_commas = int(count) - 1
        return any(
            str(value.get("quote") or "").count(",") >= required_commas
            and re.search(r",\s*(?:and|or)\s+", str(value.get("quote") or ""), re.I)
            for value in supports
        )
    return False


def validate_binding(
    binding: dict[str, Any] | None,
    row: dict[str, Any],
    fitted_passages: list[str],
    candidates: list[dict[str, Any]] | None = None,
) -> tuple[bool, str, str | None, str | None]:
    if binding is None:
        return False, "parse_failure", None, None
    expected = program(row)
    if str(binding.get("target") or "") != str(expected.get("target") or ""):
        return False, "target_mismatch", None, None
    if str(binding.get("operator") or "") != str(expected.get("operator") or ""):
        return False, "operator_mismatch", None, None
    supports = binding.get("supports")
    operands = binding.get("operands")
    if not isinstance(supports, list) or not supports:
        return False, "missing_support", None, None
    if not isinstance(operands, list) or not operands:
        return False, "missing_operand", None, None
    recovered_self_assessment = recoverable_incomplete_binding(
        binding,
        expected,
        str(row.get("question") or ""),
    )
    if str(binding.get("status") or "") != "bound" and not recovered_self_assessment:
        return False, "insufficient", None, None
    supported_ids: set[int] = set()
    for support in supports:
        if not isinstance(support, dict):
            return False, "invalid_support", None, None
        try:
            evidence_id = int(support.get("evidence_id"))
        except (TypeError, ValueError):
            return False, "invalid_evidence_id", None, None
        quote = normalize_text(str(support.get("quote") or ""))
        if evidence_id < 1 or evidence_id > len(fitted_passages) or len(quote) < 3:
            return False, "invalid_evidence_id", None, None
        if is_control_passage(fitted_passages[evidence_id - 1]):
            return False, "control_passage_not_evidence", None, None
        if quote not in normalize_text(fitted_passages[evidence_id - 1]):
            return False, "quote_not_exact", None, None
        supported_ids.add(evidence_id)
    recovered_operand_support = False
    for operand in operands:
        if not isinstance(operand, dict):
            return False, "invalid_operand", None, None
        try:
            evidence_id = int(operand.get("evidence_id"))
        except (TypeError, ValueError):
            return False, "invalid_operand_evidence", None, None
        operand_value = str(operand.get("value") or "").strip()
        if not operand_value:
            return False, "unbound_operand", None, None
        if evidence_id not in supported_ids:
            exact_value_support = False
            if 1 <= evidence_id <= len(fitted_passages):
                passage = fitted_passages[evidence_id - 1]
                exact_value_support = bool(
                    str(expected.get("target") or "") == "quantity"
                    and normalize_text(operand_value) in normalize_text(passage)
                    and TYPE_PATTERNS["quantity"].search(operand_value)
                ) or bool(
                    str(expected.get("target") or "") == "duration"
                    and str(expected.get("operator") or "") == "difference"
                    and date_operand_supported(operand_value, passage)
                )
            if not exact_value_support:
                return False, "unbound_operand", None, None
            supported_ids.add(evidence_id)
            recovered_operand_support = True
    target = str(expected.get("target") or "")
    if stale_state_binding(
        str(row.get("question") or ""),
        target,
        str(expected.get("operator") or ""),
        supported_ids,
        fitted_passages,
    ):
        return False, "stale_state_binding", None, None
    if target == "time":
        candidate_by_id = {
            str(value["candidate_id"]): value for value in (candidates or [])
        }
        selected_ids = {
            str(value.get("candidate_id") or "")
            for value in operands
            if str(value.get("role") or "") == "answer"
        }
        selected_ids.discard("")
        if len(selected_ids) != 1:
            return False, "missing_time_candidate", None, None
        selected = candidate_by_id.get(next(iter(selected_ids)))
        if selected is None:
            return False, "unknown_time_candidate", None, None
        if int(selected["evidence_id"]) not in supported_ids:
            return False, "time_candidate_not_supported", None, None
        kind = str(selected.get("kind") or "")
        question = str(row.get("question") or "")
        if re.search(r"\bwhat time\b", question, re.I):
            if kind != "explicit_clock":
                return False, "time_granularity_mismatch", None, None
            result = str(selected["value"])
            engine = "explicit_clock_projection"
        elif re.search(r"\bwhat day of the week\b", question, re.I):
            match = DATE_RE.search(str(selected.get("value") or ""))
            if kind != "resolved" or match is None:
                return False, "time_granularity_mismatch", None, None
            result = date(*(int(value) for value in match.groups())).strftime("%A")
            engine = "weekday_projection"
        elif re.search(r"\bwhat year\b", question, re.I):
            match = re.search(r"\b(?:19|20)\d{2}\b", str(selected.get("value") or ""))
            if kind != "resolved" or match is None:
                return False, "time_granularity_mismatch", None, None
            result = match.group(0)
            engine = "year_projection"
        elif kind != "resolved":
            return False, "source_date_not_executable", None, None
        else:
            result = str(selected["value"])
            engine = "typed_candidate_projection"
    else:
        query_boundary_result = query_date_difference(
            str(row.get("question") or ""),
            target,
            str(expected.get("operator") or ""),
            supports,
            fitted_passages,
        )
        if query_boundary_result is not None:
            result, engine = query_boundary_result
        else:
            result, engine = execute_bound_operands(
                binding, str(row.get("question") or "")
            )
    if result is None or not str(result).strip():
        return False, "missing_result", None, engine
    if (
        target == "duration"
        and re.search(r"^\s*how long ago\b", str(row.get("question") or ""), re.I)
        and not re.search(r"\bago\b", str(result), re.I)
    ):
        result = f"{str(result).strip()} ago"
        engine = "temporal_relation_projection"
    pattern = TYPE_PATTERNS.get(target)
    if pattern is not None and pattern.search(str(result)) is None:
        return False, "result_type_mismatch", None, engine
    if target in {"location", "person"}:
        result_text = normalize_text(result)
        support_text = " ".join(
            normalize_text(str(value.get("quote") or "")) for value in supports
        )
        if result_text not in support_text or len(result_text.split()) > 20:
            return False, "result_not_in_support", None, engine
    validation = (
        "validated_recovered"
        if recovered_self_assessment or recovered_operand_support
        else "validated"
    )
    return True, validation, str(result).strip(), engine


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    targets = set(args.targets)
    binder_system = QUANTITY_BINDER_SYSTEM if "quantity" in targets else BINDER_SYSTEM
    if args.recovery_from is not None:
        binder_system = binder_system + RECOVERY_BINDER_RULES
    unknown_targets = targets - ELIGIBLE_TARGETS
    if unknown_targets:
        raise ValueError(f"Unsupported targets: {sorted(unknown_targets)}")
    output_path = args.output_root / "qa" / args.domain / f"{METHOD}.jsonl"
    binding_path = args.output_root / "bindings" / args.domain / "typed_operand_bindings.jsonl"
    manifest_path = args.output_root / "typed_operand_binding_manifest.json"
    existing = [path for path in (output_path, binding_path, manifest_path) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {existing[0]}")

    rows = read_jsonl(args.input)
    eligible = [row for row in rows if is_eligible(row, targets)]
    recovery_trigger_ids: set[str] = set()
    if args.recovery_from is not None:
        recovery_records = read_jsonl(args.recovery_from)
        recovery_trigger_ids = {
            str(row["instance_id"])
            for row in recovery_records
            if str(row.get("binding_validation") or "")
            == "control_passage_not_evidence"
        }
        eligible = [
            row for row in eligible if str(row["instance_id"]) in recovery_trigger_ids
        ]
    if args.per_target_limit is not None:
        selected: list[dict[str, Any]] = []
        target_counts: Counter[str] = Counter()
        for row in eligible:
            target = str(program(row).get("target") or "")
            if target_counts[target] >= args.per_target_limit:
                continue
            selected.append(row)
            target_counts[target] += 1
        eligible = selected
    if args.limit_eligible is not None:
        eligible = eligible[: args.limit_eligible]
    eligible_ids = {str(row["instance_id"]) for row in eligible}
    config = load_config(args.config)
    answer_config = config["answer"]
    judge_config = config.get("judge") or answer_config
    evaluation_config = config["evaluation"]
    seed = int(config["experiment"]["seed"])

    started = time.perf_counter()
    binder = LocalGenerator(
        str(answer_config["model"]),
        revision=str(answer_config["revision"]),
        seed=seed,
        dtype=str(answer_config["dtype"]),
    )
    prompts: list[str] = []
    fitted_passages_by_id: dict[str, list[str]] = {}
    candidates_by_id: dict[str, list[dict[str, Any]]] = {}
    dropped_by_id: dict[str, int] = {}
    control_context_by_id: dict[str, int] = {}
    unfitted_recovery_ids: set[str] = set()
    for row in eligible:
        instance_id = str(row["instance_id"])
        try:
            if args.recovery_from is not None:
                (
                    prompt,
                    fitted_passages,
                    candidates,
                    dropped,
                    control_count,
                ) = fit_recovery_binding_prompt(
                    binder,
                    row,
                    args.max_input_tokens,
                    binder_system,
                )
            else:
                prompt, fitted_passages, candidates, dropped = fit_binding_prompt(
                    binder,
                    row,
                    args.max_input_tokens,
                    binder_system,
                )
                control_count = sum(
                    is_control_passage(value)
                    for value in row.get("retrieved_passages") or []
                )
        except ValueError:
            if args.recovery_from is None:
                raise
            all_passages = [str(value) for value in row.get("retrieved_passages") or []]
            fitted_passages = []
            candidates = []
            dropped = sum(not is_recovery_guidance_passage(value) for value in all_passages)
            control_count = sum(is_recovery_guidance_passage(value) for value in all_passages)
            unfitted_recovery_ids.add(instance_id)
        else:
            prompts.append(prompt)
        fitted_passages_by_id[instance_id] = fitted_passages
        candidates_by_id[instance_id] = candidates
        dropped_by_id[instance_id] = dropped
        control_context_by_id[instance_id] = control_count
    generated, binding_cache = generate_with_cache(
        binder,
        phase="typed_operand_binding",
        system_prompt=binder_system,
        user_prompts=prompts,
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        assistant_prefix=None,
        cache_path=args.output_root / "cache" / "typed_operand_binding_generations.jsonl",
        cache_enabled=True,
    )
    peak_vram_mb = binder.peak_vram_mb
    binding_records: list[dict[str, Any]] = []
    answer_by_id: dict[str, str] = {}
    validation_counts: Counter[str] = Counter()
    engine_counts: Counter[str] = Counter()
    generation_iter = iter(generated)
    for row in eligible:
        instance_id = str(row["instance_id"])
        if instance_id in unfitted_recovery_ids:
            validation = "recovery_prompt_too_long"
            validation_counts[validation] += 1
            binding_records.append(
                {
                    "instance_id": instance_id,
                    "question": row["question"],
                    "memory_program": program(row),
                    "typed_candidates": [],
                    "binding_raw": "",
                    "binding": {
                        "status": "insufficient",
                        "reason": validation,
                    },
                    "binding_valid": False,
                    "binding_validation": validation,
                    "execution_engine": None,
                    "executed_result": None,
                    "fitted_evidence_count": 0,
                    "control_context_passage_count": control_context_by_id[instance_id],
                    "dropped_evidence_count": dropped_by_id[instance_id],
                    "binding_input_tokens": None,
                    "binding_output_tokens": None,
                    "binding_latency_ms": None,
                    "inference_inputs": [
                        "question",
                        "memory_program",
                        "source_evidence_with_non_citable_program_guidance",
                    ],
                    "operand_recovery_trigger": "control_passage_not_evidence",
                    "reference_answer_access": False,
                    "baseline_answer_access": False,
                }
            )
            continue
        generation = next(generation_iter)
        parsed, parse_error = parse_binding(generation.text)
        valid, validation, result, engine = validate_binding(
            parsed,
            row,
            fitted_passages_by_id[instance_id],
            candidates_by_id[instance_id],
        )
        if parse_error is not None:
            validation = parse_error
        validation_counts[validation] += 1
        if engine:
            engine_counts[engine] += 1
        if valid and result is not None:
            answer_by_id[instance_id] = result
        binding_records.append(
            {
                "instance_id": instance_id,
                "question": row["question"],
                "memory_program": program(row),
                "typed_candidates": candidates_by_id[instance_id],
                "binding_raw": generation.text,
                "binding": parsed,
                "binding_valid": valid,
                "binding_validation": validation,
                "execution_engine": engine,
                "executed_result": result,
                "fitted_evidence_count": len(fitted_passages_by_id[instance_id]),
                "control_context_passage_count": control_context_by_id[instance_id],
                "dropped_evidence_count": dropped_by_id[instance_id],
                "binding_input_tokens": generation.input_tokens,
                "binding_output_tokens": generation.output_tokens,
                "binding_latency_ms": generation.latency_ms,
                "inference_inputs": [
                    "question",
                    "memory_program",
                    (
                        "source_evidence_with_non_citable_program_guidance"
                        if args.recovery_from is not None
                        else "retrieved_passages_with_control_context"
                    ),
                ],
                "operand_recovery_trigger": (
                    "control_passage_not_evidence"
                    if args.recovery_from is not None
                    else None
                ),
                "reference_answer_access": False,
                "baseline_answer_access": False,
            }
        )

    completed: list[dict[str, Any]] = []
    changed_positions: list[int] = []
    for source in rows:
        row = dict(source)
        instance_id = str(row["instance_id"])
        if instance_id in eligible_ids:
            original_program = dict(row.get("memory_program") or {})
            bound_program = program(row)
            if bound_program != original_program:
                row["memory_program_before_operand_binding"] = original_program
            row["memory_program"] = bound_program
        baseline_answer = str(row.get("answer") or "")
        result = answer_by_id.get(instance_id)
        changed = result is not None and not equivalent_answer(result, baseline_answer)
        if changed:
            row["baseline_answer"] = baseline_answer
            row["baseline_local_judge_correct"] = row.get("local_judge_correct")
            row["answer"] = result
            row["answer_raw"] = result
            row.update(
                programmatic_metrics(
                    result,
                    str(row["reference_answer"]),
                    f1_threshold=float(evaluation_config["programmatic_f1_threshold"]),
                )
            )
            row["programmatic_metric_revision"] = PROGRAMMATIC_METRIC_REVISION
            row["local_judge_correct"] = None
            row["local_judge_output"] = None
            changed_positions.append(len(completed))
        row["method"] = METHOD
        row["operand_binding_revision"] = REVISION
        row["operand_binding_eligible"] = instance_id in eligible_ids
        row["operand_binding_valid"] = instance_id in answer_by_id
        row["operand_binding_changed_answer"] = changed
        row["stage_calls"] = dict(row.get("stage_calls") or {})
        row["stage_calls"]["typed_operand_binder"] = int(instance_id in eligible_ids)
        completed.append(row)

    binder.release_model()
    judge_cache: dict[str, Any] | None = None
    judge_unparsed = 0
    if args.judge and changed_positions:
        judge = LocalGenerator(
            str(judge_config["model"]),
            revision=str(judge_config["revision"]),
            seed=seed,
            dtype=str(judge_config.get("dtype", answer_config["dtype"])),
        )
        unique_prompts: list[str] = []
        prompt_positions: list[int] = []
        prompt_to_position: dict[str, int] = {}
        for position in changed_positions:
            prompt = judge_prompt(completed[position])
            prompt_position = prompt_to_position.get(prompt)
            if prompt_position is None:
                prompt_position = len(unique_prompts)
                prompt_to_position[prompt] = prompt_position
                unique_prompts.append(prompt)
            prompt_positions.append(prompt_position)
        judgments, judge_cache = generate_with_cache(
            judge,
            phase="judge",
            system_prompt=JUDGE_SYSTEM,
            user_prompts=unique_prompts,
            batch_size=int(judge_config.get("batch_size", 24)),
            max_input_tokens=int(judge_config.get("max_input_tokens", 768)),
            max_new_tokens=int(judge_config.get("max_new_tokens", 8)),
            assistant_prefix=None,
            cache_path=args.output_root / "cache" / "judge_generations.jsonl",
            cache_enabled=True,
        )
        peak_vram_mb = max(peak_vram_mb, judge.peak_vram_mb)
        for row_position, prompt_position in zip(changed_positions, prompt_positions):
            judgment = judgments[prompt_position]
            parsed = parse_judge(judgment.text)
            completed[row_position]["local_judge_output"] = judgment.text
            completed[row_position]["local_judge_correct"] = parsed
            completed[row_position]["stage_latency_ms"] = dict(
                completed[row_position].get("stage_latency_ms") or {}
            )
            completed[row_position]["stage_latency_ms"]["local_judge"] = judgment.latency_ms
            judge_unparsed += int(parsed is None)
        judge.release_model()

    _write_jsonl(binding_path, binding_records)
    _write_jsonl(output_path, completed)
    evaluated = [row for row in completed if row.get("local_judge_correct") is not None]
    eligible_output = [row for row in completed if row["operand_binding_eligible"]]
    changed_output = [row for row in completed if row["operand_binding_changed_answer"]]
    paired = Counter()
    for row in changed_output:
        before = row.get("baseline_local_judge_correct")
        after = row.get("local_judge_correct")
        if before is None or after is None:
            continue
        paired[f"before_{int(before)}_after_{int(after)}"] += 1

    def mean_binding_field(field: str) -> float:
        values = [
            float(record[field])
            for record in binding_records
            if isinstance(record.get(field), (int, float))
        ]
        return mean(values) if values else 0.0

    def baseline_accuracy(records: list[dict[str, Any]]) -> float | None:
        values = [
            float(value)
            for row in records
            if (value := row.get("baseline_local_judge_correct", row.get("local_judge_correct")))
            is not None
        ]
        return mean(values) if values else None

    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Typed Operand Binding",
        "revision": REVISION,
        "dataset": args.domain,
        "questions": len(rows),
        "eligible_queries": len(eligible),
        "eligible_targets": sorted(targets),
        "valid_bindings": len(answer_by_id),
        "changed_answers": len(changed_output),
        "validation": dict(validation_counts),
        "execution_engines": dict(engine_counts),
        "reference_answer_access_for_binding": False,
        "baseline_answer_access_for_binding": False,
        "binding_inputs": [
            "question",
            "memory_program",
            (
                "source_evidence_with_non_citable_program_guidance"
                if args.recovery_from is not None
                else "retrieved_passages_with_control_context"
            ),
        ],
        "operand_recovery_from": str(args.recovery_from) if args.recovery_from else None,
        "operand_recovery_trigger_records": len(recovery_trigger_ids),
        "control_context_passages": sum(control_context_by_id.values()),
        "external_api_calls": 0,
        "binder_model": answer_config["model"],
        "binder_revision": answer_config["revision"],
        "binder_prompt_variant": (
            "source_recovery"
            if args.recovery_from is not None
            else ("quantity" if "quantity" in targets else "standard")
        ),
        "judge_model": judge_config["model"] if args.judge else None,
        "judge_revision": judge_config["revision"] if args.judge else None,
        "judge_unparsed": judge_unparsed,
        "aggregate": {
            "baseline_all_queries_local_judge_accuracy": baseline_accuracy(completed),
            "baseline_eligible_local_judge_accuracy": baseline_accuracy(eligible_output),
            "all_queries_local_judge_accuracy": (
                mean(float(row["local_judge_correct"]) for row in evaluated)
                if evaluated
                else None
            ),
            "eligible_local_judge_accuracy": (
                mean(float(row["local_judge_correct"]) for row in eligible_output if row.get("local_judge_correct") is not None)
                if any(row.get("local_judge_correct") is not None for row in eligible_output)
                else None
            ),
            "changed_local_judge_accuracy": (
                mean(float(row["local_judge_correct"]) for row in changed_output if row.get("local_judge_correct") is not None)
                if any(row.get("local_judge_correct") is not None for row in changed_output)
                else None
            ),
            "paired_changed_outcomes": dict(paired),
        },
        "mean_binding_input_tokens": mean_binding_field("binding_input_tokens"),
        "mean_binding_output_tokens": mean_binding_field("binding_output_tokens"),
        "mean_binding_latency_ms": mean_binding_field("binding_latency_ms"),
        "binding_cache": binding_cache,
        "judge_cache": judge_cache,
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_mb": peak_vram_mb,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
