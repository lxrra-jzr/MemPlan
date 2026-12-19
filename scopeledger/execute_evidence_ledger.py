from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

from .text import content_tokens


METHOD_REVISION = "mqc_evidence_ledger_v10"
EXECUTION_PREFIX = "[memory_program_execution"

CELL_RE = re.compile(
    r"^\[memory_cell=(?P<cell>\d+)\s*/\s*operator=(?P<operator>[^/\]]+)\s*/\s*"
    r"atom=(?P<atom>[^/\]]+)\s*/\s*target=(?P<target>[^/\]]+)\s*/\s*"
    r"source_event=(?P<event>.+?)\s*/\s*speaker=(?P<speaker>[^/\]]+)\s*/\s*"
    r"source_time=(?P<time>[^\]]+)\]\s*Exact source span:\s*(?P<text>.*)$",
    re.S,
)
ARABIC_NUMBER_RE = re.compile(
    r"(?P<currency>[$£€])?"
    r"(?<![\w/])(?P<number>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
    r"(?P<scale>\s*(?:k|thousand|million|billion))?"
    r"(?P<ordinal>st|nd|rd|th)?\b",
    re.I,
)
ISO_DATE_RE = re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b")
SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b")
TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")
RANGE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*[-–]\s*\d+(?:\.\d+)?\b")
MONTH_DAY_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|"
    r"nov|dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?\b",
    re.I,
)
WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?")

SMALL_NUMBERS = {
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
}
TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
NUMBER_WORDS = set(SMALL_NUMBERS) | set(TENS) | set(SCALES) | {
    "and",
    "a",
    "an",
    "half",
}

GENERIC_QUERY_TERMS = {
    "as",
    "date",
    "how",
    "many",
    "much",
    "number",
    "amount",
    "total",
    "combined",
    "currently",
    "current",
    "past",
    "recent",
    "last",
    "this",
    "year",
    "month",
    "week",
    "day",
    "time",
    "times",
}

ACTUAL_RE = re.compile(
    r"\b(?:i|we|my|our|you|your)\b.{0,70}\b(?:"
    r"have|had|got|own|owned|spent|completed|finished|bought|purchased|"
    r"raised|earned|caught|packed|brought|watched|saw|attended|used|rode|"
    r"visited|sold|cost|took|lasted|reached|scored|listened|covered|made|"
    r"graduated|stayed|went|received|arrived|worked|led|found|released"
    r")\b|\b(?:there (?:is|are|were)|it (?:took|cost)|was|were)\b",
    re.I,
)
FUTURE_RE = re.compile(
    r"\b(?:plan(?:ning)?|want|would|could|might|should|recommend|suggest|"
    r"goal|budget|estimate|expect|hope|looking to|thinking of|for example|"
    r"possible|potential|will|you['’]?ll)\b",
    re.I,
)
APPROX_RE = re.compile(r"\b(?:about|around|roughly|approximately|over|nearly)\b", re.I)
TOTAL_RE = re.compile(r"\b(?:total(?:ed)?|altogether|combined|in all)\b", re.I)
REFLECTION_RE = re.compile(
    r"\b(?:you (?:have|had|spent|raised|earned|completed|finished|own|caught|"
    r"watched|attended|used|rode|visited|scored)|with\s+(?:[$£€]?\d+|"
    r"one|two|three|four|five|six|seven|eight|nine|ten))\b",
    re.I,
)
ARTICLE_NUMBER_RE = re.compile(r"^(?:a|an)$", re.I)
COMPOUND_DURATION_RE = re.compile(
    r"\b(?P<whole>a|an|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?P<unit>seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s+and\s+a\s+half\b",
    re.I,
)

ACTION_ALIASES = {
    "pack": {"pack", "packed", "bring", "brought"},
    "buy": {"buy", "bought", "purchase", "purchased", "got"},
    "acquire": {"acquire", "acquired", "buy", "bought", "got"},
    "watch": {"watch", "watched", "saw"},
    "attend": {"attend", "attended", "went", "visited"},
    "spend": {"spend", "spent", "cost", "paid"},
    "raise": {"raise", "raised", "earned"},
    "earn": {"earn", "earned", "raised", "sold"},
    "listen": {"listen", "listened", "finished"},
    "travel": {"travel", "traveled", "trip", "stayed", "went"},
    "complete": {"complete", "completed", "finished"},
    "lead": {"lead", "led", "leading"},
    "own": {"own", "owned", "have", "got"},
    "use": {"use", "used"},
    "ride": {"ride", "rode"},
    "catch": {"catch", "caught"},
    "play": {"play", "played", "game", "games"},
    "visit": {"visit", "visited", "went", "saw"},
    "view": {"view", "viewed", "saw", "tour", "toured"},
    "miss": {"miss", "missed"},
    "wear": {"wear", "wore", "worn"},
    "read": {"read", "reading", "finished"},
    "inherit": {"inherit", "inherited"},
    "replace": {"replace", "replaced", "fix", "fixed"},
    "participate": {"participate", "participated", "attend", "attended"},
    "take": {"take", "took", "taking"},
}

DURATION_UNITS = {
    "second": Decimal("0.0166666666666667"),
    "minute": Decimal(1),
    "hour": Decimal(60),
    "day": Decimal(1440),
    "night": Decimal(1440),
    "week": Decimal(10080),
    "month": Decimal(43800),
    "year": Decimal(525600),
}
DISTANCE_UNITS = {"mile", "kilometer", "meter", "km"}
WEIGHT_UNITS = {"pound", "lb", "kilogram", "kg", "ounce"}
CURRENCY_WORDS = {"dollar", "dollars", "usd", "pound", "pounds", "euro", "euros"}


def singular(value: str) -> str:
    token = value.lower().strip(" .,:;()[]{}*#")
    aliases = {
        "hrs": "hour",
        "hr": "hour",
        "mins": "minute",
        "min": "minute",
        "miles": "mile",
        "kilometers": "kilometer",
        "kilometres": "kilometer",
        "meters": "meter",
        "metres": "meter",
        "lbs": "lb",
        "pounds": "pound",
        "kilograms": "kilogram",
        "ounces": "ounce",
        "weeks": "week",
        "days": "day",
        "hours": "hour",
        "minutes": "minute",
        "months": "month",
        "years": "year",
    }
    if token in aliases:
        return aliases[token]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


@dataclass(frozen=True)
class EvidenceCell:
    number: int
    atom: str
    source_event: str
    source_fact: str
    speaker: str
    source_time: str
    text: str


@dataclass(frozen=True)
class NumericMention:
    value: Decimal
    unit: str
    cell: int
    atom: str
    source_event: str
    source_fact: str
    speaker: str
    source_time: str
    text: str
    raw: str
    start: int
    score: float = 0.0
    expression: str = ""
    explicit_total: bool = False
    approximate: bool = False


def source_fact_id(source_event: str) -> str:
    return re.sub(r"/\d{2}$", "", str(source_event))


def parse_cell(passage: str) -> EvidenceCell | None:
    match = CELL_RE.match(str(passage).strip())
    if match is None:
        return None
    text = match.group("text").strip()
    # Time normalizations are retrieval metadata.  Their dates and offsets are
    # excluded from numerical execution while remaining in the source passage.
    text = text.split("Normalized source time:", 1)[0].strip()
    return EvidenceCell(
        number=int(match.group("cell")),
        atom=match.group("atom").strip(),
        source_event=match.group("event").strip(),
        source_fact=source_fact_id(match.group("event").strip()),
        speaker=match.group("speaker").strip(),
        source_time=match.group("time").strip(),
        text=text,
    )


def _span_overlaps(span: tuple[int, int], blocked: Iterable[tuple[int, int]]) -> bool:
    return any(span[0] < right and span[1] > left for left, right in blocked)


def _word_number(words: list[str]) -> Decimal | None:
    clean = [word.lower().replace("-", " ") for word in words]
    tokens = [part for word in clean for part in word.split() if part != "and"]
    if not tokens:
        return None
    if tokens[-2:] in (["a", "half"], ["an", "half"]):
        prefix = tokens[:-2]
        base = _word_number(prefix) if prefix else Decimal(0)
        return None if base is None else base + Decimal("0.5")
    if tokens[-1:] == ["half"]:
        prefix = tokens[:-1]
        base = _word_number(prefix) if prefix else Decimal(0)
        return None if base is None else base + Decimal("0.5")
    if tokens in (["a"], ["an"]):
        return Decimal(1)
    total = 0
    current = 0
    consumed = False
    for token in tokens:
        if token in SMALL_NUMBERS:
            current += SMALL_NUMBERS[token]
            consumed = True
        elif token in TENS:
            current += TENS[token]
            consumed = True
        elif token == "hundred":
            current = max(1, current) * 100
            consumed = True
        elif token in {"thousand", "million"}:
            total += max(1, current) * SCALES[token]
            current = 0
            consumed = True
        else:
            return None
    return Decimal(total + current) if consumed else None


def _unit_after(text: str, end: int) -> str:
    tail = text[end : end + 28]
    match = re.match(r"\s*(?:-|of\s+)?([A-Za-z]+)", tail)
    return singular(match.group(1)) if match else ""


def _blocked_numeric_spans(text: str) -> list[tuple[int, int]]:
    blocked = [match.span() for match in ISO_DATE_RE.finditer(text)]
    blocked.extend(match.span() for match in SLASH_DATE_RE.finditer(text))
    blocked.extend(match.span() for match in TIME_RE.finditer(text))
    blocked.extend(match.span() for match in RANGE_RE.finditer(text))
    blocked.extend(match.span() for match in MONTH_DAY_RE.finditer(text))
    blocked.extend(match.span() for match in re.finditer(r"\b\d+\s*/\s*\d+\b", text))
    return blocked


def extract_mentions(cell: EvidenceCell) -> list[NumericMention]:
    text = cell.text
    lower = text.lower()
    blocked = _blocked_numeric_spans(text)
    output: list[NumericMention] = []
    occupied: list[tuple[int, int]] = []
    for match in COMPOUND_DURATION_RE.finditer(text):
        whole = match.group("whole").lower()
        base = Decimal(1) if whole in {"a", "an"} else (
            Decimal(whole) if whole.isdigit() else Decimal(SMALL_NUMBERS[whole])
        )
        output.append(
            NumericMention(
                value=base + Decimal("0.5"),
                unit=singular(match.group("unit")),
                cell=cell.number,
                atom=cell.atom,
                source_event=cell.source_event,
                source_fact=cell.source_fact,
                speaker=cell.speaker,
                source_time=cell.source_time,
                text=text,
                raw=match.group(0),
                start=match.start(),
                expression=match.group(0),
                explicit_total=bool(TOTAL_RE.search(lower)),
                approximate=bool(APPROX_RE.search(lower)),
            )
        )
        occupied.append(match.span())
    for match in ARABIC_NUMBER_RE.finditer(text):
        if _span_overlaps(match.span(), blocked):
            continue
        value = Decimal(match.group("number").replace(",", ""))
        scale = (match.group("scale") or "").strip().lower()
        if scale:
            value *= Decimal({"k": 1_000, "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}[scale])
        unit = _unit_after(text, match.end())
        currency = match.group("currency")
        if currency or unit in CURRENCY_WORDS:
            unit = "currency"
        prefix = text[max(0, match.start() - 8) : match.start()].lower()
        if Decimal(1900) <= value <= Decimal(2100) and not currency and (
            not unit or re.search(r"(?:pre-|since |in |from |before )$", prefix)
        ):
            continue
        if re.match(r"\s*%", text[match.end() :]):
            continue
        if re.match(r"\s*(?:am|pm)\b", text[match.end() :], re.I):
            continue
        output.append(
            NumericMention(
                value=value,
                unit=unit,
                cell=cell.number,
                atom=cell.atom,
                source_event=cell.source_event,
                source_fact=cell.source_fact,
                speaker=cell.speaker,
                source_time=cell.source_time,
                text=text,
                raw=match.group(0),
                start=match.start(),
                expression=match.group(0).strip(),
                explicit_total=bool(TOTAL_RE.search(lower)),
                approximate=bool(APPROX_RE.search(lower)),
            )
        )
        occupied.append(match.span())

    tokens = list(WORD_RE.finditer(text))
    index = 0
    while index < len(tokens):
        first = tokens[index].group(0).lower()
        first_parts = first.split("-")
        if not all(part in NUMBER_WORDS for part in first_parts):
            index += 1
            continue
        end_index = index
        words: list[str] = []
        while end_index < len(tokens):
            raw_word = tokens[end_index].group(0).lower()
            if not all(part in NUMBER_WORDS for part in raw_word.split("-")):
                break
            words.append(raw_word)
            end_index += 1
        # Trim conjunctions and allow "two and a half" without swallowing a
        # following article from ordinary prose.
        while words and words[-1] == "and":
            words.pop()
            end_index -= 1
        span = (tokens[index].start(), tokens[end_index - 1].end()) if words else (0, 0)
        value = _word_number(words) if words else None
        unit = _unit_after(text, span[1]) if words else ""
        if (
            value is not None
            and not _span_overlaps(span, occupied + blocked)
            and not (words in (["a"], ["an"]) and not unit)
        ):
            if unit in CURRENCY_WORDS:
                unit = "currency"
            output.append(
                NumericMention(
                    value=value,
                    unit=unit,
                    cell=cell.number,
                    atom=cell.atom,
                    source_event=cell.source_event,
                    source_fact=cell.source_fact,
                    speaker=cell.speaker,
                    source_time=cell.source_time,
                    text=text,
                    raw=text[span[0] : span[1]],
                    start=span[0],
                    expression=text[span[0] : span[1]],
                    explicit_total=bool(TOTAL_RE.search(lower)),
                    approximate=bool(APPROX_RE.search(lower)),
                )
            )
        index = max(index + 1, end_index)

    return _replace_each_products(output)


def _replace_each_products(mentions: list[NumericMention]) -> list[NumericMention]:
    """Turn an explicit quantity-times-unit-price fact into one amount."""
    by_fact: dict[str, list[NumericMention]] = {}
    for mention in mentions:
        by_fact.setdefault(mention.source_fact, []).append(mention)
    output: list[NumericMention] = []
    for values in by_fact.values():
        currencies = [value for value in values if value.unit == "currency"]
        counts = [
            value
            for value in values
            if value.unit != "currency" and value.value > 0 and value.value <= 10_000
        ]
        replaced_currency: set[tuple[int, Decimal]] = set()
        for currency in currencies:
            suffix = currency.text[currency.start : currency.start + 80].lower()
            if not re.search(r"\b(?:each|apiece|per\s+(?:item|plant|unit|piece))\b", suffix):
                continue
            before = [value for value in counts if value.start < currency.start]
            if not before:
                continue
            quantity = max(before, key=lambda value: value.start)
            product = quantity.value * currency.value
            output.append(
                replace(
                    currency,
                    value=product,
                    raw=f"{quantity.raw} × {currency.raw}",
                    expression=f"{_format_decimal(quantity.value)} × {_format_decimal(currency.value)}",
                )
            )
            replaced_currency.add((currency.cell, currency.value))
        output.extend(
            value
            for value in values
            if value.unit != "currency" or (value.cell, value.value) not in replaced_currency
        )
    return output


def _query_family(question: str) -> tuple[str, str]:
    lower = question.lower()
    if re.search(r"\b(?:spent|cost|price|money|earned|raised|worth|sold|sale|dollar)\b", lower):
        return "currency", "dollars"
    for unit in ("second", "minute", "hour", "day", "week", "month", "year"):
        if re.search(
            rf"\b(?:how many|number of|total(?: number)? of)\s+{unit}s?\b",
            lower,
        ):
            return "duration", unit
    if re.search(r"\b(?:total time|duration|how long)\b", lower):
        return "duration", ""
    for unit in ("mile", "kilometer", "meter", "km"):
        if re.search(rf"\b(?:how many|total distance(?: of)?)\s+{unit}s?\b", lower):
            return "distance", unit
    if re.search(r"\b(?:distance)\b", lower):
        return "distance", ""
    for unit in ("pound", "lb", "kilogram", "kg", "ounce"):
        if re.search(rf"\b(?:how many|total weight(?: of)?)\s+{unit}s?\b", lower):
            return "weight", unit
    if re.search(r"\bweight\b", lower):
        return "weight", ""
    return "count", ""


def _mention_family(mention: NumericMention) -> str:
    if mention.unit == "currency":
        return "currency"
    if mention.unit in DURATION_UNITS:
        return "duration"
    if mention.unit in DISTANCE_UNITS:
        return "distance"
    if mention.unit in WEIGHT_UNITS:
        return "weight"
    return "count"


def _expanded_query_terms(question: str, atoms: list[str]) -> set[str]:
    terms = {
        singular(token)
        for token in content_tokens(" ".join([question, *atoms]))
        if not token.isdigit() and token not in GENERIC_QUERY_TERMS
    }
    for token in tuple(terms):
        terms.update(ACTION_ALIASES.get(token, set()))
    return terms


def _score_mention(
    mention: NumericMention,
    *,
    question: str,
    atoms: list[str],
    family: str,
) -> float:
    text_lower = mention.text.lower()
    local = mention.text[max(0, mention.start - 48) : mention.start + len(mention.raw) + 48]
    local_terms = {singular(token) for token in content_tokens(local)}
    query_terms = _expanded_query_terms(question, atoms)
    overlap = len(query_terms & local_terms)
    mention_family = _mention_family(mention)
    score = min(4.0, 0.8 * overlap)
    score += 2.4 if mention.speaker.lower() == "user" else 0.2
    score += 1.6 if ACTUAL_RE.search(text_lower) else 0.0
    if mention.speaker.lower() != "user" and REFLECTION_RE.search(text_lower):
        score += 1.5
    score += 0.8 / max(1, mention.cell)
    if family == mention_family:
        score += 2.2
    elif family == "count" and mention_family == "duration":
        score -= 1.0
    else:
        score -= 4.0
    if mention.unit and singular(mention.unit) in query_terms:
        score += 1.6
    if mention.explicit_total:
        score += 0.5
    reflection = bool(REFLECTION_RE.search(text_lower))
    if FUTURE_RE.search(text_lower) and not ACTUAL_RE.search(text_lower) and not reflection:
        score -= 5.0
    if mention.approximate:
        score -= 0.25
    article_raw = re.sub(r"^and\s+", "", mention.raw.strip(), flags=re.I)
    if ARTICLE_NUMBER_RE.fullmatch(article_raw) and mention.unit not in DURATION_UNITS:
        score -= 5.0
    if re.search(r"\bone[- ]shot\b", text_lower) and mention.value == 1:
        score -= 6.0
    if re.search(r"\bone of\b", text_lower) and mention.value == 1:
        score -= 4.0
    if re.search(r"\bnew one\b", text_lower) and mention.value == 1:
        score -= 4.0
    around = text_lower[max(0, mention.start - 32) : mention.start + len(mention.raw) + 32]
    if re.search(r"\b(?:increase|decrease|add(?:ed|itional)?|more)\b.{0,18}\bby\b|\bby\s*$", around):
        score -= 5.0
    if re.search(r"\b\d+k\s+(?:fun\s+)?runs?\b", around, re.I):
        score -= 6.0
    if re.search(r"\b(?:scale|model|version|chapter|episode)\s*$", text_lower[max(0, mention.start - 15) : mention.start], re.I):
        score -= 2.0
    return score


def _convert_value(mention: NumericMention, family: str, target_unit: str) -> Decimal | None:
    if family == "duration":
        if mention.unit not in DURATION_UNITS:
            return None
        minutes = mention.value * DURATION_UNITS[mention.unit]
        divisor = DURATION_UNITS.get(target_unit, Decimal(1))
        return minutes / divisor
    if family == "currency":
        return mention.value if mention.unit == "currency" else None
    if family == "distance":
        if mention.unit not in DISTANCE_UNITS:
            return None
        if target_unit and singular(mention.unit) != singular(target_unit):
            return None
        return mention.value
    if family == "weight":
        if mention.unit not in WEIGHT_UNITS:
            return None
        if target_unit and singular(mention.unit) != singular(target_unit):
            return None
        return mention.value
    return mention.value if _mention_family(mention) == "count" else None


def _semantic_signature(text: str) -> set[str]:
    return {
        singular(token)
        for token in content_tokens(text)
        if not token.isdigit() and token not in GENERIC_QUERY_TERMS
    }


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / max(1, len(left | right))


def _deduplicate(mentions: list[NumericMention]) -> list[NumericMention]:
    selected: list[NumericMention] = []
    for mention in sorted(mentions, key=lambda value: (-value.score, value.cell, value.start)):
        duplicate = False
        signature = _semantic_signature(mention.text)
        for prior in selected:
            if (
                mention.source_fact == prior.source_fact
                and mention.value == prior.value
                and mention.unit == prior.unit
            ):
                duplicate = True
                break
            if mention.value == prior.value and mention.unit == prior.unit:
                if _jaccard(signature, _semantic_signature(prior.text)) >= 0.48:
                    duplicate = True
                    break
        if not duplicate:
            selected.append(mention)
    return sorted(selected, key=lambda value: (value.cell, value.start))


def _timestamp(value: str) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _add_recency(mentions: list[NumericMention]) -> list[NumericMention]:
    if not mentions:
        return []
    ordered = sorted({_timestamp(value.source_time) for value in mentions})
    if len(ordered) <= 1:
        return mentions
    rank = {value: index / (len(ordered) - 1) for index, value in enumerate(ordered)}
    return [
        replace(value, score=value.score + 2.8 * rank[_timestamp(value.source_time)])
        for value in mentions
    ]


def _target_terms(question: str) -> set[str]:
    match = re.search(
        r"\b(?:how many|how much)\s+(.+?)(?=\s+(?:do|did|does|have|has|had|"
        r"am|is|are|was|were|can|could|should|will|would)\b|\?|$)",
        question,
        re.I,
    )
    if match is None:
        match = re.search(r"\btotal number of\s+(.+?)(?=\s+(?:i|we|my|our)\b|\?|$)", question, re.I)
    source = match.group(1) if match else question
    terms = {
        singular(token)
        for token in content_tokens(source)
        if token not in GENERIC_QUERY_TERMS and not token.isdigit()
    }
    family, _unit = _query_family(question)
    if family == "currency":
        terms -= {"money", "dollar", "amount"}
    elif family == "duration":
        terms -= set(DURATION_UNITS) | {"duration"}
    elif family == "distance":
        terms -= DISTANCE_UNITS | {"distance"}
    elif family == "weight":
        terms -= WEIGHT_UNITS | {"weight"}
    return terms


def _query_action_groups(question: str) -> list[set[str]]:
    query = {token.lower() for token in content_tokens(question)}
    groups: list[set[str]] = []
    for key, aliases in ACTION_ALIASES.items():
        if key in query or query & aliases:
            groups.append(set(aliases))
    return groups


def _journal_constraint(question: str) -> set[str]:
    match = re.search(
        r"\bjournal\s+([A-Z][A-Za-z]*(?:\s+(?:and|of|the|[A-Z][A-Za-z]*)){1,6})"
        r"(?=\s+(?:that|which|where)\b|[,?.])",
        question,
    )
    return set(content_tokens(match.group(1))) if match else set()


def _target_aligned(mention: NumericMention, question: str) -> bool:
    lower = mention.text.lower()
    local = mention.text[max(0, mention.start - 64) : mention.start + len(mention.raw) + 64]
    local_terms = {singular(token) for token in content_tokens(local)}
    targets = _target_terms(question)
    if targets and not (targets & local_terms):
        return False
    constraint = _journal_constraint(question)
    if constraint and not constraint.issubset(set(content_tokens(mention.text))):
        return False
    groups = _query_action_groups(question)
    if groups and not any(group & local_terms for group in groups):
        # Assistant reflections can omit the original first-person verb while
        # retaining the queried entity and an explicit supported value.
        if mention.speaker.lower() == "user" or not REFLECTION_RE.search(lower):
            return False
    if _mention_family(mention) == "count":
        generic_units = {"", "of", "them", "different", "time", "total", "already", "now"}
        if mention.unit not in generic_units and targets and singular(mention.unit) not in targets:
            following_words = re.findall(
                r"[A-Za-z]+",
                mention.text[
                    mention.start + len(mention.raw) : mention.start + len(mention.raw) + 36
                ],
            )[:2]
            following = {singular(token) for token in following_words}
            hyphen_measure = bool(
                re.match(
                    r"\s*-(?:gallon|mile|year|month|week|day|hour|inch|foot|"
                    r"pound|kilogram|liter|bedroom)\b",
                    mention.text[mention.start + len(mention.raw) :],
                    re.I,
                )
            )
            if not (targets & following) or hyphen_measure:
                return False
    if re.search(r"\b(?:left|remaining)\b", question, re.I):
        return bool(re.search(r"\b(?:left|remaining)\b", local, re.I))
    return True


def _consensus_mentions(mentions: list[NumericMention]) -> list[NumericMention]:
    groups: dict[tuple[Decimal, str, str], list[NumericMention]] = {}
    for mention in mentions:
        if re.fullmatch(r"\s*(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)[.!]?\s*", mention.text, re.I):
            groups.setdefault((mention.value, mention.unit, mention.atom), []).append(mention)
    output: list[NumericMention] = []
    for values in groups.values():
        if len({value.source_fact for value in values}) >= 2:
            output.extend(replace(value, score=max(value.score, 7.0)) for value in values)
    return output


def _stale_for_as_of(mention: NumericMention, question: str, days: int = 14) -> bool:
    match = ISO_DATE_RE.search(question)
    if match is None:
        return False
    try:
        query_time = datetime.fromisoformat(match.group(0)).timestamp()
        source_time = _timestamp(mention.source_time)
    except ValueError:
        return False
    return bool(source_time and query_time - source_time > days * 86_400)


def _resolve_target_unit(
    family: str, target_unit: str, mentions: list[NumericMention]
) -> str:
    if target_unit or family != "duration":
        return target_unit
    units = [value.unit for value in mentions if value.unit in DURATION_UNITS]
    return max(units, key=lambda unit: DURATION_UNITS[unit]) if units else "minute"


def _format_decimal(value: Decimal) -> str:
    if value == value.to_integral():
        return str(int(value))
    return format(value.normalize(), "f").rstrip("0").rstrip(".")


def _result_text(
    *,
    operator: str,
    value: Decimal,
    unit: str,
    mentions: list[NumericMention],
) -> dict[str, Any]:
    value_text = _format_decimal(value)
    if unit:
        label = singular(unit) if value == 1 else singular(unit) + "s"
        result = f"{value_text} {label}"
    else:
        result = value_text
    supports = [f"memory_cell={mention.cell}" for mention in mentions]
    operands = [mention.expression or _format_decimal(mention.value) for mention in mentions]
    computation = operands[0] if len(operands) == 1 else " + ".join(operands)
    if len(operands) > 1:
        computation += f" = {value_text}"
    text = (
        f"[memory_program_execution / operator={operator} / engine=evidence_ledger]\n"
        f"PROGRAM RESULT: {result}\n"
        f"COMPUTATION: {computation}\n"
        f"SUPPORT: {', '.join(supports)}"
    )
    return {
        "value": float(value) if value % 1 else int(value),
        "unit": unit,
        "supports": supports,
        "operands": operands,
        "text": text,
    }


def _best_by_atom(mentions: list[NumericMention], atoms: list[str]) -> list[NumericMention] | None:
    output: list[NumericMention] = []
    for atom_number in range(1, len(atoms) + 1):
        candidates = [value for value in mentions if str(value.atom) == str(atom_number)]
        if not candidates:
            return None
        candidates.sort(key=lambda value: (-value.score, value.cell, value.start))
        if candidates[0].score < 5.6:
            return None
        output.append(candidates[0])
    return _deduplicate(output)


def execute_cardinality(
    *,
    question: str,
    atoms: list[str],
    mentions: list[NumericMention],
) -> dict[str, Any] | None:
    if not re.search(r"\b(?:how many|how much|how long)\b", question, re.I):
        return None
    family, target_unit = _query_family(question)
    if family == "duration" and re.search(r"\b(?:passed since|when I|when we)\b", question, re.I):
        return None
    scored_all = [
        replace(
            mention,
            score=_score_mention(
                mention, question=question, atoms=atoms, family=family
            ),
        )
        for mention in mentions
        if _convert_value(mention, family, target_unit) is not None
    ]
    scored = [value for value in scored_all if _target_aligned(value, question)]
    candidates = _add_recency(scored)
    candidates.extend(_consensus_mentions(scored_all))
    if not candidates:
        return None

    additive = bool(re.search(r"\b(?:total|combined|and)\b", question, re.I))
    if len(atoms) > 1 and additive:
        selected = _best_by_atom(candidates, atoms)
        if not selected or len(selected) < len(atoms):
            return None
        if any(_stale_for_as_of(value, question) for value in selected):
            return None
        target_unit = _resolve_target_unit(family, target_unit, selected)
        values = [_convert_value(value, family, target_unit) for value in selected]
        if any(value is None for value in values):
            return None
        total = sum((value for value in values if value is not None), Decimal(0))
        return _result_text(
            operator="cardinality",
            value=total,
            unit=target_unit if family != "count" else "",
            mentions=selected,
        )

    candidates = _deduplicate(candidates)
    ranked = sorted(candidates, key=lambda value: (-value.score, value.cell, value.start))
    top = ranked[0]
    if top.score < 6.0:
        return None
    converted = _convert_value(top, family, target_unit)
    if converted is None:
        return None
    conflicting = [
        value
        for value in ranked[1:]
        if _convert_value(value, family, target_unit) != converted
        and value.score >= top.score - 1.25
    ]
    if conflicting:
        return None
    if _stale_for_as_of(top, question):
        return None
    agreeing = [
        value
        for value in ranked
        if _convert_value(value, family, target_unit) == converted
        and value.score >= 4.5
    ]
    return _result_text(
        operator="cardinality",
        value=converted,
        unit=target_unit if family != "count" else "",
        mentions=agreeing[:3] or [top],
    )


def execute_sum(
    *,
    question: str,
    atoms: list[str],
    mentions: list[NumericMention],
) -> dict[str, Any] | None:
    if re.search(r"\b(?:minimum|maximum|difference|average)\b", question, re.I):
        return None
    family, target_unit = _query_family(question)
    scored = [
        replace(
            mention,
            score=_score_mention(
                mention, question=question, atoms=atoms, family=family
            ),
        )
        for mention in mentions
        if _convert_value(mention, family, target_unit) is not None
        and _target_aligned(mention, question)
    ]
    candidates = _add_recency(scored)
    if not candidates:
        return None

    if len(atoms) > 1:
        selected = _best_by_atom(candidates, atoms)
        if not selected or len(selected) < len(atoms):
            return None
    else:
        selected = _deduplicate([value for value in candidates if value.score >= 5.6])
        if not selected:
            return None
        # A source-level total is already an aggregate fact.  Lower-scoring
        # component mentions from a near-duplicate statement are suppressed by
        # deduplication, while totals covering disjoint events remain additive.
        if len(selected) > 10:
            return None
        if re.search(r"\bfrom\b.+\bto\b", question, re.I) and len(selected) == 1:
            return None

    target_unit = _resolve_target_unit(family, target_unit, selected)
    values = [_convert_value(value, family, target_unit) for value in selected]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return None
    total = sum((value for value in values if value is not None), Decimal(0))
    if total <= 0:
        return None
    return _result_text(
        operator="sum",
        value=total,
        unit=(target_unit if family == "duration" else "dollar" if family == "currency" else target_unit),
        mentions=selected,
    )


def execute_evidence_ledger(inputs: dict[str, Any]) -> dict[str, Any] | None:
    """Execute from deployable inputs only.

    The caller deliberately constructs ``inputs`` without reference answers,
    benchmark labels, question types, judge outputs, or support annotations.
    """
    question = str(inputs.get("question") or "")
    program = dict(inputs.get("memory_program") or {})
    operator = str(program.get("operator") or "")
    if operator not in {"cardinality", "sum"}:
        return None
    atoms = [str(value) for value in program.get("atoms") or []]
    cells = [
        parsed
        for passage in inputs.get("retrieved_passages") or []
        if (parsed := parse_cell(str(passage))) is not None
    ]
    mentions = [mention for cell in cells for mention in extract_mentions(cell)]
    if operator == "cardinality":
        return execute_cardinality(question=question, atoms=atoms, mentions=mentions)
    return execute_sum(question=question, atoms=atoms, mentions=mentions)


def bound_passages(passages: list[str], maximum_words: int = 900) -> list[str]:
    output: list[str] = []
    used = 0
    for passage in passages:
        remaining = maximum_words - used
        if remaining <= 0:
            break
        bounded = " ".join(str(passage).split()[:remaining])
        if not bounded:
            continue
        output.append(bounded)
        used += len(bounded.split())
    return output


def apply_evidence_ledger(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    execution_inputs = {
        "question": row.get("question"),
        "memory_program": row.get("memory_program"),
        "retrieved_passages": row.get("retrieved_passages"),
    }
    result = execute_evidence_ledger(execution_inputs)
    output = dict(row)
    output["method"] = "memory_query_compiler"
    output["memory_query_compiler_revision"] = METHOD_REVISION
    if result is None:
        output["evidence_ledger_status"] = "fallback"
        return output, False
    passages = list(output.get("retrieved_passages") or [])
    position = next(
        (
            index
            for index, passage in enumerate(passages)
            if str(passage).startswith(EXECUTION_PREFIX)
        ),
        None,
    )
    if position is None:
        return output, False
    passages[position] = result["text"]
    passages = bound_passages(passages)
    output["retrieved_passages"] = passages
    output["evidence_words"] = sum(len(value.split()) for value in passages)
    output.pop("gold_union_token_recall", None)
    output["evidence_ledger_status"] = "executed"
    output["evidence_ledger_execution"] = result
    output["compiler_operator_route"] = f"execute_{row['memory_program']['operator']}_ledger"
    output["stage_calls"] = dict(output.get("stage_calls") or {})
    output["stage_calls"]["evidence_ledger_executor"] = 1
    return output, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply source-grounded cardinality and sum execution"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", default="LongMemEvalS")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = [json.loads(line) for line in args.input.open() if line.strip()]
    output: list[dict[str, Any]] = []
    routes = {"cardinality": 0, "sum": 0}
    fallbacks = {"cardinality": 0, "sum": 0}
    for source in rows:
        row, changed = apply_evidence_ledger(source)
        operator = str((source.get("memory_program") or {}).get("operator") or "")
        if operator in routes:
            (routes if changed else fallbacks)[operator] += 1
        output.append(row)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "memory_query_compiler.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Evidence Ledger Executor",
        "revision": METHOD_REVISION,
        "questions": len(output),
        "ledger_executions": routes,
        "fallbacks": fallbacks,
        "execution_inputs": ["question", "memory_program", "retrieved_passages"],
        "reference_answer_access_for_execution": False,
        "question_type_access_for_execution": False,
        "judge_access_for_execution": False,
        "external_api_calls": 0,
    }
    (args.output_root / "evidence_ledger_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
