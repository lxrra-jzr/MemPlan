from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .evidence_cells import answer_field


PROGRAM_OPERATORS = {
    "lookup",
    "union",
    "join",
    "intersection",
    "order",
    "count",
    "cardinality",
    "sum",
    "difference",
    "compare",
}

# Frozen on LoCoMo before the LongMemEval transfer run.  Keeping the route
# contract beside the program schema prevents the executor and final
# materializer from silently drifting apart.
EXECUTED_OPERATORS = {
    "union",
    "intersection",
    "cardinality",
    "sum",
    "difference",
}
EXECUTED_TARGETS = {"reason"}


def execute_program(program: dict[str, Any]) -> bool:
    return bool(
        str(program.get("operator")) in EXECUTED_OPERATORS
        or str(program.get("target")) in EXECUTED_TARGETS
    )

PROGRAM_SYSTEM = """Compile a long term memory question into one JSON memory query program.
Use exactly this schema:
{"target":"time|count|location|person|reason|duration|content",
 "operator":"lookup|union|join|intersection|order|cardinality|sum|difference|compare",
 "atoms":["standalone retrieval query", ...]}

Rules:
- Produce one to three atoms.
- Each atom must be independently understandable and retain every named person.
- An atom states only information to retrieve; never guess an answer.
- Use union when the answer aggregates several activities/items/events, join when two
  facts must be linked, intersection for a shared property, order for before/after/latest/
  earliest questions, cardinality for distinct entities or event occurrences, sum for
  adding several supported quantities, difference for an interval or numeric gap, and
  compare for an explicit non-numeric choice.
  Otherwise use lookup.
- For inference questions, retrieve observable premises instead of the inferred answer.
  Example: "Would Ana enjoy camping?" may use atoms ["Ana outdoor preferences",
  "Ana camping experiences"].
- Return JSON only, on one line."""

JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
COMPLEX_QUERY_RE = re.compile(
    r"\b(?:both|between|in common|same|different|compare|rather|or|"
    r"before|after|earlier|later|latest|first|last|"
    r"because|why|how did|how has|how have|what led|would|might|may|could|"
    r"likely|potential(?:ly)?|suspect(?:ed)?|based on|"
    r"what (?:activities|books|events|items|types|ways|changes|symbols|"
    r"instruments|artists|bands)|which (?:activities|books|events|items|cities)|"
    r"how many|number of|total|combined|altogether|how much more|difference in|in what ways|"
    r"and (?:what|where|when|who|why|how))\b",
    re.I,
)


@dataclass(frozen=True)
class MemoryProgram:
    target: str
    operator: str
    atoms: tuple[str, ...]
    planner: str
    raw: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "operator": self.operator,
            "atoms": list(self.atoms),
            "planner": self.planner,
            "raw": self.raw,
        }


OPERATOR_SEMANTICS = {
    "lookup": "select evidence that directly answers the operand",
    "union": "combine distinct supported items across all operands",
    "join": "link the supported facts across operands",
    "intersection": "retain only properties supported for every operand",
    "order": "arrange supported events by source time before answering",
    "count": "enumerate supported instances and return their count",
    "cardinality": (
        "return the latest explicit supported count, or deduplicate and count distinct "
        "supported entities or event occurrences"
    ),
    "sum": "extract compatible supported quantities and add them with their unit",
    "difference": (
        "identify the two supported endpoints and subtract them in the unit requested"
    ),
    "compare": "contrast the supported alternatives and select the matching one",
}


def serialize_program(program: dict[str, Any]) -> str:
    operator = str(program.get("operator") or "lookup").lower()
    if operator not in OPERATOR_SEMANTICS:
        operator = "lookup"
    target = str(program.get("target") or "content")
    atoms = [str(value).strip() for value in program.get("atoms") or []]
    atom_text = "; ".join(
        f"operand {number}: {value}" for number, value in enumerate(atoms, start=1)
    )
    return (
        f"[memory_query_program / target={target} / operator={operator}]\n"
        f"Execution: {OPERATOR_SEMANTICS[operator]}.\n"
        f"{atom_text}"
    ).strip()


def needs_program_planner(question: str) -> bool:
    return bool(COMPLEX_QUERY_RE.search(str(question)))


DIFFERENCE_QUERY_RE = re.compile(
    r"\b(?:difference(?: in| between)?|how much (?:more|less)|"
    r"how many (?:days|weeks|months|years) (?:passed|before|after|ago)|"
    r"(?:days|weeks|months|years) older|age gap)\b",
    re.I,
)
SUM_QUERY_RE = re.compile(
    r"\b(?:in total|total number|combined|altogether|sum of|across all|both of my)\b",
    re.I,
)
CARDINALITY_QUERY_RE = re.compile(r"\b(?:how many|number of)\b", re.I)


def numeric_operator(question: str) -> str | None:
    value = str(question)
    if DIFFERENCE_QUERY_RE.search(value):
        return "difference"
    if SUM_QUERY_RE.search(value):
        return "sum"
    if CARDINALITY_QUERY_RE.search(value):
        return "cardinality"
    return None


def fallback_program(question: str, *, planner: str = "direct") -> MemoryProgram:
    value = re.sub(r"\s+", " ", str(question)).strip()
    target = answer_field(value)
    lower = value.lower()
    arithmetic = numeric_operator(value)
    if arithmetic is not None:
        operator = arithmetic
    elif re.search(r"\b(?:before|after|earlier|later|latest|first|last)\b", lower):
        operator = "order"
    elif re.search(r"\b(?:both|in common)\b", lower):
        operator = "intersection"
    elif re.search(r"\bor\b", lower):
        operator = "compare"
    elif re.search(
        r"\b(?:what|which) (?:activities|books|events|items|types|ways|changes|"
        r"symbols|instruments|artists|bands|cities)\b|\bin what ways\b",
        lower,
    ):
        operator = "union"
    else:
        operator = "lookup"
    return MemoryProgram(
        target=target,
        operator=operator,
        atoms=(value,),
        planner=planner,
    )


def program_prompt(question: str) -> str:
    return f"Question: {str(question).strip()}\nProgram:"


def _clean_atom(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" \t\n\r-;,.\"")
    return text[:320]


def parse_program(text: str, question: str) -> MemoryProgram:
    match = JSON_OBJECT_RE.search(str(text))
    if match is None:
        return fallback_program(question, planner="fallback")
    try:
        value = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return fallback_program(question, planner="fallback")
    # The answer type is deterministic from deployable query text.  Keeping it
    # outside the neural planner prevents schema drift such as "person|content".
    target = answer_field(question)
    operator = str(value.get("operator") or "lookup").lower().strip()
    if operator not in PROGRAM_OPERATORS:
        operator = "lookup"
    raw_atoms = value.get("atoms")
    if not isinstance(raw_atoms, list):
        raw_atoms = []
    atoms = tuple(
        dict.fromkeys(
            atom for atom in (_clean_atom(item) for item in raw_atoms) if len(atom) >= 3
        )
    )[:3]
    if not atoms:
        atoms = (re.sub(r"\s+", " ", str(question)).strip(),)
    deterministic_operator = fallback_program(question).operator
    if deterministic_operator != "lookup":
        operator = deterministic_operator
    elif operator == "lookup" and len(atoms) > 1:
        operator = "join"
    return MemoryProgram(
        target=target,
        operator=operator,
        atoms=atoms,
        planner="qwen",
        raw=str(text),
    )
