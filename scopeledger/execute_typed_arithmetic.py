from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from .run_locomo_tmc import build_messages
from .run_longmemeval_tmc import build_turn_messages
from .text import token_recall_in_union


DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
UNIT_RE = re.compile(
    r"\b(?:how many|number of)\s+(days?|weeks?|months?|years?)\b", re.I
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute temporal DIFFERENCE programs deterministically"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--program-evidence", type=Path, required=True)
    parser.add_argument("--executed", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", default="LongMemEvalS")
    parser.add_argument(
        "--include-abstention",
        action="store_true",
        help="Include LongMemEval S abstention questions in dataset context.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_map(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return {
            str(row["instance_id"]): row
            for row in (json.loads(line) for line in handle if line.strip())
        }


def dataset_context(
    data: Path, domain: str, *, include_abstention: bool = False
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    records = json.loads(data.read_text(encoding="utf-8"))
    output: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    if domain == "LongMemEvalS":
        for instance in records:
            if (
                str(instance["question_id"]).endswith("_abs")
                and not include_abstention
            ):
                continue
            instance_id = f"LongMemEvalS/{instance['question_id']}"
            messages, _support, _turns = build_turn_messages(instance)
            output[instance_id] = (instance, messages)
        return output

    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record.get("sample_id") or conversation_number)
        messages = build_messages(record["conversation"])
        question_number = 0
        for qa in record["qa"]:
            if int(qa["category"]) == 5:
                continue
            question_number += 1
            output[f"LoCoMo/{conversation_id}/{question_number}"] = (qa, messages)
    return output


def iso_day(value: str) -> date:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()


def exact_atom_date(atom: str) -> date | None:
    match = re.fullmatch(r"\s*(?:date\s*:\s*)?(\d{4}-\d{2}-\d{2})\s*", atom, re.I)
    return date.fromisoformat(match.group(1)) if match else None


def event_date(trace: dict[str, Any], message: dict[str, Any]) -> date:
    resolved = list(trace.get("resolved_times") or [])
    if resolved:
        # The exact source span is the ranked event evidence; an explicitly
        # normalized relative mention (today/yesterday/last ...) is therefore
        # a more precise event date than the enclosing session timestamp.
        return date.fromisoformat(str(resolved[0]["date"])[:10])
    return iso_day(str(message["timestamp"]))


def choose_trace(
    traces: list[dict[str, Any]], atom_number: int, messages: list[dict[str, Any]]
) -> dict[str, Any] | None:
    candidates = [
        value
        for value in traces
        if str(value.get("executed_atom")) == str(atom_number)
    ]
    user = [
        value
        for value in candidates
        if str(messages[int(value["source_index"])].get("role")).lower() == "user"
    ]
    return (user or candidates or [None])[0]


def temporal_difference(
    *,
    question: str,
    program: dict[str, Any],
    traces: list[dict[str, Any]],
    messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    unit_match = UNIT_RE.search(question)
    question_date_match = DATE_RE.search(question)
    atoms = [str(value) for value in program.get("atoms") or []]
    if not unit_match or not atoms:
        return None
    if re.search(r"\bolder\b", question, re.I):
        return None
    unit = unit_match.group(1).lower().rstrip("s")
    if unit not in {"day", "week", "month", "year"}:
        return None
    endpoints: list[date] = []
    supports: list[str] = []
    ago_mode = bool(re.search(r"\bago\b", question, re.I))
    endpoint_atoms = atoms[:1] if ago_mode else atoms
    for number, atom in enumerate(endpoint_atoms, start=1):
        explicit = exact_atom_date(atom)
        if explicit is not None:
            endpoints.append(explicit)
            supports.append(f"literal:{explicit.isoformat()}")
            continue
        trace = choose_trace(traces, number, messages)
        if trace is None:
            return None
        message = messages[int(trace["source_index"])]
        endpoints.append(event_date(trace, message))
        supports.append(str(message["msg_node"]))
    if len(endpoints) == 1:
        if question_date_match is None:
            return None
        endpoints.append(date.fromisoformat(question_date_match.group(1)))
        supports.append(f"question_date:{endpoints[-1].isoformat()}")
    if len(endpoints) != 2:
        return None
    first, second = endpoints
    days = abs((second - first).days)
    if days == 0:
        return None
    if unit == "day":
        value = days
    elif unit == "week":
        value = round(days / 7)
    elif unit == "month":
        value = abs((second.year - first.year) * 12 + second.month - first.month)
    else:
        value = abs(second.year - first.year)
    label = unit if value == 1 else f"{unit}s"
    return {
        "value": value,
        "unit": label,
        "endpoints": [item.isoformat() for item in endpoints],
        "supports": supports,
        "text": (
            "[memory_program_execution / operator=difference / "
            "engine=typed_arithmetic]\n"
            f"PROGRAM RESULT: {value} {label}\n"
            f"SUPPORT: {', '.join(supports)}"
        ),
    }


def bound_passages(passages: list[str], maximum_words: int = 900) -> list[str]:
    output: list[str] = []
    used = 0
    for passage in passages:
        remaining = maximum_words - used
        if remaining <= 0:
            break
        bounded = " ".join(str(passage).split()[:remaining])
        if not bounded:
            break
        output.append(bounded)
        used += len(bounded.split())
    return output


def main() -> int:
    args = parse_args()
    programs = read_map(args.programs)
    evidence = read_map(args.program_evidence)
    rows = read_map(args.executed)
    context = dataset_context(
        args.data, args.domain, include_abstention=args.include_abstention
    )

    output: list[dict[str, Any]] = []
    deterministic = 0
    fallbacks = 0
    for instance_id, source in rows.items():
        row = dict(source)
        program_row = programs[instance_id]
        program = program_row.get("program") or program_row["memory_program"]
        if str(program.get("operator")) == "difference":
            instance, messages = context[instance_id]
            traces = [
                value
                for value in evidence[instance_id].get("path_compilation") or []
                if value.get("program_augmentation")
            ]
            result = temporal_difference(
                question=str(row["question"]),
                program=program,
                traces=traces,
                messages=messages,
            )
            if result is None:
                fallbacks += 1
            else:
                passages = list(row["retrieved_passages"])
                position = next(
                    (
                        index
                        for index, value in enumerate(passages)
                        if str(value).startswith("[memory_program_execution")
                    ),
                    None,
                )
                if position is None:
                    raise ValueError(f"Missing execution passage for {instance_id}")
                passages[position] = result["text"]
                passages = bound_passages(passages)
                row["retrieved_passages"] = passages
                row["evidence_words"] = sum(
                    len(str(value).split()) for value in passages
                )
                row["program_execution_result"] = result["text"].split("\n", 1)[1]
                row["arithmetic_execution"] = result
                row["compiler_operator_route"] = "execute_difference_typed"
                row["gold_union_token_recall"] = token_recall_in_union(
                    str(instance["answer"]), passages
                )
                row["stage_calls"] = dict(row.get("stage_calls") or {})
                row["stage_calls"]["typed_arithmetic_executor"] = 1
                deterministic += 1
        output.append(row)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "tmc_program_executed.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Typed Arithmetic Executor",
        "questions": len(output),
        "deterministic_difference_executions": deterministic,
        "difference_fallbacks": fallbacks,
        "external_api_calls": 0,
        "reference_answer_access_for_execution": False,
    }
    (args.output_root / "typed_arithmetic_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
