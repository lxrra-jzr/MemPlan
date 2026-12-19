from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from .longmtbench import DOMAIN, summarize
from .text import token_recall_in_union


METHOD = "memory_query_compiler"
REVISION = "mqc_typed_lowering_v3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lower MQC logical operators to type compatible LongMTBench+ evidence plans"
    )
    parser.add_argument("--program-rows", type=Path, required=True)
    parser.add_argument("--raw-scan", type=Path, required=True)
    parser.add_argument("--lookup-scan", type=Path, required=True)
    parser.add_argument("--thread-scan", type=Path, required=True)
    parser.add_argument("--operand-scan", type=Path, required=True)
    parser.add_argument("--structured-scan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument(
        "--answer-contract",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--contract-forms",
        nargs="*",
        choices=("calculation", "comparison", "list", "sequence", "explanation"),
        default=None,
        help="Apply contracts only to the listed objective answer forms.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["instance_id"]): row for row in rows}


def answer_form(question: str) -> str:
    value = str(question)
    if re.search(
        r"\b(?:calculate|computed?|in total|altogether|sum|total (?:cost|revenue|number)|how much|how many)\b",
        value,
        re.I,
    ):
        return "calculation"
    if re.search(
        r"\b(?:compare|contrast|difference|differ|similar|common|both|versus|vs\.?|relationship)\b",
        value,
        re.I,
    ):
        return "comparison"
    if re.search(
        r"\b(?:list|enumerate|which|what are|key (?:points|elements|features)|all (?:the|of))\b",
        value,
        re.I,
    ):
        return "list"
    if re.search(
        r"\b(?:outline|steps?|process|first|next|then|order|sequence|timeline)\b",
        value,
        re.I,
    ):
        return "sequence"
    if re.search(
        r"\b(?:why|explain|how does|how do|how did|significance|rationale)\b",
        value,
        re.I,
    ):
        return "explanation"
    return "direct"


CONTRACTS = {
    "calculation": "Return every requested field. Include the supported operands, operation, unit, and result.",
    "comparison": "State both requested operands and their supported relation or difference.",
    "list": "Return every requested item that is supported by the evidence.",
    "sequence": "Return the requested steps or events in order and include their stated effects.",
    "explanation": "State the supported result and the causal or functional relation asked in the question.",
    "direct": "Return the complete requested value or statement.",
}


def contract_passage(program: dict[str, Any], form: str) -> str:
    operator = str(program.get("operator") or "lookup")
    target = str(program.get("target") or "content")
    atoms = [str(value).strip() for value in program.get("atoms") or [] if str(value).strip()]
    operand_text = "; ".join(atoms)
    header = f"[answer_contract / form={form} / target={target} / operation={operator}]"
    operand_line = f"Required operands: {operand_text}." if operand_text else ""
    return "\n".join(value for value in (header, CONTRACTS[form], operand_line) if value)


def physical_plan(logical_route: str, form: str) -> str:
    if logical_route == "compile_direct" and form == "direct":
        return "thread_scan"
    if logical_route == "compile_direct" and form == "comparison":
        return "structured_scan"
    if logical_route in {"compile_lookup", "execute_lookup"}:
        return "lookup_scan"
    if logical_route in {
        "compile_direct",
        "compile_join",
        "compile_compare",
        "execute_difference",
        "execute_intersection",
    }:
        return "raw_scan"
    if logical_route == "execute_sum":
        return "operand_scan"
    return "structured_scan"


def main() -> int:
    args = parse_args()
    program_rows = read_rows(args.program_rows)
    sources = {
        "raw_scan": read_rows(args.raw_scan),
        "lookup_scan": read_rows(args.lookup_scan),
        "thread_scan": read_rows(args.thread_scan),
        "operand_scan": read_rows(args.operand_scan),
        "structured_scan": read_rows(args.structured_scan),
    }
    expected = set(program_rows)
    for name, rows in sources.items():
        missing = expected - set(rows)
        if missing:
            raise ValueError(f"{name} is missing {len(missing)} program rows")

    completed: list[dict[str, Any]] = []
    plan_counts: Counter[str] = Counter()
    contract_counts: Counter[str] = Counter()
    selected_contract_forms = (
        {"calculation", "comparison", "list", "sequence", "explanation"}
        if args.answer_contract
        else set(args.contract_forms or [])
    )
    for instance_id, program_row in program_rows.items():
        logical_route = str(program_row.get("compiler_operator_route") or "compile_direct")
        program = dict(program_row.get("memory_program") or {})
        form = answer_form(str(program_row.get("question") or ""))
        plan = physical_plan(logical_route, form)
        source = sources[plan][instance_id]
        row = dict(source)
        source_words = int(source.get("evidence_words") or 0)
        if source_words > args.max_evidence_words:
            raise ValueError(
                f"{instance_id} exceeds the source evidence budget: {source_words}"
            )
        source_passages = list(source.get("retrieved_passages") or [])
        contract_enabled = form in selected_contract_forms
        if contract_enabled:
            source_passages = [contract_passage(program, form)] + source_passages
            contract_counts[form] += 1
        row["retrieved_passages"] = source_passages
        row["evidence_words"] = source_words
        metric_passages = source_passages[1:] if contract_enabled else source_passages
        row["gold_union_token_recall"] = token_recall_in_union(
            str(row["reference_answer"]), metric_passages
        )
        row["method"] = METHOD
        row["memory_program"] = program
        row["memory_query_logical_route"] = logical_route
        row["memory_query_physical_plan"] = plan
        row["memory_query_answer_form"] = form
        row["memory_query_answer_contract"] = contract_enabled
        if args.answer_contract:
            revision = f"{REVISION}_contract_all"
        elif selected_contract_forms:
            revision = f"{REVISION}_contract_{'_'.join(sorted(selected_contract_forms))}"
        else:
            revision = REVISION
        row["memory_query_compiler_revision"] = revision

        planner_generated = int(
            bool(program_row.get("stage_calls", {}).get("generative_memory"))
        )
        planner_latency = float(
            program_row.get("stage_latency_ms", {}).get("program_compiler") or 0.0
        )
        row["stage_calls"] = dict(row.get("stage_calls") or {})
        row["stage_calls"]["memory_program_compiler"] = 1
        selected_executor = bool(
            plan == "structured_scan"
            and int(source.get("stage_calls", {}).get("memory_program_executor") or 0)
        )
        row["stage_calls"]["memory_program_executor"] = int(selected_executor)
        row["stage_calls"]["generative_memory"] = (
            planner_generated + int(selected_executor)
        )
        row["stage_latency_ms"] = dict(row.get("stage_latency_ms") or {})
        if plan != "structured_scan":
            row["stage_latency_ms"]["program_compiler"] = planner_latency
            row["stage_latency_ms"]["retrieval"] = float(
                row["stage_latency_ms"].get("retrieval") or 0.0
            ) + planner_latency
        row["program_input_tokens"] = int(program_row.get("program_input_tokens") or 0)
        row["program_output_tokens"] = int(program_row.get("program_output_tokens") or 0)
        completed.append(row)
        plan_counts[plan] += 1

    output_path = args.output_root / "retrieval" / DOMAIN / f"{METHOD}.jsonl"
    manifest_path = args.output_root / "typed_lowering_manifest.json"
    if (output_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {args.output_root}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler",
        "revision": completed[0]["memory_query_compiler_revision"] if completed else REVISION,
        "dataset": "Long-MT-Bench+",
        "questions": len(completed),
        "maximum_evidence_words": args.max_evidence_words,
        "answer_contract": bool(selected_contract_forms),
        "answer_contract_forms": sorted(selected_contract_forms),
        "physical_plan_counts": dict(sorted(plan_counts.items())),
        "answer_contract_counts": dict(sorted(contract_counts.items())),
        "reference_answer_access_for_plan_selection": False,
        "external_api_calls": 0,
        "planner_generation_calls": sum(
            int(bool(row.get("stage_calls", {}).get("generative_memory")))
            for row in program_rows.values()
        ),
        "executor_generation_calls": sum(
            int(row.get("stage_calls", {}).get("memory_program_executor") or 0)
            for row in completed
        ),
        "total_generative_memory_calls": sum(
            int(row.get("stage_calls", {}).get("generative_memory") or 0)
            for row in completed
        ),
        "mean_evidence_words": mean(row["evidence_words"] for row in completed),
        "aggregate": {METHOD: summarize(completed)},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
