from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .run_typed_operand_binding import promotable_binding, read_jsonl


METHOD = "memory_query_compiler"
REVISION = "mqc_operand_evidence_v1"
EXECUTION_PREFIX = "[typed_operand_execution"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serialize validated typed operand results for the common answer reader"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", choices=("LoCoMo", "LongMemEvalS"), required=True)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def bound_passages(passages: list[str], maximum_words: int) -> list[str]:
    output: list[str] = []
    used = 0
    for passage in passages:
        remaining = maximum_words - used
        if remaining <= 0:
            break
        value = " ".join(str(passage).split()[:remaining])
        if value:
            output.append(value)
            used += len(value.split())
    return output


def execution_passage(binding_record: dict[str, Any]) -> str:
    binding = dict(binding_record.get("binding") or {})
    program = dict(binding_record.get("memory_program") or {})
    supports = [
        f"E{int(value['evidence_id'])}: {str(value['quote']).strip()}"
        for value in binding.get("supports") or []
        if isinstance(value, dict) and value.get("evidence_id") is not None
    ]
    return (
        f"[typed_operand_execution / target={program.get('target')} / "
        f"operator={program.get('operator')}]\n"
        f"Validated result: {binding_record.get('executed_result')}\n"
        f"Bound support: {' | '.join(supports)}"
    )


def main() -> int:
    args = parse_args()
    output_path = args.output_root / "retrieval" / args.domain / f"{METHOD}.jsonl"
    manifest_path = args.output_root / "typed_operand_evidence_manifest.json"
    if (output_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {args.output_root}")
    rows = read_jsonl(args.input)
    binding_by_id = {str(row["instance_id"]): row for row in read_jsonl(args.bindings)}
    completed: list[dict[str, Any]] = []
    serialized = 0
    for source in rows:
        row = dict(source)
        binding = binding_by_id.get(str(row["instance_id"]))
        if binding is not None:
            bound_program = dict(binding.get("memory_program") or row.get("memory_program") or {})
            original_program = dict(row.get("memory_program") or {})
            if bound_program != original_program:
                row["memory_program_before_operand_binding"] = original_program
            row["memory_program"] = bound_program
        if binding is not None and promotable_binding(binding, source):
            passages = [execution_passage(binding)] + list(row.get("retrieved_passages") or [])
            row["retrieved_passages"] = bound_passages(passages, args.max_evidence_words)
            row["evidence_words"] = sum(
                len(value.split()) for value in row["retrieved_passages"]
            )
            row["operand_binding_serialized"] = True
            serialized += 1
        else:
            row["operand_binding_serialized"] = False
        row["method"] = METHOD
        row["operand_evidence_revision"] = REVISION
        completed.append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Typed Operand Evidence",
        "revision": REVISION,
        "dataset": args.domain,
        "questions": len(completed),
        "serialized_bindings": serialized,
        "maximum_evidence_words": args.max_evidence_words,
        "construction_inputs": ["question", "memory_program", "retrieved_passages", "validated_binding"],
        "reference_answer_access_for_construction": False,
        "external_api_calls": 0,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
