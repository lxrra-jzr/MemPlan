from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from .run_typed_operand_binding import (
    METHOD,
    REVISION,
    equivalent_answer,
    normalize_text,
    promotable_binding,
    read_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize a frozen operand execution policy from scored rows"
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--scored", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", choices=("LoCoMo", "LongMemEvalS"), required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    output_path = args.output_root / "qa" / args.domain / f"{METHOD}.jsonl"
    manifest_path = args.output_root / "typed_operand_policy_manifest.json"
    if (output_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {args.output_root}")
    baseline_rows = read_jsonl(args.baseline)
    scored_by_id = {str(row["instance_id"]): row for row in read_jsonl(args.scored)}
    binding_by_id = {str(row["instance_id"]): row for row in read_jsonl(args.bindings)}
    if set(scored_by_id) != {str(row["instance_id"]) for row in baseline_rows}:
        raise ValueError("Baseline and scored rows do not have identical question identities")

    completed: list[dict[str, Any]] = []
    promoted = 0
    for baseline in baseline_rows:
        instance_id = str(baseline["instance_id"])
        binding = binding_by_id.get(instance_id)
        use_binding = binding is not None and promotable_binding(binding, baseline)
        result = str(binding.get("executed_result") or "") if binding else ""
        changed = bool(
            use_binding
            and result
            and not equivalent_answer(result, str(baseline.get("answer") or ""))
        )
        source = scored_by_id[instance_id] if changed else baseline
        row = dict(source)
        if binding is not None:
            bound_program = dict(binding.get("memory_program") or row.get("memory_program") or {})
            original_program = dict(baseline.get("memory_program") or {})
            if bound_program != original_program:
                row["memory_program_before_operand_binding"] = original_program
            row["memory_program"] = bound_program
        if use_binding:
            promoted += 1
        row["method"] = METHOD
        row["operand_binding_revision"] = REVISION
        row["operand_binding_eligible"] = binding is not None
        row["operand_binding_valid"] = bool(use_binding)
        row["operand_binding_changed_answer"] = changed
        if changed:
            row["baseline_answer"] = baseline.get("answer")
            row["baseline_local_judge_correct"] = baseline.get("local_judge_correct")
        else:
            row.pop("baseline_answer", None)
            row.pop("baseline_local_judge_correct", None)
        completed.append(row)

    write_jsonl(output_path, completed)
    pairs = Counter()
    for row in completed:
        before = row.get("baseline_local_judge_correct")
        if before is None:
            continue
        after = row.get("local_judge_correct")
        pairs[f"before_{int(before)}_after_{int(after)}"] += 1
    baseline_accuracy = mean(float(row["local_judge_correct"]) for row in baseline_rows)
    method_accuracy = mean(float(row["local_judge_correct"]) for row in completed)
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Typed Operand Binding",
        "revision": REVISION,
        "dataset": args.domain,
        "questions": len(completed),
        "binding_records": len(binding_by_id),
        "promoted_bindings": promoted,
        "changed_answers": sum(row["operand_binding_changed_answer"] for row in completed),
        "source_date_metadata_executed": 0,
        "new_model_calls": 0,
        "external_api_calls": 0,
        "aggregate": {
            "baseline_local_judge_accuracy": baseline_accuracy,
            "local_judge_accuracy": method_accuracy,
            "effect": method_accuracy - baseline_accuracy,
            "paired_changed_outcomes": dict(pairs),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
