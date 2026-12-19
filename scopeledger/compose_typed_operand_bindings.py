from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .run_typed_operand_binding import read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose primary, source recovery, and disjoint operand bindings"
    )
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--recovery", type=Path)
    parser.add_argument("--append-bindings", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--domain",
        choices=("LoCoMo", "LongMemEvalS", "LongMTBenchPlus"),
        required=True,
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def assert_no_answer_access(rows: list[dict[str, Any]], path: Path) -> None:
    leaking = [
        str(row.get("instance_id") or "")
        for row in rows
        if row.get("reference_answer_access") is not False
        or row.get("baseline_answer_access") is not False
    ]
    if leaking:
        raise ValueError(
            f"Binding artifact records answer access in {path}: {leaking[:3]}"
        )


def main() -> int:
    args = parse_args()
    output_path = (
        args.output_root
        / "bindings"
        / args.domain
        / "typed_operand_bindings.jsonl"
    )
    manifest_path = args.output_root / "typed_operand_composition_manifest.json"
    if (output_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {args.output_root}")

    primary = read_jsonl(args.primary)
    recovery = read_jsonl(args.recovery) if args.recovery is not None else []
    assert_no_answer_access(primary, args.primary)
    if args.recovery is not None:
        assert_no_answer_access(recovery, args.recovery)
    recovery_by_id = {str(row["instance_id"]): row for row in recovery}

    composed: list[dict[str, Any]] = []
    selected_recoveries: list[str] = []
    recovery_validation = Counter()
    for primary_row in primary:
        instance_id = str(primary_row["instance_id"])
        recovery_row = recovery_by_id.get(instance_id)
        use_recovery = bool(
            str(primary_row.get("binding_validation") or "")
            == "control_passage_not_evidence"
            and recovery_row is not None
            and recovery_row.get("binding_valid")
            and str(recovery_row.get("executed_result") or "").strip()
        )
        if use_recovery:
            selected = dict(recovery_row)
            selected["operand_recovery_applied"] = True
            selected["primary_binding_validation"] = primary_row.get(
                "binding_validation"
            )
            selected_recoveries.append(instance_id)
        else:
            selected = dict(primary_row)
            selected["operand_recovery_applied"] = False
        composed.append(selected)
        if recovery_row is not None:
            recovery_validation[str(recovery_row.get("binding_validation") or "")] += 1

    positions = {str(row["instance_id"]): index for index, row in enumerate(composed)}
    appended_counts: dict[str, int] = {}
    for append_path in args.append_bindings:
        appended = read_jsonl(append_path)
        assert_no_answer_access(appended, append_path)
        accepted = 0
        for row in appended:
            instance_id = str(row["instance_id"])
            if instance_id in positions:
                current = composed[positions[instance_id]]
                if not current.get("binding_valid") and row.get("binding_valid"):
                    composed[positions[instance_id]] = dict(row)
                    accepted += 1
                continue
            positions[instance_id] = len(composed)
            composed.append(dict(row))
            accepted += 1
        appended_counts[str(append_path)] = accepted

    write_jsonl(output_path, composed)
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Typed Operand Table and Operand Recovery",
        "domain": args.domain,
        "primary_bindings": len(primary),
        "recovery_attempts": len(recovery),
        "selected_recoveries": len(selected_recoveries),
        "selected_recovery_ids": selected_recoveries,
        "recovery_validation": dict(recovery_validation),
        "append_bindings": appended_counts,
        "composed_bindings": len(composed),
        "valid_bindings": sum(bool(row.get("binding_valid")) for row in composed),
        "reference_answer_access": False,
        "baseline_answer_access": False,
        "external_api_calls": 0,
        "output": str(output_path),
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
