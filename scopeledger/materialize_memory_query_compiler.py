from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .memory_program import EXECUTED_OPERATORS, EXECUTED_TARGETS, execute_program
from .run_locomo_tmc import summarize
from .run_longmemeval_tmc import aggregate as aggregate_longmemeval
from .longmtbench import DOMAIN as LONGMT_DOMAIN
from .longmtbench import summarize as summarize_longmt


METHOD = "memory_query_compiler"
METHOD_REVISION = "mqc_program_budget_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Materialize the frozen semantic routes of Memory Query Compiler"
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--executed", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", default="LoCoMo")
    parser.add_argument("--revision", default=METHOD_REVISION)
    parser.add_argument("--physical-scan", default=None)
    parser.add_argument("--candidate-backend", default=None)
    parser.add_argument(
        "--frontend", choices=("structural", "anchored"), default=None
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def frozen_execution(program_row: dict[str, Any], program: dict[str, Any]) -> bool:
    marker = program_row.get("memory_query_frozen_execute")
    if marker is not None:
        return bool(marker)
    route = str(program_row.get("compiler_operator_route") or "")
    if program_row.get("memory_query_compiler_revision") and route:
        return route.startswith("execute_")
    return execute_program(program)


def main() -> int:
    args = parse_args()
    base_rows = read_rows(args.base)
    executed_by_id = {
        str(row["instance_id"]): row for row in read_rows(args.executed)
    }
    program_by_id = {
        str(row["instance_id"]): row for row in read_rows(args.programs)
    }
    completed: list[dict[str, Any]] = []
    routes: Counter[str] = Counter()
    for base in base_rows:
        instance_id = str(base["instance_id"])
        program_row = program_by_id[instance_id]
        program = program_row.get("program") or program_row["memory_program"]
        planned = int(
            program_row.get("stage_calls", {}).get("generative_memory") or 0
        )
        should_execute = bool(planned and frozen_execution(program_row, program))
        if should_execute:
            row = dict(executed_by_id[instance_id])
            route = f"execute_{program['operator']}"
        else:
            row = dict(base)
            route = (
                f"compile_{program['operator']}"
                if planned
                else "compile_direct"
            )
            row["memory_program"] = program
            row["program_input_tokens"] = int(
                program_row.get("program_input_tokens") or 0
            )
            row["program_output_tokens"] = int(
                program_row.get("program_output_tokens") or 0
            )
            row["stage_latency_ms"] = dict(row.get("stage_latency_ms") or {})
            planner_latency = float(
                program_row.get("stage_latency_ms", {}).get("program_compiler")
                or 0.0
            )
            row["stage_latency_ms"]["program_compiler"] = planner_latency
            row["stage_latency_ms"]["retrieval"] = float(
                row["stage_latency_ms"].get("retrieval") or 0.0
            ) + planner_latency
            row["stage_calls"] = dict(row.get("stage_calls") or {})
            row["stage_calls"]["memory_program_compiler"] = 1
            row["stage_calls"]["memory_program_executor"] = 0
            row["stage_calls"]["generative_memory"] = planned
        row["method"] = METHOD
        row["compiler_operator_route"] = route
        row["memory_query_compiler_revision"] = args.revision
        if args.physical_scan:
            row["memory_query_physical_scan"] = args.physical_scan
        if args.candidate_backend:
            row["memory_query_candidate_backend"] = args.candidate_backend
        if args.frontend:
            row["memory_query_frontend"] = args.frontend
        completed.append(row)
        routes[route] += 1

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler",
        "revision": args.revision,
        "physical_scan": args.physical_scan,
        "candidate_backend": args.candidate_backend,
        "frontend": args.frontend,
        "questions": len(completed),
        "external_api_calls": 0,
        "executed_operators": sorted(EXECUTED_OPERATORS),
        "executed_targets": sorted(EXECUTED_TARGETS),
        "route_counts": dict(sorted(routes.items())),
        "planner_calls": sum(
            int(row["stage_calls"].get("memory_program_compiler") or 0)
            and int(row["stage_calls"].get("generative_memory") or 0) >= 1
            for row in completed
        ),
        "executor_calls": sum(
            int(row["stage_calls"].get("memory_program_executor") or 0)
            for row in completed
        ),
        "aggregate": {
            METHOD: (
                summarize(completed)
                if args.domain == "LoCoMo"
                else (
                    summarize_longmt(completed)
                    if args.domain == LONGMT_DOMAIN
                    else aggregate_longmemeval(completed)
                )
            )
        },
    }
    (args.output_root / "memory_query_compiler_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
