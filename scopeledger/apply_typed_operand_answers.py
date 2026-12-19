from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .local_llm import LocalGenerator
from .metrics import PROGRAMMATIC_METRIC_REVISION, programmatic_metrics
from .run_qa import JUDGE_SYSTEM, generate_with_cache, judge_prompt, parse_judge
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
        description="Apply frozen typed operand results to another answer reader"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bindings", type=Path, required=True)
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


def main() -> int:
    args = parse_args()
    output_path = args.output_root / "qa" / args.domain / f"{METHOD}.jsonl"
    manifest_path = args.output_root / "typed_operand_application_manifest.json"
    if (output_path.exists() or manifest_path.exists()) and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {args.output_root}")
    rows = read_jsonl(args.input)
    binding_rows = read_jsonl(args.bindings)
    binding_by_id = {str(row["instance_id"]): row for row in binding_rows}
    source_by_id = {str(row["instance_id"]): row for row in rows}
    valid_results = {
        instance_id: str(row["executed_result"])
        for instance_id, row in binding_by_id.items()
        if promotable_binding(row, source_by_id.get(instance_id))
        and str(row.get("executed_result") or "").strip()
    }
    config = load_config(args.config)
    answer_config = config["answer"]
    judge_config = config.get("judge") or answer_config
    evaluation_config = config["evaluation"]
    seed = int(config["experiment"]["seed"])
    completed: list[dict[str, Any]] = []
    changed_positions: list[int] = []
    for source in rows:
        row = dict(source)
        instance_id = str(row["instance_id"])
        binding = binding_by_id.get(instance_id)
        if binding is not None:
            bound_program = dict(binding.get("memory_program") or row.get("memory_program") or {})
            original_program = dict(row.get("memory_program") or {})
            if bound_program != original_program:
                row["memory_program_before_operand_binding"] = original_program
            row["memory_program"] = bound_program
        baseline_answer = str(row.get("answer") or "")
        result = valid_results.get(instance_id)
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
        row["operand_binding_eligible"] = bool(row.get("operand_binding_eligible")) or binding is not None
        row["operand_binding_valid"] = bool(row.get("operand_binding_valid")) or result is not None
        row["operand_binding_changed_answer"] = bool(
            row.get("operand_binding_changed_answer")
        ) or changed
        row["stage_calls"] = dict(row.get("stage_calls") or {})
        row["stage_calls"]["typed_operand_binder"] = max(
            int(row["stage_calls"].get("typed_operand_binder") or 0),
            int(binding is not None),
        )
        completed.append(row)

    started = time.perf_counter()
    peak_vram_mb = 0.0
    judge_cache = None
    judge_unparsed = 0
    if changed_positions:
        judge = LocalGenerator(
            str(judge_config["model"]),
            revision=str(judge_config["revision"]),
            seed=seed,
            dtype=str(judge_config.get("dtype", answer_config["dtype"])),
        )
        unique_prompts: list[str] = []
        prompt_to_position: dict[str, int] = {}
        positions: list[int] = []
        for row_position in changed_positions:
            prompt = judge_prompt(completed[row_position])
            if prompt not in prompt_to_position:
                prompt_to_position[prompt] = len(unique_prompts)
                unique_prompts.append(prompt)
            positions.append(prompt_to_position[prompt])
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
        peak_vram_mb = judge.peak_vram_mb
        for row_position, judgment_position in zip(changed_positions, positions):
            judgment = judgments[judgment_position]
            parsed = parse_judge(judgment.text)
            completed[row_position]["local_judge_output"] = judgment.text
            completed[row_position]["local_judge_correct"] = parsed
            completed[row_position]["stage_latency_ms"] = dict(
                completed[row_position].get("stage_latency_ms") or {}
            )
            completed[row_position]["stage_latency_ms"]["local_judge"] = judgment.latency_ms
            judge_unparsed += int(parsed is None)
        judge.release_model()

    write_jsonl(output_path, completed)
    paired = Counter()
    for row in completed:
        if not row["operand_binding_changed_answer"]:
            continue
        before = row.get("baseline_local_judge_correct")
        after = row.get("local_judge_correct")
        if before is not None and after is not None:
            paired[f"before_{int(before)}_after_{int(after)}"] += 1
    baseline_values = [
        float(row.get("baseline_local_judge_correct", row.get("local_judge_correct")))
        for row in completed
        if row.get("baseline_local_judge_correct", row.get("local_judge_correct")) is not None
    ]
    new_values = [
        float(row["local_judge_correct"])
        for row in completed
        if row.get("local_judge_correct") is not None
    ]
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Typed Operand Binding",
        "revision": REVISION,
        "dataset": args.domain,
        "questions": len(completed),
        "binding_records": len(binding_rows),
        "valid_bindings": len(valid_results),
        "changed_answers": len(changed_positions),
        "binding_reused_without_model_call": True,
        "external_api_calls": 0,
        "fallback_reader_model": rows[0].get("answer_model") if rows else None,
        "judge_model": judge_config["model"],
        "judge_revision": judge_config["revision"],
        "judge_unparsed": judge_unparsed,
        "aggregate": {
            "baseline_local_judge_accuracy": mean(baseline_values) if baseline_values else None,
            "local_judge_accuracy": mean(new_values) if new_values else None,
            "paired_changed_outcomes": dict(paired),
        },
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
