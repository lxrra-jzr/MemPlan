from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .local_llm import LocalGenerator
from .memory_program import (
    PROGRAM_SYSTEM,
    fallback_program,
    needs_program_planner,
    parse_program,
    program_prompt,
)
from .run_qa import generate_with_cache
from .run_longmemeval_retrieval import iso_date
from .longmtbench import DOMAIN as LONGMT_DOMAIN
from .longmtbench import question_rows as longmt_question_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile LoCoMo questions into typed memory query programs"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--domain",
        choices=("LoCoMo", "LongMemEvalS", LONGMT_DOMAIN),
        default="LoCoMo",
    )
    parser.add_argument("--max-input-tokens", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--include-abstention",
        action="store_true",
        help="Include LongMemEval S abstention questions in the program set.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def questions(
    records: list[dict[str, Any]],
    domain: str = "LoCoMo",
    *,
    include_abstention: bool = False,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if domain == LONGMT_DOMAIN:
        for record in records:
            output.extend(longmt_question_rows(record))
        return output
    if domain == "LongMemEvalS":
        for instance in records:
            if (
                str(instance["question_id"]).endswith("_abs")
                and not include_abstention
            ):
                continue
            question_id = str(instance["question_id"])
            question_date = iso_date(str(instance["question_date"]))[:10]
            output.append(
                {
                    "instance_id": f"LongMemEvalS/{question_id}",
                    "question_id": question_id,
                    "qtype": str(instance["question_type"]),
                    "question": (
                        f"As of {question_date}, {str(instance['question']).strip()}"
                    ),
                }
            )
        return output
    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record.get("sample_id") or conversation_number)
        number = 0
        for qa in record["qa"]:
            if int(qa["category"]) == 5:
                continue
            number += 1
            output.append(
                {
                    "instance_id": f"LoCoMo/{conversation_id}/{number}",
                    "question_id": f"{conversation_id}/{number}",
                    "conversation_id": conversation_id,
                    "question_number": number,
                    "category": int(qa["category"]),
                    "question": str(qa["question"]),
                }
            )
    return output


def main() -> int:
    args = parse_args()
    output_path = args.output_root / "memory_programs.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    config = load_config(args.config)
    answer = config["answer"]
    seed = int(config["experiment"]["seed"])
    rows = questions(
        json.loads(args.data.read_text(encoding="utf-8")),
        domain=args.domain,
        include_abstention=args.include_abstention,
    )
    if args.limit is not None:
        rows = rows[: args.limit]
    planned_rows = [row for row in rows if needs_program_planner(row["question"])]
    prompts = [program_prompt(row["question"]) for row in planned_rows]
    started = time.perf_counter()
    generator = LocalGenerator(
        str(answer["model"]),
        revision=str(answer["revision"]),
        seed=seed,
        dtype=str(answer["dtype"]),
    )
    generated, cache_stats = generate_with_cache(
        generator,
        phase="memory_program",
        system_prompt=PROGRAM_SYSTEM,
        user_prompts=prompts,
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        assistant_prefix=None,
        cache_path=args.output_root / "cache" / "memory_program_generations.jsonl",
        cache_enabled=True,
    )
    generated_by_id = {
        row["instance_id"]: generation
        for row, generation in zip(planned_rows, generated)
    }
    completed: list[dict[str, Any]] = []
    for row in rows:
        generation = generated_by_id.get(row["instance_id"])
        if generation is None:
            program = fallback_program(row["question"])
            input_tokens = 0
            output_tokens = 0
            latency_ms = 0.0
        else:
            program = parse_program(generation.text, row["question"])
            input_tokens = generation.input_tokens
            output_tokens = generation.output_tokens
            latency_ms = generation.latency_ms
        completed.append(
            {
                **row,
                "program": program.as_dict(),
                "stage_latency_ms": {"program_compiler": latency_ms},
                "stage_calls": {
                    "generative_memory": int(generation is not None),
                    "memory_program_compiler": 1,
                },
                "program_input_tokens": input_tokens,
                "program_output_tokens": output_tokens,
            }
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    generated_rows = [
        row for row in completed if row["stage_calls"]["generative_memory"]
    ]
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler",
        "dataset": {
            "LoCoMo": "LoCoMo-10",
            "LongMemEvalS": "LongMemEval-S-cleaned",
            LONGMT_DOMAIN: "Long-MT-Bench+",
        }[args.domain],
        "questions": len(completed),
        "generative_plans": len(generated_rows),
        "direct_plans": len(completed) - len(generated_rows),
        "parsed_qwen_plans": sum(
            row["program"]["planner"] == "qwen" for row in completed
        ),
        "fallback_plans": sum(
            row["program"]["planner"] == "fallback" for row in completed
        ),
        "external_api_calls": 0,
        "model": answer["model"],
        "revision": answer["revision"],
        "mean_generated_input_tokens": (
            mean(row["program_input_tokens"] for row in generated_rows)
            if generated_rows
            else 0.0
        ),
        "mean_generated_output_tokens": (
            mean(row["program_output_tokens"] for row in generated_rows)
            if generated_rows
            else 0.0
        ),
        "cache": cache_stats,
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_mb": generator.peak_vram_mb,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "memory_program_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
