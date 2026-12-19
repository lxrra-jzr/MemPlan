from __future__ import annotations

import argparse
import json
import resource
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .local_llm import LocalGenerator
from .memory_program import execute_program, serialize_program
from .run_locomo_tmc import build_messages, evidence_ids, summarize
from .run_longmemeval_tmc import aggregate as aggregate_longmemeval
from .run_longmemeval_tmc import build_turn_messages
from .run_qa import generate_with_cache
from .text import token_recall_in_union
from .longmtbench import DOMAIN as LONGMT_DOMAIN
from .longmtbench import build_messages as build_longmt_messages
from .longmtbench import question_rows as longmt_question_rows
from .longmtbench import summarize as summarize_longmt


METHOD = "tmc_program_executed"
STRUCTURAL_EXECUTOR_SYSTEM = """Execute the supplied memory query program over the supplied evidence.
Follow the program operator literally: UNION combines distinct supported items, INTERSECTION keeps
only shared supported properties, JOIN links supported operand facts, ORDER uses source timestamps,
COUNT enumerates supported instances, COMPARE contrasts supported alternatives, and LOOKUP selects
direct support. Never use outside knowledge and never invent a missing operand. Return exactly two
lines:
PROGRAM RESULT: a concise supported result
SUPPORT: comma-separated memory_cell or source_event identifiers"""
ARITHMETIC_EXECUTOR_SYSTEM = """Execute the supplied memory query program over the supplied evidence.
Follow the program operator literally: UNION combines distinct supported items, INTERSECTION keeps
only shared supported properties, JOIN links supported operand facts, ORDER uses source timestamps,
CARDINALITY returns the latest explicit count or deduplicates user-reported entities/events, SUM
adds compatible supported quantities, DIFFERENCE subtracts two supported values or normalized dates,
COMPARE contrasts supported alternatives, and LOOKUP selects direct support. For arithmetic, ignore
assistant suggestions, duplicated restatements, and numbers unrelated to the requested operands; keep
the requested unit. Never use outside knowledge and never invent a missing operand. Return exactly two
lines:
PROGRAM RESULT: a concise supported result
SUPPORT: comma-separated memory_cell or source_event identifiers"""
ARITHMETIC_OPERATORS = {"cardinality", "sum", "difference"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute typed memory programs with the shared local model"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--passthrough", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--domain",
        choices=("LoCoMo", "LongMemEvalS", LONGMT_DOMAIN),
        default="LoCoMo",
    )
    parser.add_argument("--max-input-tokens", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument(
        "--program-reserve-words",
        type=int,
        default=300,
        help="Maximum words reserved for execution, program, and operand evidence.",
    )
    parser.add_argument(
        "--execution-policy",
        choices=("all", "frozen"),
        default="all",
        help="Execute every planned program or only the frozen semantic routes.",
    )
    parser.add_argument(
        "--executor-profile",
        choices=("unified", "operator_kernels"),
        default="operator_kernels",
        help="Use one arithmetic-heavy prompt or dispatch compact operator kernels.",
    )
    parser.add_argument(
        "--include-abstention",
        action="store_true",
        help="Include LongMemEval S abstention questions in dataset context.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dataset_context(
    data: Path, domain: str, *, include_abstention: bool = False
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    records = json.loads(data.read_text(encoding="utf-8"))
    if domain == LONGMT_DOMAIN:
        for record in records:
            messages = build_longmt_messages(record)
            for question_row in longmt_question_rows(record):
                output[str(question_row["instance_id"])] = {
                    "record": question_row,
                    "messages": messages,
                    "support_sessions": set(),
                    "answer_turns": set(),
                }
        return output
    if domain == "LongMemEvalS":
        for instance in records:
            if (
                str(instance["question_id"]).endswith("_abs")
                and not include_abstention
            ):
                continue
            messages, support_sessions, answer_turns = build_turn_messages(instance)
            instance_id = f"LongMemEvalS/{instance['question_id']}"
            output[instance_id] = {
                "record": instance,
                "messages": messages,
                "support_sessions": support_sessions,
                "answer_turns": answer_turns,
            }
        return output
    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record.get("sample_id") or conversation_number)
        messages = build_messages(record["conversation"])
        question_number = 0
        for qa in record["qa"]:
            if int(qa["category"]) == 5:
                continue
            question_number += 1
            output[f"LoCoMo/{conversation_id}/{question_number}"] = {
                "record": qa,
                "messages": messages,
                "support_sessions": set(),
                "answer_turns": set(),
            }
    return output


def execution_prompt(row: dict[str, Any]) -> str:
    program = serialize_program(row["memory_program"])
    passages = list(row["retrieved_passages"])
    program_passages = [
        value for value in passages if str(value).startswith("[memory_query_program")
    ]
    evidence_passages = [
        value for value in passages if not str(value).startswith("[memory_query_program")
    ]
    evidence = "\n\n".join(
        f"EVIDENCE {number}:\n{value}"
        for number, value in enumerate(program_passages + evidence_passages, start=1)
    )
    return f"Question: {row['question']}\n\n{program}\n\n{evidence}\n\nExecute:"


def executor_kernel(
    row: dict[str, Any], profile: str
) -> tuple[str, str]:
    operator = str(row.get("memory_program", {}).get("operator") or "lookup")
    if profile == "operator_kernels" and operator not in ARITHMETIC_OPERATORS:
        return "structural", STRUCTURAL_EXECUTOR_SYSTEM
    return "arithmetic", ARITHMETIC_EXECUTOR_SYSTEM


def frozen_execution(row: dict[str, Any]) -> bool:
    marker = row.get("memory_query_frozen_execute")
    if marker is not None:
        return bool(marker)
    return execute_program(row["memory_program"])


def fit_prompt(
    generator: LocalGenerator,
    row: dict[str, Any],
    maximum: int,
    system_prompt: str,
) -> tuple[str, int]:
    passages = list(row["retrieved_passages"])
    program_passages = [
        value for value in passages if str(value).startswith("[memory_query_program")
    ]
    evidence_passages = [
        value for value in passages if not str(value).startswith("[memory_query_program")
    ]
    ordered = program_passages + evidence_passages
    dropped = 0
    while True:
        candidate = dict(row)
        candidate["retrieved_passages"] = ordered
        prompt = execution_prompt(candidate)
        rendered = generator.render(system_prompt, prompt)
        tokens = len(generator.tokenizer.encode(rendered, add_special_tokens=False))
        if tokens <= maximum:
            return prompt, dropped
        if len(ordered) <= 2:
            raise ValueError(f"Unable to fit executor prompt for {row['instance_id']}")
        ordered.pop()
        dropped += 1


def clean_result(text: str) -> str:
    value = str(text).strip().strip("`").strip()
    if not value:
        return "PROGRAM RESULT: insufficient supported evidence\nSUPPORT: none"
    if "PROGRAM RESULT:" not in value.upper():
        value = f"PROGRAM RESULT: {value}"
    return value


def bounded_append(
    passages: list[str], value: str, maximum_words: int
) -> tuple[list[str], int, bool]:
    words_used = sum(len(str(item).split()) for item in passages)
    remaining = maximum_words - words_used
    if remaining <= 0:
        return passages, words_used, False
    bounded = " ".join(str(value).split()[:remaining])
    if not bounded:
        return passages, words_used, False
    return passages + [bounded], words_used + len(bounded.split()), True


def main() -> int:
    args = parse_args()
    retrieval_rows = read_rows(args.retrieval)
    passthrough = {row["instance_id"]: row for row in read_rows(args.passthrough)}
    compiler_planned = [
        row
        for row in retrieval_rows
        if int(row.get("stage_calls", {}).get("generative_memory") or 0)
    ]
    planned = [
        row
        for row in compiler_planned
        if args.execution_policy == "all" or frozen_execution(row)
    ]
    config = load_config(args.config)
    answer = config["answer"]
    generator = LocalGenerator(
        str(answer["model"]),
        revision=str(answer["revision"]),
        seed=int(config["experiment"]["seed"]),
        dtype=str(answer["dtype"]),
    )
    prompts_by_kernel: dict[str, list[tuple[dict[str, Any], str]]] = {
        "arithmetic": [],
        "structural": [],
    }
    systems: dict[str, str] = {}
    dropped_by_id: dict[str, int] = {}
    kernel_by_id: dict[str, str] = {}
    for row in planned:
        kernel, system_prompt = executor_kernel(row, args.executor_profile)
        prompt, dropped = fit_prompt(
            generator, row, args.max_input_tokens, system_prompt
        )
        prompts_by_kernel[kernel].append((row, prompt))
        systems[kernel] = system_prompt
        instance_id = str(row["instance_id"])
        dropped_by_id[instance_id] = dropped
        kernel_by_id[instance_id] = kernel
    started = time.perf_counter()
    cache_path = args.output_root / "cache" / "program_executor_generations.jsonl"
    cache_stats: dict[str, Any] = {
        "enabled": True,
        "path": str(cache_path),
        "hits": 0,
        "misses": 0,
        "malformed_lines_ignored": 0,
        "identity": "exact prompt and full generation configuration; no prompt hash",
    }
    generation_by_id: dict[str, Any] = {}
    for kernel in ("arithmetic", "structural"):
        batch = prompts_by_kernel[kernel]
        if not batch:
            continue
        kernel_rows, kernel_prompts = zip(*batch)
        generated, stats = generate_with_cache(
            generator,
            phase="memory_program_executor",
            system_prompt=systems[kernel],
            user_prompts=list(kernel_prompts),
            batch_size=args.batch_size,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            assistant_prefix=None,
            cache_path=cache_path,
            cache_enabled=True,
        )
        for key in ("hits", "misses", "malformed_lines_ignored"):
            cache_stats[key] += int(stats.get(key) or 0)
        generation_by_id.update(
            {
                str(row["instance_id"]): generation
                for row, generation in zip(kernel_rows, generated)
            }
        )
    context_by_id = dataset_context(
        args.data, args.domain, include_abstention=args.include_abstention
    )
    completed: list[dict[str, Any]] = []
    for source in retrieval_rows:
        instance_id = str(source["instance_id"])
        base = passthrough[instance_id]
        generation = generation_by_id.get(instance_id)
        if generation is None:
            row = dict(base)
            row["method"] = METHOD
            row["memory_program"] = source.get("memory_program")
            row["compiler_operator_route"] = (
                f"passthrough_{base.get('compiler_operator_route') or 'compiled'}"
            )
            row["stage_calls"] = dict(row.get("stage_calls") or {})
            row["stage_calls"].update(
                {"memory_program_compiler": 1, "memory_program_executor": 0}
            )
            completed.append(row)
            continue

        context = context_by_id[instance_id]
        messages = context["messages"]
        record = context["record"]
        base_passages = list(base["retrieved_passages"])
        program_header = serialize_program(source["memory_program"])
        execution_result = (
            f"[memory_program_execution / operator="
            f"{source['memory_program']['operator']}]\n{clean_result(generation.text)}"
        )
        program_budget = min(
            args.max_evidence_words, max(0, args.program_reserve_words)
        )
        passages: list[str] = []
        passages, _words, _ = bounded_append(
            passages, execution_result, program_budget
        )
        passages, _words, _ = bounded_append(
            passages, program_header, program_budget
        )

        source_passages = list(source["retrieved_passages"])
        supplemental = [
            str(value)
            for value in source_passages
            if str(value).startswith("[memory_cell=")
        ]
        additions = [
            item
            for item in source.get("path_compilation") or []
            if item.get("program_augmentation")
        ]
        kept_indices: list[int] = []
        kept_additions: list[dict[str, Any]] = []
        for passage, trace in zip(supplemental, additions):
            before = len(passages)
            passages, words_used, added = bounded_append(
                passages, str(passage), program_budget
            )
            if not added:
                break
            kept_indices.append(int(trace["source_index"]))
            kept_additions.append(dict(trace))
            if len(passages) == before:
                break
        for source_index, passage in zip(
            base["retrieved_indices"], base_passages
        ):
            passages, words_used, added = bounded_append(
                passages, str(passage), args.max_evidence_words
            )
            if not added:
                break
            kept_indices.append(int(source_index))
        words_used = sum(len(str(item).split()) for item in passages)
        unique_indices = list(dict.fromkeys(kept_indices))
        row = dict(base)
        row["method"] = METHOD
        row["retrieved_indices"] = unique_indices
        event_key = "raw_dia_id" if args.domain == "LoCoMo" else "msg_node"
        row["retrieved_event_ids"] = [
            messages[index][event_key] for index in unique_indices
        ]
        row["retrieved_passages"] = passages
        row["evidence_words"] = words_used
        row["memory_program"] = source["memory_program"]
        row["program_execution_result"] = clean_result(generation.text)
        row["compiler_operator_route"] = (
            f"executed_{source['memory_program']['operator']}"
        )
        row["path_compilation"] = list(base.get("path_compilation") or []) + kept_additions
        if args.domain == "LoCoMo":
            gold_ids = evidence_ids(list(record.get("evidence") or []))
            kept_ids = {
                str(messages[index]["raw_dia_id"]) for index in unique_indices
            }
            row["exact_support_hit"] = (
                float(bool(gold_ids & kept_ids)) if gold_ids else None
            )
            row["all_support_recalled"] = (
                float(gold_ids.issubset(kept_ids)) if gold_ids else None
            )
        else:
            support_sessions = set(context["support_sessions"])
            answer_turns = set(context["answer_turns"])
            kept_set = set(unique_indices)
            kept_session_ids = {
                str(messages[index]["raw_session_id"]) for index in unique_indices
            }
            support_session_ids = {
                str(messages[index]["raw_session_id"])
                for index in support_sessions
            }
            row["retrieved_session_ids"] = [
                messages[index]["raw_session_id"] for index in unique_indices
            ]
            row["exact_support_hit"] = (
                float(bool(kept_set & support_sessions))
                if support_sessions
                else None
            )
            row["all_support_recalled"] = (
                float(support_session_ids.issubset(kept_session_ids))
                if support_sessions
                else None
            )
            row["answer_turn_hit"] = (
                float(bool(kept_set & answer_turns)) if answer_turns else None
            )
        row["gold_union_token_recall"] = token_recall_in_union(
            str(record["answer"]), passages
        )
        row["stage_latency_ms"] = dict(source.get("stage_latency_ms") or {})
        row["stage_latency_ms"]["program_executor"] = generation.latency_ms
        row["stage_latency_ms"]["retrieval"] = float(
            row["stage_latency_ms"].get("retrieval") or 0.0
        ) + generation.latency_ms
        row["stage_calls"] = dict(source.get("stage_calls") or {})
        row["stage_calls"]["memory_program_executor"] = 1
        row["stage_calls"]["generative_memory"] = 2
        row["program_executor_input_tokens"] = generation.input_tokens
        row["program_executor_output_tokens"] = generation.output_tokens
        row["program_executor_dropped_passages"] = dropped_by_id[instance_id]
        row["program_executor_kernel"] = kernel_by_id[instance_id]
        completed.append(row)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    executed = [
        row for row in completed if row["stage_calls"].get("memory_program_executor")
    ]
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler with Program Execution",
        "dataset": {
            "LoCoMo": "LoCoMo-10",
            "LongMemEvalS": "LongMemEval-S-cleaned",
            LONGMT_DOMAIN: "Long-MT-Bench+",
        }[args.domain],
        "questions": len(completed),
        "compiler_planned_programs": len(compiler_planned),
        "executed_programs": len(executed),
        "execution_policy": args.execution_policy,
        "executor_profile": args.executor_profile,
        "executor_kernel_calls": dict(
            sorted(Counter(kernel_by_id.values()).items())
        ),
        "external_api_calls": 0,
        "model": answer["model"],
        "revision": answer["revision"],
        "maximum_evidence_words": args.max_evidence_words,
        "program_reserve_words": args.program_reserve_words,
        "mean_executor_input_tokens": (
            mean(row["program_executor_input_tokens"] for row in executed)
            if executed
            else 0.0
        ),
        "mean_executor_output_tokens": (
            mean(row["program_executor_output_tokens"] for row in executed)
            if executed
            else 0.0
        ),
        "executor_prompt_dropped_passages": sum(
            row["program_executor_dropped_passages"] for row in executed
        ),
        "cache": cache_stats,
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
        "runtime_seconds": time.perf_counter() - started,
        "peak_vram_mb": generator.peak_vram_mb,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "program_executor_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
