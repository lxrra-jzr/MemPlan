from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .config import load_config
from .local_llm import GenerationRecord, LocalGenerator
from .metrics import PROGRAMMATIC_METRIC_REVISION, programmatic_metrics
from .retrieval import ALL_METHODS, DEFAULT_METHODS
from .dual_state_memory import TRAJECTORY_METHODS
from .path_compiler import COMPILED_METHODS


ANSWER_SYSTEM = """You answer questions using only the supplied group-conversation evidence.
Respect message scope. A singular first-person question refers to the asking user. A statement by
one person is not automatically another person's state. For a current-state question, a later
message can update an earlier message only within the same claimant or an explicitly accepted
group decision. Use timestamps and reply links when relevant. If the evidence is insufficient,
answer exactly: There is no information available in the conversation to answer this question.
Return only a concise final answer. Never provide reasoning, citations, or a second line."""

LONGMEMEVAL_ANSWER_SYSTEM = """You are a helpful expert assistant answering a question from
the user's previous conversations. Use only the supplied evidence. Treat each timestamp as the
source time of its statement. Resolve relative times against that source time, and when statements
conflict, use the latest explicit update relevant to the question. Give a concise, direct answer. If
the evidence is insufficient, state that the answer cannot be determined. Return only the final
answer, without reasoning or citations."""

EVENTQA_ANSWER_SYSTEM = """You select the event that happens next in a book using only the
supplied source evidence and the candidate events in the question. Respect source order and any
source-grounded executed memory result. Return exactly one candidate event, copied as written in
the candidate list. Never provide reasoning, citations, labels, or a second line."""

JUDGE_SYSTEM = """You are a strict answer evaluator. Compare a candidate answer with the reference
for the given question. Accept semantically equivalent concise paraphrases and reject answers that
omit a required item, use a stale value, name the wrong owner, or assert information when the
reference says it is unavailable. Output exactly one token: CORRECT or INCORRECT."""

CACHE_VERSION = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen local QA and optional local judge")
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--result-root", type=Path, default=Path("results/scopeledger"))
    parser.add_argument(
        "--retrieval-root",
        type=Path,
        default=None,
        help="Optional source root for retrieval JSONL; outputs still use --result-root.",
    )
    parser.add_argument("--domains", nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument(
        "--prompt-profile",
        choices=("group", "longmemeval", "eventqa"),
        default="group",
        help="Shared answer prompt applied identically to every compared method.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Persist each completed generation batch and reuse exact cached prompts.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _cache_key(
    *,
    phase: str,
    model: str,
    revision: str,
    system_prompt: str,
    user_prompt: str,
    assistant_prefix: str | None,
    max_input_tokens: int,
    max_new_tokens: int,
) -> tuple[Any, ...]:
    return (
        CACHE_VERSION,
        phase,
        model,
        revision,
        system_prompt,
        user_prompt,
        assistant_prefix,
        max_input_tokens,
        max_new_tokens,
    )


def _load_generation_cache(path: Path) -> tuple[dict[tuple[Any, ...], GenerationRecord], int]:
    cached: dict[tuple[Any, ...], GenerationRecord] = {}
    malformed = 0
    if not path.exists():
        return cached, malformed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if int(row.get("cache_version", -1)) != CACHE_VERSION:
                    continue
                key = _cache_key(
                    phase=str(row["phase"]),
                    model=str(row["model"]),
                    revision=str(row["revision"]),
                    system_prompt=str(row["system_prompt"]),
                    user_prompt=str(row["user_prompt"]),
                    assistant_prefix=row.get("assistant_prefix"),
                    max_input_tokens=int(row["max_input_tokens"]),
                    max_new_tokens=int(row["max_new_tokens"]),
                )
                cached[key] = GenerationRecord(
                    text=str(row["text"]),
                    input_tokens=int(row["input_tokens"]),
                    output_tokens=int(row["output_tokens"]),
                    latency_ms=float(row["latency_ms"]),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                malformed += 1
    return cached, malformed


def _append_generation_batch(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            needs_newline = handle.read(1) != b"\n"
        if needs_newline:
            with path.open("ab") as handle:
                handle.write(b"\n")
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def generate_with_cache(
    generator: LocalGenerator,
    *,
    phase: str,
    system_prompt: str,
    user_prompts: list[str],
    batch_size: int,
    max_input_tokens: int,
    max_new_tokens: int,
    assistant_prefix: str | None,
    cache_path: Path,
    cache_enabled: bool,
) -> tuple[list[GenerationRecord], dict[str, Any]]:
    model = generator.model_name
    revision = generator.revision
    cached, malformed = (
        _load_generation_cache(cache_path) if cache_enabled else ({}, 0)
    )
    keys = [
        _cache_key(
            phase=phase,
            model=model,
            revision=revision,
            system_prompt=system_prompt,
            user_prompt=prompt,
            assistant_prefix=assistant_prefix,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
        for prompt in user_prompts
    ]
    missing_prompts = [
        prompt for prompt, key in zip(user_prompts, keys) if key not in cached
    ]

    def persist_batch(
        batch_prompts: Any, batch_records: Any
    ) -> None:
        rows = []
        for prompt, record in zip(batch_prompts, batch_records):
            rows.append(
                {
                    "cache_version": CACHE_VERSION,
                    "phase": phase,
                    "model": model,
                    "revision": revision,
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "assistant_prefix": assistant_prefix,
                    "max_input_tokens": max_input_tokens,
                    "max_new_tokens": max_new_tokens,
                    "text": record.text,
                    "input_tokens": record.input_tokens,
                    "output_tokens": record.output_tokens,
                    "latency_ms": record.latency_ms,
                }
            )
        _append_generation_batch(cache_path, rows)

    generated_missing = generator.generate(
        system_prompt=system_prompt,
        user_prompts=missing_prompts,
        batch_size=batch_size,
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        assistant_prefix=assistant_prefix,
        on_batch=persist_batch if cache_enabled else None,
    )
    for prompt, record in zip(missing_prompts, generated_missing):
        key = _cache_key(
            phase=phase,
            model=model,
            revision=revision,
            system_prompt=system_prompt,
            user_prompt=prompt,
            assistant_prefix=assistant_prefix,
            max_input_tokens=max_input_tokens,
            max_new_tokens=max_new_tokens,
        )
        cached[key] = record
    return [cached[key] for key in keys], {
        "enabled": cache_enabled,
        "path": str(cache_path) if cache_enabled else None,
        "hits": len(user_prompts) - len(missing_prompts),
        "misses": len(missing_prompts),
        "malformed_lines_ignored": malformed,
        "identity": "exact prompt and full generation configuration; no prompt hash",
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evidence_text(row: dict[str, Any]) -> str:
    return "\n\n".join(
        f"Evidence {number}:\n{passage}"
        for number, passage in enumerate(row["retrieved_passages"], start=1)
    )


def answer_prompt(row: dict[str, Any], passages: str | None = None) -> str:
    passages = passages if passages is not None else evidence_text(row)
    return (
        f"Asking user: {row.get('asking_user_id') or 'unknown'}\n"
        f"Question: {row['question']}\n\n"
        f"{passages}\n\n"
        "Give only the final answer."
    )


def rendered_token_count(
    generator: LocalGenerator,
    prompt: str,
    assistant_prefix: str | None = "FINAL: ",
    system_prompt: str = ANSWER_SYSTEM,
) -> int:
    rendered = generator.render(
        system_prompt, prompt, assistant_prefix=assistant_prefix
    )
    return len(generator.tokenizer(rendered)["input_ids"])


def fit_answer_prompt(
    generator: LocalGenerator,
    row: dict[str, Any],
    max_input_tokens: int,
    assistant_prefix: str | None = "FINAL: ",
    system_prompt: str = ANSWER_SYSTEM,
) -> tuple[str, dict[str, Any]]:
    passages = evidence_text(row)
    prompt = answer_prompt(row, passages)
    original_tokens = rendered_token_count(
        generator, prompt, assistant_prefix, system_prompt
    )
    if original_tokens <= max_input_tokens:
        return prompt, {
            "original_rendered_tokens": original_tokens,
            "fitted_rendered_tokens": original_tokens,
            "evidence_was_truncated": False,
        }
    evidence_ids = generator.tokenizer(
        passages, add_special_tokens=False
    )["input_ids"]
    keep = max(0, len(evidence_ids) - (original_tokens - max_input_tokens) - 24)
    for _ in range(8):
        fitted_passages = generator.tokenizer.decode(
            evidence_ids[:keep], skip_special_tokens=True
        ).rstrip()
        prompt = answer_prompt(row, fitted_passages)
        fitted_tokens = rendered_token_count(
            generator, prompt, assistant_prefix, system_prompt
        )
        if fitted_tokens <= max_input_tokens:
            return prompt, {
                "original_rendered_tokens": original_tokens,
                "fitted_rendered_tokens": fitted_tokens,
                "evidence_was_truncated": True,
                "evidence_tokens_removed_approx": len(evidence_ids) - keep,
            }
        keep = max(0, keep - (fitted_tokens - max_input_tokens) - 16)
    raise ValueError("Unable to fit QA prompt without truncating the chat template")


def judge_prompt(
    row: dict[str, Any], *, reference_answer: str | None = None
) -> str:
    reference = (
        str(row["reference_answer"])
        if reference_answer is None
        else reference_answer
    )
    return (
        f"Question: {row['question']}\n"
        f"Reference answer: {reference}\n"
        f"Candidate answer: {row['answer']}\n"
        "Verdict:"
    )


def fit_judge_prompt(
    generator: LocalGenerator,
    row: dict[str, Any],
    max_input_tokens: int,
) -> tuple[str, dict[str, Any]]:
    prompt = judge_prompt(row)
    rendered = generator.render(JUDGE_SYSTEM, prompt, assistant_prefix=None)
    original_tokens = len(generator.tokenizer(rendered)["input_ids"])
    if original_tokens <= max_input_tokens:
        return prompt, {
            "original_rendered_tokens": original_tokens,
            "fitted_rendered_tokens": original_tokens,
            "reference_was_truncated": False,
        }
    reference_ids = generator.tokenizer(
        str(row["reference_answer"]), add_special_tokens=False
    )["input_ids"]
    keep = max(
        0,
        len(reference_ids) - (original_tokens - max_input_tokens) - 24,
    )
    for _ in range(8):
        fitted_reference = generator.tokenizer.decode(
            reference_ids[:keep], skip_special_tokens=True
        ).rstrip()
        prompt = judge_prompt(row, reference_answer=fitted_reference)
        rendered = generator.render(JUDGE_SYSTEM, prompt, assistant_prefix=None)
        fitted_tokens = len(generator.tokenizer(rendered)["input_ids"])
        if fitted_tokens <= max_input_tokens:
            return prompt, {
                "original_rendered_tokens": original_tokens,
                "fitted_rendered_tokens": fitted_tokens,
                "reference_was_truncated": True,
                "reference_tokens_removed_approx": len(reference_ids) - keep,
            }
        keep = max(0, keep - (fitted_tokens - max_input_tokens) - 16)
    raise ValueError(
        "Unable to fit judge prompt while preserving the question and candidate"
    )


def parse_judge(text: str) -> float | None:
    value = text.strip().upper()
    if "INCORRECT" in value:
        return 0.0
    if "CORRECT" in value:
        return 1.0
    return None


def clean_answer(text: str) -> str:
    stripped = (text or "").strip()
    if stripped.startswith(("{", "[")):
        try:
            structured, _ = json.JSONDecoder().raw_decode(stripped)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(structured, (dict, list)):
                return json.dumps(structured, ensure_ascii=False)
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    for line in reversed(lines):
        lowered = line.lower()
        if lowered.startswith("final answer:") or lowered.startswith("final:"):
            return line.split(":", 1)[1].strip()
    first = lines[0]
    for prefix in ("final answer:", "final:", "answer:"):
        if first.lower().startswith(prefix):
            first = first.split(":", 1)[1].strip()
            break
    return first


def calibration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    deterministic_by_prompt: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("programmatic_rule") not in {
            "abstention",
            "date_exact",
            "url_exact",
            "short_answer_inclusion",
        } or row.get("local_judge_correct") is None:
            continue
        key = (
            str(row.get("question") or ""),
            str(row.get("reference_answer") or ""),
            str(row.get("answer") or ""),
        )
        deterministic_by_prompt.setdefault(key, row)
    deterministic = list(deterministic_by_prompt.values())
    if not deterministic:
        return {"examples": 0, "agreement": None, "confusion": {}}
    confusion = defaultdict(int)
    agree = 0
    for row in deterministic:
        program = int(row["programmatic_correct"])
        judge = int(row["local_judge_correct"])
        confusion[f"program_{program}_judge_{judge}"] += 1
        agree += int(program == judge)
    return {
        "examples": len(deterministic),
        "agreement": agree / len(deterministic),
        "confusion": dict(confusion),
        "deduplication_unit": "unique question/reference/candidate triple",
        "limitation": "Calibration uses deterministic answer forms, not blind human labels.",
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    answer_config = config["answer"]
    judge_config = config.get("judge") or answer_config
    eval_config = config["evaluation"]
    domains = args.domains or config["experiment"]["domains"]
    retrieval_root = args.retrieval_root or args.result_root
    answer_system = {
        "group": ANSWER_SYSTEM,
        "longmemeval": LONGMEMEVAL_ANSWER_SYSTEM,
        "eventqa": EVENTQA_ANSWER_SYSTEM,
    }[args.prompt_profile]
    supported_methods = set(ALL_METHODS) | set(TRAJECTORY_METHODS) | set(COMPILED_METHODS) | {
        "no_memory",
        "full_history",
        "oracle",
        "reranked_rag",
        "reranked_rag_18",
        "source_context_rag",
        "candidate_retrieval",
        "tmc_node_raw",
        "tmc_cells",
        "tmc_cells_capacity",
        "tmc_program",
        "tmc_program_no_schema",
        "tmc_program_schema",
        "tmc_program_executed",
        "memory_query_compiler",
        "mqc_compiled_evidence",
        "mqc_compiler_output",
        "mqc_executed_result",
        "com_official_common",
        "memgas_lite_official_common",
        "memgas_official_common",
        "lightmem_official_common",
        "mragent_official_common",
        "memora_official_common",
        "remem_official_common",
        "amem_official_common",
        "multi_query_rag",
        "iterative_retrieval",
        "secom_common",
        "memgas_lite_official_k1",
        "memgas_lite_official_k5",
        "memgas_official_k1",
        "memgas_official_k5",
        "scope_router_v0_1",
    }
    unknown = sorted(set(args.methods) - supported_methods)
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")

    jobs: list[dict[str, Any]] = []
    for domain in domains:
        for method in args.methods:
            path = retrieval_root / "retrieval" / domain / f"{method}.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            rows = read_jsonl(path)
            if args.limit is not None:
                rows = rows[: args.limit]
            jobs.extend(rows)
    print(f"Loaded {len(jobs)} method-query jobs")

    output_paths = {
        (domain, method): args.result_root / "qa" / domain / f"{method}.jsonl"
        for domain in domains
        for method in args.methods
    }
    for path in output_paths.values():
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite without --force: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    generator = LocalGenerator(
        str(answer_config["model"]),
        revision=str(answer_config["revision"]),
        seed=int(config["experiment"]["seed"]),
        dtype=str(answer_config["dtype"]),
    )
    unique_prompts: list[str] = []
    prompt_to_position: dict[str, int] = {}
    fit_cache: dict[str, tuple[str, dict[str, Any]]] = {}
    job_positions: list[int] = []
    job_fit_stats: list[dict[str, Any]] = []
    max_input_tokens = int(answer_config["max_input_tokens"])
    assistant_prefix = answer_config.get("assistant_prefix", "FINAL: ")
    answer_system_prompt_delivery = generator.system_prompt_delivery_for(
        assistant_prefix
    )
    for job_number, row in enumerate(jobs, start=1):
        raw_prompt = answer_prompt(row)
        fitted = fit_cache.get(raw_prompt)
        if fitted is None:
            fitted = fit_answer_prompt(
                generator,
                row,
                max_input_tokens,
                assistant_prefix,
                answer_system,
            )
            fit_cache[raw_prompt] = fitted
        prompt, fit_stats = fitted
        position = prompt_to_position.get(prompt)
        if position is None:
            position = len(unique_prompts)
            prompt_to_position[prompt] = position
            unique_prompts.append(prompt)
        job_positions.append(position)
        job_fit_stats.append(fit_stats)
        if job_number % 500 == 0 or job_number == len(jobs):
            print(f"fitted prompts {job_number}/{len(jobs)}", flush=True)
    print(f"Unique answer prompts: {len(unique_prompts)}/{len(jobs)}")
    if any(
        int(stats["fitted_rendered_tokens"]) > max_input_tokens
        for stats in job_fit_stats
    ):
        raise ValueError("QA prompt-fitting preflight failed")
    cache_path = args.result_root / "cache" / "qa_generations.jsonl"
    generated, answer_cache_stats = generate_with_cache(
        generator,
        phase="answer",
        system_prompt=answer_system,
        user_prompts=unique_prompts,
        batch_size=int(answer_config["batch_size"]),
        max_input_tokens=max_input_tokens,
        max_new_tokens=int(answer_config["max_new_tokens"]),
        assistant_prefix=assistant_prefix,
        cache_path=cache_path,
        cache_enabled=bool(args.cache),
    )
    peak_vram_mb = generator.peak_vram_mb
    completed: list[dict[str, Any]] = []
    for row, position, fit_stats in zip(jobs, job_positions, job_fit_stats):
        record = dict(row)
        generation = generated[position]
        record["answer_raw"] = generation.text
        record["answer"] = clean_answer(generation.text)
        record.update(
            programmatic_metrics(
                generation.text,
                str(record["reference_answer"]),
                f1_threshold=float(eval_config["programmatic_f1_threshold"]),
            )
        )
        record["programmatic_metric_revision"] = PROGRAMMATIC_METRIC_REVISION
        if args.prompt_profile == "eventqa":
            reference_lower = str(record["reference_answer"]).strip().lower()
            record["eventqa_recall"] = float(
                reference_lower in str(generation.text).lower()
            )
        record["stage_latency_ms"] = dict(record.get("stage_latency_ms") or {})
        record["stage_latency_ms"]["answer"] = generation.latency_ms
        record["stage_calls"] = dict(record.get("stage_calls") or {})
        record["stage_calls"]["answer_model"] = 1
        record["answer_input_tokens"] = generation.input_tokens
        record["answer_output_tokens"] = generation.output_tokens
        record["prompt_fit"] = fit_stats
        completed.append(record)

    judge_unparsed = 0
    judge_invalid_candidate_fallbacks = 0
    unique_judge_prompt_count = 0
    answer_model_released_before_judge = False
    judge_system_prompt_delivery = None
    if args.judge:
        judge_generator = generator
        if (
            str(judge_config["model"]) != str(answer_config["model"])
            or str(judge_config["revision"]) != str(answer_config["revision"])
            or str(judge_config.get("dtype", answer_config["dtype"]))
            != str(answer_config["dtype"])
        ):
            generator.release_model()
            answer_model_released_before_judge = True
            judge_generator = LocalGenerator(
                str(judge_config["model"]),
                revision=str(judge_config["revision"]),
                seed=int(config["experiment"]["seed"]),
                dtype=str(judge_config.get("dtype", answer_config["dtype"])),
            )
        judge_system_prompt_delivery = judge_generator.system_prompt_delivery_for(None)
        judge_max_input_tokens = int(judge_config.get("max_input_tokens", 768))
        unique_judge_prompts: list[str] = []
        judge_prompt_to_position: dict[str, int] = {}
        judge_positions: list[int] = []
        judge_fit_stats: list[dict[str, Any]] = []
        for row in completed:
            prompt, fit_stats = fit_judge_prompt(
                judge_generator, row, judge_max_input_tokens
            )
            position = judge_prompt_to_position.get(prompt)
            if position is None:
                position = len(unique_judge_prompts)
                judge_prompt_to_position[prompt] = position
                unique_judge_prompts.append(prompt)
            judge_positions.append(position)
            judge_fit_stats.append(fit_stats)
            row["judge_prompt_fit"] = fit_stats
        unique_judge_prompt_count = len(unique_judge_prompts)
        judged_unique, judge_cache_stats = generate_with_cache(
            judge_generator,
            phase="judge",
            system_prompt=JUDGE_SYSTEM,
            user_prompts=unique_judge_prompts,
            batch_size=max(
                1, int(judge_config.get("batch_size", int(answer_config["batch_size"]) * 2))
            ),
            max_input_tokens=judge_max_input_tokens,
            max_new_tokens=int(judge_config.get("max_new_tokens", 8)),
            assistant_prefix=None,
            cache_path=cache_path,
            cache_enabled=bool(args.cache),
        )
        peak_vram_mb = max(peak_vram_mb, judge_generator.peak_vram_mb)
        for row, position in zip(completed, judge_positions):
            judgment = judged_unique[position]
            parsed = parse_judge(judgment.text)
            parse_mode = "model_verdict"
            if parsed is None and not any(
                character.isalnum() for character in str(row.get("answer") or "")
            ):
                parsed = 0.0
                parse_mode = "deterministic_invalid_candidate"
                judge_invalid_candidate_fallbacks += 1
            row["local_judge_output"] = judgment.text
            row["local_judge_correct"] = parsed
            row["local_judge_parse"] = parse_mode if parsed is not None else "unparsed"
            row["stage_latency_ms"]["local_judge"] = judgment.latency_ms
            row["stage_calls"]["local_judge_model"] = 1
            row["judge_input_tokens"] = judgment.input_tokens
            row["judge_output_tokens"] = judgment.output_tokens
            judge_unparsed += int(parsed is None)
    else:
        judge_cache_stats = None
        judge_fit_stats = []

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in completed:
        grouped[(row["domain"], row["method"])].append(row)
    for key, rows in grouped.items():
        path = output_paths[key]
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "status": "complete",
        "model": answer_config["model"],
        "revision": answer_config["revision"],
        "seed": int(config["experiment"]["seed"]),
        "decoding": "greedy",
        "assistant_prefix": assistant_prefix,
        "answer_batch_size": int(answer_config["batch_size"]),
        "judge_batch_size": int(
            judge_config.get(
                "batch_size", int(answer_config["batch_size"]) * 2
            )
        ) if args.judge else None,
        "judge_max_input_tokens": int(
            judge_config.get("max_input_tokens", 768)
        ) if args.judge else None,
        "judge_max_new_tokens": int(
            judge_config.get("max_new_tokens", 8)
        ) if args.judge else None,
        "prompt_profile": args.prompt_profile,
        "single_seed_override": True,
        "external_api_calls": 0,
        "programmatic_metric_revision": PROGRAMMATIC_METRIC_REVISION,
        "retrieval_source_root": str(retrieval_root),
        "jobs": len(jobs),
        "unique_answer_prompts": len(unique_prompts),
        "generation_cache": {
            "answer": answer_cache_stats,
            "judge": judge_cache_stats,
        },
        "full_chat_template_preserved_preflight": True,
        "answer_system_prompt_delivery": answer_system_prompt_delivery,
        "judge_system_prompt_delivery": judge_system_prompt_delivery,
        "prompt_fitting": {
            "unique_raw_prompts": len(fit_cache),
            "unique_fitted_prompts": len(unique_prompts),
            "jobs_with_evidence_truncation": sum(
                bool(stats["evidence_was_truncated"]) for stats in job_fit_stats
            ),
            "maximum_fitted_rendered_tokens": max(
                (int(stats["fitted_rendered_tokens"]) for stats in job_fit_stats),
                default=0,
            ),
            "reader_context_limit": max_input_tokens,
        },
        "judge_enabled": args.judge,
        "judge_model": judge_config["model"] if args.judge else None,
        "judge_revision": judge_config["revision"] if args.judge else None,
        "unique_judge_prompts": unique_judge_prompt_count if args.judge else 0,
        "primary_metric": eval_config.get("primary_metric", "programmatic_accuracy"),
        "judge_is_secondary": bool(eval_config.get("judge_is_secondary", True)),
        "judge_unparsed": judge_unparsed,
        "judge_invalid_candidate_fallbacks": judge_invalid_candidate_fallbacks,
        "judge_prompt_fitting": {
            "jobs_with_reference_truncation": sum(
                bool(stats["reference_was_truncated"])
                for stats in judge_fit_stats
            ),
            "maximum_fitted_rendered_tokens": max(
                (int(stats["fitted_rendered_tokens"]) for stats in judge_fit_stats),
                default=0,
            ),
            "judge_context_limit": int(
                judge_config.get("max_input_tokens", 768)
            ) if args.judge else None,
            "question_candidate_and_verdict_preserved": True,
        } if args.judge else None,
        "answer_model_released_before_judge": answer_model_released_before_judge,
        "judge_calibration": calibration(completed) if args.judge else None,
        "peak_vram_mb": peak_vram_mb,
        "runtime_seconds": time.perf_counter() - started,
        "aggregate": {},
    }
    for (domain, method), rows in sorted(grouped.items()):
        parsed_judge = [row["local_judge_correct"] for row in rows if row.get("local_judge_correct") is not None]
        manifest["aggregate"][f"{domain}/{method}"] = {
            "queries": len(rows),
            "programmatic_accuracy": mean(row["programmatic_correct"] for row in rows),
            "token_f1": mean(row["token_f1"] for row in rows),
            "local_judge_accuracy": mean(parsed_judge) if parsed_judge else None,
            "eventqa_recall": (
                mean(row["eventqa_recall"] for row in rows)
                if args.prompt_profile == "eventqa"
                else None
            ),
            "mean_answer_latency_ms": mean(row["stage_latency_ms"]["answer"] for row in rows),
            "mean_input_tokens": mean(row["answer_input_tokens"] for row in rows),
        }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (args.result_root / "qa_manifest.json").write_text(manifest_text, encoding="utf-8")
    domain_slug = "-".join(domains)
    (args.result_root / f"qa_manifest_{domain_slug}.json").write_text(
        manifest_text, encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
