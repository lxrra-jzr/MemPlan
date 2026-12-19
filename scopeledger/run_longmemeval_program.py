from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .evidence_cells import compile_program_cells
from .memory_program import execute_program, serialize_program
from .program_candidate_backend import (
    CANDIDATE_BACKENDS,
    program_candidate_order,
)
from .reranking import LocalCrossEncoderReranker
from .retrieval import CorpusIndex
from .run_longmemeval_retrieval import iso_date
from .run_longmemeval_tmc import (
    aggregate,
    build_turn_messages,
    turn_embedding_cache,
)
from .text import token_recall_in_union


METHOD = "tmc_program"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute frozen memory query programs on LongMemEval"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--passthrough", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--domain", default="LongMemEvalS")
    parser.add_argument("--turn-candidates-per-atom", type=int, default=15)
    parser.add_argument("--maximum-cells", type=int, default=36)
    parser.add_argument("--maximum-per-source", type=int, default=2)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument(
        "--program-reserve-words",
        type=int,
        default=300,
        help="Maximum words reserved for the program header and operand evidence.",
    )
    parser.add_argument(
        "--candidate-backend",
        choices=CANDIDATE_BACKENDS,
        default="hybrid_rrf",
        help="Candidate stream used for every compiled program operand.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument(
        "--reranker-revision",
        default="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    )
    parser.add_argument("--reranker-candidates", type=int, default=100)
    parser.add_argument("--reranker-batch-size", type=int, default=32)
    parser.add_argument(
        "--include-abstention",
        action="store_true",
        help="Include LongMemEval S abstention questions.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_map(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                if "program" not in row and row.get("memory_program"):
                    row["program"] = row["memory_program"]
                output[str(row["instance_id"])] = row
    return output


def append_bounded(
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


def merge_program(
    *,
    base: dict[str, Any],
    instance: dict[str, Any],
    messages: list[dict[str, Any]],
    support_sessions: set[int],
    answer_turns: set[int],
    program_row: dict[str, Any],
    cell_indices: list[int],
    cell_passages: list[str],
    compilation: list[dict[str, Any]],
    turn_trace: list[dict[str, Any]],
    query_latency_ms: float,
    turn_reranker_latency_ms: float,
    cell_reranker_latency_ms: float,
    cell_compiler_latency_ms: float,
    candidate_backend: str,
    dense_query_calls: int,
    maximum_words: int,
    program_reserve_words: int,
) -> dict[str, Any]:
    row = dict(base)
    row["method"] = METHOD
    program_budget = min(maximum_words, max(0, program_reserve_words))
    passages: list[str] = []
    passages, _program_words, _ = append_bounded(
        passages, serialize_program(program_row["program"]), program_budget
    )
    indices: list[int] = []
    additions: list[dict[str, Any]] = []
    for source_index, passage, trace in zip(
        cell_indices, cell_passages, compilation
    ):
        before_words = sum(len(str(item).split()) for item in passages)
        passages, _program_words, added = append_bounded(
            passages, passage, program_budget
        )
        if not added:
            break
        indices.append(int(source_index))
        additions.append(
            dict(
                trace,
                program_augmentation=True,
                compiled_words=sum(len(str(item).split()) for item in passages)
                - before_words,
            )
        )
    for source_index, passage in zip(
        base["retrieved_indices"], base["retrieved_passages"]
    ):
        passages, words_used, added = append_bounded(
            passages, str(passage), maximum_words
        )
        if not added:
            break
        indices.append(int(source_index))
    words_used = sum(len(str(item).split()) for item in passages)
    unique_indices = list(dict.fromkeys(indices))
    row["retrieved_indices"] = unique_indices
    row["retrieved_event_ids"] = [
        messages[index]["msg_node"] for index in unique_indices
    ]
    row["retrieved_session_ids"] = [
        messages[index]["raw_session_id"] for index in unique_indices
    ]
    row["retrieved_passages"] = passages
    row["evidence_words"] = words_used
    row["memory_program"] = program_row["program"]
    frozen_route = str(program_row.get("compiler_operator_route") or "")
    row["memory_query_frozen_execute"] = (
        frozen_route.startswith("execute_")
        if frozen_route
        else execute_program(program_row["program"])
    )
    row["memory_query_candidate_backend"] = candidate_backend
    row["path_compilation"] = list(base.get("path_compilation") or []) + additions
    row["selected_views"] = list(base.get("selected_views") or []) + turn_trace
    row["compiler_operator_route"] = f"program_{program_row['program']['operator']}"
    kept_set = set(unique_indices)
    kept_session_ids = {
        str(messages[index]["raw_session_id"]) for index in unique_indices
    }
    support_session_ids = {
        str(messages[index]["raw_session_id"]) for index in support_sessions
    }
    row["exact_support_hit"] = (
        float(bool(kept_set & support_sessions)) if support_sessions else None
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
        str(instance["answer"]), passages
    )
    planner_latency_ms = float(
        program_row.get("stage_latency_ms", {}).get("program_compiler") or 0.0
    )
    base_latency = dict(base.get("stage_latency_ms") or {})
    row["stage_latency_ms"] = dict(base_latency)
    row["stage_latency_ms"].update(
        {
            "program_compiler": planner_latency_ms,
            "turn_reranker": turn_reranker_latency_ms,
            "cell_reranker": cell_reranker_latency_ms,
            "compiler": cell_compiler_latency_ms,
            "selection": cell_compiler_latency_ms,
            "reranker": turn_reranker_latency_ms + cell_reranker_latency_ms,
            "retrieval": (
                float(base_latency.get("retrieval") or 0.0)
                + planner_latency_ms
                + query_latency_ms
                + turn_reranker_latency_ms
                + cell_reranker_latency_ms
                + cell_compiler_latency_ms
            ),
        }
    )
    atom_count = len(program_row["program"]["atoms"])
    base_calls = dict(base.get("stage_calls") or {})
    row["stage_calls"] = dict(base_calls)
    row["stage_calls"].update(
        {
            "dense_query_encoder": int(base_calls.get("dense_query_encoder") or 0)
            + dense_query_calls,
            "cross_encoder_reranker": int(
                base_calls.get("cross_encoder_reranker") or 0
            )
            + 2 * atom_count,
            "memory_program_compiler": 1,
            "memory_program_serialization": 1,
            "evidence_cells": len(additions),
            "generative_memory": 1,
        }
    )
    row["program_input_tokens"] = int(program_row.get("program_input_tokens") or 0)
    row["program_output_tokens"] = int(program_row.get("program_output_tokens") or 0)
    return row


def main() -> int:
    args = parse_args()
    instances = [
        item
        for item in json.loads(args.data.read_text(encoding="utf-8"))
        if args.include_abstention
        or not str(item["question_id"]).endswith("_abs")
    ]
    program_by_id = read_map(args.programs)
    base_by_id = read_map(args.passthrough)
    config = load_config(args.config)
    retrieval = config["retrieval"]
    cache_root = args.cache_root or (args.output_root / "cache")
    model = None
    content_to_embedding: dict[str, int] = {}
    global_embeddings: np.ndarray | None = None
    if args.candidate_backend != "content_bm25":
        model, content_to_embedding, global_embeddings = turn_embedding_cache(
            instances,
            cache_dir=cache_root,
            source=args.data,
            model_name=str(retrieval["dense_model"]),
            revision=str(retrieval["dense_revision"]),
            batch_size=int(retrieval["dense_batch_size"]),
            device=args.device,
        )
    reranker = LocalCrossEncoderReranker(
        args.reranker_model,
        revision=args.reranker_revision,
        device=args.device,
        batch_size=args.reranker_batch_size,
    )
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for number, instance in enumerate(instances, start=1):
        instance_id = f"LongMemEvalS/{instance['question_id']}"
        base = base_by_id[instance_id]
        program_row = program_by_id[instance_id]
        if not int(program_row["stage_calls"]["generative_memory"]):
            row = dict(base)
            row["method"] = METHOD
            row["memory_program"] = program_row["program"]
            frozen_route = str(program_row.get("compiler_operator_route") or "")
            row["memory_query_frozen_execute"] = (
                frozen_route.startswith("execute_")
                if frozen_route
                else execute_program(program_row["program"])
            )
            row["memory_query_candidate_backend"] = args.candidate_backend
            row["compiler_operator_route"] = (
                f"passthrough_{base.get('compiler_operator_route') or 'compiled'}"
            )
            row["stage_calls"] = dict(row.get("stage_calls") or {})
            row["stage_calls"]["memory_program_compiler"] = 1
            row["stage_calls"]["generative_memory"] = 0
            rows.append(row)
            continue

        messages, support_sessions, answer_turns = build_turn_messages(instance)
        local_embeddings = None
        if global_embeddings is not None:
            local_embeddings = np.stack(
                [
                    global_embeddings[content_to_embedding[str(message["content"])]]
                    for message in messages
                ]
            )
        index = CorpusIndex(
            messages,
            domain=f"LongMemEvalS-{instance['question_id']}",
            cache_dir=cache_root,
            dense_model=str(retrieval["dense_model"]),
            dense_revision=str(retrieval["dense_revision"]),
            dense_batch_size=int(retrieval["dense_batch_size"]),
            candidate_k=max(80, int(retrieval["candidate_k"])),
            rrf_k0=int(retrieval["rrf_k0"]),
            device=args.device,
        )
        if model is not None and local_embeddings is not None:
            index._dense_model = model
            index._dense_embeddings = local_embeddings
        program = program_row["program"]
        atoms = [str(value) for value in program["atoms"]]
        atom_turn_indices: list[list[int]] = []
        turn_trace: list[dict[str, Any]] = []
        query_latency_ms = 0.0
        dense_query_calls = 0
        turn_reranker_latency_ms = 0.0
        for atom_number, atom in enumerate(atoms, start=1):
            candidates = program_candidate_order(
                index, atom, "User", args.candidate_backend
            )
            query_latency_ms += candidates.latency_ms
            dense_query_calls += candidates.dense_query_calls
            result = reranker.rerank(
                atom,
                messages,
                candidates.indices[: args.reranker_candidates],
            )
            turn_reranker_latency_ms += result.latency_ms
            chosen = result.indices[: args.turn_candidates_per_atom]
            atom_turn_indices.append(chosen)
            turn_trace.extend(
                {
                    "action": "PROGRAM_RETRIEVE",
                    "atom": atom_number,
                    "node": node,
                    "rank": rank,
                    "score": result.scores[node],
                    "candidate_backend": args.candidate_backend,
                }
                for rank, node in enumerate(chosen, start=1)
            )
        cell_indices, cell_passages, _words, compilation, timing = (
            compile_program_cells(
                atoms=atoms,
                operator=str(program["operator"]),
                target=str(program["target"]),
                messages=messages,
                atom_turn_indices=atom_turn_indices,
                reranker=reranker,
                maximum_cells=args.maximum_cells,
                maximum_per_source=args.maximum_per_source,
                maximum_words=args.max_evidence_words,
            )
        )
        rows.append(
            merge_program(
                base=base,
                instance=instance,
                messages=messages,
                support_sessions=support_sessions,
                answer_turns=answer_turns,
                program_row=program_row,
                cell_indices=cell_indices,
                cell_passages=cell_passages,
                compilation=compilation,
                turn_trace=turn_trace,
                query_latency_ms=query_latency_ms,
                turn_reranker_latency_ms=turn_reranker_latency_ms,
                cell_reranker_latency_ms=timing["cell_reranker_ms"],
                cell_compiler_latency_ms=timing["cell_compiler_ms"],
                candidate_backend=args.candidate_backend,
                dense_query_calls=dense_query_calls,
                maximum_words=args.max_evidence_words,
                program_reserve_words=args.program_reserve_words,
            )
        )
        if number % 25 == 0 or number == len(instances):
            print(f"[LongMemEval memory program] {number}/{len(instances)}", flush=True)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler Program Evidence",
        "dataset": "LongMemEval-S-cleaned",
        "questions": len(rows),
        "external_api_calls": 0,
        "generative_memory_calls": sum(
            int(row["stage_calls"].get("generative_memory") or 0) for row in rows
        ),
        "candidate_backend": args.candidate_backend,
        "protocol": {
            "turn_candidates_per_atom": args.turn_candidates_per_atom,
            "maximum_cells": args.maximum_cells,
            "maximum_per_source": args.maximum_per_source,
            "maximum_evidence_words": args.max_evidence_words,
            "program_reserve_words": args.program_reserve_words,
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision,
            "candidate_backend": args.candidate_backend,
            "embedding_batch_size": int(retrieval["dense_batch_size"]),
        },
        "aggregate": {METHOD: aggregate(rows)},
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "longmemeval_program_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
