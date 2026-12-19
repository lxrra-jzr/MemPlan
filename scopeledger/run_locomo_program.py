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
from .memory_program import serialize_program
from .program_candidate_backend import (
    CANDIDATE_BACKENDS,
    program_candidate_order,
)
from .reranking import LocalCrossEncoderReranker
from .retrieval import CorpusIndex
from .run_locomo_tmc import (
    build_messages,
    embedding_cache,
    evidence_ids,
    summarize,
)
from .text import token_recall_in_union


METHOD = "tmc_program"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute typed memory query programs over LoCoMo source cells"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument(
        "--passthrough",
        type=Path,
        default=Path("results/tmc_locomo_v15/retrieval/LoCoMo/tmc_retrieval.jsonl"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--turn-candidates-per-atom", type=int, default=15)
    parser.add_argument("--maximum-cells", type=int, default=36)
    parser.add_argument("--maximum-per-source", type=int, default=2)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument("--program-reserve-words", type=int, default=300)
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
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_programs(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "program" not in row and row.get("memory_program"):
                row["program"] = row["memory_program"]
            output[str(row["instance_id"])] = row
    return output


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                output[str(row["instance_id"])] = row
    return output


def compiled_row(
    *,
    conversation_id: str,
    question_number: int,
    qa: dict[str, Any],
    messages: list[dict[str, Any]],
    program_row: dict[str, Any],
    passthrough_row: dict[str, Any],
    cell_indices: list[int],
    passages: list[str],
    words: int,
    compilation: list[dict[str, Any]],
    query_latency_ms: float,
    turn_reranker_latency_ms: float,
    cell_reranker_latency_ms: float,
    cell_compiler_latency_ms: float,
    turn_trace: list[dict[str, Any]],
    candidate_backend: str,
    dense_query_calls: int,
    seed: int,
    maximum_words: int,
    program_reserve_words: int,
) -> dict[str, Any]:
    _ = conversation_id, question_number, seed, words
    row = dict(passthrough_row)
    row["method"] = METHOD
    base_passages = list(passthrough_row["retrieved_passages"])
    base_indices = [int(value) for value in passthrough_row["retrieved_indices"]]
    merged_passages: list[str] = []
    merged_indices: list[int] = []
    program_budget = min(maximum_words, max(0, program_reserve_words))
    words_used = 0
    program_header = serialize_program(program_row["program"])
    header_remaining = program_budget - words_used
    if header_remaining > 0:
        program_header = " ".join(program_header.split()[:header_remaining])
        merged_passages.append(program_header)
        words_used += len(program_header.split())
    added_compilation: list[dict[str, Any]] = []
    for source_index, passage, trace_item in zip(
        cell_indices, passages, compilation
    ):
        remaining = program_budget - words_used
        if remaining <= 0:
            break
        value = " ".join(str(passage).split()[:remaining])
        if not value:
            break
        merged_passages.append(value)
        merged_indices.append(int(source_index))
        words_used += len(value.split())
        recorded = dict(trace_item)
        recorded["compiled_words"] = len(value.split())
        recorded["program_augmentation"] = True
        added_compilation.append(recorded)
    for source_index, passage in zip(base_indices, base_passages):
        remaining = maximum_words - words_used
        if remaining <= 0:
            break
        value = " ".join(str(passage).split()[:remaining])
        if not value:
            break
        merged_passages.append(value)
        merged_indices.append(int(source_index))
        words_used += len(value.split())
    unique_indices = list(dict.fromkeys(merged_indices))
    row["retrieved_indices"] = unique_indices
    row["retrieved_event_ids"] = [
        messages[index]["raw_dia_id"] for index in unique_indices
    ]
    row["retrieved_passages"] = merged_passages
    row["evidence_words"] = words_used
    row["gold_union_token_recall"] = token_recall_in_union(
        str(qa["answer"]), merged_passages
    )
    gold_ids = evidence_ids(list(qa.get("evidence") or []))
    kept_ids = {str(messages[index]["raw_dia_id"]) for index in unique_indices}
    row["exact_support_hit"] = float(bool(gold_ids & kept_ids)) if gold_ids else None
    row["all_support_recalled"] = (
        float(gold_ids.issubset(kept_ids)) if gold_ids else None
    )
    row["selected_views"] = list(passthrough_row.get("selected_views") or []) + turn_trace
    row["path_compilation"] = list(
        passthrough_row.get("path_compilation") or []
    ) + added_compilation
    row["memory_program"] = program_row["program"]
    row["memory_query_frozen_execute"] = str(
        program_row.get("compiler_operator_route") or ""
    ).startswith("execute_")
    row["memory_query_candidate_backend"] = candidate_backend
    row["compiler_operator_route"] = (
        f"program_{str(program_row['program']['operator'])}"
    )
    program_latency_ms = float(
        program_row.get("stage_latency_ms", {}).get("program_compiler") or 0.0
    )
    base_latency = dict(passthrough_row.get("stage_latency_ms") or {})
    row["stage_latency_ms"] = dict(base_latency)
    row["stage_latency_ms"].update(
        {
            "program_compiler": program_latency_ms,
            "turn_reranker": turn_reranker_latency_ms,
            "cell_reranker": cell_reranker_latency_ms,
            "compiler": cell_compiler_latency_ms,
            "selection": cell_compiler_latency_ms,
            "reranker": turn_reranker_latency_ms + cell_reranker_latency_ms,
            "retrieval": (
                float(base_latency.get("retrieval") or 0.0)
                + program_latency_ms
                + query_latency_ms
                + turn_reranker_latency_ms
                + cell_reranker_latency_ms
                + cell_compiler_latency_ms
            ),
        }
    )
    atom_count = len(program_row["program"]["atoms"])
    base_calls = dict(passthrough_row.get("stage_calls") or {})
    row["stage_calls"] = dict(base_calls)
    row["stage_calls"].update(
        {
            "dense_query_encoder": int(base_calls.get("dense_query_encoder") or 0)
            + dense_query_calls,
            "cross_encoder_reranker": int(
                base_calls.get("cross_encoder_reranker") or 0
            )
            + 2 * atom_count,
            "trajectory_compiler": 1,
            "memory_program_compiler": 1,
            "memory_program_serialization": 1,
            "evidence_cells": len(added_compilation),
            "generative_memory": int(
                program_row.get("stage_calls", {}).get("generative_memory") or 0
            ),
        }
    )
    row["program_input_tokens"] = int(program_row.get("program_input_tokens") or 0)
    row["program_output_tokens"] = int(program_row.get("program_output_tokens") or 0)
    return row


def main() -> int:
    args = parse_args()
    records = json.loads(args.data.read_text(encoding="utf-8"))
    program_by_id = read_programs(args.programs)
    passthrough_by_id = read_rows(args.passthrough)
    config = load_config(args.config)
    retrieval = config["retrieval"]
    cache_root = args.cache_root or (args.output_root / "cache")
    model = None
    content_to_embedding: dict[str, int] = {}
    global_embeddings: np.ndarray | None = None
    if args.candidate_backend != "content_bm25":
        model, content_to_embedding, global_embeddings = embedding_cache(
            records,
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
    seed = int(config["experiment"]["seed"])
    rows: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record.get("sample_id") or conversation_number)
        messages = build_messages(record["conversation"])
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
            domain=f"LoCoMo-{conversation_id}",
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
        questions = [item for item in record["qa"] if int(item["category"]) != 5]
        for question_number, qa in enumerate(questions, start=1):
            instance_id = f"LoCoMo/{conversation_id}/{question_number}"
            program_row = program_by_id.get(instance_id)
            if program_row is None:
                raise KeyError(f"Missing memory program for {instance_id}")
            program = program_row["program"]
            if not int(
                program_row.get("stage_calls", {}).get("generative_memory") or 0
            ):
                source = passthrough_by_id.get(instance_id)
                if source is None:
                    raise KeyError(f"Missing passthrough evidence for {instance_id}")
                completed = dict(source)
                completed["method"] = METHOD
                completed["memory_program"] = program
                completed["memory_query_frozen_execute"] = str(
                    program_row.get("compiler_operator_route") or ""
                ).startswith("execute_")
                completed["memory_query_candidate_backend"] = (
                    args.candidate_backend
                )
                completed["compiler_operator_route"] = (
                    f"passthrough_{source.get('compiler_operator_route') or 'compiled'}"
                )
                completed["stage_latency_ms"] = dict(
                    completed.get("stage_latency_ms") or {}
                )
                completed["stage_latency_ms"]["program_compiler"] = 0.0
                completed["stage_calls"] = dict(completed.get("stage_calls") or {})
                completed["stage_calls"]["memory_program_compiler"] = 1
                completed["stage_calls"]["generative_memory"] = 0
                completed["program_input_tokens"] = 0
                completed["program_output_tokens"] = 0
                rows.append(completed)
                continue
            atoms = [str(value) for value in program["atoms"]]
            query_latency_ms = 0.0
            dense_query_calls = 0
            turn_reranker_latency_ms = 0.0
            atom_turn_indices: list[list[int]] = []
            turn_trace: list[dict[str, Any]] = []
            for atom_number, atom in enumerate(atoms, start=1):
                candidates = program_candidate_order(
                    index, atom, "", args.candidate_backend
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
            cell_indices, passages, words, compilation, timing = compile_program_cells(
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
            rows.append(
                compiled_row(
                    conversation_id=conversation_id,
                    question_number=question_number,
                    qa=qa,
                    messages=messages,
                    program_row=program_row,
                    passthrough_row=passthrough_by_id[instance_id],
                    cell_indices=cell_indices,
                    passages=passages,
                    words=words,
                    compilation=compilation,
                    query_latency_ms=query_latency_ms,
                    turn_reranker_latency_ms=turn_reranker_latency_ms,
                    cell_reranker_latency_ms=timing["cell_reranker_ms"],
                    cell_compiler_latency_ms=timing["cell_compiler_ms"],
                    turn_trace=turn_trace,
                    candidate_backend=args.candidate_backend,
                    dense_query_calls=dense_query_calls,
                    seed=seed,
                    maximum_words=args.max_evidence_words,
                    program_reserve_words=args.program_reserve_words,
                )
            )
        print(
            f"[LoCoMo memory program] conversation {conversation_number}/{len(records)}; "
            f"queries={len(rows)}",
            flush=True,
        )
    output_dir = args.output_root / "retrieval" / "LoCoMo"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler",
        "dataset": "LoCoMo-10",
        "questions": len(rows),
        "category_five_excluded": True,
        "inference_gold_access": False,
        "external_api_calls": 0,
        "generative_memory_calls": sum(
            row["stage_calls"]["generative_memory"] for row in rows
        ),
        "passthrough_source": str(args.passthrough),
        "passthrough_queries": sum(
            not int(row["stage_calls"]["generative_memory"]) for row in rows
        ),
        "program_queries": sum(
            bool(row["stage_calls"]["generative_memory"]) for row in rows
        ),
        "candidate_backend": args.candidate_backend,
        "protocol": {
            "turn_candidates_per_atom": args.turn_candidates_per_atom,
            "maximum_cells": args.maximum_cells,
            "maximum_per_source": args.maximum_per_source,
            "maximum_evidence_words": args.max_evidence_words,
            "dense_model": retrieval["dense_model"],
            "dense_revision": retrieval["dense_revision"],
            "embedding_batch_size": int(retrieval["dense_batch_size"]),
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision,
            "reranker_candidates": args.reranker_candidates,
            "candidate_backend": args.candidate_backend,
        },
        "aggregate": {METHOD: summarize(rows)},
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "locomo_program_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
