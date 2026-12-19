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
from .longmtbench import (
    DATASET_NAME,
    DOMAIN,
    build_messages,
    embedding_cache,
    load_json,
    question_rows,
    summarize,
)
from .memory_program import execute_program, serialize_program
from .program_candidate_backend import CANDIDATE_BACKENDS, program_candidate_order
from .reranking import LocalCrossEncoderReranker
from .retrieval import CorpusIndex
from .text import token_recall_in_union


METHOD = "tmc_program"


def frozen_execution_route(
    program_row: dict[str, Any], program: dict[str, Any]
) -> bool:
    route = str(program_row.get("compiler_operator_route") or "")
    return route.startswith("execute_") if route else execute_program(program)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile Long-MT-Bench+ memory programs over source cells"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--passthrough", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--turn-candidates-per-atom", type=int, default=15)
    parser.add_argument("--maximum-cells", type=int, default=36)
    parser.add_argument("--maximum-per-source", type=int, default=2)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument("--program-reserve-words", type=int, default=300)
    parser.add_argument(
        "--candidate-backend", choices=CANDIDATE_BACKENDS, default="hybrid_rrf"
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument(
        "--reranker-revision",
        default="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    )
    parser.add_argument("--reranker-candidates", type=int, default=100)
    parser.add_argument("--reranker-batch-size", type=int, default=32)
    parser.add_argument("--conversation-limit", type=int, default=None)
    parser.add_argument("--question-limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["instance_id"]): row for row in rows}


def append_bounded(
    passages: list[str], value: str, maximum_words: int
) -> tuple[list[str], int, bool]:
    used = sum(len(str(item).split()) for item in passages)
    remaining = maximum_words - used
    if remaining <= 0:
        return passages, used, False
    bounded = " ".join(str(value).split()[:remaining])
    if not bounded:
        return passages, used, False
    return passages + [bounded], used + len(bounded.split()), True


def main() -> int:
    args = parse_args()
    records = load_json(args.data)
    if args.conversation_limit is not None:
        records = records[: args.conversation_limit]
    programs = read_rows(args.programs)
    passthrough = read_rows(args.passthrough)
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
    rows: list[dict[str, Any]] = []
    started_all = time.perf_counter()
    for conversation_number, record in enumerate(records, start=1):
        messages = build_messages(record)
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
            domain=f"{DOMAIN}-{record['conversation_id']}",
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
        questions = question_rows(record)
        if args.question_limit is not None:
            questions = questions[: args.question_limit]
        for question_row in questions:
            instance_id = str(question_row["instance_id"])
            program_row = programs[instance_id]
            base = passthrough[instance_id]
            program = program_row.get("program") or program_row["memory_program"]
            if not int(program_row.get("stage_calls", {}).get("generative_memory") or 0):
                completed = dict(base)
                completed["method"] = METHOD
                completed["memory_program"] = program
                completed["memory_query_frozen_execute"] = frozen_execution_route(
                    program_row, program
                )
                completed["memory_query_candidate_backend"] = args.candidate_backend
                completed["compiler_operator_route"] = (
                    f"passthrough_{base.get('compiler_operator_route') or 'compiled'}"
                )
                completed["stage_calls"] = dict(completed.get("stage_calls") or {})
                completed["stage_calls"].update(
                    {"memory_program_compiler": 1, "generative_memory": 0}
                )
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
            passages: list[str] = []
            program_budget = min(args.max_evidence_words, args.program_reserve_words)
            passages, _used, _ = append_bounded(
                passages, serialize_program(program), program_budget
            )
            kept_indices: list[int] = []
            kept_compilation: list[dict[str, Any]] = []
            for source_index, passage, trace in zip(
                cell_indices, cell_passages, compilation
            ):
                passages, _used, added = append_bounded(
                    passages, passage, program_budget
                )
                if not added:
                    break
                kept_indices.append(int(source_index))
                recorded = dict(trace)
                recorded["program_augmentation"] = True
                kept_compilation.append(recorded)
            for source_index, passage in zip(
                base["retrieved_indices"], base["retrieved_passages"]
            ):
                passages, _used, added = append_bounded(
                    passages, passage, args.max_evidence_words
                )
                if not added:
                    break
                kept_indices.append(int(source_index))
            unique_indices = list(dict.fromkeys(kept_indices))
            completed = dict(base)
            completed["method"] = METHOD
            completed["retrieved_indices"] = unique_indices
            completed["retrieved_event_ids"] = [
                messages[index]["msg_node"] for index in unique_indices
            ]
            completed["retrieved_session_ids"] = [
                messages[index]["raw_session_id"] for index in unique_indices
            ]
            completed["retrieved_passages"] = passages
            completed["evidence_words"] = sum(
                len(str(value).split()) for value in passages
            )
            completed["gold_union_token_recall"] = token_recall_in_union(
                str(question_row["answer"]), passages
            )
            completed["selected_views"] = list(base.get("selected_views") or []) + turn_trace
            completed["path_compilation"] = list(base.get("path_compilation") or []) + kept_compilation
            completed["memory_program"] = program
            completed["memory_query_frozen_execute"] = frozen_execution_route(
                program_row, program
            )
            completed["memory_query_candidate_backend"] = args.candidate_backend
            completed["compiler_operator_route"] = f"program_{program['operator']}"
            program_latency_ms = float(
                program_row.get("stage_latency_ms", {}).get("program_compiler") or 0.0
            )
            completed["stage_latency_ms"] = dict(base.get("stage_latency_ms") or {})
            completed["stage_latency_ms"].update(
                {
                    "program_compiler": program_latency_ms,
                    "turn_reranker": turn_reranker_latency_ms,
                    "cell_reranker": timing["cell_reranker_ms"],
                    "compiler": timing["cell_compiler_ms"],
                    "selection": timing["cell_compiler_ms"],
                    "reranker": turn_reranker_latency_ms + timing["cell_reranker_ms"],
                    "retrieval": (
                        float(base.get("stage_latency_ms", {}).get("retrieval") or 0.0)
                        + program_latency_ms
                        + query_latency_ms
                        + turn_reranker_latency_ms
                        + timing["cell_reranker_ms"]
                        + timing["cell_compiler_ms"]
                    ),
                }
            )
            base_calls = dict(base.get("stage_calls") or {})
            completed["stage_calls"] = base_calls
            completed["stage_calls"].update(
                {
                    "dense_query_encoder": int(base_calls.get("dense_query_encoder") or 0)
                    + dense_query_calls,
                    "cross_encoder_reranker": int(base_calls.get("cross_encoder_reranker") or 0)
                    + 2 * len(atoms),
                    "trajectory_compiler": 1,
                    "memory_program_compiler": 1,
                    "memory_program_serialization": 1,
                    "evidence_cells": len(kept_compilation),
                    "generative_memory": 1,
                }
            )
            completed["program_input_tokens"] = int(
                program_row.get("program_input_tokens") or 0
            )
            completed["program_output_tokens"] = int(
                program_row.get("program_output_tokens") or 0
            )
            rows.append(completed)
        print(
            f"[{DOMAIN} program] conversation {conversation_number}/{len(records)}; "
            f"questions={len(rows)}",
            flush=True,
        )
    output_dir = args.output_root / "retrieval" / DOMAIN
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler program evidence",
        "dataset": DATASET_NAME,
        "questions": len(rows),
        "inference_gold_access": False,
        "external_api_calls": 0,
        "generative_memory_calls": sum(
            int(row["stage_calls"].get("generative_memory") or 0) for row in rows
        ),
        "passthrough_source": str(args.passthrough),
        "candidate_backend": args.candidate_backend,
        "aggregate": {METHOD: summarize(rows)},
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "longmtbench_program_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
