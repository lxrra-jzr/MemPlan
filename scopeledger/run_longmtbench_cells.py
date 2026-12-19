from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .evidence_cells import compile_evidence_cells
from .longmtbench import (
    DATASET_NAME,
    DOMAIN,
    build_messages,
    embedding_cache,
    load_json,
    make_row,
    question_rows,
    summarize,
)
from .reranking import LocalCrossEncoderReranker
from .retrieval import CorpusIndex
from .text import token_recall_in_union


METHOD = "tmc_cells"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile Long-MT-Bench+ source spans into evidence cells"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=None)
    parser.add_argument("--turn-candidates", type=int, default=30)
    parser.add_argument("--maximum-cells", type=int, default=18)
    parser.add_argument("--maximum-per-source", type=int, default=2)
    parser.add_argument("--max-evidence-words", type=int, default=900)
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


def compiled_row(
    *,
    question_row: dict[str, Any],
    messages: list[dict[str, Any]],
    cell_indices: list[int],
    passages: list[str],
    words: int,
    compilation: list[dict[str, Any]],
    query_latency_ms: float,
    turn_reranker_latency_ms: float,
    cell_reranker_latency_ms: float,
    cell_compiler_latency_ms: float,
    seed: int,
    maximum_words: int,
) -> dict[str, Any]:
    unique_indices = list(dict.fromkeys(int(value) for value in cell_indices))
    trace = [
        {"step": position, "action": "COMMIT", "node": node}
        for position, node in enumerate(unique_indices)
    ]
    row = make_row(
        question_row=question_row,
        method="reranked_rag_18",
        messages=messages,
        indices=unique_indices,
        navigation=[],
        trace=trace,
        max_evidence_words=maximum_words,
        max_words_per_turn=120,
        query_latency_ms=query_latency_ms,
        reranker_latency_ms=turn_reranker_latency_ms + cell_reranker_latency_ms,
        selection_latency_ms=cell_compiler_latency_ms,
        seed=seed,
    )
    row["method"] = METHOD
    row["retrieved_indices"] = unique_indices
    row["retrieved_event_ids"] = [
        messages[index]["msg_node"] for index in unique_indices
    ]
    row["retrieved_session_ids"] = [
        messages[index]["raw_session_id"] for index in unique_indices
    ]
    row["retrieved_passages"] = passages
    row["evidence_words"] = words
    row["gold_union_token_recall"] = token_recall_in_union(
        str(question_row["answer"]), passages
    )
    row["path_compilation"] = compilation
    row["compiler_operator_route"] = "evidence_cells"
    row["stage_latency_ms"].update(
        {
            "turn_reranker": turn_reranker_latency_ms,
            "cell_reranker": cell_reranker_latency_ms,
            "compiler": cell_compiler_latency_ms,
            "selection": cell_compiler_latency_ms,
            "reranker": turn_reranker_latency_ms + cell_reranker_latency_ms,
            "retrieval": (
                query_latency_ms
                + turn_reranker_latency_ms
                + cell_reranker_latency_ms
                + cell_compiler_latency_ms
            ),
        }
    )
    row["stage_calls"].update(
        {
            "cross_encoder_reranker": 2,
            "trajectory_compiler": 1,
            "evidence_cells": len(passages),
            "generative_memory": 0,
        }
    )
    return row


def main() -> int:
    args = parse_args()
    records = load_json(args.data)
    if args.conversation_limit is not None:
        records = records[: args.conversation_limit]
    config = load_config(args.config)
    retrieval = config["retrieval"]
    cache_root = args.cache_root or (args.output_root / "cache")
    model, content_to_embedding, global_embeddings = embedding_cache(
        records,
        cache_dir=cache_root,
        source=args.data,
        model_name=str(retrieval["dense_model"]),
        revision=str(retrieval["dense_revision"]),
        batch_size=max(8, int(retrieval["dense_batch_size"]) // 4),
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
        messages = build_messages(record)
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
        index._dense_model = model
        index._dense_embeddings = local_embeddings
        questions = question_rows(record)
        if args.question_limit is not None:
            questions = questions[: args.question_limit]
        for question_row in questions:
            question = str(question_row["question"])
            query_started = time.perf_counter()
            context = index.prepare_query(question, "User")
            query_latency_ms = (time.perf_counter() - query_started) * 1000.0
            turn_result = reranker.rerank(
                question,
                messages,
                context.hybrid_order[: args.reranker_candidates],
            )
            candidates = turn_result.indices[: args.turn_candidates]
            cell_indices, passages, words, compilation, timing = compile_evidence_cells(
                question=question,
                messages=messages,
                turn_indices=candidates,
                reranker=reranker,
                maximum_cells=args.maximum_cells,
                maximum_per_source=args.maximum_per_source,
                maximum_words=args.max_evidence_words,
            )
            rows.append(
                compiled_row(
                    question_row=question_row,
                    messages=messages,
                    cell_indices=cell_indices,
                    passages=passages,
                    words=words,
                    compilation=compilation,
                    query_latency_ms=query_latency_ms,
                    turn_reranker_latency_ms=turn_result.latency_ms,
                    cell_reranker_latency_ms=timing["cell_reranker_ms"],
                    cell_compiler_latency_ms=timing["cell_compiler_ms"],
                    seed=seed,
                    maximum_words=args.max_evidence_words,
                )
            )
        print(
            f"[{DOMAIN} cells] conversation {conversation_number}/{len(records)}; "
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
        "method": "TMC Evidence Cells",
        "dataset": DATASET_NAME,
        "questions": len(rows),
        "retrieval_ground_truth_available": False,
        "inference_gold_access": False,
        "external_api_calls": 0,
        "protocol": {
            "turn_candidates": args.turn_candidates,
            "maximum_cells": args.maximum_cells,
            "maximum_per_source": args.maximum_per_source,
            "maximum_evidence_words": args.max_evidence_words,
            "dense_model": retrieval["dense_model"],
            "dense_revision": retrieval["dense_revision"],
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision,
        },
        "aggregate": {METHOD: summarize(rows)},
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "longmtbench_cells_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
