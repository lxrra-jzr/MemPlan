from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .dual_state_memory import (
    DeployableMemoryGraph,
    FrozenDualStateController,
    com_chain_indices,
    run_reconstruction,
)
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
from .path_compiler import recover_source_dependencies
from .reranking import LocalCrossEncoderReranker
from .retrieval import CorpusIndex


METHODS = (
    "content_bm25",
    "dense_bge",
    "hybrid_rrf",
    "fixed_thread",
    "reranked_rag",
    "reranked_rag_18",
    "source_context_rag",
    "com_chain_common",
    "hage_path_common",
    "tmc_retrieval",
    "tmc",
)

RERANKED_METHODS = {
    "reranked_rag",
    "reranked_rag_18",
    "source_context_rag",
    "hage_path_common",
    "tmc_retrieval",
    "tmc",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the common local retrieval protocol on Long-MT-Bench+"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-evidence-words", type=int, default=900)
    parser.add_argument("--max-words-per-turn", type=int, default=120)
    parser.add_argument("--initial-candidates", type=int, default=24)
    parser.add_argument("--action-budget", type=int, default=16)
    parser.add_argument("--expansion-budget", type=int, default=4)
    parser.add_argument("--expansion-size", type=int, default=12)
    parser.add_argument("--commit-threshold", type=float, default=0.05)
    parser.add_argument("--explore-threshold", type=float, default=0.05)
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


def main() -> int:
    args = parse_args()
    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    records = load_json(args.data)
    if args.conversation_limit is not None:
        records = records[: args.conversation_limit]
    config = load_config(args.config)
    retrieval = config["retrieval"]
    model, content_to_embedding, global_embeddings = embedding_cache(
        records,
        cache_dir=args.output_root / "cache",
        source=args.data,
        model_name=str(retrieval["dense_model"]),
        revision=str(retrieval["dense_revision"]),
        batch_size=max(8, int(retrieval["dense_batch_size"]) // 4),
        device=args.device,
    )
    controller_device = args.device or (
        "cuda" if __import__("torch").cuda.is_available() else "cpu"
    )
    controller = FrozenDualStateController(args.checkpoint, device=controller_device)
    reranker = LocalCrossEncoderReranker(
        args.reranker_model,
        revision=args.reranker_revision,
        device=args.device,
        batch_size=args.reranker_batch_size,
    )
    seed = int(config["experiment"]["seed"])
    rows_by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in args.methods
    }
    started_all = time.perf_counter()
    total_questions = 0

    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record["conversation_id"])
        messages = build_messages(record)
        local_embeddings = np.stack(
            [
                global_embeddings[content_to_embedding[str(message["content"])]]
                for message in messages
            ]
        )
        index = CorpusIndex(
            messages,
            domain=f"{DOMAIN}-{conversation_id}",
            cache_dir=args.output_root / "cache",
            dense_model=str(retrieval["dense_model"]),
            dense_revision=str(retrieval["dense_revision"]),
            dense_batch_size=int(retrieval["dense_batch_size"]),
            candidate_k=max(80, int(retrieval["candidate_k"])),
            rrf_k0=int(retrieval["rrf_k0"]),
            device=args.device,
        )
        index._dense_model = model
        index._dense_embeddings = local_embeddings
        graph = DeployableMemoryGraph(messages, index)
        questions = question_rows(record)
        if args.question_limit is not None:
            questions = questions[: args.question_limit]

        for question_row in questions:
            total_questions += 1
            question = str(question_row["question"])
            query_started = time.perf_counter()
            context = index.prepare_query(question, "User")
            query_latency_ms = (time.perf_counter() - query_started) * 1000.0
            rerank_result = reranker.rerank(
                question,
                messages,
                context.hybrid_order[: args.reranker_candidates],
            )
            reranked_order = list(rerank_result.indices)
            controller_context = copy.copy(context)
            reranked_set = set(reranked_order)
            controller_context.hybrid_order = reranked_order + [
                value for value in context.hybrid_order if value not in reranked_set
            ]
            trajectory_cache: dict[
                str, tuple[list[int], list[dict[str, Any]], list[int], float]
            ] = {}

            def trajectory(
                source_method: str,
            ) -> tuple[list[int], list[dict[str, Any]], list[int], float]:
                if source_method in trajectory_cache:
                    return trajectory_cache[source_method]
                selection_started = time.perf_counter()
                if source_method in {
                    "tmc_retrieval",
                    "reranked_rag",
                    "reranked_rag_18",
                }:
                    count = 18 if source_method == "reranked_rag_18" else args.top_k
                    chosen = reranked_order[:count]
                    trace = [
                        {"step": position, "action": "COMMIT", "node": node}
                        for position, node in enumerate(chosen)
                    ]
                    navigation: list[int] = []
                elif source_method in {
                    "content_bm25",
                    "dense_bge",
                    "hybrid_rrf",
                    "fixed_thread",
                }:
                    retrieved = index.retrieve(
                        source_method, context, top_k=args.top_k
                    )
                    chosen = list(retrieved.indices)
                    trace = list(retrieved.selected_views)
                    navigation = []
                elif source_method == "com_chain_common":
                    chosen, trace = com_chain_indices(
                        context,
                        local_embeddings,
                        top_k=args.top_k,
                        candidate_count=40,
                        num_anchors=3,
                        blocking_ratio=0.5,
                    )
                    navigation = []
                else:
                    chosen, trace, state = run_reconstruction(
                        method=source_method,
                        graph=graph,
                        index=index,
                        context=controller_context,
                        controller=controller,
                        top_k=args.top_k,
                        initial_candidates=args.initial_candidates,
                        action_budget=args.action_budget,
                        expansion_budget=args.expansion_budget,
                        expansion_size=args.expansion_size,
                        commit_threshold=args.commit_threshold,
                        explore_threshold=args.explore_threshold,
                    )
                    navigation = state.navigation
                latency_ms = (time.perf_counter() - selection_started) * 1000.0
                trajectory_cache[source_method] = (
                    list(chosen),
                    list(trace),
                    list(navigation),
                    latency_ms,
                )
                return trajectory_cache[source_method]

            for method in args.methods:
                if method in {"tmc", "source_context_rag"}:
                    selection_started = time.perf_counter()
                    chosen = reranked_order[: args.top_k]
                    navigation, trace = recover_source_dependencies(
                        question, messages, chosen, maximum=8
                    )
                    selection_latency_ms = (
                        time.perf_counter() - selection_started
                    ) * 1000.0
                    if method == "source_context_rag":
                        chosen = list(chosen) + list(navigation)
                else:
                    chosen, trace, navigation, selection_latency_ms = trajectory(method)
                rows_by_method[method].append(
                    make_row(
                        question_row=question_row,
                        method=method,
                        messages=messages,
                        indices=list(chosen),
                        navigation=list(navigation),
                        trace=list(trace),
                        max_evidence_words=args.max_evidence_words,
                        max_words_per_turn=args.max_words_per_turn,
                        query_latency_ms=query_latency_ms,
                        reranker_latency_ms=(
                            rerank_result.latency_ms
                            if method in RERANKED_METHODS
                            else 0.0
                        ),
                        selection_latency_ms=selection_latency_ms,
                        seed=seed,
                    )
                )
        print(
            f"[{DOMAIN}] conversation {conversation_number}/{len(records)}; "
            f"questions={total_questions}",
            flush=True,
        )

    output_dir = args.output_root / "retrieval" / DOMAIN
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, Any] = {}
    for method, rows in rows_by_method.items():
        path = output_dir / f"{method}.jsonl"
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite without --force: {path}")
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        aggregate[method] = summarize(rows)
    manifest = {
        "status": "complete",
        "method": "Common local long term memory matrix",
        "dataset": DATASET_NAME,
        "domain": DOMAIN,
        "conversations": len(records),
        "questions": total_questions,
        "methods": list(args.methods),
        "inference_gold_access": False,
        "retrieval_ground_truth_available": False,
        "external_api_calls": 0,
        "checkpoint": str(args.checkpoint),
        "protocol": {
            "top_k": args.top_k,
            "max_evidence_words": args.max_evidence_words,
            "max_words_per_turn": args.max_words_per_turn,
            "dense_model": retrieval["dense_model"],
            "dense_revision": retrieval["dense_revision"],
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision,
            "reranker_candidates": args.reranker_candidates,
        },
        "aggregate": aggregate,
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    (args.output_root / "longmtbench_tmc_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
