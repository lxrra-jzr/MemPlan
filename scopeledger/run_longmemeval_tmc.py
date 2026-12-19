from __future__ import annotations

import argparse
import copy
import json
import resource
import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .config import load_config
from .data import bounded_evidence, bounded_evidence_preserve_nodes
from .dual_state_memory import (
    DeployableMemoryGraph,
    FrozenDualStateController,
    com_chain_indices,
    run_reconstruction,
)
from .path_compiler import (
    compile_path_passages,
    recover_source_dependencies,
    uses_compiler_operations,
    uses_typed_operations,
)
from .retrieval import CorpusIndex
from .reranking import LocalCrossEncoderReranker
from .run_longmemeval_retrieval import iso_date
from .text import token_recall_in_union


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
    "dmr_single_state",
    "dmr_dual_state",
    "tmc_retrieval",
    "tmc_nec",
    "tmc",
    "tmc_node_raw",
)

RERANKED_METHODS = {
    "reranked_rag",
    "reranked_rag_18",
    "source_context_rag",
    "hage_path_common",
    "dmr_single_state",
    "dmr_dual_state",
    "tmc_retrieval",
    "tmc_nec",
    "tmc",
    "tmc_node_raw",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run NEC trajectories and TMC on LongMemEval-S"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results/tmc_longmemeval"))
    parser.add_argument("--domain", default="LongMemEvalS")
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--exclude-abstention", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--reranker-model", default=None)
    parser.add_argument(
        "--reranker-revision", default="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    )
    parser.add_argument("--reranker-candidates", type=int, default=100)
    parser.add_argument("--reranker-batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def build_turn_messages(
    instance: dict[str, Any],
) -> tuple[list[dict[str, Any]], set[int], set[int]]:
    messages: list[dict[str, Any]] = []
    answer_turns: set[int] = set()
    answer_sessions = {str(value) for value in instance.get("answer_session_ids") or ()}
    previous: str | None = None
    question_id = str(instance["question_id"])
    for session_number, (session_id, date, session) in enumerate(
        zip(
            instance["haystack_session_ids"],
            instance["haystack_dates"],
            instance["haystack_sessions"],
        ),
        start=1,
    ):
        for turn_number, turn in enumerate(session, start=1):
            role = str(turn.get("role") or "unknown").lower()
            event_id = (
                f"{question_id}/{session_id}/{session_number:03d}/{turn_number:02d}"
            )
            index = len(messages)
            messages.append(
                {
                    "content": (
                        f"[Session date: {date}]\n{role}: "
                        f"{str(turn.get('content') or '').strip()}"
                    ),
                    "author": "User" if role == "user" else "Assistant",
                    "role": role,
                    "timestamp": iso_date(str(date)),
                    "reply_to": previous,
                    "msg_node": event_id,
                    "_channel": question_id,
                    "raw_session_id": str(session_id),
                }
            )
            if bool(turn.get("has_answer")):
                answer_turns.add(index)
            previous = event_id
    support_sessions = {
        index
        for index, message in enumerate(messages)
        if str(message["raw_session_id"]) in answer_sessions
    }
    return messages, support_sessions, answer_turns


def turn_embedding_cache(
    instances: list[dict[str, Any]],
    *,
    cache_dir: Path,
    source: Path,
    model_name: str,
    revision: str,
    batch_size: int,
    device: str | None,
) -> tuple[Any, dict[str, int], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    unique: dict[str, int] = {}
    contents: list[str] = []
    for instance in instances:
        messages, _support_sessions, _answer_turns = build_turn_messages(instance)
        for message in messages:
            content = str(message["content"])
            if content not in unique:
                unique[content] = len(contents)
                contents.append(content)
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_path = cache_dir / "LongMemEvalS_turn_bge_small_f16.npy"
    meta_path = cache_dir / "LongMemEvalS_turn_bge_small_f16.meta.json"
    expected = {
        "source_name": source.name,
        "source_size": source.stat().st_size,
        "instances": len(instances),
        "unique_turns": len(contents),
        "model": model_name,
        "revision": revision,
    }
    model = SentenceTransformer(model_name, revision=revision, device=device)
    if array_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in expected.items()):
            vectors = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
            return model, unique, vectors
    encoded = model.encode(
        contents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float16)
    np.save(array_path, encoded)
    meta_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    vectors = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
    return model, unique, vectors


def output_row(
    *,
    instance: dict[str, Any],
    method: str,
    question: str,
    messages: list[dict[str, Any]],
    indices: list[int],
    navigation: list[int],
    trace: list[dict[str, Any]],
    support_sessions: set[int],
    answer_turns: set[int],
    max_evidence_words: int,
    max_words_per_turn: int,
    query_latency_ms: float,
    reranker_latency_ms: float,
    selection_latency_ms: float,
    expansion_count: int,
    seed: int,
) -> dict[str, Any]:
    source_indices = list(indices)
    compiler_started = time.perf_counter()
    compiler_enabled = method in {"tmc_retrieval", "tmc_nec"} or (
        method == "tmc" and uses_compiler_operations(question)
    )
    if compiler_enabled:
        source = {
            "question": question,
            "asking_user_id": "User",
            "retrieved_indices": source_indices,
            "navigation_indices": navigation,
            "selected_views": trace,
        }
        typed = uses_typed_operations(question)
        kept, passages, words, compilation = compile_path_passages(
            row=source,
            messages=messages,
            include_navigation=True,
            resolve_time=True,
            typed_operations=typed,
            max_messages=10,
            max_words=max_evidence_words,
            max_navigation_messages=8 if method in {"tmc", "tmc_nec"} else 0,
        )
        compiler_route = "typed" if typed else "trajectory_time"
    else:
        evidence_top_k = (
            18
            if method in {
                "reranked_rag_18",
                "source_context_rag",
                "tmc",
                "tmc_node_raw",
                "com_official_common",
            }
            else 10
        )
        raw_indices = (
            list(source_indices) + list(navigation)
            if method == "tmc"
            else source_indices
        )
        if method == "tmc_node_raw":
            kept, passages, words = bounded_evidence_preserve_nodes(
                messages,
                raw_indices,
                top_k=evidence_top_k,
                max_words=max_evidence_words,
                max_words_per_message=max_words_per_turn,
            )
        else:
            kept, passages, words = bounded_evidence(
                messages,
                raw_indices,
                top_k=evidence_top_k,
                max_words=max_evidence_words,
                max_words_per_message=max_words_per_turn,
            )
        compilation = []
        compiler_route = "source_passthrough" if method == "tmc" else None
    compiler_latency_ms = (
        (time.perf_counter() - compiler_started) * 1000.0
        if compiler_enabled
        else 0.0
    )
    retrieval_latency_ms = (
        query_latency_ms
        + reranker_latency_ms
        + selection_latency_ms
        + compiler_latency_ms
    )

    kept_set = set(kept)
    kept_session_ids = {str(messages[index]["raw_session_id"]) for index in kept}
    support_session_ids = {
        str(messages[index]["raw_session_id"]) for index in support_sessions
    }
    row = {
        "instance_id": f"LongMemEvalS/{instance['question_id']}",
        "question_id": instance["question_id"],
        "domain": "LongMemEvalS",
        "qtype": str(instance["question_type"]),
        "seed": seed,
        "method": method,
        "question": question,
        "asking_user_id": "User",
        "reference_answer": instance["answer"],
        "question_date": instance["question_date"],
        "retrieved_event_ids": [messages[index]["msg_node"] for index in kept],
        "retrieved_session_ids": [messages[index]["raw_session_id"] for index in kept],
        "retrieved_indices": kept,
        "retrieved_passages": passages,
        "evidence_words": words,
        "navigation_indices": navigation,
        "navigation_event_ids": [messages[index]["msg_node"] for index in navigation],
        "exact_support_eligible": bool(support_sessions),
        "exact_support_count": len(support_session_ids),
        "exact_support_hit": (
            float(bool(kept_set & support_sessions)) if support_sessions else None
        ),
        "all_support_recalled": (
            float(support_session_ids.issubset(kept_session_ids))
            if support_session_ids
            else None
        ),
        "answer_turn_hit": (
            float(bool(kept_set & answer_turns)) if answer_turns else None
        ),
        "gold_union_token_recall": token_recall_in_union(
            str(instance["answer"]), passages
        ),
        "selected_views": trace,
        "path_compilation": compilation,
        "compiler_operator_route": compiler_route,
        "stage_latency_ms": {
            "retrieval": retrieval_latency_ms,
            "query": query_latency_ms,
            "reranker": reranker_latency_ms,
            "selection": selection_latency_ms,
            "compiler": compiler_latency_ms,
        },
        "stage_calls": {
            "dense_query_encoder": 1 + expansion_count,
            "cross_encoder_reranker": int(reranker_latency_ms > 0.0),
            "source_dependency_recovery": sum(
                item.get("relation") == "source_dependency" for item in trace
            ),
            "graph_expansion": expansion_count,
            "generative_memory": 0,
            "trajectory_compiler": int(compiler_enabled),
            "source_passthrough": int(
                method == "tmc" and not compiler_enabled
            ),
        },
    }
    return row


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["exact_support_eligible"]]
    turn_eligible = [row for row in rows if row["answer_turn_hit"] is not None]
    return {
        "queries": len(rows),
        "support_hit": mean(row["exact_support_hit"] for row in eligible),
        "all_support_recalled": mean(row["all_support_recalled"] for row in eligible),
        "answer_turn_hit": mean(row["answer_turn_hit"] for row in turn_eligible),
        "gold_union_token_recall": mean(row["gold_union_token_recall"] for row in rows),
        "mean_messages": mean(len(row["retrieved_indices"]) for row in rows),
        "mean_words": mean(row["evidence_words"] for row in rows),
        "mean_retrieval_latency_ms": mean(row["stage_latency_ms"]["retrieval"] for row in rows),
        "mean_query_latency_ms": mean(row["stage_latency_ms"]["query"] for row in rows),
        "mean_reranker_latency_ms": mean(row["stage_latency_ms"]["reranker"] for row in rows),
        "mean_selection_latency_ms": mean(row["stage_latency_ms"]["selection"] for row in rows),
        "mean_compiler_latency_ms": mean(row["stage_latency_ms"]["compiler"] for row in rows),
    }


def main() -> int:
    args = parse_args()
    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    config = load_config(args.config)
    retrieval_config = config["retrieval"]
    instances = json.loads(args.data.read_text(encoding="utf-8"))
    if args.exclude_abstention:
        instances = [
            item for item in instances if not str(item["question_id"]).endswith("_abs")
        ]
    if args.limit is not None:
        instances = instances[: args.limit]
    model, content_to_embedding, global_embeddings = turn_embedding_cache(
        instances,
        cache_dir=args.output_root / "cache",
        source=args.data,
        model_name=str(retrieval_config["dense_model"]),
        revision=str(retrieval_config["dense_revision"]),
        batch_size=max(8, int(retrieval_config["dense_batch_size"]) // 4),
        device=args.device,
    )
    controller_device = args.device or (
        "cuda" if __import__("torch").cuda.is_available() else "cpu"
    )
    controller = FrozenDualStateController(args.checkpoint, device=controller_device)
    reranker = (
        LocalCrossEncoderReranker(
            args.reranker_model,
            revision=args.reranker_revision,
            device=args.device,
            batch_size=args.reranker_batch_size,
        )
        if args.reranker_model
        else None
    )
    rows_by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in args.methods
    }
    started_all = time.perf_counter()
    seed = int(config["experiment"]["seed"])

    for number, instance in enumerate(instances, start=1):
        messages, support_sessions, answer_turns = build_turn_messages(instance)
        local_embeddings = np.stack(
            [global_embeddings[content_to_embedding[str(message["content"])]] for message in messages]
        )
        index = CorpusIndex(
            messages,
            domain=f"LongMemEvalS-{instance['question_id']}",
            cache_dir=args.output_root / "cache",
            dense_model=str(retrieval_config["dense_model"]),
            dense_revision=str(retrieval_config["dense_revision"]),
            dense_batch_size=int(retrieval_config["dense_batch_size"]),
            candidate_k=max(80, int(retrieval_config["candidate_k"])),
            rrf_k0=int(retrieval_config["rrf_k0"]),
            device=args.device,
        )
        index._dense_model = model
        index._dense_embeddings = local_embeddings
        graph = DeployableMemoryGraph(messages, index)
        question_date = iso_date(str(instance["question_date"]))[:10]
        question = f"As of {question_date}, {str(instance['question']).strip()}"
        query_started = time.perf_counter()
        context = index.prepare_query(question, "User")
        query_latency_ms = (time.perf_counter() - query_started) * 1000.0
        rerank_result = (
            reranker.rerank(
                question,
                messages,
                context.hybrid_order[: args.reranker_candidates],
            )
            if reranker is not None
            else None
        )
        reranked_order = (
            rerank_result.indices if rerank_result is not None else context.hybrid_order
        )
        controller_context = copy.copy(context)
        reranked_set = set(reranked_order)
        controller_context.hybrid_order = list(reranked_order) + [
            index for index in context.hybrid_order if index not in reranked_set
        ]
        trajectory_cache: dict[
            str, tuple[list[int], list[dict[str, Any]], list[int], float]
        ] = {}

        def trajectory(source_method: str):
            cached = trajectory_cache.get(source_method)
            if cached is not None:
                return cached
            selection_started = time.perf_counter()
            if source_method in {
                "tmc_retrieval",
                "reranked_rag",
                "reranked_rag_18",
            }:
                count = 18 if source_method == "reranked_rag_18" else args.top_k
                chosen = list(reranked_order[:count])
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
                retrieved = index.retrieve(source_method, context, top_k=args.top_k)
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
            selection_latency_ms = (
                time.perf_counter() - selection_started
            ) * 1000.0
            cached = (chosen, trace, navigation, selection_latency_ms)
            trajectory_cache[source_method] = cached
            return cached

        full_tmc_row: dict[str, Any] | None = None
        for method in args.methods:
            if method == "tmc_node_raw":
                if full_tmc_row is None:
                    raise ValueError(
                        "tmc_node_raw requires tmc to precede it in --methods"
                    )
                rows_by_method[method].append(
                    output_row(
                        instance=instance,
                        method=method,
                        question=question,
                        messages=messages,
                        indices=list(full_tmc_row["retrieved_indices"]),
                        navigation=[],
                        trace=list(full_tmc_row["selected_views"]),
                        support_sessions=support_sessions,
                        answer_turns=answer_turns,
                        max_evidence_words=args.max_evidence_words,
                        max_words_per_turn=args.max_words_per_turn,
                        query_latency_ms=query_latency_ms,
                        reranker_latency_ms=(
                            rerank_result.latency_ms
                            if rerank_result is not None
                            else 0.0
                        ),
                        selection_latency_ms=float(
                            full_tmc_row["stage_latency_ms"]["selection"]
                        ),
                        expansion_count=0,
                        seed=seed,
                    )
                )
                continue
            if method in {"tmc", "source_context_rag"}:
                selection_started = time.perf_counter()
                chosen = list(reranked_order[: args.top_k])
                navigation, trace = recover_source_dependencies(
                    question,
                    messages,
                    chosen,
                    asking_user="User",
                    maximum=8,
                )
                selection_latency_ms = (
                    time.perf_counter() - selection_started
                ) * 1000.0
                if method == "source_context_rag":
                    chosen = list(chosen) + list(navigation)
            else:
                source_method = (
                    "dmr_dual_state" if method == "tmc_nec" else method
                )
                chosen, trace, navigation, selection_latency_ms = trajectory(source_method)
            method_reranker_latency_ms = (
                rerank_result.latency_ms
                if rerank_result is not None and method in RERANKED_METHODS
                else 0.0
            )
            expansion_count = sum(
                item.get("action") in {"EXPLORE", "TRAVERSE_AND_ACCUMULATE"}
                and item.get("relation") != "source_dependency"
                for item in trace
            )
            completed_row = output_row(
                    instance=instance,
                    method=method,
                    question=question,
                    messages=messages,
                    indices=chosen,
                    navigation=navigation,
                    trace=trace,
                    support_sessions=support_sessions,
                    answer_turns=answer_turns,
                    max_evidence_words=args.max_evidence_words,
                    max_words_per_turn=args.max_words_per_turn,
                    query_latency_ms=query_latency_ms,
                    reranker_latency_ms=method_reranker_latency_ms,
                    selection_latency_ms=selection_latency_ms,
                    expansion_count=expansion_count,
                    seed=seed,
                )
            rows_by_method[method].append(completed_row)
            if method == "tmc":
                full_tmc_row = completed_row
        if number % 25 == 0 or number == len(instances):
            print(f"[LongMemEvalS] compiled {number}/{len(instances)}", flush=True)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for method, rows in rows_by_method.items():
        path = output_dir / f"{method}.jsonl"
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite without --force: {path}")
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[method] = aggregate(rows)

    manifest = {
        "status": "complete",
        "method": "Trajectory Memory Compiler",
        "controller": "Navigation Evidence Controller",
        "dataset": "LongMemEval-S-cleaned",
        "instances": len(instances),
        "abstention_excluded": args.exclude_abstention,
        "granularity": "individual dialogue turn",
        "inference_gold_access": False,
        "generative_memory_calls": 0,
        "checkpoint": str(args.checkpoint),
        "protocol": {
            "top_k": args.top_k,
            "max_evidence_words": args.max_evidence_words,
            "initial_candidates": args.initial_candidates,
            "action_budget": args.action_budget,
            "expansion_budget": args.expansion_budget,
            "expansion_size": args.expansion_size,
            "commit_threshold": args.commit_threshold,
            "explore_threshold": args.explore_threshold,
            "dense_model": retrieval_config["dense_model"],
            "dense_revision": retrieval_config["dense_revision"],
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision if args.reranker_model else None,
            "reranker_candidates": args.reranker_candidates if args.reranker_model else None,
        },
        "aggregate": summary,
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    manifest_path = args.output_root / "longmemeval_tmc_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
