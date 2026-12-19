from __future__ import annotations

import argparse
import copy
import json
import resource
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from dateutil import parser as date_parser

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

CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NEC trajectories and TMC on LoCoMo")
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results/tmc_locomo"))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--exclude-category-five", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--conversation-limit", type=int, default=None)
    parser.add_argument("--question-limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def session_numbers(conversation: dict[str, Any]) -> list[int]:
    numbers = []
    for key in conversation:
        match = re.fullmatch(r"session_(\d+)", key)
        if match and isinstance(conversation[key], list):
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def build_messages(conversation: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    previous: str | None = None
    for session_number in session_numbers(conversation):
        date_text = str(conversation[f"session_{session_number}_date_time"])
        timestamp = date_parser.parse(date_text, fuzzy=True).isoformat()
        for turn in conversation[f"session_{session_number}"]:
            dia_id = str(turn["dia_id"])
            image = str(turn.get("blip_caption") or "").strip()
            content = (
                f"[Conversation date: {date_text}]\n{turn['speaker']}: "
                f"{str(turn.get('text') or '').strip()}"
            )
            if image:
                content += f"\nImage description: {image}"
            messages.append(
                {
                    "content": content,
                    "author": str(turn["speaker"]),
                    "role": "participant",
                    "timestamp": timestamp,
                    "reply_to": previous,
                    "msg_node": dia_id,
                    "_channel": "private_conversation",
                    "raw_session_id": f"D{session_number}",
                    "raw_dia_id": dia_id,
                }
            )
            previous = dia_id
    return messages


def evidence_ids(values: list[Any]) -> set[str]:
    output: set[str] = set()
    for value in values:
        for piece in re.split(r"[;,]", str(value)):
            cleaned = piece.strip()
            if cleaned:
                output.add(cleaned)
    return output


def embedding_cache(
    records: list[dict[str, Any]],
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
    for record in records:
        for message in build_messages(record["conversation"]):
            content = str(message["content"])
            if content not in unique:
                unique[content] = len(contents)
                contents.append(content)
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_path = cache_dir / "LoCoMo_turn_bge_small_f16.npy"
    meta_path = cache_dir / "LoCoMo_turn_bge_small_f16.meta.json"
    expected = {
        "source_name": source.name,
        "source_size": source.stat().st_size,
        "conversations": len(records),
        "unique_turns": len(contents),
        "model": model_name,
        "revision": revision,
    }
    model = SentenceTransformer(model_name, revision=revision, device=device)
    if array_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in expected.items()):
            return model, unique, np.asarray(
                np.load(array_path, mmap_mode="r"), dtype=np.float32
            )
    encoded = model.encode(
        contents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float16)
    np.save(array_path, encoded)
    meta_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    return model, unique, np.asarray(
        np.load(array_path, mmap_mode="r"), dtype=np.float32
    )


def make_row(
    *,
    conversation_id: str,
    question_number: int,
    qa: dict[str, Any],
    method: str,
    messages: list[dict[str, Any]],
    indices: list[int],
    navigation: list[int],
    trace: list[dict[str, Any]],
    max_evidence_words: int,
    max_words_per_turn: int,
    query_latency_ms: float,
    reranker_latency_ms: float,
    selection_latency_ms: float,
    seed: int,
) -> dict[str, Any]:
    question = str(qa["question"])
    compiler_started = time.perf_counter()
    compiler_enabled = method in {"tmc_retrieval", "tmc_nec"} or (
        method == "tmc" and uses_compiler_operations(question)
    )
    if compiler_enabled:
        typed = uses_typed_operations(question)
        kept, passages, words, compilation = compile_path_passages(
            row={
                "question": question,
                "asking_user_id": "",
                "retrieved_indices": indices,
                "navigation_indices": navigation,
                "selected_views": trace,
            },
            messages=messages,
            include_navigation=True,
            resolve_time=True,
            typed_operations=typed,
            max_messages=10,
            max_words=max_evidence_words,
            max_navigation_messages=8 if method in {"tmc", "tmc_nec"} else 0,
        )
        route = "typed" if typed else "trajectory_time"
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
            list(indices) + list(navigation) if method == "tmc" else list(indices)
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
        route = "source_passthrough" if method == "tmc" else None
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
    gold_ids = evidence_ids(list(qa.get("evidence") or []))
    kept_ids = {str(messages[index]["raw_dia_id"]) for index in kept}
    dependency_count = sum(
        item.get("relation") == "source_dependency" for item in trace
    )
    expansion_count = sum(
        item.get("action") in {"EXPLORE", "TRAVERSE_AND_ACCUMULATE"}
        and item.get("relation") != "source_dependency"
        for item in trace
    )
    return {
        "instance_id": f"LoCoMo/{conversation_id}/{question_number}",
        "question_id": f"{conversation_id}/{question_number}",
        "domain": "LoCoMo",
        "conversation_id": conversation_id,
        "qtype": CATEGORY_NAMES.get(int(qa["category"]), f"category_{qa['category']}"),
        "category": int(qa["category"]),
        "seed": seed,
        "method": method,
        "question": question,
        "asking_user_id": "",
        "reference_answer": str(qa["answer"]),
        "retrieved_event_ids": [messages[index]["raw_dia_id"] for index in kept],
        "retrieved_indices": kept,
        "retrieved_passages": passages,
        "evidence_words": words,
        "navigation_indices": navigation,
        "navigation_event_ids": [messages[index]["raw_dia_id"] for index in navigation],
        "exact_support_eligible": bool(gold_ids),
        "exact_support_count": len(gold_ids),
        "exact_support_hit": float(bool(gold_ids & kept_ids)) if gold_ids else None,
        "all_support_recalled": float(gold_ids.issubset(kept_ids)) if gold_ids else None,
        "gold_union_token_recall": token_recall_in_union(str(qa["answer"]), passages),
        "selected_views": trace,
        "path_compilation": compilation,
        "compiler_operator_route": route,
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
            "source_dependency_recovery": dependency_count,
            "graph_expansion": expansion_count,
            "generative_memory": 0,
            "trajectory_compiler": int(compiler_enabled),
            "source_passthrough": int(
                method == "tmc" and not compiler_enabled
            ),
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["exact_support_eligible"]]
    return {
        "queries": len(rows),
        "support_eligible": len(eligible),
        "support_hit": mean(row["exact_support_hit"] for row in eligible),
        "all_support_recalled": mean(row["all_support_recalled"] for row in eligible),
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
    records = json.loads(args.data.read_text(encoding="utf-8"))
    if args.conversation_limit is not None:
        records = records[: args.conversation_limit]
    config = load_config(args.config)
    retrieval_config = config["retrieval"]
    model, content_to_embedding, global_embeddings = embedding_cache(
        records,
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
    seed = int(config["experiment"]["seed"])
    rows_by_method = {method: [] for method in args.methods}
    started_all = time.perf_counter()
    total_questions = 0

    for conversation_number, record in enumerate(records, start=1):
        conversation_id = str(record.get("sample_id") or conversation_number)
        messages = build_messages(record["conversation"])
        local_embeddings = np.stack(
            [global_embeddings[content_to_embedding[str(message["content"])]] for message in messages]
        )
        index = CorpusIndex(
            messages,
            domain=f"LoCoMo-{conversation_id}",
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
        questions = list(record["qa"])
        if args.exclude_category_five:
            questions = [item for item in questions if int(item["category"]) != 5]
        if args.question_limit is not None:
            questions = questions[: args.question_limit]

        for question_number, qa in enumerate(questions, start=1):
            total_questions += 1
            query_started = time.perf_counter()
            context = index.prepare_query(str(qa["question"]), "")
            query_latency_ms = (time.perf_counter() - query_started) * 1000.0
            rerank_result = (
                reranker.rerank(
                    str(qa["question"]),
                    messages,
                    context.hybrid_order[: args.reranker_candidates],
                )
                if reranker is not None
                else None
            )
            reranked_order = (
                rerank_result.indices
                if rerank_result is not None
                else context.hybrid_order
            )
            controller_context = copy.copy(context)
            reranked_set = set(reranked_order)
            controller_context.hybrid_order = list(reranked_order) + [
                index for index in context.hybrid_order if index not in reranked_set
            ]
            cache: dict[
                str, tuple[list[int], list[dict[str, Any]], list[int], float]
            ] = {}

            def trajectory(source_method: str):
                if source_method in cache:
                    return cache[source_method]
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
                cache[source_method] = (
                    chosen,
                    trace,
                    navigation,
                    selection_latency_ms,
                )
                return cache[source_method]

            full_tmc_row: dict[str, Any] | None = None
            for method in args.methods:
                if method == "tmc_node_raw":
                    if full_tmc_row is None:
                        raise ValueError(
                            "tmc_node_raw requires tmc to precede it in --methods"
                        )
                    rows_by_method[method].append(
                        make_row(
                            conversation_id=conversation_id,
                            question_number=question_number,
                            qa=qa,
                            method=method,
                            messages=messages,
                            indices=list(full_tmc_row["retrieved_indices"]),
                            navigation=[],
                            trace=list(full_tmc_row["selected_views"]),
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
                            seed=seed,
                        )
                    )
                    continue
                if method in {"tmc", "source_context_rag"}:
                    selection_started = time.perf_counter()
                    chosen = list(reranked_order[: args.top_k])
                    navigation, trace = recover_source_dependencies(
                        str(qa["question"]),
                        messages,
                        chosen,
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
                completed_row = make_row(
                        conversation_id=conversation_id,
                        question_number=question_number,
                        qa=qa,
                        method=method,
                        messages=messages,
                        indices=chosen,
                        navigation=navigation,
                        trace=trace,
                        max_evidence_words=args.max_evidence_words,
                        max_words_per_turn=args.max_words_per_turn,
                        query_latency_ms=query_latency_ms,
                        reranker_latency_ms=method_reranker_latency_ms,
                        selection_latency_ms=selection_latency_ms,
                        seed=seed,
                    )
                rows_by_method[method].append(completed_row)
                if method == "tmc":
                    full_tmc_row = completed_row
        print(
            f"[LoCoMo] compiled conversation {conversation_number}/{len(records)}; "
            f"questions={total_questions}",
            flush=True,
        )

    output_dir = args.output_root / "retrieval" / "LoCoMo"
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
        "method": "Trajectory Memory Compiler",
        "controller": "Navigation Evidence Controller",
        "dataset": "LoCoMo-10",
        "conversations": len(records),
        "questions": total_questions,
        "category_five_excluded": args.exclude_category_five,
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
            "dense_model": retrieval_config["dense_model"],
            "dense_revision": retrieval_config["dense_revision"],
            "reranker_model": args.reranker_model,
            "reranker_revision": args.reranker_revision if args.reranker_model else None,
            "reranker_candidates": args.reranker_candidates if args.reranker_model else None,
        },
        "aggregate": aggregate,
        "runtime_seconds": time.perf_counter() - started_all,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    path = args.output_root / "locomo_tmc_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
