from __future__ import annotations

import argparse
import json
import resource
import time
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from .config import load_config
from .data import bounded_evidence
from .retrieval import ALL_METHODS, CorpusIndex
from .text import token_recall_in_union


DEFAULT_METHODS = (
    "no_memory",
    "oracle",
    "content_bm25",
    "dense_bge",
    "hybrid_rrf",
    "temporal_hybrid",
    "fixed_thread",
    "scopeledger_full",
    "scopeledger_no_temporal",
    "scopeledger_no_platform",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run session retrieval on LongMemEval-cleaned")
    parser.add_argument("--config", type=Path, default=Path("configs/tmc_natural_qa.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("results/scopeledger"))
    parser.add_argument("--domain", default="LongMemEvalS")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-evidence-words", type=int, default=1800)
    parser.add_argument("--max-session-words", type=int, default=240)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--manifest-name", default="longmemeval_retrieval_manifest.json")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def iso_date(value: str) -> str:
    return datetime.strptime(value, "%Y/%m/%d (%a) %H:%M").isoformat()


def session_content(date: str, session: list[dict[str, Any]]) -> str:
    turns = "\n".join(
        f"{str(turn.get('role') or 'unknown')}: {str(turn.get('content') or '').strip()}"
        for turn in session
    )
    return f"[Session date: {date}]\n{turns}"


def build_messages(instance: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    previous: str | None = None
    question_id = str(instance["question_id"])
    for number, (session_id, date, session) in enumerate(
        zip(
            instance["haystack_session_ids"],
            instance["haystack_dates"],
            instance["haystack_sessions"],
        ),
        start=1,
    ):
        event_id = f"{question_id}/{session_id}/{number:03d}"
        messages.append(
            {
                "content": session_content(date, session),
                "author": "User",
                "role": "user-assistant session",
                "timestamp": iso_date(date),
                "reply_to": previous,
                "msg_node": event_id,
                "_channel": question_id,
                "raw_session_id": str(session_id),
            }
        )
        previous = event_id
    return messages


def embedding_cache(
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
        for date, session in zip(instance["haystack_dates"], instance["haystack_sessions"]):
            content = session_content(date, session)
            if content not in unique:
                unique[content] = len(contents)
                contents.append(content)
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_path = cache_dir / "LongMemEvalS_session_bge_small_f16.npy"
    meta_path = cache_dir / "LongMemEvalS_session_bge_small_f16.meta.json"
    expected = {
        "source_name": source.name,
        "source_size": source.stat().st_size,
        "unique_sessions": len(contents),
        "model": model_name,
        "revision": revision,
    }
    model = SentenceTransformer(model_name, revision=revision, device=device)
    vectors: np.ndarray
    if array_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in expected.items()):
            vectors = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
            return model, unique, vectors
    vectors_f16 = model.encode(
        contents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float16)
    np.save(array_path, vectors_f16)
    meta_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    vectors = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
    return model, unique, vectors


def main() -> int:
    args = parse_args()
    unknown = sorted(set(args.methods) - (set(ALL_METHODS) | {"no_memory", "oracle"}))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    config = load_config(args.config)
    retrieval_config = config["retrieval"]
    instances = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit is not None:
        instances = instances[: args.limit]
    print(f"[{args.domain}] instances={len(instances)}")
    started = time.perf_counter()
    model, content_to_embedding, global_embeddings = embedding_cache(
        instances,
        cache_dir=args.output_root / "cache",
        source=args.data,
        model_name=str(retrieval_config["dense_model"]),
        revision=str(retrieval_config["dense_revision"]),
        batch_size=max(8, int(retrieval_config["dense_batch_size"]) // 4),
        device=args.device,
    )
    rows_by_method: dict[str, list[dict[str, Any]]] = {
        method: [] for method in args.methods
    }
    seed = int(config["experiment"]["seed"])

    for number, instance in enumerate(instances, start=1):
        messages = build_messages(instance)
        local_embeddings = np.stack(
            [global_embeddings[content_to_embedding[message["content"]]] for message in messages]
        )
        index = CorpusIndex(
            messages,
            domain=f"{args.domain}-{instance['question_id']}",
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
        question_date_iso = iso_date(str(instance["question_date"]))[:10]
        question = f"As of {question_date_iso}, {str(instance['question']).strip()}"
        context = index.prepare_query(question, "User")
        support_ids = set(str(value) for value in instance.get("answer_session_ids") or ())
        support_indices = [
            idx
            for idx, message in enumerate(messages)
            if message["raw_session_id"] in support_ids
        ]
        support_set = set(support_indices)
        abstention = str(instance["question_id"]).endswith("_abs")

        for method in args.methods:
            if method == "no_memory":
                chosen: list[int] = []
                scope_prediction: dict[str, Any] = {}
                selected_views: list[dict[str, Any]] = []
                latency_ms = 0.0
            elif method == "oracle":
                chosen = support_indices[: args.top_k]
                scope_prediction = {}
                selected_views = [
                    {"view": "gold_oracle", "index": idx} for idx in chosen
                ]
                latency_ms = 0.0
            else:
                output = index.retrieve(method, context, top_k=args.top_k)
                chosen = output.indices
                scope_prediction = output.scope_prediction
                selected_views = output.selected_views
                latency_ms = output.latency_ms
            kept, passages, words = bounded_evidence(
                messages,
                chosen,
                top_k=args.top_k,
                max_words=args.max_evidence_words,
                max_words_per_message=args.max_session_words,
            )
            row = {
                "instance_id": f"{args.domain}/{instance['question_id']}",
                "question_id": instance["question_id"],
                "domain": args.domain,
                "qtype": (
                    f"{instance['question_type']}/abstention"
                    if abstention
                    else instance["question_type"]
                ),
                "seed": seed,
                "method": method,
                "question": question,
                "asking_user_id": "User",
                "reference_answer": instance["answer"],
                "question_date": instance["question_date"],
                "retrieved_event_ids": [messages[idx]["msg_node"] for idx in kept],
                "retrieved_session_ids": [messages[idx]["raw_session_id"] for idx in kept],
                "retrieved_indices": kept,
                "retrieved_passages": passages,
                "evidence_words": words,
                "exact_support_eligible": bool(support_set),
                "exact_support_count": len(support_set),
                "exact_support_hit": (
                    float(bool(support_set & set(kept))) if support_set else None
                ),
                "all_support_recalled": (
                    float(support_set.issubset(set(kept))) if support_set else None
                ),
                "gold_union_token_recall": token_recall_in_union(
                    str(instance["answer"]),
                    [str(messages[idx].get("content") or "") for idx in kept],
                ),
                "scope_prediction": scope_prediction,
                "selected_views": selected_views,
                "stage_latency_ms": {"retrieval": latency_ms},
                "stage_calls": {
                    "dense_query_encoder": int(method not in {"no_memory", "oracle"}),
                    "generative_memory": 0,
                    "oracle_access": int(method == "oracle"),
                },
            }
            rows_by_method[method].append(row)
        if number % 25 == 0 or number == len(instances):
            print(f"[{args.domain}] retrieved {number}/{len(instances)}", flush=True)

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate: dict[str, Any] = {}
    for method, rows in rows_by_method.items():
        path = output_dir / f"{method}.jsonl"
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite without --force: {path}")
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        eligible = [row for row in rows if row["exact_support_eligible"]]
        aggregate[method] = {
            "queries": len(rows),
            "support_eligible": len(eligible),
            "support_hit_at_k": mean(row["exact_support_hit"] for row in eligible),
            "all_support_recall_at_k": mean(row["all_support_recalled"] for row in eligible),
            "gold_union_token_recall": mean(row["gold_union_token_recall"] for row in rows),
            "mean_retrieval_latency_ms": mean(row["stage_latency_ms"]["retrieval"] for row in rows),
        }
    manifest = {
        "status": "complete",
        "evaluation_type": "official_ground_truth_session_retrieval_plus_local_reader",
        "dataset": "LongMemEval-S-cleaned",
        "license": "MIT",
        "source_file": str(args.data),
        "source_size": args.data.stat().st_size,
        "dense_device": args.device or "auto",
        "instances": len(instances),
        "methods": list(args.methods),
        "top_k": args.top_k,
        "max_evidence_words": args.max_evidence_words,
        "max_session_words": args.max_session_words,
        "privileged_metadata_in_main_methods": False,
        "oracle_is_upper_bound_only": True,
        "aggregate": aggregate,
        "runtime_seconds": time.perf_counter() - started,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    }
    path = args.output_root / args.manifest_name
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
