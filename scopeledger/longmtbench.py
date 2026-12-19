from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np

from .data import bounded_evidence, bounded_evidence_preserve_nodes
from .path_compiler import (
    compile_path_passages,
    uses_compiler_operations,
    uses_typed_operations,
)
from .text import token_recall_in_union


DOMAIN = "LongMTBenchPlus"
DATASET_NAME = "Long-MT-Bench+"


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _exchange_text(value: Any) -> str:
    value = _plain(value)
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def load_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    records = [_plain(row) for row in table.to_pylist()]
    return normalize_records(records)


def normalize_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for position, source in enumerate(records):
        row = _plain(source)
        sessions = [
            [_exchange_text(exchange) for exchange in session if _exchange_text(exchange)]
            for session in row["sessions"]
        ]
        questions = [str(value).strip() for value in row["questions"]]
        answers = [str(value).strip() for value in row["answers"]]
        if len(questions) != len(answers):
            raise ValueError(
                f"Conversation {row.get('conversation_id', position)} has "
                f"{len(questions)} questions and {len(answers)} answers"
            )
        normalized.append(
            {
                "conversation_id": str(row.get("conversation_id", position)),
                "sessions": sessions,
                "questions": questions,
                "answers": answers,
            }
        )
    return normalized


def load_json(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"Expected a list of conversations: {path}")
    return normalize_records(value)


def build_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    previous: str | None = None
    conversation_id = str(record["conversation_id"])
    for session_number, session in enumerate(record["sessions"], start=1):
        session_id = f"S{session_number}"
        for turn_number, exchange in enumerate(session, start=1):
            event_id = f"{conversation_id}/{session_id}/T{turn_number}"
            messages.append(
                {
                    "content": (
                        f"[Session {session_number}, turn {turn_number}]\n"
                        f"{str(exchange).strip()}"
                    ),
                    "author": "User",
                    "role": "user-assistant turn",
                    "timestamp": None,
                    "reply_to": previous,
                    "msg_node": event_id,
                    "_channel": conversation_id,
                    "raw_session_id": session_id,
                    "raw_turn_id": event_id,
                }
            )
            previous = event_id
    return messages


def question_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    conversation_id = str(record["conversation_id"])
    return [
        {
            "instance_id": f"{DOMAIN}/{conversation_id}/{number}",
            "question_id": f"{conversation_id}/{number}",
            "conversation_id": conversation_id,
            "question_number": number,
            "question": question,
            "answer": answer,
            "qtype": "long_range",
        }
        for number, (question, answer) in enumerate(
            zip(record["questions"], record["answers"]), start=1
        )
    ]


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
        for message in build_messages(record):
            content = str(message["content"])
            if content not in unique:
                unique[content] = len(contents)
                contents.append(content)
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_path = cache_dir / "LongMTBenchPlus_turn_bge_small_f16.npy"
    meta_path = cache_dir / "LongMTBenchPlus_turn_bge_small_f16.meta.json"
    expected = {
        "source_name": source.name,
        "source_size": source.stat().st_size,
        "conversations": len(records),
        "unique_turns": len(contents),
        "model": model_name,
        "revision": revision,
    }
    model = SentenceTransformer(
        model_name, revision=revision, device=device
    )
    if array_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if all(metadata.get(key) == value for key, value in expected.items()):
            return model, unique, np.asarray(
                np.load(array_path, mmap_mode="r"), dtype=np.float32
            )
    vectors = model.encode(
        contents,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float16)
    np.save(array_path, vectors)
    meta_path.write_text(
        json.dumps(expected, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return model, unique, np.asarray(
        np.load(array_path, mmap_mode="r"), dtype=np.float32
    )


def make_row(
    *,
    question_row: dict[str, Any],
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
    import time

    question = str(question_row["question"])
    compiler_started = time.perf_counter()
    compiler_enabled = method in {"tmc_retrieval", "tmc_nec"} or (
        method == "tmc" and uses_compiler_operations(question)
    )
    if compiler_enabled:
        kept, passages, words, compilation = compile_path_passages(
            row={
                "question": question,
                "asking_user_id": "User",
                "retrieved_indices": indices,
                "navigation_indices": navigation,
                "selected_views": trace,
            },
            messages=messages,
            include_navigation=True,
            resolve_time=False,
            typed_operations=uses_typed_operations(question),
            max_messages=10,
            max_words=max_evidence_words,
            max_navigation_messages=8 if method in {"tmc", "tmc_nec"} else 0,
        )
        route = "typed" if uses_typed_operations(question) else "trajectory"
    else:
        evidence_top_k = 18 if method in {
            "reranked_rag_18",
            "source_context_rag",
            "tmc",
            "tmc_node_raw",
            "com_official_common",
        } else 10
        raw_indices = list(indices) + list(navigation) if method == "tmc" else list(indices)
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
    dependency_count = sum(
        item.get("relation") == "source_dependency" for item in trace
    )
    expansion_count = sum(
        item.get("action") in {"EXPLORE", "TRAVERSE_AND_ACCUMULATE"}
        and item.get("relation") != "source_dependency"
        for item in trace
    )
    return {
        "instance_id": question_row["instance_id"],
        "question_id": question_row["question_id"],
        "domain": DOMAIN,
        "conversation_id": question_row["conversation_id"],
        "qtype": question_row["qtype"],
        "seed": seed,
        "method": method,
        "question": question,
        "asking_user_id": "User",
        "reference_answer": str(question_row["answer"]),
        "retrieved_event_ids": [messages[index]["msg_node"] for index in kept],
        "retrieved_session_ids": [messages[index]["raw_session_id"] for index in kept],
        "retrieved_indices": kept,
        "retrieved_passages": passages,
        "evidence_words": words,
        "navigation_indices": navigation,
        "navigation_event_ids": [messages[index]["msg_node"] for index in navigation],
        "exact_support_eligible": False,
        "exact_support_count": 0,
        "exact_support_hit": None,
        "all_support_recalled": None,
        "gold_union_token_recall": token_recall_in_union(
            str(question_row["answer"]), passages
        ),
        "selected_views": trace,
        "path_compilation": compilation,
        "compiler_operator_route": route,
        "stage_latency_ms": {
            "retrieval": (
                query_latency_ms
                + reranker_latency_ms
                + selection_latency_ms
                + compiler_latency_ms
            ),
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
            "source_passthrough": int(method == "tmc" and not compiler_enabled),
        },
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"queries": 0}
    return {
        "queries": len(rows),
        "support_eligible": 0,
        "support_hit": None,
        "all_support_recalled": None,
        "gold_union_token_recall": mean(
            float(row["gold_union_token_recall"]) for row in rows
        ),
        "mean_messages": mean(len(row["retrieved_indices"]) for row in rows),
        "mean_words": mean(float(row["evidence_words"]) for row in rows),
        "mean_retrieval_latency_ms": mean(
            float(row["stage_latency_ms"]["retrieval"]) for row in rows
        ),
        "mean_query_latency_ms": mean(
            float(row["stage_latency_ms"].get("query") or 0.0) for row in rows
        ),
        "mean_reranker_latency_ms": mean(
            float(row["stage_latency_ms"].get("reranker") or 0.0) for row in rows
        ),
        "mean_selection_latency_ms": mean(
            float(row["stage_latency_ms"].get("selection") or 0.0) for row in rows
        ),
        "mean_compiler_latency_ms": mean(
            float(row["stage_latency_ms"].get("compiler") or 0.0) for row in rows
        ),
    }
