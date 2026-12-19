from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import numpy as np
from rank_bm25 import BM25Okapi


TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)?")


def lexical_tokens(text: str) -> list[str]:
    return [value.lower().replace("’", "'") for value in TOKEN_RE.findall(text)]


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    values = text.split()
    stride = chunk_size - overlap
    return [" ".join(values[start : start + chunk_size]) for start in range(0, len(values), stride)]


def ranked_indices(scores: np.ndarray, limit: int | None = None) -> list[int]:
    values = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((np.arange(len(values)), -values)).tolist()
    return order if limit is None else order[:limit]


def reciprocal_rank_fusion(orders: Iterable[list[int]], k0: int) -> list[int]:
    fused: dict[int, float] = {}
    for order in orders:
        for rank, index in enumerate(order, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k0 + rank)
    return [index for index, _ in sorted(fused.items(), key=lambda item: (-item[1], item[0]))]


def normalized_rrf_scores(orders: Iterable[list[int]], size: int, k0: int) -> np.ndarray:
    values = np.zeros(size, dtype=np.float64)
    for order in orders:
        for rank, index in enumerate(order, start=1):
            values[index] += 1.0 / (k0 + rank)
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros(size, dtype=np.float64)
    return (values - low) / (high - low)


def bounded_passages(passages: Iterable[str], budget: int) -> list[str]:
    output: list[str] = []
    remaining = budget
    for passage in passages:
        words = str(passage).split()
        if not words or remaining <= 0:
            break
        kept = words[:remaining]
        output.append(" ".join(kept))
        remaining -= len(kept)
    return output


def centered_snippet(text: str, width: int) -> str:
    words = text.split()
    if len(words) <= width:
        return text
    start = max(0, (len(words) - width) // 2)
    return " ".join(words[start : start + width])


def choose_ordered_candidate(
    matches: list[dict[str, Any]], anchor_index: int
) -> dict[str, Any]:
    eligible = [match for match in matches if int(match["chunk_index"]) >= anchor_index]
    if not eligible:
        raise ValueError("At least one source-ordered candidate match is required")
    return max(
        eligible,
        key=lambda match: (
            float(match["score"]),
            -max(0, int(match["chunk_index"]) - anchor_index),
            -int(match["candidate_index"]),
        ),
    )


def choose_successor_feasible_anchor(
    anchor_pool: list[int],
    anchor_scores: dict[int, float],
    candidate_pools: list[list[int]],
) -> int | None:
    """Choose the highest-scoring anchor that admits a retrieved successor."""
    feasible = [
        int(anchor)
        for anchor in anchor_pool
        if any(int(candidate) >= int(anchor) for pool in candidate_pools for candidate in pool)
    ]
    if not feasible:
        return None
    return max(feasible, key=lambda value: (float(anchor_scores[value]), -value))


def align_ordered_events(
    pools: list[list[int]],
    scores: list[dict[int, float]],
    *,
    gap_penalty: float,
) -> list[int]:
    """Find the highest-scoring monotone source alignment for an event sequence."""
    if not pools or len(pools) != len(scores):
        raise ValueError("Event pools and scores must be non-empty and aligned")
    if gap_penalty < 0:
        raise ValueError("gap_penalty must be non-negative")

    states: dict[int, tuple[float, tuple[int, ...]]] = {
        int(chunk): (float(scores[0][chunk]), (int(chunk),)) for chunk in pools[0]
    }
    for pool, score_map in zip(pools[1:], scores[1:]):
        next_states: dict[int, tuple[float, tuple[int, ...]]] = {}
        for raw_chunk in pool:
            chunk = int(raw_chunk)
            transitions = []
            for previous, (value, path) in states.items():
                if previous <= chunk:
                    objective = value + float(score_map[chunk]) - gap_penalty * (chunk - previous)
                    transitions.append((objective, path + (chunk,)))
            if transitions:
                next_states[chunk] = max(transitions, key=lambda value: (value[0], tuple(-x for x in value[1])))
        if not next_states:
            raise ValueError("No monotone source alignment exists for the event sequence")
        states = next_states
    return list(max(states.values(), key=lambda value: (value[0], tuple(-x for x in value[1])))[1])


def align_ordered_score_arrays(
    scores: list[np.ndarray],
    *,
    gap_penalty: float,
) -> list[int]:
    """Globally align events over every source position in linear time per event."""
    if not scores:
        raise ValueError("At least one event score array is required")
    size = len(scores[0])
    if size == 0 or any(len(values) != size for values in scores):
        raise ValueError("Event score arrays must have one shared non-zero length")
    if gap_penalty < 0:
        raise ValueError("gap_penalty must be non-negative")

    positions = np.arange(size, dtype=np.float64)
    objective = np.asarray(scores[0], dtype=np.float64).copy()
    backpointers: list[np.ndarray] = []
    for raw_values in scores[1:]:
        adjusted = objective + gap_penalty * positions
        prefix_best = np.empty(size, dtype=np.int64)
        best = 0
        for position in range(size):
            if adjusted[position] > adjusted[best]:
                best = position
            prefix_best[position] = best
        objective = (
            np.asarray(raw_values, dtype=np.float64)
            - gap_penalty * positions
            + adjusted[prefix_best]
        )
        backpointers.append(prefix_best)

    current = int(np.argmax(objective))
    path = [current]
    for pointers in reversed(backpointers):
        current = int(pointers[current])
        path.append(current)
    return list(reversed(path))


def retrieval_input(row: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "instance_id",
        "domain",
        "context_id",
        "question",
        "previous_events",
        "anchor_event",
        "candidate_events",
        "source",
    }
    result = {key: row[key] for key in allowed}
    if "reference_answer" in result:
        raise AssertionError("Evaluation label entered retrieval input")
    return result


@dataclass
class QueryState:
    payload: dict[str, Any]
    bm25_scores: np.ndarray
    bm25_order: list[int]
    dense_scores: np.ndarray | None
    dense_order: list[int]
    hybrid_order: list[int]
    candidate_base_pools: list[list[int]]
    candidate_feasibility_pools: list[list[int]]
    anchor_pool: list[int]
    generic_rerank_scores: dict[int, float]
    candidate_base_scores: list[dict[int, float]]
    anchor_scores: dict[int, float]
    history_scores: list[np.ndarray]
    anchor_index: int | None = None
    anchor_strategy: str | None = None
    history_indices: list[int] | None = None
    candidate_ordered_pools: list[list[int]] | None = None
    candidate_ordered_scores: list[dict[int, float]] | None = None


class BookIndex:
    def __init__(
        self,
        *,
        context_id: str,
        context_path: Path,
        cache_root: Path,
        chunk_size: int,
        overlap: int,
    ) -> None:
        self.context_id = context_id
        self.context_path = context_path
        self.cache_root = cache_root
        self.chunks = chunk_words(context_path.read_text(encoding="utf-8"), chunk_size, overlap)
        self.bm25 = BM25Okapi([lexical_tokens(text) for text in self.chunks])
        self.dense_embeddings: np.ndarray | None = None
        self.query_vectors: dict[str, np.ndarray] = {}

    def lexical_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(lexical_tokens(query)), dtype=np.float32)

    def ensure_dense(self, config: dict[str, Any], model: Any) -> np.ndarray:
        if self.dense_embeddings is not None:
            return self.dense_embeddings
        cache_dir = self.cache_root / "dense"
        cache_dir.mkdir(parents=True, exist_ok=True)
        array_path = cache_dir / f"{self.context_id}_bge_small_f16.npy"
        meta_path = cache_dir / f"{self.context_id}_bge_small_f16.meta.json"
        expected = {
            "context_id": self.context_id,
            "chunks": len(self.chunks),
            "model": config["dense_model"],
            "revision": config["dense_revision"],
        }
        if array_path.exists() and meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata == expected:
                self.dense_embeddings = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
                return self.dense_embeddings
        vectors = model.encode(
            self.chunks,
            batch_size=int(config["dense_batch_size"]),
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float16)
        np.save(array_path, vectors)
        meta_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        self.dense_embeddings = np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32)
        return self.dense_embeddings

    def encode_queries(self, texts: list[str], config: dict[str, Any], model: Any) -> None:
        missing = list(dict.fromkeys(text for text in texts if text not in self.query_vectors))
        if not missing:
            return
        prefixed = [f"Represent this sentence for searching relevant passages: {text}" for text in missing]
        vectors = model.encode(
            prefixed,
            batch_size=int(config["dense_batch_size"]),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        for text, vector in zip(missing, vectors):
            self.query_vectors[text] = vector

    def dense_scores(self, query: str) -> np.ndarray:
        if self.dense_embeddings is None or query not in self.query_vectors:
            raise RuntimeError("Dense index/query preflight incomplete")
        return np.asarray(self.dense_embeddings @ self.query_vectors[query], dtype=np.float32)

    def passage(self, index: int, *, snippet_words: int | None = None, label: str = "Source") -> str:
        text = self.chunks[index]
        if snippet_words is not None:
            text = centered_snippet(text, snippet_words)
        return f"{label} [{self.context_id}/chunk_{index:05d}]:\n{text}"


def _score_pairs(cross_encoder: Any, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
    if not pairs:
        return []
    values = cross_encoder.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return [float(value) for value in values]


def _full_question_states(
    index: BookIndex,
    rows: list[dict[str, Any]],
    retrieval_config: dict[str, Any],
    *,
    methods: set[str],
    dense_model: Any | None,
    cross_encoder: Any | None,
) -> tuple[list[QueryState], dict[str, float]]:
    started = time.perf_counter()
    needs_dense = bool(methods - {"content_bm25"})
    needs_reranker = bool(methods & {"reranked_rag", "candidate_retrieval", "memory_query_compiler"})
    payloads = [retrieval_input(row) for row in rows]
    if needs_dense:
        assert dense_model is not None
        index.ensure_dense(retrieval_config, dense_model)
        dense_texts: list[str] = []
        for payload in payloads:
            dense_texts.extend(
                [payload["question"], *payload["previous_events"], *payload["candidate_events"]]
            )
        index.encode_queries(dense_texts, retrieval_config, dense_model)
    indexing_seconds = time.perf_counter() - started

    started = time.perf_counter()
    states: list[QueryState] = []
    candidate_pool_size = int(retrieval_config.get("candidate_pool_per_option", 3))
    anchor_candidates = int(retrieval_config.get("anchor_candidates", 8))
    generic_candidates = int(retrieval_config["top_k_candidates"])
    k0 = int(retrieval_config["rrf_k0"])
    for payload in payloads:
        lexical = index.lexical_scores(payload["question"])
        lexical_order = ranked_indices(lexical)
        if needs_dense:
            dense = index.dense_scores(payload["question"])
            dense_order = ranked_indices(dense)
            hybrid = reciprocal_rank_fusion(
                [lexical_order[:generic_candidates], dense_order[:generic_candidates]], k0
            )
        else:
            dense = None
            dense_order = []
            hybrid = lexical_order[:generic_candidates]
        candidate_pools: list[list[int]] = []
        candidate_feasibility_pools: list[list[int]] = []
        anchor_pool: list[int] = []
        history_scores: list[np.ndarray] = []
        if needs_reranker:
            for candidate in payload["candidate_events"]:
                candidate_lexical = ranked_indices(index.lexical_scores(candidate), generic_candidates)
                candidate_dense = ranked_indices(index.dense_scores(candidate), generic_candidates)
                candidate_fused = reciprocal_rank_fusion(
                    [candidate_lexical, candidate_dense], k0
                )
                candidate_feasibility_pools.append(candidate_fused)
                candidate_pools.append(candidate_fused[:candidate_pool_size])
            anchor_lexical = ranked_indices(index.lexical_scores(payload["anchor_event"]), generic_candidates)
            anchor_dense = ranked_indices(index.dense_scores(payload["anchor_event"]), generic_candidates)
            anchor_pool = reciprocal_rank_fusion([anchor_lexical, anchor_dense], k0)[:anchor_candidates]
            if "memory_query_compiler" in methods:
                for event in payload["previous_events"]:
                    event_lexical = ranked_indices(index.lexical_scores(event))
                    event_dense = ranked_indices(index.dense_scores(event))
                    history_scores.append(
                        normalized_rrf_scores(
                            [event_lexical, event_dense], len(index.chunks), k0
                        )
                    )
        states.append(
            QueryState(
                payload=payload,
                bm25_scores=lexical,
                bm25_order=lexical_order,
                dense_scores=dense,
                dense_order=dense_order,
                hybrid_order=hybrid,
                candidate_base_pools=candidate_pools,
                candidate_feasibility_pools=candidate_feasibility_pools,
                anchor_pool=anchor_pool,
                generic_rerank_scores={},
                candidate_base_scores=[{} for _ in payload["candidate_events"]],
                anchor_scores={},
                history_scores=history_scores,
            )
        )
    retrieval_seconds = time.perf_counter() - started

    reranker_phase1_seconds = 0.0
    reranker_phase2_seconds = 0.0
    if needs_reranker:
        assert cross_encoder is not None
        pairs: list[tuple[str, str]] = []
        keys: list[tuple[str, int, int, int]] = []
        for state_index, state in enumerate(states):
            if "reranked_rag" in methods:
                for chunk_index in state.hybrid_order[: int(retrieval_config["reranker_candidates"])]:
                    pairs.append((state.payload["question"], index.chunks[chunk_index]))
                    keys.append(("generic", state_index, -1, chunk_index))
            if methods & {"candidate_retrieval", "memory_query_compiler"}:
                for candidate_index, pool in enumerate(state.candidate_base_pools):
                    candidate = state.payload["candidate_events"][candidate_index]
                    for chunk_index in pool:
                        pairs.append((candidate, index.chunks[chunk_index]))
                        keys.append(("candidate", state_index, candidate_index, chunk_index))
            if "memory_query_compiler" in methods:
                for chunk_index in state.anchor_pool:
                    pairs.append((state.payload["anchor_event"], index.chunks[chunk_index]))
                    keys.append(("anchor", state_index, -1, chunk_index))
        started = time.perf_counter()
        values = _score_pairs(cross_encoder, pairs, int(retrieval_config["reranker_batch_size"]))
        reranker_phase1_seconds = time.perf_counter() - started
        for key, value in zip(keys, values):
            kind, state_index, candidate_index, chunk_index = key
            state = states[state_index]
            if kind == "generic":
                state.generic_rerank_scores[chunk_index] = value
            elif kind == "candidate":
                state.candidate_base_scores[candidate_index][chunk_index] = value
            else:
                state.anchor_scores[chunk_index] = value

        if "memory_query_compiler" in methods:
            second_pairs: list[tuple[str, str]] = []
            second_keys: list[tuple[int, int, int]] = []
            for state_index, state in enumerate(states):
                state.anchor_index = choose_successor_feasible_anchor(
                    state.anchor_pool,
                    state.anchor_scores,
                    state.candidate_feasibility_pools,
                )
                if state.anchor_index is None:
                    state.history_indices = align_ordered_score_arrays(
                        state.history_scores,
                        gap_penalty=float(retrieval_config.get("history_gap_penalty", 0.001)),
                    )
                    state.anchor_index = state.history_indices[-1]
                    state.anchor_strategy = "global_history_fallback"
                else:
                    state.history_indices = [state.anchor_index]
                    state.anchor_strategy = "successor_feasible_anchor"
                ordered_pools: list[list[int]] = []
                ordered_scores: list[dict[int, float]] = []
                for candidate_index, candidate in enumerate(state.payload["candidate_events"]):
                    lexical_order = ranked_indices(
                        index.lexical_scores(candidate), generic_candidates
                    )
                    dense_order = ranked_indices(
                        index.dense_scores(candidate), generic_candidates
                    )
                    fused = reciprocal_rank_fusion([lexical_order, dense_order], k0)
                    eligible = [value for value in fused if value >= state.anchor_index]
                    pool = (eligible or fused)[:candidate_pool_size]
                    ordered_pools.append(pool)
                    score_map: dict[int, float] = {}
                    for chunk_index in pool:
                        cached = state.candidate_base_scores[candidate_index].get(chunk_index)
                        if cached is None:
                            second_pairs.append((candidate, index.chunks[chunk_index]))
                            second_keys.append((state_index, candidate_index, chunk_index))
                        else:
                            score_map[chunk_index] = cached
                    ordered_scores.append(score_map)
                state.candidate_ordered_pools = ordered_pools
                state.candidate_ordered_scores = ordered_scores
            started = time.perf_counter()
            second_values = _score_pairs(
                cross_encoder, second_pairs, int(retrieval_config["reranker_batch_size"])
            )
            reranker_phase2_seconds = time.perf_counter() - started
            for key, value in zip(second_keys, second_values):
                state_index, candidate_index, chunk_index = key
                assert states[state_index].candidate_ordered_scores is not None
                states[state_index].candidate_ordered_scores[candidate_index][chunk_index] = value

    return states, {
        "dense_index_and_query_seconds": indexing_seconds,
        "lexical_and_rank_seconds": retrieval_seconds,
        "reranker_phase1_seconds": reranker_phase1_seconds,
        "reranker_phase2_seconds": reranker_phase2_seconds,
    }


def _candidate_matches(
    state: QueryState,
    *,
    ordered: bool,
) -> list[dict[str, Any]]:
    pools = state.candidate_ordered_pools if ordered else state.candidate_base_pools
    scores = state.candidate_ordered_scores if ordered else state.candidate_base_scores
    if pools is None or scores is None:
        raise RuntimeError("Candidate scoring was not prepared")
    matches = []
    for candidate_index, (pool, score_map) in enumerate(zip(pools, scores)):
        chunk_index = max(pool, key=lambda value: (score_map[value], -value))
        matches.append(
            {
                "candidate_index": candidate_index,
                "candidate": state.payload["candidate_events"][candidate_index],
                "chunk_index": chunk_index,
                "score": score_map[chunk_index],
            }
        )
    return matches


def _method_output(
    method: str,
    state: QueryState,
    index: BookIndex,
    max_words: int,
) -> tuple[list[int], list[str], dict[str, Any]]:
    if method == "content_bm25":
        order = state.bm25_order
        indices = order[:3]
        passages = bounded_passages((index.passage(value) for value in indices), max_words)
        return indices, passages, {}
    if method == "dense_bge":
        indices = state.dense_order[:3]
        passages = bounded_passages((index.passage(value) for value in indices), max_words)
        return indices, passages, {}
    if method == "hybrid_rrf":
        indices = state.hybrid_order[:3]
        passages = bounded_passages((index.passage(value) for value in indices), max_words)
        return indices, passages, {}
    if method == "reranked_rag":
        order = sorted(
            state.generic_rerank_scores,
            key=lambda value: (-state.generic_rerank_scores[value], value),
        )
        indices = order[:3]
        passages = bounded_passages((index.passage(value) for value in indices), max_words)
        return indices, passages, {"reranker_candidates": len(state.generic_rerank_scores)}
    if method == "candidate_retrieval":
        matches = _candidate_matches(state, ordered=False)
        indices = [int(match["chunk_index"]) for match in matches]
        passages = []
        for match in matches:
            candidate_number = int(match["candidate_index"]) + 1
            passages.append(
                f"Candidate {candidate_number}: {match['candidate']}\n"
                + index.passage(
                    int(match["chunk_index"]),
                    snippet_words=118,
                    label=f"Candidate {candidate_number} source match",
                )
            )
        strongest = max(matches, key=lambda value: (float(value["score"]), -int(value["candidate_index"])))
        return indices, bounded_passages(passages, max_words), {
            "candidate_matches": matches,
            "retrieval_selected_candidate": strongest["candidate"],
        }
    if method == "memory_query_compiler":
        if state.anchor_index is None or state.history_indices is None:
            raise RuntimeError("Successor program was not prepared")
        matches = _candidate_matches(state, ordered=True)
        selected = choose_ordered_candidate(matches, state.anchor_index)
        selected_index = int(selected["chunk_index"])
        program_result = (
            "Executed memory program: successor(anchor, candidates)\n"
            f"Anchor event: {state.payload['anchor_event']}\n"
            f"Selected subsequent event: {selected['candidate']}\n"
            f"Source order: chunk {state.anchor_index} -> chunk {selected_index}."
        )
        passages = bounded_passages(
            [
                program_result,
                index.passage(state.anchor_index, snippet_words=260, label="Anchor provenance"),
                index.passage(selected_index, snippet_words=420, label="Successor provenance"),
            ],
            max_words,
        )
        return [state.anchor_index, selected_index], passages, {
            "memory_program": {
                "operator": "successor",
                "anchor": state.payload["anchor_event"],
                "candidates": state.payload["candidate_events"],
                "selected_candidate": selected["candidate"],
                "anchor_chunk": state.anchor_index,
                "successor_chunk": selected_index,
                "history_chunks": state.history_indices,
                "history_order_satisfied": all(
                    left <= right
                    for left, right in zip(state.history_indices, state.history_indices[1:])
                ),
                "source_order_satisfied": selected_index >= state.anchor_index,
                "anchor_strategy": state.anchor_strategy,
            },
            "candidate_matches": matches,
            "retrieval_selected_candidate": selected["candidate"],
            "memory_query_compiler_revision": "mqc_successor_v2",
        }
    raise ValueError(f"Unknown method: {method}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen EventQA retrieval comparison")
    parser.add_argument("--config", type=Path, default=Path("configs/mqc_eventqa_transfer.json"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--merge-manifest",
        action="store_true",
        help="Merge a method-subset rerun into already complete retrieval outputs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    retrieval_config = dict(config["retrieval"])
    retrieval_config.update(config["candidate_retrieval"])
    retrieval_config.update(config["memory_query_compiler"])
    frozen_methods = list(config["retrieval"]["methods"])
    methods = list(args.methods or frozen_methods)
    unknown = sorted(set(methods) - set(frozen_methods))
    if unknown:
        raise ValueError(f"Methods outside frozen protocol: {unknown}")
    output_paths = {
        method: args.output_root / "retrieval" / "EventQA" / f"{method}.jsonl"
        for method in methods
    }
    for path in output_paths.values():
        if path.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite without --force: {path}")

    rows = read_jsonl(args.data_root / "questions.jsonl")
    if len(rows) != int(config["dataset"]["questions"]):
        raise ValueError("EventQA question-count preflight failed")
    needs_dense = bool(set(methods) - {"content_bm25"})
    needs_reranker = bool(
        set(methods) & {"reranked_rag", "candidate_retrieval", "memory_query_compiler"}
    )
    dense_model = None
    cross_encoder = None
    if needs_dense:
        from sentence_transformers import SentenceTransformer

        dense_model = SentenceTransformer(
            retrieval_config["dense_model"],
            revision=retrieval_config["dense_revision"],
            device=args.device,
        )
    if needs_reranker:
        from sentence_transformers import CrossEncoder

        cross_encoder = CrossEncoder(
            retrieval_config["reranker_model"],
            revision=retrieval_config["reranker_revision"],
            device=args.device,
            max_length=512,
            trust_remote_code=True,
        )

    started_all = time.perf_counter()
    outputs: dict[str, list[dict[str, Any]]] = {method: [] for method in methods}
    book_timings: dict[str, dict[str, float]] = {}
    context_ids = list(dict.fromkeys(str(row["context_id"]) for row in rows))
    for context_number, context_id in enumerate(context_ids, start=1):
        book_rows = [row for row in rows if row["context_id"] == context_id]
        context_path = Path(book_rows[0]["context_path"])
        index = BookIndex(
            context_id=context_id,
            context_path=context_path,
            cache_root=args.cache_root,
            chunk_size=int(config["chunking"]["chunk_words"]),
            overlap=int(config["chunking"]["overlap_words"]),
        )
        states, timings = _full_question_states(
            index,
            book_rows,
            retrieval_config,
            methods=set(methods),
            dense_model=dense_model,
            cross_encoder=cross_encoder,
        )
        book_timings[context_id] = timings | {"chunks": len(index.chunks)}
        amortized_ms = 1000.0 * sum(timings.values()) / len(book_rows)
        for source_row, state in zip(book_rows, states):
            for method in methods:
                indices, passages, extra = _method_output(
                    method,
                    state,
                    index,
                    int(retrieval_config["max_evidence_words"]),
                )
                evidence_words = sum(len(value.split()) for value in passages)
                if evidence_words > int(retrieval_config["max_evidence_words"]):
                    raise ValueError("Evidence budget violation")
                record = {
                    **state.payload,
                    "reference_answer": source_row["reference_answer"],
                    "method": method,
                    "retrieved_indices": [f"{context_id}/chunk_{value:05d}" for value in indices],
                    "retrieved_passages": passages,
                    "evidence_words": evidence_words,
                    "stage_latency_ms": {"retrieval_amortized": amortized_ms},
                    "stage_calls": {
                        "external_api": 0,
                        "dense_embedding": int(needs_dense),
                        "cross_encoder": int(
                            method in {"reranked_rag", "candidate_retrieval", "memory_query_compiler"}
                        ),
                    },
                    "chunking_revision": "eventqa_words_384_overlap_64_v1",
                    **extra,
                }
                outputs[method].append(record)
        print(
            f"completed context {context_number}/{len(context_ids)}: {context_id} "
            f"({len(index.chunks)} chunks, {len(book_rows)} questions)",
            flush=True,
        )

    for method, method_rows in outputs.items():
        if len(method_rows) != len(rows):
            raise ValueError(f"Incomplete method output: {method}")
        write_jsonl(output_paths[method], method_rows)
    manifest_path = args.output_root / "eventqa_retrieval_manifest.json"
    previous_manifest = None
    manifest_methods = methods
    if args.merge_manifest:
        if not manifest_path.exists():
            raise FileNotFoundError("--merge-manifest requires an existing retrieval manifest")
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous_manifest.get("protocol_revision") != config["protocol_revision"]:
            raise ValueError("Cannot merge retrieval manifests from different protocol revisions")
        manifest_methods = [
            method
            for method in frozen_methods
            if (args.output_root / "retrieval" / "EventQA" / f"{method}.jsonl").exists()
        ]
    manifest = {
        "status": "complete",
        "protocol_revision": config["protocol_revision"],
        "methods": manifest_methods,
        "run_methods": methods,
        "questions": len(rows),
        "contexts": len(context_ids),
        "dataset_revision": config["dataset"]["hub_revision"],
        "official_repository_revision": config["official_repository"]["revision"],
        "chunking": config["chunking"],
        "max_evidence_words": retrieval_config["max_evidence_words"],
        "dense_model": retrieval_config["dense_model"] if needs_dense else None,
        "dense_revision": retrieval_config["dense_revision"] if needs_dense else None,
        "reranker_model": retrieval_config["reranker_model"] if needs_reranker else None,
        "reranker_revision": retrieval_config["reranker_revision"] if needs_reranker else None,
        "device": args.device,
        "external_api_calls": 0,
        "reference_answer_used_by_retrieval": False,
        "runtime_seconds": time.perf_counter() - started_all,
        "book_timings": book_timings,
        "aggregate": {},
    }
    if previous_manifest is not None:
        manifest["merged_from_runtime_seconds"] = previous_manifest.get("runtime_seconds")
    for method in manifest_methods:
        method_rows = outputs.get(method)
        if method_rows is None:
            method_rows = read_jsonl(
                args.output_root / "retrieval" / "EventQA" / f"{method}.jsonl"
            )
        if len(method_rows) != len(rows):
            raise ValueError(f"Incomplete merged method output: {method}")
        selected = [row for row in method_rows if row.get("retrieval_selected_candidate") is not None]
        manifest["aggregate"][method] = {
            "queries": len(method_rows),
            "mean_evidence_words": mean(row["evidence_words"] for row in method_rows),
            "selected_candidate_accuracy": (
                mean(
                    row["retrieval_selected_candidate"].strip().lower()
                    == row["reference_answer"].strip().lower()
                    for row in selected
                )
                if selected
                else None
            ),
        }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
