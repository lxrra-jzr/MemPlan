from __future__ import annotations

import bisect
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn

from .metrics import is_abstention_reference
from .retrieval import QueryContext, CorpusIndex, _decision_score, _safe_time, _update_score
from .text import DATE_RE, URL_RE, content_tokens, normalized, reciprocal_rank_fusion, tokens, top_indices


# These methods are produced by run_dual_state_memory.py rather than
# CorpusIndex.retrieve().  Keeping the names here lets the common QA runner
# recognize their retrieval artifacts without pretending that they are static
# CorpusIndex modes.
TRAJECTORY_METHODS = (
    "com_chain_common",
    "hage_path_common",
    "dmr_direct",
    "dmr_single_state",
    "dmr_dual_state",
    "pcm_endpoint_only",
    "pcm_no_time",
    "pcm_full",
    "pcm_typed",
    "pcm_routed",
)

RELATIONS = (
    "initial",
    "reply",
    "author",
    "channel_time",
    "mention",
    "cue_sparse",
    "cue_dense",
)
RELATION_TO_INDEX = {name: index for index, name in enumerate(RELATIONS)}

MENTION_RE = re.compile(r"@?(User_\d+)", re.I)
WEEKDAY_TO_INDEX = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
}


@dataclass(frozen=True)
class FrontierNode:
    index: int
    depth: int = 0
    parent: int | None = None
    relations: tuple[str, ...] = ("initial",)


@dataclass
class ReconstructionState:
    navigation: list[int] = field(default_factory=list)
    evidence: list[int] = field(default_factory=list)
    frontier: dict[int, FrontierNode] = field(default_factory=dict)
    consumed: set[int] = field(default_factory=set)
    expanded: set[int] = field(default_factory=set)
    trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class PolicyScores:
    answer: float
    navigation: float


@dataclass(frozen=True)
class ControllerExample:
    domain: str
    instance_id: str
    question: str
    asking_user: str
    node_index: int
    node_id: str
    depth: int
    relations: tuple[str, ...]
    answer_target: float
    navigation_target: float
    target_utility: float
    unlocked_utility: float
    scalars: tuple[float, ...]


def answer_support_utility(reference: str, passage: str) -> float:
    """Deterministic training-only evidence utility in [0, 1].

    It never runs at evaluation time.  Exact dates/URLs and complete short
    answers receive strict credit; longer answers use content-token coverage
    with a phrase-match bonus.  Abstention references deliberately provide no
    positive memory target.
    """

    if is_abstention_reference(reference):
        return 0.0
    ref_norm = normalized(reference)
    passage_norm = normalized(passage)
    if not ref_norm or not passage_norm:
        return 0.0

    ref_dates = DATE_RE.findall(reference)
    if ref_dates:
        return float(set(ref_dates).issubset(set(DATE_RE.findall(passage))))
    ref_urls = [item.rstrip(".,;)") for item in URL_RE.findall(reference)]
    if ref_urls:
        passage_urls = [item.rstrip(".,;)") for item in URL_RE.findall(passage)]
        return float(set(ref_urls).issubset(set(passage_urls)))

    ref_tokens = content_tokens(reference)
    passage_tokens = set(content_tokens(passage))
    if not ref_tokens:
        return 0.0
    coverage = sum(token in passage_tokens for token in set(ref_tokens)) / len(set(ref_tokens))
    phrase = float(ref_norm in passage_norm)
    if len(ref_tokens) <= 8:
        return max(phrase, coverage if coverage == 1.0 else 0.6 * coverage)
    return min(1.0, max(phrase, coverage))


def resolved_relative_dates(text: str, timestamp: str) -> set[str]:
    """Resolve common operational deadline expressions against message time."""
    try:
        base = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return set(DATE_RE.findall(text))
    lower = str(text).lower()
    dates = set(DATE_RE.findall(text))
    if re.search(r"\b(?:today|tonight)\b", lower):
        dates.add(base.isoformat())
    if re.search(r"\btomorrow\b", lower):
        dates.add((base + timedelta(days=1)).isoformat())
    if re.search(r"\bday after tomorrow\b", lower):
        dates.add((base + timedelta(days=2)).isoformat())

    for match in re.finditer(
        r"\b(?:(next|this|last)\s+)?"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        lower,
    ):
        modifier, weekday = match.groups()
        target = WEEKDAY_TO_INDEX[weekday]
        if modifier == "last":
            delta = -((base.weekday() - target) % 7 or 7)
        elif modifier == "next":
            delta = (target - base.weekday()) % 7 or 7
        else:
            delta = (target - base.weekday()) % 7
        dates.add((base + timedelta(days=delta)).isoformat())

    if re.search(r"\b(?:end of (?:the )?week|week'?s end)\b", lower):
        dates.add((base + timedelta(days=(4 - base.weekday()) % 7)).isoformat())
    for match in re.finditer(
        r"\b(?:in|within|by)\s+(\d+|one|two|three|four|five|six|seven)\s+days?\b",
        lower,
    ):
        raw = match.group(1)
        days = int(raw) if raw.isdigit() else NUMBER_WORDS[raw]
        dates.add((base + timedelta(days=days)).isoformat())
    return dates


TEMPORAL_QUERY_TERMS = {
    "date",
    "deadline",
    "due",
    "yyyy",
    "mm",
    "dd",
    "when",
    "completed",
    "complete",
}


def message_support_utility(
    reference: str, message: dict[str, Any], question: str = ""
) -> float:
    content = str(message.get("content") or "")
    ref_dates = set(DATE_RE.findall(reference))
    if ref_dates:
        resolved = resolved_relative_dates(content, str(message.get("timestamp") or ""))
        if not ref_dates.issubset(resolved):
            return 0.0
        if question:
            query_terms = set(content_tokens(question)) - TEMPORAL_QUERY_TERMS
            passage_terms = set(content_tokens(content))
            if len(query_terms & passage_terms) < min(2, len(query_terms)):
                return 0.0
        return 1.0
    return answer_support_utility(reference, content)


def evidence_set_utility(reference: str, passages: Iterable[str]) -> float:
    """Smooth answer coverage for a set of committed evidence messages."""
    if is_abstention_reference(reference):
        return 0.0
    joined = "\n".join(str(passage) for passage in passages if passage)
    ref_norm = normalized(reference)
    joined_norm = normalized(joined)
    if not ref_norm or not joined_norm:
        return 0.0

    ref_dates = set(DATE_RE.findall(reference))
    if ref_dates:
        return len(ref_dates & set(DATE_RE.findall(joined))) / len(ref_dates)
    ref_urls = {item.rstrip(".,;)") for item in URL_RE.findall(reference)}
    if ref_urls:
        found_urls = {item.rstrip(".,;)") for item in URL_RE.findall(joined)}
        return len(ref_urls & found_urls) / len(ref_urls)

    ref_terms = set(content_tokens(reference))
    if not ref_terms:
        return 0.0
    found_terms = set(content_tokens(joined))
    coverage = len(ref_terms & found_terms) / len(ref_terms)
    return min(1.0, max(float(ref_norm in joined_norm), coverage))


class DeployableMemoryGraph:
    """Graph over platform-observable message fields only.

    The graph uses reply links, local author/channel trajectories, and explicit
    user mentions.  Cue-conditioned sparse/dense edges are generated lazily by
    `expand`, so a bridge node can reveal evidence not present in the initial
    query ranking.
    """

    def __init__(self, messages: list[dict[str, Any]], index: CorpusIndex) -> None:
        self.messages = messages
        self.index = index
        self.adjacency: list[dict[int, set[str]]] = [defaultdict(set) for _ in messages]
        self.timestamps = np.asarray([_safe_time(row.get("timestamp")) for row in messages])
        self._expansion_cache: dict[
            tuple[str, int, int, int, bool], tuple[FrontierNode, ...]
        ] = {}
        self._build_structural_edges()

    def _link(self, left: int, right: int, relation: str) -> None:
        if left == right or not (0 <= left < len(self.messages)) or not (0 <= right < len(self.messages)):
            return
        self.adjacency[left][right].add(relation)
        self.adjacency[right][left].add(relation)

    def _build_structural_edges(self) -> None:
        node_to_index = {
            str(row.get("msg_node") or ""): index
            for index, row in enumerate(self.messages)
            if row.get("msg_node")
        }
        for index, row in enumerate(self.messages):
            parent = node_to_index.get(str(row.get("reply_to") or ""))
            if parent is not None:
                self._link(index, parent, "reply")

        by_author: dict[str, list[int]] = defaultdict(list)
        by_channel: dict[str, list[int]] = defaultdict(list)
        by_channel_author: dict[tuple[str, str], list[int]] = defaultdict(list)
        for index, row in enumerate(self.messages):
            author = str(row.get("author") or "")
            channel = str(row.get("_channel") or "")
            if author:
                by_author[author].append(index)
            if channel:
                by_channel[channel].append(index)
            if author and channel:
                by_channel_author[(channel, author)].append(index)

        def connect_local(groups: Iterable[list[int]], relation: str, radius: int) -> None:
            for group in groups:
                ordered = sorted(group, key=lambda idx: (self.timestamps[idx], idx))
                for position, left in enumerate(ordered):
                    for offset in range(1, radius + 1):
                        if position + offset < len(ordered):
                            self._link(left, ordered[position + offset], relation)

        connect_local(by_author.values(), "author", radius=1)
        connect_local(by_channel_author.values(), "author", radius=2)
        connect_local(by_channel.values(), "channel_time", radius=1)

        # A mention links to the nearest authored message in the same channel.
        # This is bounded and avoids the all-to-all author clique used by many
        # naive group-memory graphs.
        for index, row in enumerate(self.messages):
            channel = str(row.get("_channel") or "")
            for mentioned in {value for value in MENTION_RE.findall(str(row.get("content") or ""))}:
                candidates = by_channel_author.get((channel, mentioned), [])
                if not candidates:
                    candidates = by_author.get(mentioned, [])
                if not candidates:
                    continue
                ordered = sorted(candidates, key=lambda idx: (self.timestamps[idx], idx))
                times = [self.timestamps[idx] for idx in ordered]
                position = bisect.bisect_left(times, self.timestamps[index])
                nearest = []
                if position < len(ordered):
                    nearest.append(ordered[position])
                if position:
                    nearest.append(ordered[position - 1])
                if nearest:
                    target = min(nearest, key=lambda idx: (abs(self.timestamps[idx] - self.timestamps[index]), idx))
                    self._link(index, target, "mention")

    def high_information_cues(self, node_index: int, question: str, limit: int = 7) -> list[str]:
        question_terms = set(content_tokens(question))
        candidates = []
        seen = set()
        for token in content_tokens(str(self.messages[node_index].get("content") or "")):
            if token in seen or token in question_terms or len(token) < 3:
                continue
            seen.add(token)
            idf = float(self.index.content_index.idf.get(token, 0.0))
            specificity = idf + 0.8 * float(bool(re.search(r"\d|_", token)))
            candidates.append((specificity, token))
        return [token for _, token in sorted(candidates, key=lambda pair: (-pair[0], pair[1]))[:limit]]

    def expanded_query(self, node_index: int, question: str) -> str:
        return " ".join([question, *self.high_information_cues(node_index, question)]).strip()

    def expand_many(
        self,
        context: QueryContext,
        anchors: list[int],
        *,
        limit: int = 14,
        structural_limit: int = 6,
        dense: bool = True,
    ) -> dict[int, list[FrontierNode]]:
        """Batch the encoder work used by several training-time expansions."""
        if dense:
            self.index.dense_scores_batch(
                [self.expanded_query(anchor, context.question) for anchor in anchors]
            )
        return {
            anchor: self.expand(
                context,
                anchor,
                limit=limit,
                structural_limit=structural_limit,
                dense=dense,
            )
            for anchor in anchors
        }

    def expand(
        self,
        context: QueryContext,
        anchor: int,
        *,
        limit: int = 14,
        structural_limit: int = 6,
        dense: bool = True,
    ) -> list[FrontierNode]:
        cache_key = (context.question, anchor, limit, structural_limit, dense)
        cached = self._expansion_cache.get(cache_key)
        if cached is not None:
            return list(cached)
        structural = sorted(
            self.adjacency[anchor].items(),
            key=lambda item: (
                -max(context.dense_scores[item[0]], context.lexical_scores[item[0]]),
                item[0],
            ),
        )[:structural_limit]

        expanded_query = self.expanded_query(anchor, context.question)
        sparse_scores = np.asarray(
            self.index.content_index.get_scores(tokens(expanded_query)), dtype=np.float32
        )
        sparse_order = top_indices(sparse_scores, max(40, limit * 4))
        rankings: list[list[int]] = [sparse_order]
        dense_order: list[int] = []
        if dense:
            dense_scores = self.index.dense_scores_for(expanded_query)
            dense_order = top_indices(dense_scores, max(40, limit * 4))
            rankings.append(dense_order)
        fused = reciprocal_rank_fusion(rankings, self.index.rrf_k0)
        cue_order = [idx for idx, _ in sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))]

        output: list[FrontierNode] = []
        seen = {anchor}
        for node_index, relations in structural:
            if node_index in seen:
                continue
            seen.add(node_index)
            output.append(
                FrontierNode(
                    node_index,
                    depth=1,
                    parent=anchor,
                    relations=tuple(sorted(relations)),
                )
            )
        sparse_set = set(sparse_order[: max(40, limit * 4)])
        dense_set = set(dense_order[: max(40, limit * 4)])
        for node_index in cue_order:
            if node_index in seen:
                continue
            relations = []
            if node_index in sparse_set:
                relations.append("cue_sparse")
            if node_index in dense_set:
                relations.append("cue_dense")
            seen.add(node_index)
            output.append(
                FrontierNode(
                    node_index,
                    depth=1,
                    parent=anchor,
                    relations=tuple(relations),
                )
            )
            if len(output) >= limit:
                break
        result = tuple(output[:limit])
        self._expansion_cache[cache_key] = result
        return list(result)


def relation_vector(relations: Iterable[str]) -> np.ndarray:
    vector = np.zeros(len(RELATIONS), dtype=np.float32)
    for relation in relations:
        position = RELATION_TO_INDEX.get(relation)
        if position is not None:
            vector[position] = 1.0
    return vector


def rank_lookup(order: list[int]) -> dict[int, int]:
    return {index: rank for rank, index in enumerate(order, start=1)}


def _safe_rank_score(lookup: dict[int, int], index: int, candidate_k: int) -> float:
    return 1.0 / float(lookup.get(index, candidate_k + 1))


def controller_scalars(
    index: CorpusIndex,
    context: QueryContext,
    frontier: FrontierNode,
    state: ReconstructionState,
) -> np.ndarray:
    node = frontier.index
    row = index.messages[node]
    q_terms = set(content_tokens(context.question))
    m_terms = set(content_tokens(str(row.get("content") or "")))
    union = len(q_terms | m_terms)
    lexical_rank = rank_lookup(context.lexical_order)
    dense_rank = rank_lookup(context.dense_order)
    platform_rank = rank_lookup(context.platform_order)
    hybrid_rank = rank_lookup(context.hybrid_order)
    timestamp_values = index.timestamps
    low = float(timestamp_values.min()) if len(timestamp_values) else 0.0
    span = max(1.0, float(timestamp_values.max()) - low) if len(timestamp_values) else 1.0
    content = str(row.get("content") or "")
    mentioned = {value.lower() for value in MENTION_RE.findall(content)}
    return np.concatenate(
        [
            np.asarray(
                [
                    float(context.dense_scores[node]),
                    math.log1p(max(0.0, float(context.lexical_scores[node]))),
                    math.log1p(max(0.0, float(context.platform_scores[node]))),
                    _safe_rank_score(lexical_rank, node, index.candidate_k),
                    _safe_rank_score(dense_rank, node, index.candidate_k),
                    _safe_rank_score(platform_rank, node, index.candidate_k),
                    _safe_rank_score(hybrid_rank, node, index.candidate_k),
                    len(q_terms & m_terms) / max(1, union),
                    math.log1p(len(tokens(content))),
                    float(str(row.get("author") or "") == context.asking_user),
                    float(context.asking_user.lower() in mentioned if context.asking_user else False),
                    float(bool(row.get("reply_to"))),
                    float(_decision_score(content)),
                    float(_update_score(content)),
                    (float(index.timestamps[node]) - low) / span,
                    min(1.0, frontier.depth / 3.0),
                    min(1.0, len(state.evidence) / 8.0),
                    min(1.0, len(state.navigation) / 4.0),
                    float(context.scope.owner_scoped),
                    float(context.scope.group_scoped),
                    float(context.scope.current_state),
                    float(context.scope.needs_thread),
                    float(context.scope.needs_multiple_evidence),
                    float(context.scope.audience_scoped),
                ],
                dtype=np.float32,
            ),
            relation_vector(frontier.relations),
        ]
    )


class DualStateValueNetwork(nn.Module):
    """Two value heads over separate navigation and answer states."""

    def __init__(self, embedding_dim: int = 384, scalar_dim: int = 31, hidden_dim: int = 128) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.scalar_dim = scalar_dim
        self.hidden_dim = hidden_dim
        projection_dim = 64
        self.query_projection = nn.Linear(embedding_dim, projection_dim)
        self.node_projection = nn.Linear(embedding_dim, projection_dim)
        self.evidence_projection = nn.Linear(embedding_dim, projection_dim)
        self.navigation_projection = nn.Linear(embedding_dim, projection_dim)
        joint_dim = projection_dim * 8 + scalar_dim
        self.shared = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.answer_head = nn.Linear(hidden_dim, 1)
        self.navigation_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        query: torch.Tensor,
        node: torch.Tensor,
        evidence_state: torch.Tensor,
        navigation_state: torch.Tensor,
        scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = torch.tanh(self.query_projection(query))
        m = torch.tanh(self.node_projection(node))
        e = torch.tanh(self.evidence_projection(evidence_state))
        n = torch.tanh(self.navigation_projection(navigation_state))
        features = torch.cat(
            [q, m, q * m, torch.abs(q - m), e, n, m * e, m * n, scalars], dim=-1
        )
        hidden = self.shared(features)
        return self.answer_head(hidden).squeeze(-1), self.navigation_head(hidden).squeeze(-1)


def state_embedding(embeddings: np.ndarray, indices: list[int], embedding_dim: int) -> np.ndarray:
    if not indices:
        return np.zeros(embedding_dim, dtype=np.float32)
    return np.asarray(embeddings[np.asarray(indices, dtype=np.int64)].mean(axis=0), dtype=np.float32)


class FrozenDualStateController:
    def __init__(self, checkpoint_path: Path, device: str = "cpu") -> None:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = checkpoint["model_config"]
        self.model = DualStateValueNetwork(**config)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(device).eval()
        self.device = torch.device(device)
        self.scalar_mean = np.asarray(checkpoint["scalar_mean"], dtype=np.float32)
        self.scalar_std = np.asarray(checkpoint["scalar_std"], dtype=np.float32)
        self.metadata = dict(checkpoint.get("metadata") or {})

    def score(
        self,
        *,
        embeddings: np.ndarray,
        query_embedding: np.ndarray,
        nodes: list[int],
        evidence: list[int],
        navigation: list[int],
        scalars: np.ndarray,
    ) -> list[PolicyScores]:
        if not nodes:
            return []
        embedding_dim = int(embeddings.shape[1])
        evidence_vector = state_embedding(embeddings, evidence, embedding_dim)
        navigation_vector = state_embedding(embeddings, navigation, embedding_dim)
        normalized_scalars = (scalars - self.scalar_mean) / self.scalar_std
        count = len(nodes)
        with torch.inference_mode():
            answer_logits, navigation_logits = self.model(
                torch.as_tensor(np.repeat(query_embedding[None, :], count, axis=0), device=self.device),
                torch.as_tensor(np.asarray(embeddings[nodes], dtype=np.float32), device=self.device),
                torch.as_tensor(np.repeat(evidence_vector[None, :], count, axis=0), device=self.device),
                torch.as_tensor(np.repeat(navigation_vector[None, :], count, axis=0), device=self.device),
                torch.as_tensor(normalized_scalars, device=self.device),
            )
            answer = torch.sigmoid(answer_logits).cpu().numpy()
            navigation_scores = torch.sigmoid(navigation_logits).cpu().numpy()
        return [
            PolicyScores(answer=float(a), navigation=float(n))
            for a, n in zip(answer, navigation_scores)
        ]


def com_chain_indices(
    context: QueryContext,
    embeddings: np.ndarray,
    *,
    top_k: int = 10,
    candidate_count: int = 40,
    num_anchors: int = 3,
    blocking_ratio: float = 0.5,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Local, same-embedding implementation of the open CoM chain filter."""

    candidates = context.hybrid_order[:candidate_count]
    anchors = candidates[:num_anchors]
    merged: list[int] = []
    trace: list[dict[str, Any]] = []
    for anchor in anchors:
        chain = [anchor]
        remaining = [node for node in candidates if node != anchor]
        previous = float(context.dense_scores[anchor])
        while remaining and len(chain) < top_k:
            context_vector = np.asarray(embeddings[chain].mean(axis=0), dtype=np.float32)
            context_vector /= max(1e-8, float(np.linalg.norm(context_vector)))
            scored = []
            for node in remaining:
                score = float(context.dense_scores[node]) * float(np.dot(embeddings[node], context_vector))
                scored.append((score, node))
            best_score, best_node = max(scored, key=lambda pair: (pair[0], -pair[1]))
            if best_score < previous * blocking_ratio:
                break
            chain.append(best_node)
            remaining.remove(best_node)
            previous = best_score
        for position, node in enumerate(chain):
            if node not in merged:
                merged.append(node)
                trace.append({"action": "COM_CHAIN", "node": node, "anchor": anchor, "position": position})
            if len(merged) >= top_k:
                return merged, trace
    for node in candidates:
        if node not in merged:
            merged.append(node)
            trace.append({"action": "COM_FILL", "node": node})
        if len(merged) >= top_k:
            break
    return merged, trace


def run_reconstruction(
    *,
    method: str,
    graph: DeployableMemoryGraph,
    index: CorpusIndex,
    context: QueryContext,
    controller: FrozenDualStateController,
    top_k: int,
    initial_candidates: int,
    action_budget: int,
    expansion_budget: int,
    expansion_size: int,
    commit_threshold: float,
    explore_threshold: float,
) -> tuple[list[int], list[dict[str, Any]], ReconstructionState]:
    if method not in {"hage_path_common", "dmr_direct", "dmr_single_state", "dmr_dual_state"}:
        raise ValueError(method)
    state = ReconstructionState()
    for node in context.hybrid_order[:initial_candidates]:
        state.frontier[node] = FrontierNode(node)

    embeddings = index.ensure_dense_embeddings()
    query_embedding = index.dense_query_embedding(context.question)
    expansions = 0
    for step in range(action_budget):
        available = [item for item in state.frontier.values() if item.index not in state.evidence]
        if not available or len(state.evidence) >= top_k:
            break
        scalar_matrix = np.stack(
            [controller_scalars(index, context, item, state) for item in available], axis=0
        )
        scores = controller.score(
            embeddings=embeddings,
            query_embedding=query_embedding,
            nodes=[item.index for item in available],
            evidence=state.evidence,
            navigation=state.navigation,
            scalars=scalar_matrix,
        )

        best_commit_position = max(range(len(available)), key=lambda pos: (scores[pos].answer, -available[pos].index))
        explorable_positions = [
            position
            for position, node in enumerate(available)
            if node.index not in state.expanded
        ]
        best_explore_position = (
            max(
                explorable_positions,
                key=lambda pos: (scores[pos].navigation, -available[pos].index),
            )
            if explorable_positions
            else None
        )
        commit_value = scores[best_commit_position].answer
        explore_value = (
            scores[best_explore_position].navigation
            if best_explore_position is not None and expansions < expansion_budget
            else -1.0
        )

        if method == "dmr_direct":
            explore_value = -1.0
        if method == "hage_path_common":
            # HAGE-style single objective: follow the highest predicted path
            # value and expose every visited node to the reader.
            combined = [max(score.answer, score.navigation) for score in scores]
            position = max(range(len(available)), key=lambda pos: (combined[pos], -available[pos].index))
            node = available[position]
            value = combined[position]
            if value < min(commit_threshold, explore_threshold):
                state.trace.append({"step": step, "action": "STOP", "value": value})
                break
            state.consumed.add(node.index)
            state.expanded.add(node.index)
            state.navigation.append(node.index)
            if node.index not in state.evidence:
                state.evidence.append(node.index)
            state.trace.append(
                {"step": step, "action": "TRAVERSE_AND_ACCUMULATE", "node": node.index, "value": value}
            )
            if expansions < expansion_budget:
                for child in graph.expand(context, node.index, limit=expansion_size):
                    if child.index not in state.frontier:
                        state.frontier[child.index] = FrontierNode(
                            child.index,
                            depth=node.depth + 1,
                            parent=node.index,
                            relations=child.relations,
                        )
                expansions += 1
            continue

        # The heads solve tasks with very different class priors, so their raw
        # probabilities are not directly comparable.  Compare threshold-normalized
        # action margins while retaining independently frozen stop thresholds.
        commit_margin = (commit_value - commit_threshold) / max(1e-6, 1.0 - commit_threshold)
        explore_margin = (explore_value - explore_threshold) / max(1e-6, 1.0 - explore_threshold)
        choose_commit = commit_margin >= 0.0 and commit_margin >= explore_margin
        choose_explore = explore_margin >= 0.0 and explore_margin > commit_margin
        if not choose_commit and not choose_explore:
            state.trace.append(
                {
                    "step": step,
                    "action": "STOP",
                    "best_answer_value": commit_value,
                    "best_navigation_value": explore_value,
                    "best_answer_margin": commit_margin,
                    "best_navigation_margin": explore_margin,
                }
            )
            break

        if choose_commit:
            node = available[best_commit_position]
            state.consumed.add(node.index)
            if node.index not in state.evidence:
                state.evidence.append(node.index)
            state.trace.append(
                {
                    "step": step,
                    "action": "COMMIT",
                    "node": node.index,
                    "value": commit_value,
                    "margin": commit_margin,
                }
            )
            continue

        if best_explore_position is None:
            raise RuntimeError("EXPLORE selected without an eligible frontier node")
        node = available[best_explore_position]
        state.expanded.add(node.index)
        state.navigation.append(node.index)
        if method == "dmr_single_state" and node.index not in state.evidence:
            state.evidence.append(node.index)
        children = graph.expand(context, node.index, limit=expansion_size)
        added = 0
        for child in children:
            if child.index not in state.frontier:
                state.frontier[child.index] = FrontierNode(
                    child.index,
                    depth=node.depth + 1,
                    parent=node.index,
                    relations=child.relations,
                )
                added += 1
        expansions += 1
        state.trace.append(
            {
                "step": step,
                "action": "EXPLORE",
                "node": node.index,
                "value": explore_value,
                "margin": explore_margin,
                "children_added": added,
                "exposed_to_reader": method == "dmr_single_state",
            }
        )

    return state.evidence[:top_k], state.trace, state
