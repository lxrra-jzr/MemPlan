from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from rank_bm25 import BM25Okapi

from .ledger import ScopedLedger
from .text import (
    DATE_RE,
    FIRST_PERSON_GROUP_RE,
    FIRST_PERSON_SINGULAR_RE,
    USER_ID_RE,
    content_tokens,
    reciprocal_rank_fusion,
    tokens,
    top_indices,
)


MAIN_METHODS = (
    "content_bm25",
    "platform_meta_bm25",
    "dense_bge",
    "hybrid_rrf",
    "hybrid_meta_rrf",
    "private_shared",
    "temporal_hybrid",
    "fixed_thread",
    "scopeledger_full",
)

ABLATION_METHODS = (
    "scopeledger_no_owner",
    "scopeledger_no_temporal",
    "scopeledger_no_thread",
    "scopeledger_no_common_ground",
    "scopeledger_no_lex_bridge",
    "scopeledger_no_platform",
    "scopeledger_core",
)

EXPERIMENTAL_METHODS = (
    "scopeledger_core_dense",
    "scopeledger_scope_first",
    "scopeledger_scope_first_compact",
)

DEFAULT_METHODS = MAIN_METHODS + ABLATION_METHODS
ALL_METHODS = DEFAULT_METHODS + EXPERIMENTAL_METHODS

CURRENT_RE = re.compile(
    r"\b(?:current|currently|latest|now|most recent|updated|revised|final|"
    r"present approach|present plan|still using|status)\b",
    re.I,
)
GROUP_RE = re.compile(
    r"\b(?:team(?:'s)?|group|shared|agreed|agreement|decision|approval|"
    r"current plan|current approach|we|our)\b",
    re.I,
)
THREAD_RE = re.compile(
    r"\b(?:thread|reply|discussion|according to|as it relates|related to|"
    r"considering|in response to|brought into|as verified by)\b",
    re.I,
)
MULTI_EVIDENCE_RE = re.compile(
    r"\b(?:both|combined|which teams|as well as|based on|according to|"
    r"related to|considering|as verified by)\b",
    re.I,
)
AUDIENCE_QUERY_RE = re.compile(
    r"\b(?:for me|applies to me|applicable to me|my instruction|my action|"
    r"asked me|assigned to me|directed at me)\b",
    re.I,
)
SCOPE_FIRST_CURRENT_RE = re.compile(r"\b(?:in force|operative|effective now)\b", re.I)
SCOPE_FIRST_GROUP_RE = re.compile(
    r"\b(?:everyone|collectively|settled? on|ratified|team chose)\b", re.I
)
SCOPE_FIRST_THREAD_RE = re.compile(
    r"\b(?:branch|beneath|reply chain|conversation chain|parent message)\b", re.I
)
SCOPE_FIRST_AUDIENCE_QUERY_RE = re.compile(
    r"\b(?:directed at me|meant for (?:me|my role)|addressed to me|"
    r"aimed at me|assigned to me|for my role)\b",
    re.I,
)
AS_OF_RE = re.compile(r"\bas of\s+(20\d{2}-\d{2}-\d{2})\b", re.I)

ACCEPTANCE_PATTERNS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\bapproved\b",
        r"\bagreed\b",
        r"\baccepted\b",
        r"\bconfirmed\b",
        r"\bsigned off\b",
        r"\bsign[- ]?off is complete\b",
        r"\bdecision is\b",
        r"\bwe(?:'re| are) going with\b",
        r"\bwe will (?:use|adopt|proceed|ship|lock)\b",
        r"\blocked (?:in|for|as)\b",
        r"\bfinalized\b",
    )
)
UPDATE_PATTERNS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\binstead\b",
        r"\bno longer\b",
        r"\brevised\b",
        r"\bupdated\b",
        r"\bchanged?\b",
        r"\bshift(?:ed)? to\b",
        r"\bmove to\b",
        r"\breplace\b",
        r"\boverride\b",
        r"\bnow\b",
    )
)
MENTION_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_/-]*)")
NEGATED_PROMOTION_RE = re.compile(
    r"\b(?:not approved|unapproved|not accepted|not final|pending approval|"
    r"proposal only|privately propose|i propose|we propose)\b",
    re.I,
)
SCOPE_FIRST_NEGATED_PROMOTION_RE = re.compile(
    r"\b(?:not ratified|nobody (?:has )?ratified|without ratification)\b", re.I
)
SCOPE_FIRST_ACCEPTANCE_RE = re.compile(
    r"\b(?:ratified|settled on|team chose|collectively selected)\b", re.I
)


@dataclass(frozen=True)
class ScopePrediction:
    asking_user: str
    owner_scoped: bool
    group_scoped: bool
    current_state: bool
    needs_thread: bool
    needs_multiple_evidence: bool
    audience_scoped: bool
    explicit_users: tuple[str, ...]
    matched_roles: tuple[str, ...]
    as_of_date: str | None


@dataclass
class QueryContext:
    question: str
    asking_user: str
    scope: ScopePrediction
    lexical_scores: np.ndarray
    platform_scores: np.ndarray
    dense_scores: np.ndarray
    lexical_order: list[int]
    platform_order: list[int]
    dense_order: list[int]
    hybrid_order: list[int]
    hybrid_rrf: dict[int, float]
    hybrid_meta_order: list[int]
    hybrid_meta_rrf: dict[int, float]
    component_latency_ms: dict[str, float]
    eligible_indices: frozenset[int] | None = None


@dataclass
class RetrievalOutput:
    indices: list[int]
    scope_prediction: dict[str, Any]
    selected_views: list[dict[str, Any]]
    latency_ms: float


def _safe_time(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _metadata_text(message: dict[str, Any]) -> str:
    """Only platform-observable fields; never phase/topic/oracle labels."""
    fields = (
        message.get("author"),
        message.get("role"),
        message.get("_channel"),
        message.get("timestamp"),
        message.get("reply_to"),
        message.get("msg_node"),
    )
    return " ".join(str(value) for value in fields if value not in (None, ""))


def _decision_score(text: str) -> float:
    if NEGATED_PROMOTION_RE.search(text or ""):
        return 0.0
    hits = sum(bool(pattern.search(text or "")) for pattern in ACCEPTANCE_PATTERNS)
    return min(1.0, hits / 2.0)


def _update_score(text: str) -> float:
    hits = sum(bool(pattern.search(text or "")) for pattern in UPDATE_PATTERNS)
    return min(1.0, hits / 2.0)


def _scope_first_decision_score(text: str) -> float:
    if SCOPE_FIRST_NEGATED_PROMOTION_RE.search(text or ""):
        return 0.0
    return max(_decision_score(text), float(bool(SCOPE_FIRST_ACCEPTANCE_RE.search(text or ""))))


class CorpusIndex:
    """Shared retrieval backbone for all baselines and ScopeLedger variants."""

    def __init__(
        self,
        messages: list[dict[str, Any]],
        *,
        domain: str,
        cache_dir: Path,
        dense_model: str,
        dense_revision: str,
        dense_batch_size: int = 256,
        candidate_k: int = 240,
        rrf_k0: int = 60,
        device: str | None = None,
    ) -> None:
        self.messages = messages
        self.domain = domain
        self.cache_dir = cache_dir
        self.dense_model_name = dense_model
        self.dense_revision = dense_revision
        self.dense_batch_size = dense_batch_size
        self.candidate_k = candidate_k
        self.rrf_k0 = rrf_k0
        self.device = device

        self.contents = [str(message.get("content") or "") for message in messages]
        self.content_index = BM25Okapi([tokens(text) for text in self.contents])
        self.platform_index = BM25Okapi(
            [tokens(f"{_metadata_text(message)} {message.get('content', '')}") for message in messages]
        )

        self.ledger = ScopedLedger(
            messages, decision_scorer=_decision_score, update_scorer=_update_score
        )
        invariant_status = self.ledger.audit_invariants()
        if not all(invariant_status.values()):
            raise ValueError(f"Scoped ledger invariant failure: {invariant_status}")
        self.node_to_index = self.ledger.node_to_index
        self.children = self.ledger.children
        self.author_to_indices = self.ledger.by_claimant
        self.role_to_indices: dict[str, list[int]] = defaultdict(list)
        self.roles_by_author: dict[str, Counter[str]] = defaultdict(Counter)
        self.audience_tags = self.ledger.audience_tags
        self.timestamps = np.asarray([_safe_time(item.get("timestamp")) for item in messages])
        self.decision_scores = np.asarray([event.decision_score for event in self.ledger.events])
        self.update_scores = np.asarray([event.update_score for event in self.ledger.events])

        for index, message in enumerate(messages):
            author = str(message.get("author") or "")
            role = str(message.get("role") or "")
            if role:
                self.role_to_indices[role].append(index)
            if author and role:
                self.roles_by_author[author][role] += 1

        self.known_roles = sorted(self.role_to_indices, key=len, reverse=True)
        self.role_signatures = self._build_role_signatures()
        self._dense_model = None
        self._dense_embeddings: np.ndarray | None = None
        self._query_embedding_cache: dict[str, np.ndarray] = {}

    def _build_role_signatures(self, top_n: int = 80) -> dict[str, set[str]]:
        global_counts: Counter[str] = Counter()
        role_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for message in self.messages:
            role = str(message.get("role") or "")
            unique = set(content_tokens(str(message.get("content") or "")))
            global_counts.update(unique)
            if role:
                role_counts[role].update(unique)
        signatures: dict[str, set[str]] = {}
        total_docs = max(1, len(self.messages))
        for role, counts in role_counts.items():
            role_docs = max(1, len(self.role_to_indices[role]))
            scored = []
            for term, count in counts.items():
                if len(term) < 3 or term.isdigit():
                    continue
                role_rate = count / role_docs
                global_rate = global_counts[term] / total_docs
                score = role_rate * math.log1p((role_rate + 1e-6) / (global_rate + 1e-6))
                scored.append((score, term))
            signatures[role] = {term for _, term in sorted(scored, reverse=True)[:top_n]}
        return signatures

    def _load_dense_model(self):
        if self._dense_model is None:
            from sentence_transformers import SentenceTransformer

            self._dense_model = SentenceTransformer(
                self.dense_model_name,
                revision=self.dense_revision,
                device=self.device,
            )
        return self._dense_model

    def ensure_dense_embeddings(self) -> np.ndarray:
        if self._dense_embeddings is not None:
            return self._dense_embeddings
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        array_path = self.cache_dir / f"{self.domain}_bge_small_f16.npy"
        meta_path = self.cache_dir / f"{self.domain}_bge_small_f16.meta.json"
        expected = {
            "domain": self.domain,
            "messages": len(self.messages),
            "model": self.dense_model_name,
            "revision": self.dense_revision,
        }
        if array_path.exists() and meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if all(metadata.get(key) == value for key, value in expected.items()):
                self._dense_embeddings = np.asarray(
                    np.load(array_path, mmap_mode="r"), dtype=np.float32
                )
                return self._dense_embeddings

        model = self._load_dense_model()
        vectors = model.encode(
            self.contents,
            batch_size=self.dense_batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float16)
        np.save(array_path, vectors)
        meta_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
        self._dense_embeddings = np.asarray(
            np.load(array_path, mmap_mode="r"), dtype=np.float32
        )
        return self._dense_embeddings

    def dense_scores_for(self, query: str) -> np.ndarray:
        if query not in self._query_embedding_cache:
            model = self._load_dense_model()
            prefixed = f"Represent this sentence for searching relevant passages: {query}"
            vector = model.encode(
                [prefixed],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            self._query_embedding_cache[query] = vector
        embeddings = self.ensure_dense_embeddings()
        return np.asarray(embeddings @ self._query_embedding_cache[query], dtype=np.float32)

    def dense_scores_batch(self, queries: list[str]) -> list[np.ndarray]:
        """Encode uncached queries together and return scores in input order."""
        missing = list(dict.fromkeys(query for query in queries if query not in self._query_embedding_cache))
        if missing:
            model = self._load_dense_model()
            prefixed = [
                f"Represent this sentence for searching relevant passages: {query}"
                for query in missing
            ]
            vectors = model.encode(
                prefixed,
                batch_size=self.dense_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)
            for query, vector in zip(missing, vectors):
                self._query_embedding_cache[query] = vector
        embeddings = self.ensure_dense_embeddings()
        return [
            np.asarray(embeddings @ self._query_embedding_cache[query], dtype=np.float32)
            for query in queries
        ]

    def dense_query_embedding(self, query: str) -> np.ndarray:
        """Return the normalized query vector used by the shared dense retriever."""
        if query not in self._query_embedding_cache:
            self.dense_scores_for(query)
        return np.asarray(self._query_embedding_cache[query], dtype=np.float32)

    def infer_scope(self, question: str, asking_user: str) -> ScopePrediction:
        explicit_users = tuple(sorted({value for value in USER_ID_RE.findall(question)}))
        query_terms = set(content_tokens(question))
        role_scores: list[tuple[float, str]] = []
        question_lower = question.lower()
        for role in self.known_roles:
            role_terms = set(content_tokens(role))
            exact = role.lower() in question_lower
            direct_overlap = len(query_terms & role_terms) / max(1, len(role_terms))
            signature_overlap = len(query_terms & self.role_signatures.get(role, set())) / max(1, len(query_terms))
            score = (1.0 if exact else 0.0) + direct_overlap + 0.35 * signature_overlap
            if score >= 0.34:
                role_scores.append((score, role))
        matched_roles = tuple(role for _, role in sorted(role_scores, reverse=True)[:2])
        as_of = AS_OF_RE.search(question)
        return ScopePrediction(
            asking_user=asking_user,
            owner_scoped=bool(asking_user and FIRST_PERSON_SINGULAR_RE.search(question)),
            group_scoped=bool(FIRST_PERSON_GROUP_RE.search(question) or GROUP_RE.search(question)),
            current_state=bool(CURRENT_RE.search(question)),
            needs_thread=bool(THREAD_RE.search(question)),
            needs_multiple_evidence=bool(MULTI_EVIDENCE_RE.search(question)),
            audience_scoped=bool(AUDIENCE_QUERY_RE.search(question)),
            explicit_users=explicit_users,
            matched_roles=matched_roles,
            as_of_date=as_of.group(1) if as_of else None,
        )

    def prepare_query(
        self,
        question: str,
        asking_user: str,
        eligible_indices: Iterable[int] | None = None,
    ) -> QueryContext:
        eligible: frozenset[int] | None = None
        candidate_subset: np.ndarray | None = None
        if eligible_indices is not None:
            eligible = frozenset(
                index
                for index in (int(value) for value in eligible_indices)
                if 0 <= index < len(self.messages)
            )
            candidate_subset = np.asarray(sorted(eligible), dtype=np.int64)
        started = time.perf_counter()
        lexical_scores = np.asarray(self.content_index.get_scores(tokens(question)), dtype=np.float32)
        lexical_ms = (time.perf_counter() - started) * 1000.0
        platform_query = f"{asking_user} {question}".strip()
        started = time.perf_counter()
        platform_scores = np.asarray(
            self.platform_index.get_scores(tokens(platform_query)), dtype=np.float32
        )
        platform_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        dense_scores = self.dense_scores_for(question)
        dense_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        lexical_order = top_indices(
            lexical_scores, self.candidate_k, candidate_subset
        )
        platform_order = top_indices(
            platform_scores, self.candidate_k, candidate_subset
        )
        dense_order = top_indices(dense_scores, self.candidate_k, candidate_subset)
        fused = reciprocal_rank_fusion((lexical_order, dense_order), self.rrf_k0)
        hybrid_order = [item for item, _ in sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))]
        meta_fused = reciprocal_rank_fusion(
            (lexical_order, dense_order, platform_order), self.rrf_k0
        )
        hybrid_meta_order = [
            item for item, _ in sorted(meta_fused.items(), key=lambda pair: (-pair[1], pair[0]))
        ]
        fusion_ms = (time.perf_counter() - started) * 1000.0
        started = time.perf_counter()
        scope = self.infer_scope(question, asking_user)
        scope_ms = (time.perf_counter() - started) * 1000.0
        return QueryContext(
            question=question,
            asking_user=asking_user,
            scope=scope,
            lexical_scores=lexical_scores,
            platform_scores=platform_scores,
            dense_scores=dense_scores,
            lexical_order=lexical_order,
            platform_order=platform_order,
            dense_order=dense_order,
            hybrid_order=hybrid_order,
            hybrid_rrf=fused,
            hybrid_meta_order=hybrid_meta_order,
            hybrid_meta_rrf=meta_fused,
            component_latency_ms={
                "content_bm25": lexical_ms,
                "platform_meta_bm25": platform_ms,
                "dense_query_and_search": dense_ms,
                "rank_and_fusion": fusion_ms,
                "scope_inference": scope_ms,
            },
            eligible_indices=eligible,
        )

    def _subset_hybrid(self, context: QueryContext, subset: Iterable[int], k: int) -> list[int]:
        candidates = {
            int(index)
            for index in subset
            if 0 <= int(index) < len(self.messages)
        }
        if context.eligible_indices is not None:
            candidates.intersection_update(context.eligible_indices)
        subset_array = np.asarray(sorted(candidates), dtype=np.int64)
        if len(subset_array) == 0:
            return []
        lexical = top_indices(context.lexical_scores, min(k, len(subset_array)), subset_array)
        dense = top_indices(context.dense_scores, min(k, len(subset_array)), subset_array)
        fused = reciprocal_rank_fusion((lexical, dense), self.rrf_k0)
        return [item for item, _ in sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))]

    def _subset_dense(self, context: QueryContext, subset: Iterable[int], k: int) -> list[int]:
        candidates = {
            int(index)
            for index in subset
            if 0 <= int(index) < len(self.messages)
        }
        if context.eligible_indices is not None:
            candidates.intersection_update(context.eligible_indices)
        subset_array = np.asarray(sorted(candidates), dtype=np.int64)
        if len(subset_array) == 0:
            return []
        return top_indices(
            context.dense_scores, min(k, len(subset_array)), subset_array
        )

    def _filter_as_of(self, order: Iterable[int], as_of_date: str | None) -> list[int]:
        if not as_of_date:
            return list(order)
        cutoff = _safe_time(f"{as_of_date}T23:59:59")
        return [index for index in order if self.timestamps[index] <= cutoff]

    def _temporal_order(self, context: QueryContext, base: list[int]) -> list[int]:
        pool = base[: max(80, self.candidate_k // 2)]
        if not pool:
            return []
        time_values = self.timestamps[pool]
        low = float(time_values.min())
        span = max(1.0, float(time_values.max()) - low)
        scores = []
        for rank, index in enumerate(pool, start=1):
            relevance = 1.0 / (self.rrf_k0 + rank)
            recency = (self.timestamps[index] - low) / span
            update = self.update_scores[index]
            scores.append((relevance + 0.010 * recency + 0.006 * update, index))
        return [index for _, index in sorted(scores, key=lambda pair: (-pair[0], pair[1]))]

    def _thread_order(
        self,
        context: QueryContext,
        seeds: list[int],
        conditional: bool,
        global_order: list[int] | None = None,
    ) -> list[int]:
        global_rank = {
            index: rank
            for rank, index in enumerate(global_order or context.hybrid_order)
        }
        candidates: dict[int, float] = {}
        for seed_rank, seed_index in enumerate(seeds[:8], start=1):
            message = self.messages[seed_index]
            parent = str(message.get("reply_to") or "")
            depth = 0
            while parent and depth < 2:
                parent_index = self.node_to_index.get(parent)
                if parent_index is None:
                    break
                if (
                    context.eligible_indices is not None
                    and parent_index not in context.eligible_indices
                ):
                    parent = str(self.messages[parent_index].get("reply_to") or "")
                    depth += 1
                    continue
                relevance_rank = global_rank.get(parent_index, self.candidate_k + 100)
                if not conditional or context.scope.needs_thread or relevance_rank < self.candidate_k // 2:
                    candidates[parent_index] = max(
                        candidates.get(parent_index, 0.0),
                        1.0 / (seed_rank + depth + 1),
                    )
                parent = str(self.messages[parent_index].get("reply_to") or "")
                depth += 1
            node = str(message.get("msg_node") or "")
            for child_index in self.children.get(node, ()):
                if (
                    context.eligible_indices is not None
                    and child_index not in context.eligible_indices
                ):
                    continue
                relevance_rank = global_rank.get(child_index, self.candidate_k + 100)
                if not conditional or context.scope.needs_thread or relevance_rank < self.candidate_k // 2:
                    candidates[child_index] = max(
                        candidates.get(child_index, 0.0), 0.8 / (seed_rank + 1)
                    )
        return [index for index, _ in sorted(candidates.items(), key=lambda pair: (-pair[1], pair[0]))]

    def _role_order(self, context: QueryContext) -> list[int]:
        indices: list[int] = []
        for role in context.scope.matched_roles:
            indices.extend(self.role_to_indices.get(role, ()))
        return self._subset_hybrid(context, set(indices), self.candidate_k)

    def _audience_order(
        self,
        context: QueryContext,
        *,
        dense_only: bool = False,
        include_role_phrases: bool = False,
    ) -> list[int]:
        if not context.asking_user:
            return []
        tags = {context.asking_user.lower()}
        for role, _ in self.roles_by_author.get(context.asking_user, {}).most_common(2):
            tags.update(content_tokens(role))
            tags.add(role.lower().replace(" ", ""))
        role_patterns = [
            re.compile(
                rf"\b(?:to|for)\s+(?:the\s+)?{re.escape(role)}\b|"
                rf"\b{re.escape(role)}\s*[:,]",
                re.I,
            )
            for role in self.roles_by_author.get(context.asking_user, {})
        ] if include_role_phrases else []
        indices = [
            index
            for index, mentions in enumerate(self.audience_tags)
            if tags & mentions
            or any(pattern.search(self.contents[index]) for pattern in role_patterns)
        ]
        subset = self._subset_dense if dense_only else self._subset_hybrid
        return subset(context, indices, self.candidate_k)

    @staticmethod
    def _select_from_views(
        view_orders: list[tuple[str, list[int], int]],
        fill_order: list[int],
        top_k: int,
    ) -> tuple[list[int], list[dict[str, Any]]]:
        selected: list[int] = []
        trace: list[dict[str, Any]] = []
        seen: set[int] = set()
        for name, order, quota in view_orders:
            used = 0
            for index in order:
                if index in seen:
                    continue
                selected.append(index)
                seen.add(index)
                used += 1
                trace.append({"view": name, "index": index})
                if used >= quota or len(selected) >= top_k:
                    break
            if len(selected) >= top_k:
                break
        if len(selected) < top_k:
            for index in fill_order:
                if index in seen:
                    continue
                selected.append(index)
                seen.add(index)
                trace.append({"view": "global_fill", "index": index})
                if len(selected) >= top_k:
                    break
        return selected, trace

    def retrieve(self, method: str, context: QueryContext, top_k: int = 10) -> RetrievalOutput:
        if method not in ALL_METHODS:
            raise ValueError(f"Unknown method: {method}")
        started = time.perf_counter()
        scope_dict = asdict(context.scope)
        trace: list[dict[str, Any]] = []

        if method == "content_bm25":
            indices = context.lexical_order[:top_k]
        elif method == "platform_meta_bm25":
            indices = context.platform_order[:top_k]
        elif method == "dense_bge":
            indices = context.dense_order[:top_k]
        elif method == "hybrid_rrf":
            indices = context.hybrid_order[:top_k]
        elif method == "hybrid_meta_rrf":
            indices = context.hybrid_meta_order[:top_k]
        elif method == "private_shared":
            if context.scope.owner_scoped and context.asking_user:
                owner = self._subset_hybrid(
                    context, self.author_to_indices.get(context.asking_user, ()), self.candidate_k
                )
                indices, trace = self._select_from_views(
                    [("private_owner", owner, 5)], context.hybrid_order, top_k
                )
            else:
                indices = context.hybrid_order[:top_k]
        elif method == "temporal_hybrid":
            if context.scope.current_state:
                temporal = self._temporal_order(context, context.hybrid_order)
                indices, trace = self._select_from_views(
                    [("recency", temporal, 5)], context.hybrid_order, top_k
                )
            else:
                indices = context.hybrid_order[:top_k]
        elif method == "fixed_thread":
            thread = self._thread_order(context, context.hybrid_order[:5], conditional=False)
            indices, trace = self._select_from_views(
                [("fixed_thread", thread, 5)], context.hybrid_order, top_k
            )
        else:
            dense_core = method == "scopeledger_core_dense"
            minimal_core = method in {"scopeledger_core", "scopeledger_core_dense"}
            scope_first = method in {
                "scopeledger_scope_first",
                "scopeledger_scope_first_compact",
            }
            effective_top_k = top_k
            scope_first_audience = bool(
                SCOPE_FIRST_AUDIENCE_QUERY_RE.search(context.question)
                if scope_first
                else context.scope.audience_scoped
            )
            scope_first_thread = bool(
                context.scope.needs_thread
                or (scope_first and SCOPE_FIRST_THREAD_RE.search(context.question))
            )
            scope_first_group = bool(
                context.scope.group_scoped
                or (scope_first and SCOPE_FIRST_GROUP_RE.search(context.question))
            )
            scope_first_current = bool(
                context.scope.current_state
                or (scope_first and SCOPE_FIRST_CURRENT_RE.search(context.question))
            )
            if (
                method == "scopeledger_scope_first_compact"
                and not scope_first_current
                and not scope_first_group
            ):
                effective_top_k = min(top_k, 5)
            if scope_first:
                scope_dict.update(
                    {
                        "scope_first_audience": scope_first_audience,
                        "scope_first_thread": scope_first_thread,
                        "scope_first_group": scope_first_group,
                        "scope_first_current": scope_first_current,
                    }
                )
            use_owner = method != "scopeledger_no_owner"
            use_temporal = method != "scopeledger_no_temporal" and not minimal_core
            use_thread = method != "scopeledger_no_thread"
            use_common = method != "scopeledger_no_common_ground" and not minimal_core
            use_lex_bridge = method != "scopeledger_no_lex_bridge" and not minimal_core
            use_platform = method != "scopeledger_no_platform" and not minimal_core

            if dense_core:
                global_source = context.dense_order
            else:
                global_source = context.hybrid_meta_order if use_platform else context.hybrid_order
            global_order = self._filter_as_of(global_source, context.scope.as_of_date)
            subset_order = self._subset_dense if dense_core else self._subset_hybrid
            owner_order: list[int] = []
            if use_owner and context.scope.owner_scoped and context.asking_user:
                owner_order = subset_order(
                    context,
                    self.author_to_indices.get(context.asking_user, ()),
                    self.candidate_k,
                )
                owner_order = self._filter_as_of(owner_order, context.scope.as_of_date)

            explicit_indices: list[int] = []
            for user in context.scope.explicit_users:
                explicit_indices.extend(self.author_to_indices.get(user, ()))
            explicit_order = subset_order(context, set(explicit_indices), self.candidate_k)

            common_order: list[int] = []
            if use_common and scope_first_group:
                decision_scores = (
                    np.asarray(
                        [_scope_first_decision_score(text) for text in self.contents]
                    )
                    if scope_first
                    else self.decision_scores
                )
                common_candidates = np.flatnonzero(decision_scores >= 0.5)
                common_order = subset_order(context, common_candidates, self.candidate_k)
                common_order = self._filter_as_of(common_order, context.scope.as_of_date)

            temporal_order: list[int] = []
            if use_temporal and scope_first_current:
                temporal_base = owner_order if owner_order else global_order
                temporal_order = self._temporal_order(context, temporal_base)

            role_order = self._role_order(context) if use_lex_bridge else []
            audience_order = (
                self._audience_order(
                    context,
                    dense_only=dense_core,
                    include_role_phrases=scope_first,
                )
                if scope_first_audience else []
            )
            seed_order = owner_order[:3] + global_order[:5]
            thread_order = (
                self._thread_order(
                    context, seed_order, conditional=True, global_order=global_order
                ) if use_thread else []
            )

            views: list[tuple[str, list[int], int]] = []
            if scope_first and scope_first_audience:
                if audience_order:
                    views.append(("audience_first", audience_order, 3))
                if explicit_order:
                    views.append(("explicit_claimant", explicit_order, 2))
                if thread_order and (
                    scope_first_thread or context.scope.needs_multiple_evidence
                ):
                    views.append(("conditional_thread_first", thread_order, 2))
                views.append(("global_evidence", global_order, 5))
            elif scope_first and scope_first_thread:
                if thread_order:
                    views.append(("conditional_thread_first", thread_order, 3))
                if explicit_order:
                    views.append(("explicit_claimant", explicit_order, 2))
                elif owner_order:
                    views.append(("owner_trajectory", owner_order, 2))
                views.append(("global_evidence", global_order, 5))
            elif scope_first and scope_first_group:
                if common_order:
                    views.append(("common_ground_first", common_order, 3))
                if temporal_order:
                    views.append(("current_state", temporal_order, 2))
                if thread_order and context.scope.needs_multiple_evidence:
                    views.append(("conditional_thread_first", thread_order, 2))
                views.append(("global_evidence", global_order, 5))
            elif scope_first and owner_order:
                views.append(("owner_trajectory", owner_order, 3))
                if temporal_order:
                    views.append(("same_owner_update", temporal_order, 2))
                if thread_order:
                    views.append(("conditional_thread", thread_order, 1))
                views.append(("global_evidence", global_order, 4))
            elif owner_order:
                views.append(("owner_trajectory", owner_order, 3))
                if temporal_order:
                    views.append(("same_owner_update", temporal_order, 2))
                if thread_order:
                    views.append(("conditional_thread", thread_order, 1))
                views.append(("global_evidence", global_order, 4))
            elif context.scope.group_scoped and context.scope.current_state:
                if common_order:
                    views.append(("common_ground", common_order, 2))
                if temporal_order:
                    views.append(("current_state", temporal_order, 2))
                if thread_order:
                    views.append(("conditional_thread", thread_order, 1))
                views.append(("global_evidence", global_order, 5))
            else:
                if explicit_order:
                    views.append(("explicit_claimant", explicit_order, 3))
                if audience_order:
                    views.append(("audience", audience_order, 3))
                if role_order:
                    views.append(("role_lexicon", role_order, 1))
                views.append(("global_evidence", global_order, 7))
                if thread_order and (
                    context.scope.needs_thread or context.scope.needs_multiple_evidence
                ):
                    views.append(("conditional_thread", thread_order, 3))

            indices, trace = self._select_from_views(
                views, global_order, effective_top_k
            )

        selection_ms = (time.perf_counter() - started) * 1000.0
        components = context.component_latency_ms
        if method == "content_bm25":
            base_ms = components["content_bm25"]
        elif method == "platform_meta_bm25":
            base_ms = components["platform_meta_bm25"]
        elif method == "dense_bge":
            base_ms = components["dense_query_and_search"] + components["rank_and_fusion"] / 3.0
        elif method == "scopeledger_core_dense":
            base_ms = components["dense_query_and_search"] + components["scope_inference"]
        else:
            base_ms = (
                components["content_bm25"]
                + components["dense_query_and_search"]
                + components["rank_and_fusion"]
            )
            if method == "hybrid_meta_rrf" or (
                method.startswith("scopeledger") and method != "scopeledger_no_platform"
            ):
                base_ms += components["platform_meta_bm25"]
            if method.startswith("scopeledger") or method == "private_shared":
                base_ms += components["scope_inference"]
        latency_ms = base_ms + selection_ms
        return RetrievalOutput(
            indices=list(indices),
            scope_prediction=scope_dict,
            selected_views=trace,
            latency_ms=latency_ms,
        )
