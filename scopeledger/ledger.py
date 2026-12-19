from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from .text import USER_ID_RE


MENTION_RE = re.compile(r"@([A-Za-z][A-Za-z0-9_/-]*)")


@dataclass(frozen=True)
class LedgerEvent:
    index: int
    event_id: str
    content: str
    claimant: str
    role: str
    timestamp: str
    reply_to: str | None
    channel: str
    subject_mentions: tuple[str, ...]
    audience_tags: tuple[str, ...]
    decision_score: float
    update_score: float


class ScopedLedger:
    """Append-only raw-event ledger with non-destructive scoped views.

    Views contain integer pointers into ``events``. Appending an event can add
    pointers but cannot edit or remove an earlier event or another claimant's
    trajectory. Common-ground membership is derived only through the supplied
    observable promotion scorer; benchmark decision labels are not accepted.
    """

    def __init__(
        self,
        messages: list[dict[str, Any]],
        *,
        decision_scorer: Callable[[str], float],
        update_scorer: Callable[[str], float],
    ) -> None:
        self.decision_scorer = decision_scorer
        self.update_scorer = update_scorer
        self.events: list[LedgerEvent] = []
        self.by_claimant: dict[str, list[int]] = defaultdict(list)
        self.common_ground: list[int] = []
        self.node_to_index: dict[str, int] = {}
        self.children: dict[str, list[int]] = defaultdict(list)
        self.audience_tags: list[set[str]] = []
        for message in messages:
            self.append(message)

    def append(self, message: dict[str, Any]) -> int:
        event_id = str(message.get("msg_node") or f"event_{len(self.events)}")
        if event_id in self.node_to_index:
            raise ValueError(f"Duplicate event id: {event_id}")
        content = str(message.get("content") or "")
        claimant = str(message.get("author") or "")
        audience = {match.lower() for match in MENTION_RE.findall(content)}
        audience.update(value.lower() for value in USER_ID_RE.findall(content))
        subjects = tuple(sorted({value for value in USER_ID_RE.findall(content)}))
        event = LedgerEvent(
            index=len(self.events),
            event_id=event_id,
            content=content,
            claimant=claimant,
            role=str(message.get("role") or ""),
            timestamp=str(message.get("timestamp") or ""),
            reply_to=str(message.get("reply_to")) if message.get("reply_to") else None,
            channel=str(message.get("_channel") or ""),
            subject_mentions=subjects,
            audience_tags=tuple(sorted(audience)),
            decision_score=float(self.decision_scorer(content)),
            update_score=float(self.update_scorer(content)),
        )
        self.events.append(event)
        self.node_to_index[event_id] = event.index
        self.audience_tags.append(set(event.audience_tags))
        if claimant:
            self.by_claimant[claimant].append(event.index)
        if event.reply_to:
            self.children[event.reply_to].append(event.index)
        if event.decision_score >= 0.5:
            self.common_ground.append(event.index)
        return event.index

    def claimant_snapshot(self, claimant: str) -> tuple[str, ...]:
        return tuple(self.events[index].event_id for index in self.by_claimant.get(claimant, ()))

    def audit_invariants(self) -> dict[str, bool]:
        event_ids = [event.event_id for event in self.events]
        claimant_disjoint = True
        owners: dict[int, str] = {}
        for claimant, indices in self.by_claimant.items():
            for index in indices:
                if index in owners and owners[index] != claimant:
                    claimant_disjoint = False
                owners[index] = claimant
        return {
            "unique_event_ids": len(event_ids) == len(set(event_ids)),
            "claimant_views_non_overlapping": claimant_disjoint,
            "common_ground_traceable": all(0 <= index < len(self.events) for index in self.common_ground),
            "all_children_traceable": all(
                0 <= child < len(self.events) for children in self.children.values() for child in children
            ),
        }

