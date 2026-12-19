from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


QTYPES = (
    "multi_hop",
    "knowledge_update",
    "temporal",
    "user_implicit",
    "term_ambiguity",
    "abstention",
)

DEPLOYABLE_FIELDS = (
    "content",
    "author",
    "role",
    "timestamp",
    "reply_to",
    "msg_node",
    "_channel",
)


def conversation_path(dataset_root: Path, domain: str) -> Path:
    return (
        dataset_root
        / "data"
        / "final"
        / domain
        / f"synthetic_domain_channels_rolevariants_{domain}.json"
    )


def load_messages(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    messages: list[dict[str, Any]] = []
    for channel, channel_messages in raw.items():
        if not isinstance(channel_messages, list):
            continue
        for message in channel_messages:
            if not isinstance(message, dict):
                continue
            item = dict(message)
            item["_channel"] = channel
            messages.append(item)
    messages.sort(
        key=lambda item: (
            str(item.get("_channel", "")),
            str(item.get("timestamp", "")),
            str(item.get("msg_node", "")),
        )
    )
    return messages


def load_questions(root: Path, domain: str, qtypes: Iterable[str] = QTYPES) -> list[dict[str, Any]]:
    questions: list[dict[str, Any]] = []
    for qtype in qtypes:
        path = root / "questions" / domain / f"{qtype}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            item["qtype"] = qtype
            item["domain"] = domain
            questions.append(item)
    return questions


def deployable_message(message: dict[str, Any]) -> dict[str, Any]:
    return {key: message.get(key) for key in DEPLOYABLE_FIELDS}


def format_deployable_evidence(message: dict[str, Any], max_words: int | None = None) -> str:
    tags = [
        f"event={message.get('msg_node') or '?'}",
        f"author={message.get('author') or '?'}",
        f"role={message.get('role') or '?'}",
        f"channel={message.get('_channel') or '?'}",
        f"timestamp={message.get('timestamp') or '?'}",
    ]
    if message.get("reply_to"):
        tags.append(f"reply_to={message['reply_to']}")
    content = str(message.get("content") or "").strip()
    if max_words is not None:
        content = " ".join(content.split()[:max_words])
    return f"[{' / '.join(tags)}]\n{content}"


def bounded_evidence(
    messages: list[dict[str, Any]],
    indices: list[int],
    *,
    top_k: int,
    max_words: int,
    max_words_per_message: int | None = None,
) -> tuple[list[int], list[str], int]:
    kept_indices: list[int] = []
    passages: list[str] = []
    words_used = 0
    for index in indices:
        if len(kept_indices) >= top_k or not (0 <= index < len(messages)):
            break
        content_words = str(messages[index].get("content") or "").split()
        remaining = max_words - words_used
        if remaining <= 0:
            break
        take = min(len(content_words), remaining)
        if max_words_per_message is not None:
            take = min(take, max_words_per_message)
        if take <= 0:
            continue
        kept_indices.append(index)
        passages.append(format_deployable_evidence(messages[index], max_words=take))
        words_used += take
    return kept_indices, passages, words_used


def bounded_evidence_preserve_nodes(
    messages: list[dict[str, Any]],
    indices: list[int],
    *,
    top_k: int,
    max_words: int,
    max_words_per_message: int,
) -> tuple[list[int], list[str], int]:
    """Waterfill a word budget while retaining every valid selected node."""

    kept = [
        index
        for index in dict.fromkeys(int(value) for value in indices)
        if 0 <= index < len(messages)
    ][:top_k]
    capacities = [
        min(
            len(str(messages[index].get("content") or "").split()),
            max_words_per_message,
        )
        for index in kept
    ]
    allocations = [0 for _ in kept]
    remaining = max_words
    active = {position for position, capacity in enumerate(capacities) if capacity > 0}
    while active and remaining > 0:
        share = max(1, remaining // len(active))
        progressed = False
        for position in sorted(active):
            grant = min(capacities[position] - allocations[position], share, remaining)
            if grant > 0:
                allocations[position] += grant
                remaining -= grant
                progressed = True
            if remaining <= 0:
                break
        active = {
            position
            for position in active
            if allocations[position] < capacities[position]
        }
        if not progressed:
            break
    output_indices: list[int] = []
    passages: list[str] = []
    for index, allocation in zip(kept, allocations):
        if allocation <= 0:
            continue
        output_indices.append(index)
        passages.append(format_deployable_evidence(messages[index], max_words=allocation))
    return output_indices, passages, sum(allocations)
