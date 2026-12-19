from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any


PREVIOUS_HEADER = "These are the events that have already occurred:"
CANDIDATE_HEADER = "Below is a list of possible subsequent events:"
OPTION_RE = re.compile(r"\[[\s\S]*?\](?=\s*Your task is)")
NUMBERED_EVENT_RE = re.compile(r"^\s*\d+\.\s*(.+?)\s*$")


def parse_eventqa_question(question: str) -> tuple[list[str], list[str]]:
    if PREVIOUS_HEADER not in question or CANDIDATE_HEADER not in question:
        raise ValueError("Question does not match the official EventQA format")
    previous_block = question.split(PREVIOUS_HEADER, 1)[1].split(CANDIDATE_HEADER, 1)[0]
    previous_events = []
    for line in previous_block.splitlines():
        match = NUMBERED_EVENT_RE.match(line)
        if match:
            previous_events.append(match.group(1).strip())
    option_match = OPTION_RE.search(question)
    if option_match is None:
        raise ValueError("Unable to locate EventQA candidate list")
    parsed = ast.literal_eval(option_match.group(0))
    if not isinstance(parsed, list) or not all(isinstance(value, str) for value in parsed):
        raise ValueError("EventQA candidates must be a list of strings")
    candidates = [value.strip() for value in parsed]
    if not previous_events or len(candidates) < 2:
        raise ValueError("EventQA question has incomplete operands")
    return previous_events, candidates


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(parquet_path: Path, output_root: Path, source: str) -> dict[str, Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to read the official parquet file") from exc

    table = pq.read_table(parquet_path)
    contexts_dir = output_root / "contexts"
    contexts_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    context_records: list[dict[str, Any]] = []
    selected_table_rows: list[int] = []
    for table_index in range(table.num_rows):
        metadata = table["metadata"][table_index].as_py() or {}
        if metadata.get("source") != source:
            continue
        context_index = len(context_records)
        context_id = f"eventqa_full_book_{context_index}"
        context = str(table["context"][table_index].as_py())
        questions = list(table["questions"][table_index].as_py() or [])
        answers = list(table["answers"][table_index].as_py() or [])
        question_ids = list(metadata.get("qa_pair_ids") or [])
        if not (len(questions) == len(answers) == len(question_ids)):
            raise ValueError(f"Mismatched arrays in parquet row {table_index}")
        context_path = contexts_dir / f"{context_id}.txt"
        context_path.write_text(context, encoding="utf-8")
        selected_table_rows.append(table_index)
        context_records.append(
            {
                "context_id": context_id,
                "parquet_row": table_index,
                "path": str(context_path),
                "characters": len(context),
                "words": len(context.split()),
                "questions": len(questions),
            }
        )
        for question_index, (question, answers_for_question, official_id) in enumerate(
            zip(questions, answers, question_ids)
        ):
            previous_events, candidates = parse_eventqa_question(str(question))
            answer_list = (
                list(answers_for_question)
                if isinstance(answers_for_question, list)
                else [str(answers_for_question)]
            )
            if len(answer_list) != 1 or answer_list[0] not in candidates:
                raise ValueError(f"Invalid answer/candidate relation at row {table_index}, q {question_index}")
            rows.append(
                {
                    "instance_id": f"{context_id}_q_{question_index:03d}",
                    "domain": "EventQA",
                    "context_id": context_id,
                    "context_path": str(context_path),
                    "official_question_id": str(official_id),
                    "question_index": question_index,
                    "question": str(question),
                    "previous_events": previous_events,
                    "anchor_event": previous_events[-1],
                    "candidate_events": candidates,
                    "reference_answer": str(answer_list[0]),
                    "source": source,
                }
            )
    if not rows:
        raise ValueError(f"No rows found for metadata source {source!r}")
    question_path = output_root / "questions.jsonl"
    _write_jsonl(question_path, rows)
    manifest = {
        "status": "complete",
        "dataset": "ai-hyz/MemoryAgentBench",
        "dataset_revision": "7ea066982b140a19337e17e60d45d4076e042faf",
        "config": "Accurate_Retrieval",
        "split": "test",
        "source": source,
        "license": "mit",
        "official_repository_revision": "fe1735de8cf8b9908e1e3d3b5612afc815698062",
        "input_parquet": str(parquet_path),
        "selected_parquet_rows": selected_table_rows,
        "contexts": len(context_records),
        "questions": len(rows),
        "questions_path": str(question_path),
        "context_records": context_records,
        "answer_access_policy": "reference_answer is copied for evaluation only; retrieval adapters exclude it",
    }
    (output_root / "prepare_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare official MemoryAgentBench EventQA full")
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source", default="eventqa_full")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = prepare(args.parquet, args.output_root, args.source)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
