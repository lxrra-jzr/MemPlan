from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .run_locomo_tmc import summarize
from .run_longmemeval_tmc import aggregate as aggregate_longmemeval


METHOD = "memory_query_compiler"
DATE_ANCHOR_RE = re.compile(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compose one syntax-selected frontend per memory query"
    )
    parser.add_argument("--structural", type=Path, required=True)
    parser.add_argument(
        "--anchored", "--arithmetic", dest="anchored", type=Path, required=True
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--domain", choices=("LoCoMo", "LongMemEvalS"), required=True)
    parser.add_argument("--revision", default="mqc_query_coordinate_v9")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_map(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return {
            str(row["instance_id"]): row
            for row in (json.loads(line) for line in handle if line.strip())
        }


def frontend_for_question(question: str) -> str:
    if DATE_ANCHOR_RE.search(str(question)):
        return "anchored"
    return "structural"


def main() -> int:
    args = parse_args()
    structural = read_map(args.structural)
    anchored = read_map(args.anchored)
    if set(structural) != set(anchored):
        raise ValueError("Structural and anchored frontends must cover identical queries")

    completed: list[dict[str, Any]] = []
    frontends: Counter[str] = Counter()
    for instance_id, structural_row in structural.items():
        frontend = frontend_for_question(str(structural_row["question"]))
        source = (
            anchored[instance_id]
            if frontend == "anchored"
            else structural_row
        )
        row = dict(source)
        row["method"] = METHOD
        row["memory_query_frontend"] = frontend
        row["memory_query_compiler_revision"] = args.revision
        completed.append(row)
        frontends[frontend] += 1

    output_dir = args.output_root / "retrieval" / args.domain
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{METHOD}.jsonl"
    if output_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite without --force: {output_path}")
    with output_path.open("w", encoding="utf-8") as handle:
        for row in completed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "status": "complete",
        "method": "Memory Query Compiler",
        "revision": args.revision,
        "domain": args.domain,
        "questions": len(completed),
        "frontend_rule_inputs": ["question_text"],
        "frontend_counts": dict(sorted(frontends.items())),
        "structural_source": str(args.structural),
        "anchored_source": str(args.anchored),
        "gold_answer_access": False,
        "gold_evidence_access": False,
        "dataset_label_routing": False,
        "external_api_calls": 0,
        "aggregate": {
            METHOD: (
                summarize(completed)
                if args.domain == "LoCoMo"
                else aggregate_longmemeval(completed)
            )
        },
    }
    (args.output_root / f"frontend_manifest_{args.domain}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
