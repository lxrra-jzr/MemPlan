from __future__ import annotations

import argparse
import json
from pathlib import Path

from .longmtbench import load_parquet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize the public Long-MT-Bench+ parquet release"
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.output.exists() or args.manifest.exists()) and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite without --force: {args.output}"
        )
    rows = load_parquet(args.input)
    questions = sum(len(row["questions"]) for row in rows)
    sessions = sum(len(row["sessions"]) for row in rows)
    turns = sum(len(session) for row in rows for session in row["sessions"])
    if len(rows) != 11 or questions != 288 or sessions != 54 or turns != 720:
        raise ValueError(
            "Unexpected Long-MT-Bench+ release statistics: "
            f"conversations={len(rows)} questions={questions} "
            f"sessions={sessions} turns={turns}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "status": "complete",
        "dataset": "Long-MT-Bench+",
        "source_repository": "panzs19/Long-MT-Bench-Plus",
        "source_split": "default/test",
        "source_file": str(args.input),
        "source_bytes": args.input.stat().st_size,
        "conversations": len(rows),
        "sessions": sessions,
        "turns": turns,
        "questions": questions,
        "external_api_calls": 0,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
