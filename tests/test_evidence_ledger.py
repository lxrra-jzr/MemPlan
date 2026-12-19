from __future__ import annotations

import copy
import unittest

from scopeledger.execute_evidence_ledger import (
    METHOD_REVISION,
    apply_evidence_ledger,
    execute_evidence_ledger,
    parse_cell,
)


def cell(
    number: int,
    text: str,
    *,
    atom: int = 1,
    speaker: str = "User",
    event: str | None = None,
    source_time: str = "2023-05-20T09:02:00",
) -> str:
    source = event or f"sample/user_turn_{number}/001/01"
    return (
        f"[memory_cell={number} / operator=sum / atom={atom} / target=count / "
        f"source_event={source} / speaker={speaker} / "
        f"source_time={source_time}] Exact source span: "
        f"{text}"
    )


class EvidenceLedgerTest(unittest.TestCase):
    def test_cell_parser_preserves_provenance(self) -> None:
        parsed = parse_cell(cell(3, "I caught 12 bass."))
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.number, 3)
        self.assertEqual(parsed.source_fact, "sample/user_turn_3/001")
        self.assertEqual(parsed.speaker, "User")

    def test_cardinality_selects_packed_not_worn_count(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "How many shirts did I pack for the trip?",
                "memory_program": {
                    "operator": "cardinality",
                    "atoms": ["shirts packed for the trip"],
                },
                "retrieved_passages": [
                    cell(
                        1,
                        "On my trip, I brought 7 shirts and 5 pairs of shorts, "
                        "but I only ended up wearing 3 shirts and 2 shorts.",
                    )
                ],
            }
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["value"], 7)

    def test_sum_deduplicates_same_source_fact(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "How much money did I raise for charity in total?",
                "memory_program": {
                    "operator": "sum",
                    "atoms": ["charity money raised"],
                },
                "retrieved_passages": [
                    cell(1, "I raised $500 for the shelter.", event="x/a/001/01"),
                    cell(2, "I raised $500 for the shelter.", event="x/a/001/02"),
                    cell(3, "I raised $250 for the food bank.", event="x/b/001/01"),
                ],
            }
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["value"], 750)
        self.assertEqual(len(result["supports"]), 2)

    def test_sum_multiplies_explicit_each_price(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "What is the total amount I earned selling the plants?",
                "memory_program": {
                    "operator": "sum",
                    "atoms": ["plant sales amount"],
                },
                "retrieved_passages": [
                    cell(1, "I sold 20 potted plants for $7.5 each at the market.")
                ],
            }
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["value"], 150)
        self.assertIn("20 × 7.5", result["text"])

    def test_multi_atom_duration_is_normalized_before_sum(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "How many hours in total did I spend on both activities?",
                "memory_program": {
                    "operator": "sum",
                    "atoms": ["first activity duration", "second activity duration"],
                },
                "retrieved_passages": [
                    cell(1, "I spent 90 minutes on the first activity.", atom=1),
                    cell(2, "I spent 2 hours on the second activity.", atom=2),
                ],
            }
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["value"], 3.5)
        self.assertEqual(result["unit"], "hour")

    def test_future_suggestion_falls_back(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "How many bikes do I own?",
                "memory_program": {
                    "operator": "cardinality",
                    "atoms": ["bikes owned"],
                },
                "retrieved_passages": [
                    cell(1, "You could buy 3 bikes if your budget allows.", speaker="Assistant")
                ],
            }
        )
        self.assertIsNone(result)

    def test_count_rejects_numeric_modifier_of_another_entity(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "How many projects am I leading?",
                "memory_program": {
                    "operator": "cardinality",
                    "atoms": ["projects currently led"],
                },
                "retrieved_passages": [
                    cell(1, "I am leading a team of five engineers on the project.")
                ],
            }
        )
        self.assertIsNone(result)

    def test_latest_ordinal_updates_prior_total(self) -> None:
        result = execute_evidence_ledger(
            {
                "question": "As of 2023-05-10, how many projects have I completed?",
                "memory_program": {
                    "operator": "cardinality",
                    "atoms": ["projects completed"],
                },
                "retrieved_passages": [
                    cell(
                        1,
                        "I completed 4 projects.",
                        event="x/a/001/01",
                        source_time="2023-04-01T09:00:00",
                    ),
                    cell(
                        2,
                        "I just finished my 5th project.",
                        event="x/b/001/01",
                        source_time="2023-05-01T09:00:00",
                    ),
                ],
            }
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["value"], 5)

    def test_reference_and_labels_cannot_change_execution(self) -> None:
        base = {
            "instance_id": "LongMemEvalS/synthetic",
            "question": "How many bikes do I own?",
            "memory_program": {"operator": "cardinality", "atoms": ["bikes owned"]},
            "retrieved_passages": [
                "[memory_program_execution / operator=cardinality] PROGRAM RESULT: 0",
                cell(1, "I own 3 bikes: a road bike, mountain bike, and commuter bike."),
            ],
            "reference_answer": "3",
            "qtype": "counting",
            "judge_score": 1,
            "stage_calls": {},
        }
        altered = copy.deepcopy(base)
        altered["reference_answer"] = "999"
        altered["qtype"] = "changed"
        altered["judge_score"] = 0
        left, left_changed = apply_evidence_ledger(base)
        right, right_changed = apply_evidence_ledger(altered)
        self.assertTrue(left_changed and right_changed)
        self.assertEqual(left["retrieved_passages"], right["retrieved_passages"])
        self.assertEqual(left["evidence_ledger_execution"], right["evidence_ledger_execution"])
        self.assertEqual(left["memory_query_compiler_revision"], METHOD_REVISION)


if __name__ == "__main__":
    unittest.main()
