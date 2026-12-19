from scopeledger.materialize_typed_operand_evidence import (
    bound_passages,
    execution_passage,
)


def test_execution_passage_exposes_result_and_exact_support() -> None:
    record = {
        "memory_program": {"target": "time", "operator": "lookup"},
        "executed_result": "calendar year 2022",
        "binding": {
            "supports": [
                {"evidence_id": 1, "quote": "I painted it last year"}
            ]
        },
    }
    value = execution_passage(record)
    assert "Validated result: calendar year 2022" in value
    assert "E1: I painted it last year" in value


def test_evidence_budget_keeps_execution_prefix() -> None:
    passages = ["result value", "one two three four", "five six seven"]
    assert bound_passages(passages, 5) == ["result value", "one two three"]
