"""Replay synthetic planner and binder outputs through the MemPlan core."""

import json

from scopeledger.memory_program import parse_program
from scopeledger.run_typed_operand_binding import program, validate_binding


def main():
    question = "How many days passed between the workshop and the concert?"
    passages = ["The workshop was on 2024-03-02.", "The concert was on 2024-03-09."]
    planner_output = {
        "target": "duration",
        "operator": "difference",
        "atoms": ["workshop date", "concert date"],
    }
    parsed = parse_program(json.dumps(planner_output), question)
    row = {"question": question, "memory_program": parsed.as_dict()}
    plan = program(row)
    binding = {
        "status": "bound",
        "target": "duration",
        "operator": "difference",
        "supports": [
            {"evidence_id": 1, "quote": "workshop was on 2024-03-02"},
            {"evidence_id": 2, "quote": "concert was on 2024-03-09"},
        ],
        "operands": [
            {"role": "start", "value": "2024-03-02", "unit": "date", "evidence_id": 1},
            {"role": "end", "value": "2024-03-09", "unit": "date", "evidence_id": 2},
        ],
        "result": "9 days",  # Intentionally wrong: the executor recomputes it.
    }
    valid, reason, answer, engine = validate_binding(binding, row, passages)
    if not valid:
        raise ValueError(reason)
    print(question)
    print(f"Plan: {plan['operator']} ({plan['target']})")
    print(f"Proposed: {binding['result']} | Computed: {answer} ({engine})")
    assert answer == "7 days"


if __name__ == "__main__":
    main()
