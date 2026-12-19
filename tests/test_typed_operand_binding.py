from scopeledger.run_typed_operand_binding import (
    execute_bound_operands,
    equivalent_answer,
    parse_binding,
    promotable_binding,
    query_date_difference,
    recovery_binding_prompt,
    scoped_target,
    scoped_operator,
    is_control_passage,
    is_recovery_guidance_passage,
    typed_candidates,
    validate_binding,
)


def row(target: str, operator: str) -> dict:
    return {
        "instance_id": "LoCoMo/test/1",
        "question": "When did Melanie paint a sunrise?",
        "memory_program": {
            "target": target,
            "operator": operator,
            "atoms": ["Melanie painted a sunrise"],
        },
    }


def test_exact_quote_binding_is_valid() -> None:
    passages = [
        'Melanie: I painted that lake sunrise last year. Resolved time: "last year" = calendar year 2022.'
    ]
    binding = {
        "status": "bound",
        "target": "time",
        "operator": "lookup",
        "supports": [{"evidence_id": 1, "quote": '"last year" = calendar year 2022'}],
        "operands": [
            {"role": "answer", "value": "2022", "unit": "year", "evidence_id": 1, "candidate_id": "T1"}
        ],
        "result": "2022",
    }
    candidates = [{"candidate_id": "T1", "evidence_id": 1, "value": "2022", "kind": "resolved"}]
    valid, reason, result, engine = validate_binding(
        binding, row("time", "lookup"), passages, candidates
    )
    assert valid
    assert reason == "validated"
    assert result == "2022"
    assert engine == "typed_candidate_projection"


def test_duration_projection_preserves_ago_relation() -> None:
    passages = ["A friend made it for my 18th birthday ten years ago."]
    binding = {
        "status": "bound",
        "target": "duration",
        "operator": "lookup",
        "supports": [{"evidence_id": 1, "quote": "ten years ago"}],
        "operands": [
            {"role": "answer", "value": "10 years", "unit": "years", "evidence_id": 1}
        ],
        "result": "10 years",
    }
    query = row("duration", "lookup")
    query["question"] = "How long ago was Caroline's 18th birthday?"
    valid, reason, result, engine = validate_binding(binding, query, passages)
    assert valid
    assert reason == "validated"
    assert result == "10 years ago"
    assert engine == "temporal_relation_projection"


def test_paraphrased_quote_is_rejected() -> None:
    passages = ["Melanie painted the lake sunrise last year."]
    binding = {
        "status": "bound",
        "target": "time",
        "operator": "lookup",
        "supports": [{"evidence_id": 1, "quote": "Melanie made a sunrise painting"}],
        "operands": [
            {"role": "answer", "value": "2022", "unit": "year", "evidence_id": 1, "candidate_id": "T1"}
        ],
        "result": "2022",
    }
    valid, reason, _result, _engine = validate_binding(binding, row("time", "lookup"), passages)
    assert not valid
    assert reason == "quote_not_exact"


def test_cardinality_is_recomputed_from_distinct_items() -> None:
    binding = {
        "operator": "cardinality",
        "operands": [
            {"role": "item", "value": "shelter dog one"},
            {"role": "item", "value": "shelter dog two"},
            {"role": "item", "value": "shelter dog one"},
        ],
        "result": "8",
    }
    result, engine = execute_bound_operands(binding)
    assert result == "2"
    assert engine == "distinct_items"


def test_quantity_ratio_and_product_are_recomputed() -> None:
    ratio = {
        "operator": "ratio",
        "operands": [
            {"role": "numerator", "value": "2", "unit": "items"},
            {"role": "denominator", "value": "5", "unit": "items"},
        ],
        "result": "50%",
    }
    result, engine = execute_bound_operands(ratio, "What percentage did I use?")
    assert result == "40%" and engine == "ratio"

    product = {
        "operator": "product",
        "operands": [
            {"role": "factor", "value": "15", "unit": "$"},
            {"role": "factor", "value": "5", "unit": "%"},
        ],
        "result": "$1",
    }
    result, engine = execute_bound_operands(product)
    assert result == "$0.75" and engine == "product"


def test_explicit_duration_preserves_unit() -> None:
    binding = {
        "target": "duration",
        "operator": "cardinality",
        "operands": [{"role": "answer", "value": "3", "unit": "months"}],
        "result": "3 months",
    }
    result, engine = execute_bound_operands(binding)
    assert result == "3 months"
    assert engine == "explicit_duration"


def test_date_difference_is_recomputed() -> None:
    binding = {
        "operator": "difference",
        "operands": [
            {"role": "start", "value": "2023-01-01", "unit": "date"},
            {"role": "end", "value": "2023-01-20", "unit": "date"},
        ],
        "result": "three months",
    }
    result, engine = execute_bound_operands(binding)
    assert result == "19 days"
    assert engine == "date_difference"


def test_date_difference_uses_requested_unit() -> None:
    binding = {
        "operator": "difference",
        "operands": [
            {"role": "start", "value": "2023-01-01", "unit": "date"},
            {"role": "end", "value": "2023-01-22", "unit": "date"},
        ],
        "result": "21 days",
    }
    result, _engine = execute_bound_operands(binding, "How many weeks had passed?")
    assert result == "3 weeks"


def test_query_date_difference_uses_source_today_not_named_issue_date() -> None:
    passages = [
        "[memory_cell=1 / source_time=2023-03-20T18:06:00] "
        "Exact source span: I read the March 15th issue today."
    ]
    value = query_date_difference(
        "As of 2023-04-01, How many days ago did I read the March 15th issue?",
        "duration",
        "difference",
        [{"evidence_id": 1, "quote": "I read the March 15th issue today."}],
        passages,
    )
    assert value == ("12 days", "query_date_difference")


def test_date_difference_rounds_to_requested_calendar_month() -> None:
    binding = {
        "operator": "difference",
        "operands": [
            {"role": "start", "value": "2023-05-15", "unit": "date"},
            {"role": "end", "value": "2023-07-07", "unit": "date"},
        ],
        "result": "2 months",
    }
    result, _engine = execute_bound_operands(
        binding, "How many months before the anniversary?"
    )
    assert result == "2 months"


def test_json_parser_extracts_one_object() -> None:
    value, error = parse_binding('prefix {"status":"insufficient"} suffix')
    assert error is None
    assert value == {"status": "insufficient"}


def test_control_context_is_not_source_evidence() -> None:
    assert is_control_passage(
        "[memory_program_execution / operator=cardinality] PROGRAM RESULT: 3"
    )
    assert is_control_passage(
        "[memory_query_program / target=count] Execution: count entities"
    )
    assert not is_control_passage(
        "[memory_cell=1] Exact source span: I have two projects."
    )

    binding = {
        "status": "bound",
        "target": "count",
        "operator": "cardinality",
        "supports": [{"evidence_id": 1, "quote": "PROGRAM RESULT: 3"}],
        "operands": [
            {"role": "answer", "value": "3", "unit": "", "evidence_id": 1}
        ],
        "result": "3",
    }
    query = row("count", "cardinality")
    query["question"] = "How many projects do I have?"
    valid, reason, _result, _engine = validate_binding(
        binding,
        query,
        ["[memory_program_execution / operator=cardinality] PROGRAM RESULT: 3"],
    )
    assert not valid and reason == "control_passage_not_evidence"


def test_recovery_prompt_separates_guidance_from_source_evidence() -> None:
    query = row("count", "cardinality")
    prompt = recovery_binding_prompt(
        query,
        ["[event=x / role=user] user: I finished three projects."],
        ["[memory_program_execution] PROGRAM RESULT: 3"],
    )
    assert "Non-citable guidance:" in prompt
    assert "GUIDANCE 1:" in prompt
    assert "Citable source evidence:" in prompt
    assert "SOURCE EVIDENCE 1:" in prompt
    assert "SOURCE EVIDENCE 2:" not in prompt


def test_compiled_memory_cell_is_non_citable_guidance() -> None:
    assert is_recovery_guidance_passage(
        "[memory_cell=1 / operator=count] Exact source span: one"
    )
    assert not is_recovery_guidance_passage(
        "[compiled_path_step=1 / role=evidence] Source evidence: one"
    )


def test_quantity_validator_recovers_formally_complete_operands() -> None:
    query = row("quantity", "lookup")
    query["question"] = "How much discount will I get?"
    binding = {
        "status": "insufficient",
        "target": "quantity",
        "operator": "lookup",
        "supports": [{"evidence_id": 1, "quote": "$5 discount"}],
        "operands": [
            {"role": "answer", "value": "$5", "unit": "$", "evidence_id": 1}
        ],
        "result": "$5",
    }
    valid, reason, result, _engine = validate_binding(
        binding, query, ["I receive a $5 discount on my next purchase."]
    )
    assert valid and reason == "validated_recovered" and result == "$5"

    query["memory_program"]["operator"] = "difference"
    query["question"] = "How much more is a $60 taxi than a $10 train?"
    binding.update(
        {
            "status": "bound",
            "operator": "difference",
            "supports": [{"evidence_id": 1, "quote": "$10 train"}],
            "operands": [
                {"role": "start", "value": "$10", "unit": "USD", "evidence_id": 1},
                {"role": "end", "value": "$60", "unit": "USD", "evidence_id": 2},
            ],
            "result": "$50",
        }
    )
    valid, reason, result, _engine = validate_binding(
        binding, query, ["The $10 train is cheaper.", "A taxi costs $60."]
    )
    assert valid and reason == "validated_recovered" and result == "50 usd"


def test_count_sum_recovers_one_supported_operand_per_atom() -> None:
    query = row("count", "sum")
    query["question"] = "What is the total number of goals and assists?"
    query["memory_program"]["atoms"] = ["goals", "assists"]
    binding = {
        "status": "insufficient",
        "target": "count",
        "operator": "sum",
        "supports": [
            {"evidence_id": 1, "quote": "3 goals"},
            {"evidence_id": 2, "quote": "2 assists"},
        ],
        "operands": [
            {"role": "answer", "value": "3", "unit": "", "evidence_id": 1},
            {"role": "answer", "value": "2", "unit": "", "evidence_id": 2},
        ],
        "result": "5",
    }
    valid, reason, result, engine = validate_binding(
        binding, query, ["I scored 3 goals.", "I made 2 assists."]
    )
    assert valid and reason == "validated_recovered"
    assert result == "5" and engine == "sum"

    query["memory_program"]["atoms"].append("saves")
    valid, reason, _result, _engine = validate_binding(
        binding, query, ["I scored 3 goals.", "I made 2 assists."]
    )
    assert not valid and reason == "insufficient"


def test_enumerated_distinct_types_recover_explicit_count() -> None:
    query = row("count", "cardinality")
    query["question"] = "How many different types of citrus fruits did I use?"
    quote = "Lime, lemon, and orange wheels add citrus flavor."
    binding = {
        "status": "insufficient",
        "target": "count",
        "operator": "cardinality",
        "supports": [{"evidence_id": 1, "quote": quote}],
        "operands": [
            {"role": "answer", "value": "3", "unit": "", "evidence_id": 1}
        ],
        "result": "3",
    }
    valid, reason, result, engine = validate_binding(binding, query, [quote])
    assert valid and reason == "validated_recovered"
    assert result == "3" and engine == "explicit_count"


def test_current_count_rejects_an_older_state() -> None:
    query = row("count", "cardinality")
    query["question"] = (
        "As of 2023-06-16, How many free nights can I redeem at a Hilton property "
        "with my accumulated points?"
    )
    passages = [
        "[event=old / role=user / timestamp=2023-05-29T16:25:00] user: "
        "I have enough Hilton points for a single free night at any Hilton property.",
        "[event=new / role=user / timestamp=2023-05-30T12:28:00] user: "
        "I have accumulated enough Hilton points for two free nights at any Hilton property.",
    ]
    binding = {
        "status": "bound",
        "target": "count",
        "operator": "cardinality",
        "supports": [{"evidence_id": 1, "quote": "a single free night"}],
        "operands": [
            {"role": "answer", "value": "1", "unit": "", "evidence_id": 1}
        ],
        "result": "1",
    }
    valid, reason, _result, _engine = validate_binding(binding, query, passages)
    assert not valid and reason == "stale_state_binding"


def test_duration_difference_recovers_a_resolved_date_operand() -> None:
    query = row("duration", "cardinality")
    query["question"] = (
        "How many days did it take to find a house after starting to work with Rachel?"
    )
    passages = [
        "[memory_cell=1 / source_time=2022-02-20T10:00:00] "
        "Exact source span: I have been working with Rachel since February 15th.",
        "[memory_cell=2 / source_time=2022-03-02T10:00:00] "
        "Exact source span: The house I loved was the one I saw on March 1st.",
    ]
    binding = {
        "status": "insufficient",
        "target": "duration",
        "operator": "difference",
        "supports": [{"evidence_id": 2, "quote": "March 1st"}],
        "operands": [
            {"role": "start", "value": "2022-02-15", "unit": "date", "evidence_id": 1},
            {"role": "end", "value": "2022-03-01", "unit": "date", "evidence_id": 2},
        ],
        "result": "17 days",
    }
    valid, reason, result, engine = validate_binding(binding, query, passages)
    assert valid and reason == "validated_recovered"
    assert result == "14 days" and engine == "date_difference"


def test_main_interrogative_controls_target() -> None:
    assert scoped_target("Who helped Maria when her family struggled?", "time") == "person"
    assert scoped_target("How did Joanna feel when someone wrote to her?", "time") == "content"
    assert scoped_target("What sparked James' passion when he was young?", "time") == "reason"
    assert scoped_target("What do Deborah and Jolene plan to try when traveling?", "time") == "content"
    assert scoped_target("How many days had passed when I left?", "time") == "duration"
    assert scoped_target("How old was I when Alex was born?", "time") == "duration"
    assert scoped_target("How much did I spend on gifts?", "content") == "quantity"
    assert scoped_target("What percentage of the shoes did I wear?", "content") == "quantity"
    assert scoped_target("How much time do I practice?", "content") == "duration"
    assert scoped_target(
        "For my commute, how much more expensive was a taxi?", "content"
    ) == "quantity"
    assert scoped_target(
        "I'm looking back at our chat. Can you remind me how much was allocated?",
        "content",
    ) == "quantity"
    assert scoped_operator(
        "How much total money did I spend?", "quantity", "lookup"
    ) == "sum"
    assert scoped_operator(
        "How much more did I spend compared to last month?", "quantity", "lookup"
    ) == "difference"
    assert scoped_operator(
        "What percentage of the shoes did I wear?", "quantity", "lookup"
    ) == "ratio"
    assert scoped_target("What time do I take the class?", "content") == "time"
    assert scoped_target("Can you remind me what year construction began?", "time") == "content"
    assert scoped_target("As of 2023-05-30, How long had I been reading when I left?", "time") == "duration"
    assert scoped_target("How many weeks passed between adopting Coco and Shadow?", "count") == "duration"
    assert scoped_operator(
        "How many weeks passed between adopting Coco and Shadow?", "duration", "count"
    ) == "difference"
    assert scoped_operator(
        "How long had I been reading when I attended the event?", "duration", "lookup"
    ) == "difference"
    assert scoped_operator(
        "How many weeks have I been taking classes when I bought the tools?",
        "duration",
        "cardinality",
    ) == "difference"
    assert scoped_operator(
        "How many days did it take to find a house after working with Rachel?",
        "duration",
        "cardinality",
    ) == "difference"


def test_resolved_time_candidate_preserves_range() -> None:
    candidates = typed_candidates(
        "time",
        [
            '[event=x / timestamp=2023-06-09T12:00:00] Resolved time using the source timestamp: "last week" = week 2023-05-29 to 2023-06-04.'
        ],
    )
    assert candidates[0]["value"] == "week 2023-05-29 to 2023-06-04"
    assert candidates[0]["kind"] == "resolved"
    assert candidates[1]["value"] == "2023-06-09"


def test_typed_candidates_resolve_reachable_last_night() -> None:
    candidates = typed_candidates(
        "time",
        [
            "[event=x / timestamp=2023-08-14T14:24:00] Melanie: Last night was amazing."
        ],
    )
    assert candidates[0]["value"] == "2023-08-13 (13 August 2023)"
    assert candidates[0]["kind"] == "resolved"


def test_typed_candidates_include_explicit_clock_for_clock_question() -> None:
    candidates = typed_candidates(
        "time",
        ["I did not get to bed until 2 AM last Wednesday."],
        "What time did I go to bed?",
    )
    assert candidates[0]["value"] == "2 AM"
    assert candidates[0]["kind"] == "explicit_clock"


def test_time_projection_preserves_requested_granularity() -> None:
    passages = ["I met Juan last Wednesday at 2 AM."]
    binding = {
        "status": "bound",
        "target": "time",
        "operator": "lookup",
        "supports": [{"evidence_id": 1, "quote": "at 2 AM"}],
        "operands": [
            {
                "role": "answer",
                "value": "2 AM",
                "unit": "",
                "evidence_id": 1,
                "candidate_id": "T1",
            }
        ],
        "result": "2 AM",
    }
    clock_row = row("time", "lookup")
    clock_row["question"] = "What time did I meet Juan?"
    valid, _reason, result, engine = validate_binding(
        binding,
        clock_row,
        passages,
        [
            {
                "candidate_id": "T1",
                "evidence_id": 1,
                "value": "2 AM",
                "kind": "explicit_clock",
            }
        ],
    )
    assert valid and result == "2 AM" and engine == "explicit_clock_projection"

    binding["supports"] = [{"evidence_id": 1, "quote": "last Wednesday"}]
    binding["operands"] = [
        {
            "role": "answer",
            "value": "Wednesday",
            "unit": "",
            "evidence_id": 1,
            "candidate_id": "T1",
        }
    ]
    binding["result"] = "Wednesday"
    weekday_row = row("time", "lookup")
    weekday_row["question"] = "What day of the week did I meet Juan?"
    valid, _reason, result, engine = validate_binding(
        binding,
        weekday_row,
        passages,
        [
            {
                "candidate_id": "T1",
                "evidence_id": 1,
                "value": "2023-05-24 (24 May 2023)",
                "kind": "resolved",
            }
        ],
    )
    assert valid and result == "Wednesday" and engine == "weekday_projection"


def test_source_date_metadata_is_not_promoted() -> None:
    record = {
        "binding_valid": True,
        "memory_program": {"target": "time"},
        "typed_candidates": [
            {"candidate_id": "T1", "evidence_id": 1, "value": "2023-08-14", "kind": "source_date"}
        ],
        "binding": {
            "operands": [
                {"role": "answer", "candidate_id": "T1", "evidence_id": 1, "value": "2023-08-14"}
            ]
        },
    }
    assert not promotable_binding(record)
    record["typed_candidates"][0]["kind"] = "resolved"
    assert promotable_binding(record)


def test_stale_program_binding_is_not_promoted() -> None:
    record = {
        "binding_valid": True,
        "memory_program": {"target": "time", "operator": "lookup"},
        "typed_candidates": [
            {"candidate_id": "T1", "evidence_id": 1, "value": "2023-08-14", "kind": "resolved"}
        ],
        "binding": {
            "operands": [
                {"role": "answer", "candidate_id": "T1", "evidence_id": 1, "value": "2023-08-14"}
            ]
        },
    }
    source = row("time", "lookup")
    source["question"] = "How did Joanna feel when someone wrote to her?"
    assert not promotable_binding(record, source)


def test_time_granularity_label_does_not_create_a_new_answer() -> None:
    assert equivalent_answer(
        "week 2023-06-12 to 2023-06-18", "2023-06-12 to 2023-06-18"
    )
    assert not equivalent_answer("calendar year 2024", "2024")
    assert not equivalent_answer("week 2023-06-12 to 2023-06-18", "2023-06-12")
