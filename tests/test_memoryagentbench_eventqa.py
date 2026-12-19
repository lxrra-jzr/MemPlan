from scopeledger.prepare_memoryagentbench_eventqa import parse_eventqa_question
from scopeledger.run_eventqa_retrieval import (
    align_ordered_events,
    align_ordered_score_arrays,
    bounded_passages,
    choose_ordered_candidate,
    choose_successor_feasible_anchor,
    chunk_words,
    retrieval_input,
)


def test_parse_eventqa_question() -> None:
    question = """These are the events that have already occurred:

1. A first event happened.
2. A second event happened.

Below is a list of possible subsequent events:

['The real event happened.', 'A distractor happened.']

 Your task is to choose from the above events which event happens next based on the book excerpt.
"""
    previous, candidates = parse_eventqa_question(question)
    assert previous == ["A first event happened.", "A second event happened."]
    assert candidates == ["The real event happened.", "A distractor happened."]


def test_parse_eventqa_question_handles_quotes() -> None:
    question = """These are the events that have already occurred:
1. Pat read Lee's note.
Below is a list of possible subsequent events:
[\"Lee said it was Pat's turn.\", 'Pat left.']
Your task is to choose from the above events which event happens next based on the book excerpt.
"""
    previous, candidates = parse_eventqa_question(question)
    assert previous[-1] == "Pat read Lee's note."
    assert candidates[0] == "Lee said it was Pat's turn."


def test_chunking_and_budget_are_deterministic() -> None:
    text = " ".join(str(value) for value in range(12))
    assert chunk_words(text, 5, 2) == [
        "0 1 2 3 4",
        "3 4 5 6 7",
        "6 7 8 9 10",
        "9 10 11",
    ]
    passages = bounded_passages(["a b c", "d e f"], 5)
    assert passages == ["a b c", "d e"]


def test_ordered_candidate_enforces_source_order() -> None:
    matches = [
        {"candidate_index": 0, "chunk_index": 3, "score": 10.0},
        {"candidate_index": 1, "chunk_index": 8, "score": 4.0},
        {"candidate_index": 2, "chunk_index": 9, "score": 3.0},
    ]
    selected = choose_ordered_candidate(matches, anchor_index=7)
    assert selected["candidate_index"] == 1


def test_ordered_candidate_rejects_missing_successor() -> None:
    matches = [{"candidate_index": 0, "chunk_index": 3, "score": 10.0}]
    try:
        choose_ordered_candidate(matches, anchor_index=7)
    except ValueError as error:
        assert "source-ordered" in str(error)
    else:
        raise AssertionError("Expected the hard source-order constraint to reject the match")


def test_anchor_selection_enforces_joint_successor_feasibility() -> None:
    anchors = [12, 7, 3]
    scores = {12: 0.9, 7: 0.8, 3: 0.1}
    candidates = [[5, 6], [8]]
    assert choose_successor_feasible_anchor(anchors, scores, candidates) == 7


def test_ordered_event_alignment_combines_score_and_continuity() -> None:
    pools = [[1, 8], [3, 9], [5, 20]]
    scores = [
        {1: 0.9, 8: 0.2},
        {3: 0.8, 9: 0.7},
        {5: 0.6, 20: 0.9},
    ]
    assert align_ordered_events(pools, scores, gap_penalty=0.1) == [1, 3, 5]


def test_full_source_event_alignment_is_monotone() -> None:
    import numpy as np

    scores = [
        np.asarray([0.9, 0.1, 0.0, 0.0]),
        np.asarray([0.0, 0.8, 0.1, 0.0]),
        np.asarray([0.0, 0.0, 0.7, 0.75]),
    ]
    assert align_ordered_score_arrays(scores, gap_penalty=0.1) == [0, 1, 2]


def test_retrieval_input_excludes_evaluation_label() -> None:
    row = {
        "instance_id": "x",
        "domain": "EventQA",
        "context_id": "book",
        "question": "q",
        "previous_events": ["a"],
        "anchor_event": "a",
        "candidate_events": ["b", "c"],
        "reference_answer": "b",
        "source": "eventqa_full",
    }
    assert "reference_answer" not in retrieval_input(row)
