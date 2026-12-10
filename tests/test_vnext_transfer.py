import pytest

from butterfly.learning.vnext_transfer import (
    build_transfer_cases, selector_input, validate_selection, run_transfer,
)


def pool():
    return {"a": {"history": [], "prompt": "example", "answer": "value", "family": "private"}}


def test_selector_input_does_not_expose_labels_or_expected():
    case = build_transfer_cases(1)[0]
    request = selector_input(case, pool())
    assert set(request) == {"history", "current_user_turn", "examples"}
    assert set(request["examples"][0]) == {"id", "history", "prompt", "answer"}


@pytest.mark.parametrize("raw", ['{"ids":["bad"]}', '{"ids":["a","a"]}', '{"ids":[],"x":1}', 'null'])
def test_invalid_selection(raw):
    with pytest.raises(ValueError):
        validate_selection(raw, pool())


def test_transfer_new_domains_and_reproducibility():
    cases = build_transfer_cases(123)
    assert len(cases) == 15
    assert cases == build_transfer_cases(123)
    assert not any(".txt" in case["expected"] for case in cases)


def test_transfer_improvement_with_no_control_regression():
    cases = build_transfer_cases(123)
    ordered_prompts = {case["prompt"] for case in cases if case["group"] == "ordered_transfer"}
    def choose(request, available):
        return ["a"] if request["current_user_turn"] in ordered_prompts else []
    def answer(case, examples):
        return (case["expected"] if examples or case["group"] != "ordered_transfer" else "wrong", "stop")
    report = run_transfer(cases, pool(), choose, answer)
    assert report["status"] == "transfer_improvement_experimental"
    assert report["baseline"]["correct"] == 9
    assert report["retrieval"]["correct"] == 15


def test_irrelevant_retrieval_rejected_even_if_scores_perfect():
    result = run_transfer(build_transfer_cases(1), pool(), lambda request, available: ["a"],
                          lambda case, examples: (case["expected"], "stop"))
    assert result["status"] == "transfer_regression_or_irrelevant_retrieval"
    assert result["unnecessary_retrieval"] == 3


def test_empty_pool_no_inference():
    def unexpected(*args):
        pytest.fail("Should not infer without recovered lessons")
    assert run_transfer([], {}, unexpected, unexpected)["status"] == "no_recovered_lessons"
