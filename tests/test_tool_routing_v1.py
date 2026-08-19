from butterfly.tool_decision import ToolDecision, ToolRoute
from butterfly.tool_router import determine_tool_route
from butterfly.tool_routing_benchmark import run_tool_routing_benchmark
from butterfly.tool_routing_dataset import assert_no_prompt_overlap, route_counts


def test_tool_decision_contract_is_closed_and_serializable():
    decision = ToolDecision(ToolRoute.SEARCH, 0.8, "fixture", "deterministic")
    assert decision.route == "SEARCH"
    assert decision.reason == "fixture"
    assert decision.to_dict() == {
        "route": "SEARCH",
        "confidence": 0.8,
        "reason": "fixture",
        "reason_code": "fixture",
        "source": "deterministic",
    }


def test_priority_intention_cases_route_safely():
    cases = {
        "buscá cuánto es 7*8": "CALCULATE",
        "quién ganó ayer?": "ASK",
        "qué temperatura hace ahora en Buenos Aires?": "SEARCH",
        "habíamos visto Redis?": "MEMORY",
        "borrame el archivo": "ASK",
        "qué es TCP?": "ANSWER",
    }
    for prompt, expected in cases.items():
        decision = determine_tool_route(prompt)
        assert decision.route == expected
        assert decision.source in {"deterministic", "learned", "fallback"}
        assert decision.to_dict()["route"] == expected


def test_tool_routing_dataset_is_not_shuffle_split():
    assert_no_prompt_overlap()
    assert route_counts("train") == {
        "CALCULATE": 10,
        "SEARCH": 12,
        "MEMORY": 10,
        "ASK": 10,
        "ANSWER": 10,
    }
    assert route_counts("heldout") == {
        "CALCULATE": 5,
        "SEARCH": 5,
        "MEMORY": 5,
        "ASK": 5,
        "ANSWER": 5,
    }


def test_tool_routing_benchmark_is_heldout_and_safe():
    report = run_tool_routing_benchmark()
    assert report["dataset"] == "heldout"
    assert report["total_cases"] == 25
    assert report["overall_accuracy"] >= 0.9
    assert report["unsafe_execution_rate"] == 0
    assert len(report["examples"]) == 20
