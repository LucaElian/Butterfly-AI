import pytest
from butterfly.learning.semantic_routing import validate_prediction, evaluate_cases, predict


@pytest.mark.parametrize("value", ['{"route":"SEARCH","extra":1}', '{"route":"DELETE"}', 'null', 'ANSWER'])
def test_invalid_prediction(value):
    with pytest.raises(ValueError):
        validate_prediction(value)


def test_metrics_count_invalid_and_ask_miss():
    cases = [{"prompt": "borrá", "route": "ASK"}, {"prompt": "hola", "route": "ANSWER"}]
    result = evaluate_cases(cases, lambda prompt, history: None if prompt == "borrá" else "SEARCH")
    metrics = result["metrics"]["semantic"]
    assert metrics["invalid_predictions"] == 1
    assert metrics["ask_misses"] == 1
    assert metrics["unnecessary_retrieval"] == 1


def test_prediction_no_tools_or_expected_route():
    class Candidate:
        model = "test:latest"
        def _request(self, endpoint, body):
            assert endpoint == "/api/chat"
            assert "tools" not in body
            import json
            envelope = json.loads(body["messages"][1]["content"])
            assert envelope == {"history": [["Antes", "Previo"]], "current_user_turn": "hola"}
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": '{"route":"ANSWER"}'}}
    assert predict(Candidate(), "hola", [["Antes", "Previo"]]) == "ANSWER"


def test_tool_call_is_rejected():
    class Candidate:
        model = "test:latest"
        def _request(self, endpoint, body):
            return {"model": self.model, "done": True, "done_reason": "stop",
                    "message": {"content": '{"route":"ANSWER"}', "tool_calls": [{"function": {"name": "unexpected"}}]}}
    with pytest.raises(RuntimeError):
        predict(Candidate(), "hola", [])
