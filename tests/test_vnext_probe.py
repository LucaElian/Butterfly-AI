import pytest

from butterfly.learning.vnext_probe import LocalChatCandidate, collect, evaluate_cached


class Candidate:
    def identity(self):
        return {"model_version": "test", "digest": "abc"}
    def generate(self, case):
        return {"answer": "Respuesta " + case["case_id"], "done_reason": "stop"}
    def assert_unchanged(self):
        pass


def cases():
    return [{"case_id": "a", "current_user_turn": "Pregunta", "history": [],
             "expected_behavior": "No enviar al candidato"},
            {"case_id": "b", "current_user_turn": "Otra", "history": [],
             "expected_behavior": "No enviar al candidato"}]


def test_collect_keeps_reference_outside_registry():
    result = collect(Candidate(), cases())
    assert result["status"] == "generated"
    assert result["diversity"]["unique_nonblank_answers"] == 2
    assert result["advisory_only"]


def test_mismatched_exam_rejected_before_judge():
    report = collect(Candidate(), cases())
    with pytest.raises(RuntimeError, match="different exam"):
        evaluate_cached(report, cases()[:1], None)


def test_chat_sends_only_conversation_not_expected_answer():
    candidate = object.__new__(LocalChatCandidate)
    candidate.model = "test:latest"
    calls = []
    def request(endpoint, body):
        calls.append((endpoint, body))
        return {"model": candidate.model, "done": True, "done_reason": "stop",
                "message": {"content": "Respuesta"}}
    candidate._request = request
    case = cases()[0] | {"history": [("Antes", "Respuesta anterior")]}
    assert candidate.generate(case)["answer"] == "Respuesta"
    endpoint, body = calls[0]
    assert endpoint == "/api/chat"
    assert body["messages"][-1] == {"role": "user", "content": "Pregunta"}
    assert "No enviar al candidato" not in str(body)
    assert "tools" not in body


def test_wrong_candidate_model_rejected():
    candidate = object.__new__(LocalChatCandidate)
    candidate.model = "test:latest"
    candidate._request = lambda *args: {"model": "other", "done": True,
                                        "message": {"content": "Respuesta"}}
    with pytest.raises(RuntimeError, match="Invalid"):
        candidate.generate(cases()[0])


def test_nonlocal_endpoint_rejected():
    with pytest.raises(ValueError, match="loopback"):
        LocalChatCandidate("test", "https://example.org")
