import json
import pytest

from butterfly.computer_use import intent_abstraction as abstraction


def test_rule_requires_bounded_string(monkeypatch):
    for value in ({}, {"rule": ""}, {"rule": "x" * 361}, {"rule": "ok", "extra": 1}):
        monkeypatch.setattr(abstraction, "request_action", lambda *a, **k: value)
        with pytest.raises(abstraction.InvalidModelAction):
            abstraction.extract_rule(None, [])
    monkeypatch.setattr(abstraction, "request_action", lambda *a, **k: {"rule": "regla general"})
    assert abstraction.extract_rule(None, []) == "regla general"


def test_abstraction_must_beat_both_and_protect_correct_cases():
    rows = [
        {"case": "1", "expected": "zip", "baseline": "indeterminado",
         "examples": "zip", "abstract": "zip"},
        {"case": "2", "expected": "tar", "baseline": "indeterminado",
         "examples": "indeterminado", "abstract": "tar"},
    ]
    assert abstraction.abstract_scores(rows, [{}], ("zip", "tar"))["decision"] == "accepted_experimental"
    rows[1]["abstract"] = "zip"
    assert abstraction.abstract_scores(rows, [{}], ("zip", "tar"))["decision"] == "rejected_or_inconclusive"
    rows[1]["abstract"] = "tar"
    rows[1]["examples"] = "tar"
    assert abstraction.abstract_scores(rows, [{}], ("zip", "tar"))["decision"] == "rejected_or_inconclusive"


def test_rule_frozen_before_new_domain_evaluation(tmp_path, monkeypatch):
    class Candidate:
        def identity(self):
            return {"digest": "test"}
        def assert_unchanged(self):
            pass

    class Store:
        def vnext_learning_packets(self, digest, limit):
            assert digest == "test"
            return []

    lesson = {"prompt": "example from another domain", "answer": "corte"}
    monkeypatch.setattr(abstraction, "ROOT", tmp_path)
    monkeypatch.setattr(abstraction, "new_candidate", lambda *a, **k: Candidate())
    monkeypatch.setattr(abstraction, "open_intent_store", Store)
    monkeypatch.setattr(abstraction, "recover_intent_packet", lambda *a: ("key", [lesson]))
    seen = []
    expected = {request: goal for _, _, cases in abstraction.DOMAINS for _, request, goal in cases}

    def extract(candidate, examples):
        assert not seen
        assert examples == [lesson]
        return "general principle"

    def interpret(candidate, observation, request, instruction, schema):
        assert observation == {}
        assert all(text not in instruction for text in expected)
        seen.append(request)
        return expected[request] if "general principle" in instruction else "indeterminado"

    monkeypatch.setattr(abstraction, "extract_rule", extract)
    monkeypatch.setattr(abstraction, "interpret_goal", interpret)
    report = abstraction.run("test", autonomy_idle=True)
    assert report["status"] == "complete"
    assert report["scores"]["decision"] == "accepted_experimental"
    assert len(seen) == 36
    assert report["recovered_packet_id"] == "key"
    assert json.loads((tmp_path / report["saved_path"]).read_text(encoding="utf-8")) == report
