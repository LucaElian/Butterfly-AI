from butterfly.learning.verified_retry import verify_exact, run_verified_retry


def case(group="ordered_transfer"):
    return {"id": "test", "group": group, "prompt": "Pedido", "history": [],
            "expected": "azul"}


def pool():
    return {"a": {"history": [], "prompt": "Ejemplo", "answer": "otro"}}


def test_format_diagnostic_does_not_relax_exactness():
    assert verify_exact("Azul.", "stop", "azul") == "format"
    assert verify_exact("rojo", "stop", "azul") == "content_or_other"
    assert verify_exact("azul", "length", "azul") == "incomplete"
    assert verify_exact("azul", "stop", "azul") == "pass"


def test_correct_baseline_never_calls_selector_or_retry():
    calls = []
    def answer(task, examples, feedback):
        calls.append((examples, feedback))
        return "azul", "stop"
    def choose(*args):
        raise AssertionError("Should not retrieve")
    report = run_verified_retry([case()], pool(), choose, answer)
    assert calls == [([], None)]
    assert report["guarded_final"]["correct"] == 1
    assert report["cases_with_retrieval"] == 0


def test_matched_feedback_distinguishes_memory_from_retry():
    calls = []
    def answer(task, examples, feedback):
        calls.append(feedback)
        return ("azul" if examples else "Azul.", "stop")
    report = run_verified_retry([case()], pool(), lambda *args: ["a"], answer)
    assert calls[0] is None and calls[1] == calls[2]
    assert "azul" not in calls[1]
    assert report["memory_only_rescues"] == 1
    assert report["status"] == "memory_benefit_experimental"


def test_failed_memory_cannot_replace_verified_plain_retry():
    def answer(task, examples, feedback):
        return ("azul" if feedback and not examples else "rojo", "stop")
    result = run_verified_retry([case()], pool(), lambda *args: ["a"], answer)
    assert result["memory_retry_losses"] == 1
    assert result["guarded_final"]["correct"] == 1
    assert result["status"] == "memory_benefit_not_demonstrated"


def test_failed_attempts_remain_unresolved():
    result = run_verified_retry([case()], pool(), lambda *args: [],
                                lambda *args: ("rojo", "stop"))
    assert result["unresolved_cases"] == 1
    assert not result["rows"][0]["accepted"]


def test_invalid_selector_is_reported():
    result = run_verified_retry([case()], pool(), lambda *args: ["unknown"],
                                lambda *args: ("rojo", "stop"))
    assert result["selector_errors"] == 1
    assert result["status"] == "selector_incomplete"
