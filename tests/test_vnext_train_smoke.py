from types import SimpleNamespace

import pytest
import torch

from butterfly.learning.vnext_train_smoke import train_steps


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.frozen = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.adapter = torch.nn.Parameter(torch.tensor(0.0))
    def forward(self):
        return SimpleNamespace(loss=(self.frozen + self.adapter - 2).square())


def test_optimizer_changes_only_trainable_parameters():
    model = Tiny()
    result = train_steps(model, {})
    assert result["adapter_parameters_changed"]
    assert len(result["losses"]) == 2
    assert result["losses"][1] < result["losses"][0]
    assert model.frozen.item() == 1.0
    assert model.frozen.grad is None


def test_step_limit():
    with pytest.raises(ValueError):
        train_steps(Tiny(), {}, steps=3)


def test_nonfinite_loss_rejected():
    model = Tiny()
    model.adapter.data.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        train_steps(model, {})


def test_pilot_disjoint_generated_dialogues():
    from butterfly.learning.vnext_train_smoke import pilot_cases, case_messages
    from butterfly.learning.vnext_learning import _names, FAMILIES

    train, validation = pilot_cases(41)
    assert len(train) == 24
    assert len(validation) == 9
    assert not _names(train) & _names(validation)
    for family in FAMILIES:
        assert sum(c["family"] == family for c in train) == 8
    for case in validation:
        messages = case_messages(case)
        assert messages[-1] == {"role": "user", "content": case["prompt"]}


def test_pilot_does_not_accept_case_regression_even_if_total_improves():
    from butterfly.learning.vnext_train_smoke import pilot_decision

    rows = [{"case_id": str(i), "family": "reference", "expected": str(i), "correct": i == 0}
            for i in range(3)]
    adapted = [{**r, "correct": i != 0} for i, r in enumerate(rows)]
    assert pilot_decision(rows, adapted)["decision"] == "rejected_case_regression"
    adapted[0]["correct"] = True
    assert pilot_decision(rows, adapted)["decision"] == "accepted_experimental"


def test_batch_training_stays_bounded():
    from butterfly.learning.vnext_train_smoke import train_batches

    with pytest.raises(ValueError):
        train_batches(Tiny(), [{}] * 25)
    assert len(train_batches(Tiny(), [{}] * 3)["losses"]) == 3


def test_select_development_uses_failures_and_bounded_rehearsal():
    from butterfly.learning.vnext_train_smoke import select_development
    cases = [{"id": str(i), "family": "reference", "expected": str(i)} for i in range(4)]
    rows = [{"case_id": str(i), "family": "reference", "expected": str(i),
             "correct": i != 2} for i in range(4)]
    chosen, failures = select_development(cases, rows)
    assert failures == 1
    assert [c["id"] for c in chosen] == ["0", "2"]
    rows[2]["correct"] = True
    assert select_development(cases, rows) == ([], 0)


def test_retention_detects_individual_regression():
    from butterfly.learning.vnext_train_smoke import retention_regressions
    before = [{"case_id": "a", "family": "reference", "expected": "x", "correct": True}]
    after = [{**before[0], "correct": False}]
    assert retention_regressions(before, after) == ["a"]
    with pytest.raises(ValueError):
        retention_regressions(before, [{**after[0], "expected": "y"}])


def test_continuation_rolls_back_failed_candidate(tmp_path, monkeypatch):
    from butterfly.learning import vnext_train_smoke as training

    model = Tiny()
    old_development, anchor = training.pilot_cases(100)
    development, validation = training.pilot_cases(200)
    def rows(cases, correct):
        return [{"case_id": c["id"], "family": c["family"], "expected": c["expected"],
                 "correct": correct} for c in cases]
    source = {"adapted_rows": rows(anchor, True)}
    monkeypatch.setattr(training.secrets, "randbits", lambda _: 200)
    monkeypatch.setattr(training, "make_batch", lambda *a: {})
    results = iter([rows(anchor, True), None, rows(validation, False),
                    rows(validation, True), rows(anchor, False)])
    def assess(model, tokenizer, cases, **kwargs):
        result = next(results)
        return rows(cases, False) if result is None else result
    monkeypatch.setattr(training, "assess_model", assess)
    report = {}
    training.continuation_cycle(model, None, source, anchor, old_development,
                                report, tmp_path / "report.json")
    assert report["accepted_cycles"] == 0
    assert report["continuation_decision"] == "rejected_and_rolled_back"
    assert model.adapter.item() == 0.0


def test_continuation_does_not_train_mastered_development(tmp_path, monkeypatch):
    from butterfly.learning import vnext_train_smoke as training

    old, anchor = training.pilot_cases(100)
    def rows(cases):
        return [{"case_id": c["id"], "family": c["family"], "expected": c["expected"],
                 "correct": True} for c in cases]
    monkeypatch.setattr(training.secrets, "randbits", lambda _: 200)
    monkeypatch.setattr(training, "assess_model", lambda m, t, cases, **kw: rows(cases))
    monkeypatch.setattr(training, "train_batches", lambda *a, **kw: pytest.fail("unnecessary training"))
    report = {}
    training.continuation_cycle(Tiny(), None, {"adapted_rows": rows(anchor)}, anchor, old,
                                report, tmp_path / "report.json")
    assert report["accepted_cycles"] == 0
    assert report["continuation_decision"] == "no_development_failures"
