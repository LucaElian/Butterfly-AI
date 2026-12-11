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
