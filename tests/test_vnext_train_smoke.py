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
