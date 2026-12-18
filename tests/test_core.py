"""Check the staged gradients and both inference schedules against the equations."""

import pytest
import torch
from torch import nn
from torch.nn.functional import mse_loss

from foco import refine, train_step


class LinearCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.4))
        self.states = []

    def forward(self, condition, state):
        self.states.append(state)
        return self.scale * (condition - state)


@pytest.mark.parametrize("shape", [(8, 2, 4, 4), (8, 2, 4, 4, 4)])
def test_staged_gradients_match_detached_objective(shape):
    torch.manual_seed(0)
    condition, initial, target = [torch.randn(shape, requires_grad=True) for _ in range(3)]
    model = LinearCorrection()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scale = model.scale.detach().clone().requires_grad_()

    # Reference calculation with one combined backward pass.
    torch.manual_seed(42)
    sample_shape = (shape[0],) + (1,) * (len(shape) - 1)
    t = torch.sigmoid(0.8 + 0.8 * torch.randn(sample_shape))
    mask = torch.rand(sample_shape) < 0.5
    assert mask.any() and not mask.all()

    def endpoint(state):
        return state + scale * (condition.detach() - state)

    first = endpoint(initial.detach())
    partial = torch.lerp(initial.detach(), first.detach(), t)
    second = endpoint(partial)
    successor = torch.where(mask, second, first).detach()
    expected = (
        0.5 * mse_loss(first, target.detach())
        + 0.5 * mse_loss(second, target.detach())
        + mse_loss(endpoint(successor), target.detach())
    )
    expected.backward()

    torch.manual_seed(42)
    loss = train_step(model, optimizer, condition, initial, target)
    torch.testing.assert_close(loss, expected.detach())
    torch.testing.assert_close(model.scale, scale - 0.1 * scale.grad)
    assert len(model.states) == 3
    for actual, reference in zip(model.states, (initial, partial, successor)):
        torch.testing.assert_close(actual, reference)
        assert not actual.requires_grad
    assert not loss.requires_grad
    assert condition.grad is initial.grad is target.grad is None


@pytest.mark.parametrize(
    "schedule, weights",
    [
        ("independent", (1.0, 1.0, 0.5, 0.25)),
        ("aware", (0.25, 1 / 3, 0.5, 1.0)),
    ],
)
def test_refinement_keeps_condition_fixed(schedule, weights):
    model = LinearCorrection().eval()
    condition = torch.ones(2, 1, 4, 4)
    initial = torch.zeros_like(condition)
    result = refine(model, condition, initial, steps=len(weights), schedule=schedule)
    expected = torch.zeros_like(initial)
    for weight in weights:
        expected = expected + weight * 0.4 * (1 - expected)
    torch.testing.assert_close(result, expected)
    assert len(model.states) == len(weights)
    assert not result.requires_grad
    assert initial.count_nonzero() == 0


def test_invalid_inputs():
    model = LinearCorrection()
    field = torch.zeros(2, 1, 4, 4)
    with pytest.raises(ValueError, match="steps"):
        refine(model, field, field, steps=0)
    with pytest.raises(ValueError, match="schedule"):
        refine(model, field, field, schedule="unknown")
    with pytest.raises(ValueError, match="shape"):
        refine(model, field.expand(2, 3, 4, 4), field)
