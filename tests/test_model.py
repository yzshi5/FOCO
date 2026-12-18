"""Shape, initialization, and gradient checks for the FOCO corrector."""

import pytest
import torch

from foco.model import Corrector


@pytest.mark.parametrize("grid", [(8, 12), (4, 6, 8)])
def test_zero_initial_correction_preserves_grid(grid):
    model = Corrector(4, 2, dims=len(grid), channel_mult=(1, 2))
    condition = torch.randn(2, 4, *grid)
    state = torch.randn(2, 2, *grid)
    torch.testing.assert_close(model(condition, state), torch.zeros_like(state))


def test_checkpointed_rms_model_learns_from_both_inputs():
    model = Corrector(
        1,
        1,
        model_channels=8,
        channel_mult=(1, 2, 2),
        normalization="channel_rms",
        use_checkpoint=True,
    )
    condition = torch.randn(2, 1, 16, 16)
    state = torch.randn_like(condition)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    # One update moves the output layer away from its zero initialization.
    (model(condition, state) - 1).square().mean().backward()
    optimizer.step()
    condition.requires_grad_()
    state.requires_grad_()
    gradients = torch.autograd.grad(model(condition, state).sum(), (condition, state))
    for grad in gradients:
        assert grad.isfinite().all()
        assert grad.abs().sum() > 0


def test_rejects_incompatible_inputs():
    model = Corrector(4, 1, channel_mult=(1, 2, 2))
    state = torch.zeros(2, 1, 8, 12)
    with pytest.raises(ValueError, match="spatial sizes"):
        model(torch.zeros(2, 4, 8, 8), state)
    with pytest.raises(ValueError, match="channels"):
        model(torch.zeros(2, 1, 8, 12), state)
    with pytest.raises(ValueError, match="divisible by 4"):
        model(torch.zeros(2, 4, 8, 10), state[..., :10])
