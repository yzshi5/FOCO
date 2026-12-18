"""FOCO training and inference for any residual corrector G(condition, state)."""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import mse_loss


def _correction(corrector: nn.Module, condition: Tensor, state: Tensor) -> Tensor:
    delta = corrector(condition, state)
    if delta.shape != state.shape:
        raise ValueError(f"Expected correction shape {state.shape}, got {delta.shape}")
    return delta


def train_step(
    corrector: nn.Module,
    optimizer: torch.optim.Optimizer,
    condition: Tensor,
    initial: Tensor,
    target: Tensor,
) -> Tensor:
    """Accumulate three endpoint losses, update once, and return the detached loss.

    Pass a batch of frozen surrogate predictions as initial. The first axis
    indexes samples. Each sample gets its own interpolation and successor.
    """
    if initial.shape != target.shape or initial.ndim < 2:
        raise ValueError("initial and target must have the same batched field shape")
    condition, initial, target = condition.detach(), initial.detach(), target.detach()
    sample_shape = (initial.size(0),) + (1,) * (initial.ndim - 1)
    corrector.train()
    optimizer.zero_grad(set_to_none=True)

    # The first correction also supplies the direction for the partial state.
    delta = _correction(corrector, condition, initial)
    endpoint = initial + delta
    loss_0 = mse_loss(endpoint, target)
    (0.5 * loss_0).backward()

    # Draw one logit-normal fraction per sample, shared across the entire grid.
    noise = torch.randn(sample_shape, device=initial.device, dtype=initial.dtype)
    t = torch.sigmoid(0.8 + 0.8 * noise)
    partial = initial + t * delta.detach()
    partial_endpoint = partial + _correction(corrector, condition, partial)
    loss_t = mse_loss(partial_endpoint, target)
    (0.5 * loss_t).backward()

    # Supervise one detached successor of either branch with equal probability.
    use_partial = torch.rand(sample_shape, device=initial.device) < 0.5
    successor = torch.where(use_partial, partial_endpoint.detach(), endpoint.detach())
    final = successor + _correction(corrector, condition, successor)
    loss_s = mse_loss(final, target)
    loss_s.backward()
    optimizer.step()

    return 0.5 * (loss_0.detach() + loss_t.detach()) + loss_s.detach()


@torch.no_grad()
def refine(
    corrector: nn.Module,
    condition: Tensor,
    initial: Tensor,
    *,
    steps: int = 2,
    schedule: Literal["independent", "aware"] = "independent",
) -> Tensor:
    """Refine one forecast with a fixed condition. Call corrector.eval() first.

    The independent schedule starts with two full steps and halves each
    subsequent step. The aware schedule divides each correction by the
    number of steps left, including the current step.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if schedule not in ("independent", "aware"):
        raise ValueError("schedule must be 'independent' or 'aware'")

    state = initial
    for k in range(steps):
        if schedule == "aware":
            weight = 1.0 / (steps - k)
        else:
            weight = 1.0 if k < 2 else 0.5 ** (k - 1)
        state = state + weight * _correction(corrector, condition, state)
    return state
