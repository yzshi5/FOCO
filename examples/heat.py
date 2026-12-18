"""Train a small frozen surrogate and a FOCO corrector on periodic 2D heat flow."""

import argparse

import torch
from torch import nn

from foco import Corrector, refine, train_step


def heat_pairs(count, size=16):
    """Solve u_t = Δu on a periodic unit square at time 0.01 in Fourier space."""
    initial = torch.randn(count, 1, size, size)
    k = 2 * torch.pi * torch.fft.fftfreq(size, d=1 / size)
    decay = torch.exp(-0.01 * (k[:, None].square() + k[None, :].square()))
    target = torch.fft.ifft2(torch.fft.fft2(initial) * decay).real
    return initial, target


def fit_surrogate(inputs, targets):
    """Fit a shared 3x3 stencil by least squares, then freeze it."""
    model = nn.Conv2d(1, 1, 3, padding=1, padding_mode="circular", bias=False)
    padded = nn.functional.pad(inputs, (1, 1, 1, 1), mode="circular")
    patches = nn.functional.unfold(padded, kernel_size=3).transpose(1, 2)
    weights = torch.linalg.lstsq(patches.reshape(-1, 9), targets.reshape(-1, 1)).solution
    model.requires_grad_(False)
    model.weight.copy_(weights.view_as(model.weight))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--updates", type=int, default=100)
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))

    inputs, targets = heat_pairs(256)
    test_inputs, test_targets = heat_pairs(64)
    base = fit_surrogate(inputs, targets).to(args.device)
    inputs, targets = inputs.to(args.device), targets.to(args.device)
    predictions = base(inputs)
    corrector = Corrector(
        1, 1, model_channels=8, channel_mult=(1, 2, 2), normalization="channel_rms"
    ).to(args.device)
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=2e-3)

    for _ in range(args.updates):
        batch = torch.randint(len(inputs), (8,), device=args.device)
        train_step(corrector, optimizer, inputs[batch], predictions[batch], targets[batch])

    condition = test_inputs.to(args.device)
    target = test_targets.to(args.device)
    initial = base(condition)
    corrector.eval()
    print(f"Frozen surrogate   MSE = {nn.functional.mse_loss(initial, target):.6f}")
    for steps in (1, 2):
        result = refine(corrector, condition, initial, steps=steps)
        print(f"FOCO (K={steps})         MSE = {nn.functional.mse_loss(result, target):.6f}")


if __name__ == "__main__":
    main()
