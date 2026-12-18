# FOCO

**Test-Time Refinement for PDE Surrogates via Flow Corrector**

FOCO learns to correct a frozen PDE surrogate's prediction. Given the original
input and the current solution estimate, a shared network predicts the remaining
correction. Each update refines the same forecast at a fixed physical time.

This repository contains the [training and inference algorithm](foco/core.py),
a [2D and 3D U-Net](foco/model.py), and a [heat equation example](examples/heat.py)
that runs on CPU. The example generates its own data. Paper datasets, pretrained
weights, and benchmark-specific scripts are outside the scope of this release.

## Quick start

With Python 3.10+ and [uv](https://docs.astral.sh/uv/), run

```bash
git clone https://github.com/yzshi5/FOCO.git
cd FOCO
uv venv --python 3.12
uv pip install --torch-backend cpu -e ".[dev]"
.venv/bin/python examples/heat.py
.venv/bin/python -m pytest -q
```

The example solves the periodic 2D heat equation in Fourier space, fits a
small convolutional surrogate by least squares, then freezes it and trains
a corrector. It prints the held-out mean squared error of the original
prediction and the results after one and two corrections.

For GPU use, install a CUDA-enabled build of PyTorch in your environment,
install the package with `python -m pip install -e .`, and run
`python examples/heat.py --device cuda`.

## Use your own surrogate

Suppose `surrogate` predicts a four-channel output from a history of four
frames, each with four channels. Flatten the time and channel axes of the
history to give a condition of shape `[B, 16, H, W]`. The prediction and
target both have shape `[B, 4, H, W]`.

```python
import torch
from foco import Corrector, refine, train_step

device = "cuda" if torch.cuda.is_available() else "cpu"
surrogate = surrogate.to(device).eval().requires_grad_(False)
corrector = Corrector(condition_channels=16, state_channels=4).to(device)
optimizer = torch.optim.AdamW(corrector.parameters(), lr=5e-4)

for condition, target in train_loader:
    condition, target = condition.to(device), target.to(device)
    initial = surrogate(condition)
    loss = train_step(corrector, optimizer, condition, initial, target)

corrector.eval()
condition = next(iter(test_loader))[0].to(device)
initial = surrogate(condition)
prediction = refine(corrector, condition, initial, steps=2)
```

For a 3D grid, pass `dims=3` and use channels-first tensors
`[B, C, D, H, W]`. The default U-Net downsamples four times, so each
spatial size must be divisible by 16. For super-resolution, lift the
condition to the prediction grid before passing it to the corrector.
You can also supply any PyTorch module whose `forward(condition, state)`
returns a residual with the same shape as `state`.

## How FOCO works

Each call to `train_step` trains on three states from the same sample.

1. Correct the initial surrogate prediction.
2. Move partway along that correction using a logit-normal interpolation
   fraction, then correct the intermediate estimate.
3. Choose either corrected estimate with equal probability and correct it again.

Every branch predicts the same reference solution. The mean squared errors
have weights **½, ½, and 1**. FOCO detaches the generated states, accumulates
the three gradients sequentially, and updates the optimizer once.

At inference, `steps` counts corrector calls per forecast. Both schedules
apply a fraction of the newly predicted correction at each call.

| `schedule` | Two calls | Four calls |
| --- | --- | --- |
| `"independent"` (default) | 1, 1 | 1, 1, ½, ¼ |
| `"aware"` | ½, 1 | ¼, ⅓, ½, 1 |

The independent schedule lets you extend a trajectory. The aware schedule
divides each correction by the remaining number of calls. For autoregressive
forecasting, feed the final refined prediction into the history before
advancing to the next physical time step.

## License

[MIT](LICENSE). See [third-party notices](THIRD_PARTY.md) for U-Net attribution.
