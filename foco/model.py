"""The shared FOCO U-Net, adapted from guided-diffusion. See THIRD_PARTY.md."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class _ChannelRMSNorm(nn.Module):
    """Normalize across channels independently at every grid point."""

    def __init__(self, channels: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = eps

    def forward(self, x):
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        scale = torch.rsqrt(work.square().mean(dim=1, keepdim=True) + self.eps)
        weight = self.weight.view(1, -1, *([1] * (x.ndim - 2)))
        return (work * scale * weight).to(x.dtype)


def _zero(module):
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class _ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, *, conv, norm, embedding_dim, dropout):
        super().__init__()
        self.in_layers = nn.Sequential(
            norm(in_ch), nn.SiLU(), conv(in_ch, out_ch, 3, padding=1)
        )
        self.affine = nn.Sequential(nn.SiLU(), nn.Linear(embedding_dim, 2 * out_ch))
        self.norm = norm(out_ch)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout),
            _zero(conv(out_ch, out_ch, 3, padding=1)),
        )
        self.skip = nn.Identity() if in_ch == out_ch else conv(in_ch, out_ch, 1)

    def forward(self, x, embedding):
        h = self.in_layers(x)
        affine = self.affine(embedding).to(h.dtype)
        scale, shift = affine.view(*affine.shape, *([1] * (x.ndim - 2))).chunk(2, dim=1)
        h = self.norm(h) * (1 + scale) + shift
        return self.skip(x) + self.out_layers(h)


class _Attention(nn.Module):
    """Single-head spatial self-attention at the coarsest level."""

    def __init__(self, channels, norm):
        super().__init__()
        self.norm = norm(channels)
        self.qkv = nn.Conv1d(channels, 3 * channels, 1)
        self.proj_out = _zero(nn.Conv1d(channels, channels, 1))

    def forward(self, x):
        flat = x.flatten(2)
        q, k, v = self.qkv(self.norm(flat)).chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(x.shape[1]))
        scores = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        weights = scores.float().softmax(dim=-1).to(scores.dtype)
        attended = torch.einsum("bts,bcs->bct", weights, v)
        return (flat + self.proj_out(attended)).reshape_as(x)


class Corrector(nn.Module):
    """Predict a residual from a fixed condition and the current solution estimate.

    Both tensors use [batch, channels, *spatial] layout on the same grid.
    Every spatial size must be divisible by 2 ** (len(channel_mult) - 1).
    Use channel_rms for ERA5 and group for the dynamical systems.
    """

    def __init__(
        self,
        condition_channels: int,
        state_channels: int,
        *,
        dims: int = 2,
        normalization: str = "group",
        model_channels: int = 32,
        num_res_blocks: int = 1,
        channel_mult: Sequence[int] = (1, 1, 2, 2, 2),
        use_checkpoint: bool = False,
        dropout: float = 0.0,
        rms_norm_eps: float = 1e-5,
    ):
        super().__init__()
        if dims not in (2, 3):
            raise ValueError("dims must be 2 or 3")
        if min(condition_channels, state_channels, model_channels, num_res_blocks) < 1:
            raise ValueError("Channel counts and num_res_blocks must be positive")
        if not channel_mult or min(channel_mult) < 1:
            raise ValueError("channel_mult must contain positive multipliers")
        if normalization == "group":
            if model_channels % 32:
                raise ValueError("GroupNorm requires model_channels divisible by 32")
            norm = partial(nn.GroupNorm, 32)
        elif normalization == "channel_rms":
            if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
                raise ValueError("rms_norm_eps must be finite and positive")
            norm = partial(_ChannelRMSNorm, eps=rms_norm_eps)
        else:
            raise ValueError("normalization must be 'group' or 'channel_rms'")

        self.condition_channels = condition_channels
        self.state_channels = state_channels
        self.dims = dims
        self.downsample_factor = 2 ** (len(channel_mult) - 1)
        self.use_checkpoint = use_checkpoint

        # Evaluate the sinusoidal code at zero. Its learned projection is
        # shared across all correction steps, independently of the budget.
        code = torch.zeros(model_channels)
        code[: model_channels // 2] = 1
        self.register_buffer("zero_time", code, persistent=False)
        embedding_dim = 4 * model_channels
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

        conv = nn.Conv2d if dims == 2 else nn.Conv3d
        block = partial(
            _ResidualBlock, conv=conv, norm=norm, embedding_dim=embedding_dim, dropout=dropout
        )
        widths = [model_channels * multiplier for multiplier in channel_mult]
        ch = widths[0]
        self.encoder = nn.ModuleList(
            [conv(condition_channels + state_channels, ch, 3, padding=1)]
        )
        skips = [ch]
        for level, channels in enumerate(widths):
            for _ in range(num_res_blocks):
                self.encoder.append(block(ch, channels))
                ch = channels
                skips.append(ch)
            if level < len(widths) - 1:
                self.encoder.append(conv(ch, ch, 3, stride=2, padding=1))
                skips.append(ch)

        self.middle = nn.ModuleList([block(ch, ch), _Attention(ch, norm), block(ch, ch)])
        self.decoder = nn.ModuleList()
        for level in reversed(range(len(widths))):
            for _ in range(num_res_blocks + 1):
                self.decoder.append(block(ch + skips.pop(), widths[level]))
                ch = widths[level]
            if level:
                self.decoder.append(
                    nn.Sequential(
                        nn.Upsample(scale_factor=2, mode="nearest"), conv(ch, ch, 3, padding=1)
                    )
                )

        # Start training with the identity map for the corrected estimate.
        self.out = nn.Sequential(
            norm(ch), nn.SiLU(), _zero(conv(ch, state_channels, 3, padding=1))
        )

    def _run(self, layer, x, embedding):
        args = (x, embedding) if isinstance(layer, _ResidualBlock) else (x,)
        if (
            self.use_checkpoint
            and torch.is_grad_enabled()
            and isinstance(layer, (_ResidualBlock, _Attention))
        ):
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    def forward(self, condition: Tensor, state: Tensor) -> Tensor:
        """Return a correction with the same shape as state."""
        if condition.ndim != self.dims + 2 or state.ndim != self.dims + 2:
            raise ValueError(
                f"Expected two channels-first tensors with {self.dims} spatial axes"
            )
        if condition.shape[0] != state.shape[0] or condition.shape[2:] != state.shape[2:]:
            raise ValueError("Condition and state must have the same batch and spatial sizes")
        if (
            condition.shape[1] != self.condition_channels
            or state.shape[1] != self.state_channels
        ):
            raise ValueError(
                f"Expected {self.condition_channels} condition and {self.state_channels} state channels"
            )
        if any(size % self.downsample_factor for size in state.shape[2:]):
            raise ValueError(f"Spatial sizes must be divisible by {self.downsample_factor}")

        x = torch.cat((condition, state), dim=1)
        embedding = self.time_embed(self.zero_time.expand(x.shape[0], -1))
        skips = []
        for layer in self.encoder:
            x = self._run(layer, x, embedding)
            skips.append(x)
        for layer in self.middle:
            x = self._run(layer, x, embedding)
        for layer in self.decoder:
            if isinstance(layer, _ResidualBlock):
                x = torch.cat((x, skips.pop()), dim=1)
            x = self._run(layer, x, embedding)
        return self.out(x)
