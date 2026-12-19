"""
Epsilon-prediction UNet for the DDPM diffusion baseline.

Architecture mirrors the VelocityUNet from the flow matching baseline
(same contract: 3 input channels = x_t + F_obs_tilde + U, 1 output channel).
The only semantic difference is that this model predicts noise (epsilon)
rather than velocity.

DATA CONTRACT:
- Input channels must NOT include V.
- Model sees only: x_t (noised state), F_obs_tilde (observed floor in tilde
  space), and U (unobserved mask).
"""

from __future__ import annotations

import math
from functools import partial
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _gradient_checkpoint


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class SelfAttention2d(nn.Module):
    """Spatial self-attention for feature maps."""

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        assert channels % num_heads == 0, (
            f"channels={channels} must be divisible by num_heads={num_heads}"
        )

        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)

        qkv = self.qkv(x)  # [B, 3*C, H, W]
        qkv = qkv.reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # [3, B, heads, HW, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Uses FlashAttention / memory-efficient kernels on A100 automatically.
        out = F.scaled_dot_product_attention(q, k, v)  # [B, heads, HW, head_dim]
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)
        return out + residual


def sinusoidal_time_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    max_period: int = 10000,
) -> torch.Tensor:
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        half_dim, device=timesteps.device, dtype=torch.float32
    )
    exponent = exponent / max(half_dim, 1)
    frequencies = torch.exp(exponent)
    args = timesteps.float()[:, None] * frequencies[None, :]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if embedding_dim % 2 == 1:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class EpsUNet(nn.Module):
    """
    UNet for predicting noise (epsilon) in DDPM.

    Input channels are fixed by the baseline contract:
    `x_t`, `F_obs_tilde`, and `U` → total 3 channels.
    V is NEVER part of the input.
    """

    # Class-level assertion: V must not be in input channels.
    _INPUT_CHANNEL_NAMES = ("x_t", "F_obs_tilde", "U")

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 4),
        time_embed_dim: int = 256,
        num_res_blocks: int = 2,
        use_attention: bool = True,
        attn_num_heads: int = 8,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if len(channel_mults) < 2:
            raise ValueError("`channel_mults` must have at least two levels.")
        if num_res_blocks < 1:
            raise ValueError("`num_res_blocks` must be >= 1.")
        if in_channels != 3:
            raise ValueError(
                f"EpsUNet requires exactly 3 input channels (x_t, F_obs_tilde, U). "
                f"Got {in_channels}. V must NOT be included."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_embed_dim = time_embed_dim
        self.num_res_blocks = num_res_blocks
        self.use_attention = use_attention
        self.gradient_checkpointing = gradient_checkpointing

        level_channels = [base_channels * m for m in channel_mults]

        # Time embedding MLP.
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        self.input_conv = nn.Conv2d(
            in_channels, level_channels[0], kernel_size=3, padding=1
        )

        # Encoder (downsampling path).
        self.down_blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = level_channels[0]
        for level, out_ch in enumerate(level_channels):
            level_blocks = nn.ModuleList()
            for block_idx in range(num_res_blocks):
                in_ch = current if block_idx == 0 else out_ch
                level_blocks.append(ResidualBlock(in_ch, out_ch, time_embed_dim))
                current = out_ch
            self.down_blocks.append(level_blocks)
            if level < len(level_channels) - 1:
                self.downsamples.append(
                    nn.Conv2d(current, current, kernel_size=4, stride=2, padding=1)
                )

        # Middle.
        self.mid_block1 = ResidualBlock(current, current, time_embed_dim)
        self.mid_attn = (
            SelfAttention2d(current, num_heads=attn_num_heads)
            if use_attention
            else nn.Identity()
        )
        self.mid_block2 = ResidualBlock(current, current, time_embed_dim)

        # Decoder (upsampling path).
        self.up_blocks = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for level in reversed(range(len(level_channels))):
            skip_channels = level_channels[level]
            level_blocks = nn.ModuleList()
            level_blocks.append(
                ResidualBlock(current + skip_channels, skip_channels, time_embed_dim)
            )
            current = skip_channels
            for _ in range(1, num_res_blocks):
                level_blocks.append(ResidualBlock(current, current, time_embed_dim))
            self.up_blocks.append(level_blocks)
            if level > 0:
                self.upsamples.append(
                    nn.ConvTranspose2d(
                        current, current, kernel_size=4, stride=2, padding=1
                    )
                )

        self.output_norm = nn.GroupNorm(_group_count(current), current)
        self.output_conv = nn.Conv2d(current, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        F_obs_tilde: torch.Tensor,
        U: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict noise (epsilon) given noised state, timestep, and conditioning.

        Args:
            x_t:          [B, 1, H, W] noised state in tilde space
            t:            [B] integer timesteps (or scalar)
            F_obs_tilde:  [B, 1, H, W] observed floor in tilde space
            U:            [B, 1, H, W] unobserved mask in {0, 1}

        Returns:
            eps_pred:     [B, 1, H, W] predicted noise
        """
        # No-leakage assertion: input must be exactly 3 channels.
        if t.ndim == 0:
            t = torch.full((x_t.shape[0],), float(t.item()), device=x_t.device)
        if t.ndim != 1:
            raise ValueError(f"`t` must have shape [B], got {t.shape}.")
        if t.shape[0] != x_t.shape[0]:
            raise ValueError(
                f"Batch mismatch between x_t ({x_t.shape[0]}) and t ({t.shape[0]})."
            )

        x_in = torch.cat([x_t, F_obs_tilde, U], dim=1)
        if x_in.shape[1] != self.in_channels:
            raise ValueError(
                f"Model expected {self.in_channels} channels, got {x_in.shape[1]}. "
                "Ensure V is NOT included in model input."
            )

        t_emb = sinusoidal_time_embedding(
            timesteps=t, embedding_dim=self.time_embed_dim
        )
        t_emb = self.time_mlp(t_emb)

        def _run_block(block: ResidualBlock, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
            if self.gradient_checkpointing and self.training:
                return _gradient_checkpoint(block, x, emb, use_reentrant=False)
            return block(x, emb)

        # Encoder.
        skips: list[torch.Tensor] = []
        h = self.input_conv(x_in)
        for level, level_blocks in enumerate(self.down_blocks):
            for block in level_blocks:
                h = _run_block(block, h, t_emb)
            skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)

        # Middle.
        h = _run_block(self.mid_block1, h, t_emb)
        h = self.mid_attn(h)
        h = _run_block(self.mid_block2, h, t_emb)

        # Decoder.
        for level, level_blocks in enumerate(self.up_blocks):
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = _run_block(level_blocks[0], h, t_emb)
            for block in level_blocks[1:]:
                h = _run_block(block, h, t_emb)
            if level < len(self.upsamples):
                h = self.upsamples[level](h)

        return self.output_conv(F.silu(self.output_norm(h)))
