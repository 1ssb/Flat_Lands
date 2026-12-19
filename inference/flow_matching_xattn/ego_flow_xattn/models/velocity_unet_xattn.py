"""
VelocityUNet with spatial cross-attention conditioning.

Architecture:
    Denoising path: x_t (1 ch) → UNet with time embedding → velocity (1 ch)
    Condition path:  [F_obs_tilde, U] (2 ch) → lightweight encoder → multi-scale features
    Interaction:     Cross-attention at configurable resolution levels
                     (Q from denoiser, K/V from condition encoder)

This follows the SpatialTransformer pattern from Rombach et al. (CVPR 2022),
where the observed floor map acts as a spatial conditioning signal injected
via cross-attention at intermediate UNet resolution levels.

Cross-attention is skipped at the highest-resolution level(s) (controlled by
``xattn_start_level``) because input concatenation already provides per-pixel
conditioning there, and full-resolution attention is prohibitively expensive
(Dhariwal & Nichol, NeurIPS 2021, Sec. 4 — attention at 32×32 and below).

Attention kernels use ``F.scaled_dot_product_attention`` (Dao et al.,
NeurIPS 2022 — FlashAttention) for O(N) memory and fused CUDA execution.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _gradient_checkpoint


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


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


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """ResBlock with additive time embedding."""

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


class ResidualBlockNoTime(nn.Module):
    """ResBlock without time conditioning (for the condition encoder)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class _SkipCrossAttn(nn.Module):
    """No-op stand-in for CrossAttention2d at levels where xattn is skipped."""

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return x


class SelfAttention2d(nn.Module):
    """Spatial multi-head self-attention."""

    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        assert channels % num_heads == 0

        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x
        x = self.norm(x)

        qkv = self.qkv(x).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        qkv = qkv.permute(1, 0, 2, 4, 3)  # [3, B, heads, HW, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)
        return out + residual


class CrossAttention2d(nn.Module):
    """Spatial cross-attention: Q from denoising features, K/V from condition.

    Following Rombach et al. (CVPR 2022) SpatialTransformer pattern.
    """

    def __init__(
        self,
        feature_channels: int,
        context_channels: int,
        num_heads: int = 4,
    ):
        super().__init__()
        self.feature_channels = feature_channels
        self.num_heads = num_heads
        assert feature_channels % num_heads == 0

        self.norm_x = nn.GroupNorm(_group_count(feature_channels), feature_channels)
        self.norm_ctx = nn.GroupNorm(_group_count(context_channels), context_channels)

        self.to_q = nn.Conv2d(feature_channels, feature_channels, kernel_size=1)
        self.to_kv = nn.Conv2d(context_channels, feature_channels * 2, kernel_size=1)
        self.proj = nn.Conv2d(feature_channels, feature_channels, kernel_size=1)

        # Zero-initialize output projection so xattn starts as identity
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       [B, C, H, W] denoising features
            context: [B, C_ctx, H, W] condition features (same spatial size)
        """
        B, C, H, W = x.shape
        residual = x

        x = self.norm_x(x)
        context = self.norm_ctx(context)

        head_dim = C // self.num_heads
        q = self.to_q(x).reshape(B, self.num_heads, head_dim, H * W).permute(0, 1, 3, 2)
        kv = self.to_kv(context).reshape(B, 2, self.num_heads, head_dim, H * W).permute(1, 0, 2, 4, 3)
        k, v = kv[0], kv[1]

        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)
        return out + residual


# ---------------------------------------------------------------------------
# Condition Encoder
# ---------------------------------------------------------------------------

class ConditionEncoder(nn.Module):
    """Lightweight encoder for [F_obs_tilde, U] producing multi-scale features.

    Architecture mirrors the denoising UNet's encoder structure but is smaller
    (no time embedding, single ResBlock per level). Produces one feature map
    per resolution level for cross-attention.
    """

    def __init__(
        self,
        in_channels: int = 2,  # F_obs_tilde (1) + U (1)
        level_channels: list[int] | None = None,
    ) -> None:
        super().__init__()
        if level_channels is None:
            level_channels = [32, 64, 128, 128]

        self.input_conv = nn.Conv2d(in_channels, level_channels[0], kernel_size=3, padding=1)

        self.blocks = nn.ModuleList()
        self.downsamples = nn.ModuleList()

        current = level_channels[0]
        for level, out_ch in enumerate(level_channels):
            self.blocks.append(ResidualBlockNoTime(current, out_ch))
            current = out_ch
            if level < len(level_channels) - 1:
                self.downsamples.append(
                    nn.Conv2d(current, current, kernel_size=4, stride=2, padding=1)
                )

    def forward(self, cond: torch.Tensor) -> list[torch.Tensor]:
        """Returns list of feature maps [level_0, level_1, ..., level_N-1]."""
        h = self.input_conv(cond)
        features = []
        for level, block in enumerate(self.blocks):
            h = block(h)
            features.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)
        return features


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class VelocityUNetXAttn(nn.Module):
    """Velocity UNet with spatial cross-attention conditioning.

    Compared to the baseline VelocityUNet:
    - Denoising path input: x_t only (1 ch) + F_obs_tilde + U concatenated (3 ch total,
      same as baseline for backward compatibility with clamping)
    - Condition encoder: separate lightweight network on [F_obs_tilde, U]
    - Cross-attention after ResBlocks at each encoder/decoder level
    - Self-attention at bottleneck (same as baseline)
    - Cross-attention also at bottleneck

    The forward() signature is identical to VelocityUNet for drop-in compatibility.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        channel_mults: Sequence[int] = (1, 2, 4, 4),
        time_embed_dim: int = 128,
        num_res_blocks: int = 2,
        use_attention: bool = True,
        attn_num_heads: int = 4,
        gradient_checkpointing: bool = False,
        xattn_start_level: int = 1,
    ) -> None:
        super().__init__()
        if len(channel_mults) < 2:
            raise ValueError("`channel_mults` must have at least two levels.")
        if num_res_blocks < 1:
            raise ValueError("`num_res_blocks` must be >= 1.")
        if xattn_start_level < 0 or xattn_start_level > len(channel_mults):
            raise ValueError(
                f"`xattn_start_level` must be in [0, {len(channel_mults)}], "
                f"got {xattn_start_level}."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.time_embed_dim = time_embed_dim
        self.num_res_blocks = num_res_blocks
        self.use_attention = use_attention
        self.gradient_checkpointing = gradient_checkpointing
        self.xattn_start_level = xattn_start_level

        level_channels = [base_channels * m for m in channel_mults]

        # ---- Condition encoder ----
        self.condition_encoder = ConditionEncoder(
            in_channels=2,  # F_obs_tilde + U
            level_channels=level_channels,
        )

        # ---- Time embedding ----
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # ---- Denoising UNet (input still concatenates all 3 channels) ----
        self.input_conv = nn.Conv2d(in_channels, level_channels[0], kernel_size=3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_xattn = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        current = level_channels[0]
        for level, out_ch in enumerate(level_channels):
            level_blocks = nn.ModuleList()
            for block_idx in range(num_res_blocks):
                in_ch = current if block_idx == 0 else out_ch
                level_blocks.append(ResidualBlock(in_ch, out_ch, time_embed_dim))
                current = out_ch
            self.down_blocks.append(level_blocks)
            # Cross-attention at levels >= xattn_start_level; skip at high-res
            if level >= xattn_start_level:
                self.down_xattn.append(
                    CrossAttention2d(
                        feature_channels=current,
                        context_channels=level_channels[level],
                        num_heads=attn_num_heads,
                    )
                )
            else:
                self.down_xattn.append(_SkipCrossAttn())
            if level < len(level_channels) - 1:
                self.downsamples.append(
                    nn.Conv2d(current, current, kernel_size=4, stride=2, padding=1)
                )

        # Mid
        self.mid_block1 = ResidualBlock(current, current, time_embed_dim)
        self.mid_attn = (
            SelfAttention2d(current, num_heads=attn_num_heads)
            if use_attention
            else nn.Identity()
        )
        self.mid_xattn = CrossAttention2d(
            feature_channels=current,
            context_channels=level_channels[-1],
            num_heads=attn_num_heads,
        )
        self.mid_block2 = ResidualBlock(current, current, time_embed_dim)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_xattn = nn.ModuleList()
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
            # Cross-attention in decoder too (skip at high-res levels)
            if level >= xattn_start_level:
                self.up_xattn.append(
                    CrossAttention2d(
                        feature_channels=current,
                        context_channels=level_channels[level],
                        num_heads=attn_num_heads,
                    )
                )
            else:
                self.up_xattn.append(_SkipCrossAttn())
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
        """Same signature as VelocityUNet — drop-in replacement."""
        if t.ndim == 0:
            t = torch.full((x_t.shape[0],), float(t.item()), device=x_t.device)
        if t.ndim != 1:
            raise ValueError(f"`t` must have shape [B], got {t.shape}.")
        if t.shape[0] != x_t.shape[0]:
            raise ValueError(
                f"Batch mismatch between x_t ({x_t.shape[0]}) and t ({t.shape[0]})."
            )

        # Condition encoder: produce multi-scale features from [F_obs_tilde, U]
        cond_input = torch.cat([F_obs_tilde, U], dim=1)  # [B, 2, H, W]
        cond_features = self.condition_encoder(cond_input)  # list of [B, C_l, H_l, W_l]

        # Denoising path: still concatenate all 3 channels at input
        x_in = torch.cat([x_t, F_obs_tilde, U], dim=1)
        if x_in.shape[1] != self.in_channels:
            raise ValueError(
                f"Model expected {self.in_channels} channels, got {x_in.shape[1]}."
            )

        t_emb = sinusoidal_time_embedding(timesteps=t, embedding_dim=self.time_embed_dim)
        t_emb = self.time_mlp(t_emb)

        def _run_block(block: ResidualBlock, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
            if self.gradient_checkpointing and self.training:
                return _gradient_checkpoint(block, x, emb, use_reentrant=False)
            return block(x, emb)

        # Encoder
        skips: list[torch.Tensor] = []
        h = self.input_conv(x_in)
        for level, level_blocks in enumerate(self.down_blocks):
            for block in level_blocks:
                h = _run_block(block, h, t_emb)
            # Cross-attend to condition features at this resolution
            h = self.down_xattn[level](h, cond_features[level])
            skips.append(h)
            if level < len(self.downsamples):
                h = self.downsamples[level](h)

        # Mid
        h = _run_block(self.mid_block1, h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_xattn(h, cond_features[-1])
        h = _run_block(self.mid_block2, h, t_emb)

        # Decoder
        for level, level_blocks in enumerate(self.up_blocks):
            skip = skips.pop()
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = _run_block(level_blocks[0], h, t_emb)
            for block in level_blocks[1:]:
                h = _run_block(block, h, t_emb)
            # Cross-attend to condition features
            # Decoder levels are reversed: level 0 = deepest, so context index is reversed
            ctx_level = len(self.up_blocks) - 1 - level
            h = self.up_xattn[level](h, cond_features[ctx_level])
            if level < len(self.upsamples):
                h = self.upsamples[level](h)

        return self.output_conv(F.silu(self.output_norm(h)))
