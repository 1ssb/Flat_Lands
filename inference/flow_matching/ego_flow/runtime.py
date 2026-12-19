"""Inference model construction from the archived research runtime."""
from __future__ import annotations

from typing import Any
import torch
from ego_flow.models import VelocityUNet


def build_velocity_model(config: dict[str, Any], device: torch.device) -> VelocityUNet:
    model_cfg = config.get("model", {})
    model = VelocityUNet(
        in_channels=3,
        out_channels=1,
        base_channels=int(model_cfg.get("base_channels", 64)),
        channel_mults=tuple(model_cfg.get("channel_mults", [1, 2, 4, 4])),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 256)),
        num_res_blocks=int(model_cfg.get("num_res_blocks", 2)),
        use_attention=bool(model_cfg.get("use_attention", True)),
        attn_num_heads=int(model_cfg.get("attn_num_heads", 8)),
        gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", False)),
    )
    return model.to(device)
