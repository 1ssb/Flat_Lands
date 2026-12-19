from __future__ import annotations

import torch


def clamp_observed(
    x: torch.Tensor,
    U: torch.Tensor,
    F_obs_tilde: torch.Tensor,
) -> torch.Tensor:
    """
    Clamp state to observed footprint:
    clamp(x) = (1-U) * F_obs_tilde + U * x
    """
    if x.shape != U.shape or x.shape != F_obs_tilde.shape:
        raise ValueError(
            f"Shape mismatch in clamp: x={x.shape}, U={U.shape}, F_obs={F_obs_tilde.shape}"
        )
    return (1.0 - U) * F_obs_tilde + U * x

