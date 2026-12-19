"""
Clamp rule for the diffusion baseline.

At every reverse diffusion step, observed-region consistency is enforced:

    x ← (1 - U) · F_obs_tilde + U · x

Where U=0 (observed region), output is forced to F_obs_tilde.
Where U=1 (unknown region), output passes through unchanged.
"""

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
            f"Shape mismatch in clamp: x={x.shape}, U={U.shape}, "
            f"F_obs={F_obs_tilde.shape}"
        )
    return (1.0 - U) * F_obs_tilde + U * x
