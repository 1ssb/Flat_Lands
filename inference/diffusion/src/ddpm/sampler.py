"""
Sampling for the diffusion baseline (DDPM and DDIM).

Both samplers apply the clamp rule at every reverse step:
    x ← (1 - U) · F_obs_tilde + U · x
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .clamp import clamp_observed
from .noise_schedule import CosineNoiseSchedule


def _repeat_for_k(x: torch.Tensor, k: int) -> torch.Tensor:
    return x.repeat_interleave(k, dim=0)


def _reshape_k(x: torch.Tensor, batch_size: int, k: int) -> torch.Tensor:
    return x.reshape(batch_size, k, *x.shape[1:])


def _initialize_sampling_state(
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    K_samples: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch_size = F_obs_tilde.shape[0]
    F_obs_rep = _repeat_for_k(F_obs_tilde, K_samples)
    U_rep = _repeat_for_k(U, K_samples)
    x = torch.randn(
        F_obs_rep.shape,
        device=F_obs_rep.device,
        dtype=F_obs_rep.dtype,
        generator=generator,
    )
    x = clamp_observed(x=x, U=U_rep, F_obs_tilde=F_obs_rep)
    return x, F_obs_rep, U_rep, batch_size


@torch.no_grad()
def sample_ddpm(
    model: nn.Module,
    schedule: CosineNoiseSchedule,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    Full DDPM reverse sampling (stochastic).

    Returns dict with keys:
        'x_hat':      [B, K, 1, H, W] continuous predictions in tilde space
        'F_hat_prob': [B, K, 1, H, W] probability-like map in [0, 1]
        'F_hat_bin':  [B, K, 1, H, W] binary predictions (threshold 0.5)
    """
    x, F_obs_rep, U_rep, batch_size = _initialize_sampling_state(
        F_obs_tilde=F_obs_tilde,
        U=U,
        K_samples=K_samples,
        generator=generator,
    )

    use_cfg = guidance_scale != 1.0
    null_F = torch.zeros_like(F_obs_rep) if use_cfg else None
    null_U = torch.zeros_like(U_rep) if use_cfg else None
    T = schedule.num_timesteps

    for step in reversed(range(T)):
        t = torch.full((x.shape[0],), fill_value=step, device=x.device, dtype=torch.long)

        # Predict noise.
        eps_pred = model(x_t=x, t=t, F_obs_tilde=F_obs_rep, U=U_rep)
        if use_cfg:
            eps_uncond = model(x_t=x, t=t, F_obs_tilde=null_F, U=null_U)
            eps_pred = eps_uncond + guidance_scale * (eps_pred - eps_uncond)

        # Compute posterior mean and variance.
        mean, log_var, _ = schedule.p_mean_variance(eps_pred=eps_pred, x_t=x, t=t)

        # Add noise for all steps except t=0.
        noise = torch.zeros_like(x) if step == 0 else torch.randn_like(x)
        x = mean + torch.exp(0.5 * log_var) * noise

        # Clamp observed region at every step.
        x = clamp_observed(x=x, U=U_rep, F_obs_tilde=F_obs_rep)

    F_hat_prob = torch.clamp((x + 1.0) * 0.5, min=0.0, max=1.0)
    F_hat_bin = (F_hat_prob >= 0.5).float()
    return {
        "x_hat": _reshape_k(x, batch_size=batch_size, k=K_samples),
        "F_hat_prob": _reshape_k(F_hat_prob, batch_size=batch_size, k=K_samples),
        "F_hat_bin": _reshape_k(F_hat_bin, batch_size=batch_size, k=K_samples),
    }


@torch.no_grad()
def sample_ddim(
    model: nn.Module,
    schedule: CosineNoiseSchedule,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    n_steps: int = 50,
    eta: float = 0.0,
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """
    DDIM sampling (deterministic when eta=0, stochastic when eta>0).

    Uses a uniform sub-sequence of n_steps timesteps for fast sampling.

    Returns dict with keys:
        'x_hat':      [B, K, 1, H, W] continuous predictions in tilde space
        'F_hat_prob': [B, K, 1, H, W] probability-like map in [0, 1]
        'F_hat_bin':  [B, K, 1, H, W] binary predictions (threshold 0.5)
    """
    if n_steps <= 0:
        raise ValueError(f"n_steps must be > 0, got {n_steps}.")

    x, F_obs_rep, U_rep, batch_size = _initialize_sampling_state(
        F_obs_tilde=F_obs_tilde,
        U=U,
        K_samples=K_samples,
        generator=generator,
    )

    use_cfg = guidance_scale != 1.0
    null_F = torch.zeros_like(F_obs_rep) if use_cfg else None
    null_U = torch.zeros_like(U_rep) if use_cfg else None

    T = schedule.num_timesteps
    # Build uniform subsequence of timesteps.
    step_size = max(T // n_steps, 1)
    timesteps = list(range(0, T, step_size))
    if timesteps[-1] != T - 1:
        timesteps.append(T - 1)
    timesteps = list(reversed(timesteps))  # highest to lowest

    for i, step in enumerate(timesteps):
        t = torch.full(
            (x.shape[0],), fill_value=step, device=x.device, dtype=torch.long
        )
        t_prev = torch.full(
            (x.shape[0],),
            fill_value=timesteps[i + 1] if i + 1 < len(timesteps) else -1,
            device=x.device,
            dtype=torch.long,
        )

        eps_pred = model(x_t=x, t=t, F_obs_tilde=F_obs_rep, U=U_rep)
        if use_cfg:
            eps_uncond = model(x_t=x, t=t, F_obs_tilde=null_F, U=null_U)
            eps_pred = eps_uncond + guidance_scale * (eps_pred - eps_uncond)

        x = schedule.ddim_step(
            eps_pred=eps_pred, x_t=x, t=t, t_prev=t_prev, eta=eta
        )

        # Clamp observed region at every step.
        x = clamp_observed(x=x, U=U_rep, F_obs_tilde=F_obs_rep)

    F_hat_prob = torch.clamp((x + 1.0) * 0.5, min=0.0, max=1.0)
    F_hat_bin = (F_hat_prob >= 0.5).float()
    return {
        "x_hat": _reshape_k(x, batch_size=batch_size, k=K_samples),
        "F_hat_prob": _reshape_k(F_hat_prob, batch_size=batch_size, k=K_samples),
        "F_hat_bin": _reshape_k(F_hat_bin, batch_size=batch_size, k=K_samples),
    }


@torch.no_grad()
def sample_with_solver(
    model: nn.Module,
    schedule: CosineNoiseSchedule,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    n_steps: int,
    solver: Literal["ddpm", "ddim"],
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    eta: float = 0.0,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Unified sampling interface."""
    if solver == "ddpm":
        return sample_ddpm(
            model=model,
            schedule=schedule,
            F_obs_tilde=F_obs_tilde,
            U=U,
            K_samples=K_samples,
            generator=generator,
            guidance_scale=guidance_scale,
        )
    elif solver == "ddim":
        return sample_ddim(
            model=model,
            schedule=schedule,
            F_obs_tilde=F_obs_tilde,
            U=U,
            n_steps=n_steps,
            eta=eta,
            K_samples=K_samples,
            generator=generator,
            guidance_scale=guidance_scale,
        )
    else:
        raise ValueError(f"Unknown solver: {solver}. Use 'ddpm' or 'ddim'.")
