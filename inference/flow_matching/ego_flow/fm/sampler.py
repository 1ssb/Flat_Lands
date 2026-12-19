from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from .clamp import clamp_observed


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
def sample_euler(
    model: nn.Module,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    n_steps: int,
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    if n_steps <= 0:
        raise ValueError(f"`n_steps` must be > 0, got {n_steps}.")

    x, F_obs_rep, U_rep, batch_size = _initialize_sampling_state(
        F_obs_tilde=F_obs_tilde,
        U=U,
        K_samples=K_samples,
        generator=generator,
    )

    use_cfg = guidance_scale != 1.0
    null_F = torch.zeros_like(F_obs_rep) if use_cfg else None
    null_U = torch.zeros_like(U_rep) if use_cfg else None

    dt = 1.0 / n_steps
    for step in range(n_steps):
        t = torch.full(
            (x.shape[0],),
            fill_value=step * dt,
            device=x.device,
            dtype=x.dtype,
        )
        velocity = model(x_t=x, t=t, F_obs_tilde=F_obs_rep, U=U_rep)
        if use_cfg:
            v_uncond = model(x_t=x, t=t, F_obs_tilde=null_F, U=null_U)
            velocity = v_uncond + guidance_scale * (velocity - v_uncond)
        x = x + dt * velocity
        x = clamp_observed(x=x, U=U_rep, F_obs_tilde=F_obs_rep)

    x_hat = x
    F_hat_bin = (x_hat > 0).float()
    return {
        "x_hat": _reshape_k(x_hat, batch_size=batch_size, k=K_samples),
        "F_hat_bin": _reshape_k(F_hat_bin, batch_size=batch_size, k=K_samples),
    }


@torch.no_grad()
def sample_heun(
    model: nn.Module,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    n_steps: int,
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    if n_steps <= 0:
        raise ValueError(f"`n_steps` must be > 0, got {n_steps}.")

    x, F_obs_rep, U_rep, batch_size = _initialize_sampling_state(
        F_obs_tilde=F_obs_tilde,
        U=U,
        K_samples=K_samples,
        generator=generator,
    )

    use_cfg = guidance_scale != 1.0
    null_F = torch.zeros_like(F_obs_rep) if use_cfg else None
    null_U = torch.zeros_like(U_rep) if use_cfg else None

    def _guided_velocity(x_in: torch.Tensor, t_in: torch.Tensor) -> torch.Tensor:
        v_cond = model(x_t=x_in, t=t_in, F_obs_tilde=F_obs_rep, U=U_rep)
        if not use_cfg:
            return v_cond
        v_uncond = model(x_t=x_in, t=t_in, F_obs_tilde=null_F, U=null_U)
        return v_uncond + guidance_scale * (v_cond - v_uncond)

    dt = 1.0 / n_steps
    for step in range(n_steps):
        t = torch.full(
            (x.shape[0],),
            fill_value=step * dt,
            device=x.device,
            dtype=x.dtype,
        )
        t_next = torch.full(
            (x.shape[0],),
            fill_value=(step + 1) * dt,
            device=x.device,
            dtype=x.dtype,
        )

        velocity_t = _guided_velocity(x, t)
        x_predictor = clamp_observed(
            x=x + dt * velocity_t,
            U=U_rep,
            F_obs_tilde=F_obs_rep,
        )
        velocity_next = _guided_velocity(x_predictor, t_next)
        x = x + 0.5 * dt * (velocity_t + velocity_next)
        x = clamp_observed(x=x, U=U_rep, F_obs_tilde=F_obs_rep)

    x_hat = x
    F_hat_bin = (x_hat > 0).float()
    return {
        "x_hat": _reshape_k(x_hat, batch_size=batch_size, k=K_samples),
        "F_hat_bin": _reshape_k(F_hat_bin, batch_size=batch_size, k=K_samples),
    }


@torch.no_grad()
def sample_with_solver(
    model: nn.Module,
    F_obs_tilde: torch.Tensor,
    U: torch.Tensor,
    n_steps: int,
    solver: Literal["euler", "heun"],
    K_samples: int = 8,
    generator: torch.Generator | None = None,
    guidance_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    if solver == "euler":
        return sample_euler(
            model=model,
            F_obs_tilde=F_obs_tilde,
            U=U,
            n_steps=n_steps,
            K_samples=K_samples,
            generator=generator,
            guidance_scale=guidance_scale,
        )
    if solver == "heun":
        return sample_heun(
            model=model,
            F_obs_tilde=F_obs_tilde,
            U=U,
            n_steps=n_steps,
            K_samples=K_samples,
            generator=generator,
            guidance_scale=guidance_scale,
        )
    raise ValueError(f"Unsupported solver '{solver}'. Use 'euler' or 'heun'.")


