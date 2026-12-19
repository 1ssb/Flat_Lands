"""
Cosine noise schedule for DDPM (Improved DDPM, Nichol & Dhariwal 2021).

Provides alpha_bar(t), alpha(t), beta(t) for diffusion forward/reverse processes.

Uses nn.Module so that pre-computed buffers are registered and move to the
correct device with `schedule.to(device)` — avoiding repeated CPU→GPU copies
inside the training and sampling loops.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class CosineNoiseSchedule(nn.Module):
    """Cosine noise schedule with pre-computed buffers (registered on device)."""

    def __init__(self, num_timesteps: int = 1000, s: float = 0.008) -> None:
        super().__init__()
        if num_timesteps < 1:
            raise ValueError(f"num_timesteps must be >= 1, got {num_timesteps}.")
        self.num_timesteps = num_timesteps
        self.s = s

        # Pre-compute alpha_bar for all timesteps [0..T-1] and also t=T.
        steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
        f_t = torch.cos(((steps / num_timesteps) + s) / (1.0 + s) * (math.pi / 2)) ** 2
        alpha_bar = f_t / f_t[0]
        alpha_bar = torch.clamp(alpha_bar, min=1e-6, max=1.0)

        # alpha_bar[t] for t in [0, T-1]
        ab = alpha_bar[:-1].float()
        # alpha_bar[t-1] for t in [0, T-1]; at t=0, use alpha_bar[-1] = 1.0
        ab_prev = torch.cat(
            [torch.tensor([1.0], dtype=torch.float32), alpha_bar[:-2].float()]
        )

        # beta[t] = 1 - alpha_bar[t] / alpha_bar[t-1]
        beta = torch.clamp(1.0 - ab / ab_prev, min=1e-6, max=0.999)
        alpha = 1.0 - beta

        # Register all derived tensors as persistent buffers so they
        # follow .to(device) and .half() calls automatically.
        self.register_buffer("_alpha_bar", ab)
        self.register_buffer("_alpha_bar_prev", ab_prev)
        self.register_buffer("_beta", beta)
        self.register_buffer("_alpha", alpha)
        self.register_buffer("_sqrt_alpha_bar", torch.sqrt(ab))
        self.register_buffer("_sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - ab))
        self.register_buffer("_sqrt_recip_alpha_bar", torch.sqrt(1.0 / ab))
        self.register_buffer(
            "_sqrt_recip_alpha_bar_minus_one", torch.sqrt(1.0 / ab - 1.0)
        )

        # Posterior variance: beta_tilde = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
        posterior_variance = beta * (1.0 - ab_prev) / (1.0 - ab + 1e-8)
        self.register_buffer("_posterior_variance", posterior_variance)
        self.register_buffer(
            "_posterior_log_variance_clipped",
            torch.log(torch.clamp(posterior_variance, min=1e-20)),
        )

        # Posterior mean coefficients:
        # mu_tilde = coeff1 * x_0 + coeff2 * x_t
        self.register_buffer(
            "_posterior_mean_coeff1",
            beta * torch.sqrt(ab_prev) / (1.0 - ab + 1e-8),
        )
        self.register_buffer(
            "_posterior_mean_coeff2",
            (1.0 - ab_prev) * torch.sqrt(alpha) / (1.0 - ab + 1e-8),
        )

    def _extract(self, buf: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Gather values from buffer at time indices t, shaped for broadcasting."""
        vals = buf[t.long()]
        return vals[:, None, None, None]  # [B, 1, 1, 1]

    # ------------------------------------------------------------------
    # Forward process: q(x_t | x_0)
    # ------------------------------------------------------------------

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sample x_t ~ q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1-alpha_bar_t) * I).

        Returns (x_t, noise).
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_ab = self._extract(self._sqrt_alpha_bar, t)
        sqrt_one_minus_ab = self._extract(self._sqrt_one_minus_alpha_bar, t)
        x_t = sqrt_ab * x_0 + sqrt_one_minus_ab * noise
        return x_t, noise

    # ------------------------------------------------------------------
    # Reverse process helpers
    # ------------------------------------------------------------------

    def predict_x0_from_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        """Recover x_0 estimate from eps prediction: x_0 = (x_t - sqrt(1-ab)*eps) / sqrt(ab)."""
        sqrt_recip = self._extract(self._sqrt_recip_alpha_bar, t)
        sqrt_recip_m1 = self._extract(self._sqrt_recip_alpha_bar_minus_one, t)
        return sqrt_recip * x_t - sqrt_recip_m1 * eps

    def q_posterior_mean_variance(
        self, x_0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior q(x_{t-1} | x_t, x_0)."""
        coeff1 = self._extract(self._posterior_mean_coeff1, t)
        coeff2 = self._extract(self._posterior_mean_coeff2, t)
        mean = coeff1 * x_0 + coeff2 * x_t
        log_var = self._extract(self._posterior_log_variance_clipped, t)
        return mean, log_var

    def p_mean_variance(
        self, eps_pred: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute p(x_{t-1} | x_t) from the eps prediction.

        Returns (mean, log_variance, x_0_pred).
        """
        x_0_pred = self.predict_x0_from_eps(x_t=x_t, t=t, eps=eps_pred)
        mean, log_var = self.q_posterior_mean_variance(x_0=x_0_pred, x_t=x_t, t=t)
        return mean, log_var, x_0_pred

    # ------------------------------------------------------------------
    # DDIM step helpers
    # ------------------------------------------------------------------

    def ddim_step(
        self,
        eps_pred: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        t_prev: torch.Tensor,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """
        One DDIM reverse step from t to t_prev.

        eta=0 gives deterministic (DDIM), eta=1 gives stochastic (DDPM-like).
        """
        alpha_bar_t = self._extract(self._alpha_bar, t)
        alpha_bar_prev = torch.where(
            t_prev >= 0,
            self._alpha_bar[t_prev.long().clamp(min=0)],
            torch.ones(1, device=t.device, dtype=self._alpha_bar.dtype),
        )[:, None, None, None]

        x_0_pred = self.predict_x0_from_eps(x_t=x_t, t=t, eps=eps_pred)

        # Direction pointing to x_t.
        sigma = eta * torch.sqrt(
            (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t + 1e-8)
            * (1.0 - alpha_bar_t / (alpha_bar_prev + 1e-8))
        )
        sigma = torch.clamp(sigma, min=0.0)

        dir_xt = torch.sqrt(
            torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0)
        ) * eps_pred

        x_prev = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt
        if eta > 0:
            x_prev = x_prev + sigma * torch.randn_like(x_prev)
        return x_prev
