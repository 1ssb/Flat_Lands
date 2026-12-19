"""Diffusion (DDPM/DDIM) adapter — generative K=8."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_DIFF_DIR = str(Path(_PROJECT_ROOT) / "diffusion")
if _DIFF_DIR not in sys.path:
    sys.path.insert(0, _DIFF_DIR)


def load_model(checkpoint_path: str, config_path: str = None, device: str = "cpu"):
    """Load the archived diffusion EMA inference state."""
    from safetensors.torch import load_file
    from src.runtime import build_eps_model
    from src.ddpm.noise_schedule import CosineNoiseSchedule
    if config_path is None:
        config_path = str(Path(_DIFF_DIR) / "configs" / "baseline.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    dev = torch.device(device)
    model = build_eps_model(config=config, device=dev)
    model.load_state_dict(load_file(checkpoint_path, device="cpu"), strict=True)
    model.eval()
    schedule = CosineNoiseSchedule(num_timesteps=int(config.get("num_timesteps", 1000))).to(dev)
    return model, schedule, config, device


def predict(model_tuple, F_obs: np.ndarray, U: np.ndarray, K: int = 8,
            n_steps: int = 50, solver: str = "ddim", eta: float = 0.0,
            seed: int = 42, **kwargs) -> np.ndarray:
    """Run Diffusion (DDIM) sampling.

    Returns: [K, 256, 256] float32 probability maps (BEFORE hard merge).
    """
    from src.ddpm.sampler import sample_with_solver

    model, schedule, config, device = model_tuple
    dev = torch.device(device)

    F_obs_tilde = torch.from_numpy(2.0 * F_obs - 1.0).unsqueeze(0).unsqueeze(0).float().to(dev)
    U_t = torch.from_numpy(U).unsqueeze(0).unsqueeze(0).float().to(dev)

    generator = torch.Generator(device=dev).manual_seed(seed)
    guidance_scale = kwargs.get("guidance_scale")
    if guidance_scale is None:
        guidance_scale = config.get("cfg", {}).get("guidance_scale", 1.0)
    guidance_scale = float(guidance_scale)

    with torch.no_grad():
        result = sample_with_solver(
            model=model,
            schedule=schedule,
            F_obs_tilde=F_obs_tilde,
            U=U_t,
            n_steps=n_steps,
            solver=solver,
            K_samples=K,
            generator=generator,
            eta=eta,
            guidance_scale=guidance_scale,
        )

    # result["F_hat_prob"] is [1, K, 1, H, W]
    P_pred = result["F_hat_prob"][0, :, 0].cpu().numpy()  # [K, H, W]
    return P_pred
