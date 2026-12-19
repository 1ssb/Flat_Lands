"""Flow Matching (baseline) adapter — generative K=8."""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_FM_DIR = str(Path(_PROJECT_ROOT) / "flow_matching")
if _FM_DIR not in sys.path:
    sys.path.insert(0, _FM_DIR)


def load_model(checkpoint_path: str, config_path: str = None, device: str = "cpu"):
    """Load the archived flow-matching EMA inference state."""
    from safetensors.torch import load_file
    from ego_flow.runtime import build_velocity_model
    if config_path is None:
        config_path = str(Path(_FM_DIR) / "configs" / "baseline.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    dev = torch.device(device)
    model = build_velocity_model(config=config, device=dev)
    model.load_state_dict(load_file(checkpoint_path, device="cpu"), strict=True)
    model.eval()
    return model, config, device


def predict(model_tuple, F_obs: np.ndarray, U: np.ndarray, K: int = 8,
            n_steps: int = 50, solver: str = "heun", seed: int = 42, **kwargs) -> np.ndarray:
    """Run Flow Matching sampling.

    Returns: [K, 256, 256] float32 probability maps (BEFORE hard merge).
    """
    from ego_flow.fm.sampler import sample_with_solver

    model, config, device = model_tuple
    dev = torch.device(device)

    # Prepare conditioning in tilde space {-1, +1}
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
            F_obs_tilde=F_obs_tilde,
            U=U_t,
            n_steps=n_steps,
            solver=solver,
            K_samples=K,
            generator=generator,
            guidance_scale=guidance_scale,
        )

    # result["x_hat"] is [1, K, 1, H, W] in tilde space
    x_hat = result["x_hat"][0, :, 0]  # [K, H, W]
    P_pred = torch.clamp((x_hat + 1.0) * 0.5, 0.0, 1.0).cpu().numpy()  # [K, H, W]
    return P_pred
