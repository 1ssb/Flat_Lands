"""U-Net adapter — deterministic K=1."""
import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_UNET_SRC = str(Path(_PROJECT_ROOT) / "unet" / "src")
if _UNET_SRC not in sys.path:
    sys.path.insert(0, _UNET_SRC)


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load the archived U-Net inference state."""
    from mc.models import create_unet
    from safetensors.torch import load_file
    model = create_unet({"model": {"in_channels": 2, "out_channels": 1, "features": [32, 64, 128, 256], "num_groups": 8}})
    model.load_state_dict(load_file(checkpoint_path, device="cpu"), strict=True)
    model.to(device).eval()
    return model, device


def predict(model_tuple, F_obs: np.ndarray, U: np.ndarray, K: int = 1, **kwargs) -> np.ndarray:
    """Run U-Net inference.

    Returns: [K, 256, 256] float32 probability maps (BEFORE hard merge).
    """
    model, device = model_tuple

    obs_t = torch.from_numpy(F_obs).unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]
    u_t = torch.from_numpy(U).unsqueeze(0).unsqueeze(0).float()
    x = torch.cat([obs_t, u_t], dim=1).to(device)  # [1, 2, H, W]

    with torch.no_grad():
        logits = model(x)  # [1, 1, H, W]
        p = torch.sigmoid(logits).squeeze().cpu().numpy()  # [H, W]

    return p[np.newaxis]  # [1, H, W]
