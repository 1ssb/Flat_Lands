"""PConv-UNet adapter — deterministic K=1.

NOTE: pconv_unet/src and unet/src both expose ``mc.models``.  When the
U-Net adapter is imported first its ``mc.models`` is cached in
``sys.modules``, shadowing the PConv version.  We therefore import
directly from the file path with importlib to avoid the collision.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
_PCONV_SRC = Path(_PROJECT_ROOT) / "pconv_unet" / "src"


def _import_pconv_models():
    """Import mc.models from the pconv_unet tree (not unet)."""
    spec = importlib.util.spec_from_file_location(
        "mc.models._pconv",
        _PCONV_SRC / "mc" / "models" / "pconv_unet.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load the archived PConv-UNet inference state."""
    from safetensors.torch import load_file
    model = _import_pconv_models().create_pconv_unet({"model": {"in_channels": 2, "out_channels": 1, "features": [32, 64, 128, 256], "num_groups": 8}})
    model.load_state_dict(load_file(checkpoint_path, device="cpu"), strict=True)
    model.to(device).eval()
    return model, device


def predict(model_tuple, F_obs: np.ndarray, U: np.ndarray, K: int = 1, **kwargs) -> np.ndarray:
    """Run PConv-UNet inference.

    Returns: [K, 256, 256] float32 probability maps (BEFORE hard merge).
    """
    model, device = model_tuple

    obs_t = torch.from_numpy(F_obs).unsqueeze(0).unsqueeze(0).float()
    u_t = torch.from_numpy(U).unsqueeze(0).unsqueeze(0).float()
    x = torch.cat([obs_t, u_t], dim=1).to(device)  # [1, 2, H, W]

    with torch.no_grad():
        logits = model(x)  # [1, 1, H, W]
        p = torch.sigmoid(logits).squeeze().cpu().numpy()

    return p[np.newaxis]  # [1, H, W]
