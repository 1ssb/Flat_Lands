"""Complete one FlatLands observation using an exported inference checkpoint."""
import argparse
import importlib
from pathlib import Path

import numpy as np

MODELS = ("unet", "pconv_unet", "diffusion", "flow_matching", "fm_xattn")
GENERATIVE = {"diffusion", "flow_matching", "fm_xattn"}


def binary_map(path):
    array = np.load(path, allow_pickle=False)
    if array.shape != (256, 256) or not np.isin(array, (0, 1)).all():
        raise ValueError(f"{path}: expected a 256 x 256 binary NumPy array")
    return array.astype(np.float32)


def merge_and_threshold(predicted, observed, unknown):
    """Apply the archived evaluator's hard merge and >= 0.5 threshold."""
    merged = (1.0 - unknown) * observed + unknown * predicted
    return (merged >= 0.5).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--weights", type=Path, required=True, help="Exported .safetensors file")
    parser.add_argument("--observed", type=Path, required=True, help="Observed-floor binary .npy")
    parser.add_argument("--unknown", type=Path, required=True, help="Unobserved-mask binary .npy")
    parser.add_argument("--output", type=Path, required=True, help="Output .npy file")
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    parser.add_argument("--samples", type=int, default=None, help="Generative samples (default: 4)")
    parser.add_argument("--steps", type=int, default=None, help="Override the model's sampler steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override classifier-free guidance for generative models")
    args = parser.parse_args()
    if args.weights.suffix != ".safetensors":
        parser.error("--weights must be a .safetensors file")
    generative = args.model in GENERATIVE
    samples = args.samples if args.samples is not None else (4 if generative else 1)
    if samples < 1 or (not generative and samples != 1):
        parser.error("--samples must be positive and deterministic models require one sample")
    if args.steps is not None and (not generative or args.steps < 1):
        parser.error("--steps must be positive and is only supported for generative models")
    if args.guidance_scale is not None and (not generative or not np.isfinite(args.guidance_scale)):
        parser.error("--guidance-scale must be finite and is only supported for generative models")
    observed, unknown = binary_map(args.observed), binary_map(args.unknown)
    if np.any(observed * unknown):
        parser.error("observed-floor and unobserved masks must be disjoint")
    adapter = importlib.import_module(f"evaluation.adapters.{args.model}")
    model = adapter.load_model(str(args.weights), device=args.device)
    options = {"K": samples, "seed": args.seed}
    if args.steps is not None:
        options["n_steps"] = args.steps
    if args.guidance_scale is not None:
        options["guidance_scale"] = args.guidance_scale
    predicted = adapter.predict(model, observed, unknown, **options)
    if predicted.shape != (samples, 256, 256) or not np.isfinite(predicted).all():
        raise ValueError("model returned an invalid prediction")
    np.save(args.output, merge_and_threshold(predicted, observed, unknown), allow_pickle=False)
    print(f"Saved {samples} binary completion(s) to {args.output}")


if __name__ == "__main__":
    main()
