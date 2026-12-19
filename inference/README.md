# FlatLands inference

Complete a bird’s-eye-view floormap from an observed floor map and an unobserved-cell mask. This package contains inference code for U-Net, PConv-UNet, diffusion, flow matching and FM+XAttn. It takes already constructed maps; RGB-to-BEV preprocessing, training, benchmark scoring and robot planning are outside this package.

## Inputs and output

Provide two binary `256 × 256` NumPy `.npy` arrays. `observed.npy` marks observed floor; `unknown.npy` marks unobserved cells. The masks must be disjoint. The output is a binary `.npy` array of shape `[K, 256, 256]`. Observed labels are retained. The hard-merged result is thresholded at `>= 0.5`, following the retained evaluator.

From the project root, with dependencies and a compatible local safetensors file available:

```sh
python inference/infer.py --model fm_xattn --weights fm_xattn.safetensors \
  --observed observed.npy --unknown unknown.npy --output completion.npy
```

`--model` accepts `unet`, `pconv_unet`, `diffusion`, `flow_matching` or `fm_xattn`. Deterministic models return one completion. Generators default to four samples; `--samples`, `--steps`, `--seed`, `--guidance-scale` and `--device` control inference.

## Dependencies

The code uses Python, PyTorch, NumPy, PyYAML and safetensors; see `requirements.txt`. The local checks used Python 3.12.15, PyTorch 2.15.0, NumPy 2.5.5, PyYAML 6.0.4 and safetensors 0.8.0. Dependency versions have not been validated in a clean environment.

## Reproducibility and rights

The five state-only exports have passed strict loading and CPU smoke tests. On a synthetic input, archived and staged generator adapters matched at two sampling steps with one sample, using shared staged architectures and samplers. Full-sampler and paper-metric parity have not been established. The registered plain flow-matching checkpoint records training seed 0; the paper describes seed 42 for single-model runs. The retained sampler uses `unconditional + scale * (conditional - unconditional)`, where scale 1 is conditional-only; its scale convention differs from the parameterization printed in the paper. Historical settings and paper-result parity require further verification.

`flow_matching/LICENSE` contains a CC BY-NC 4.0 notice. Rights for the other code and trained weights, the scope of third-party notices, and terms for redistribution remain under review. The repository's dataset notice does not establish a code or weight license. See `PROVENANCE.md` for the source and modifications.
