# FlatLands inference

Complete a bird’s-eye-view floormap from an observed floor map and an unobserved-cell mask. This package contains inference code for U-Net, PConv-UNet, diffusion, flow matching and FM+XAttn. It takes already constructed maps; RGB-to-BEV preprocessing, training, benchmark scoring and robot planning are outside this package.

## Inputs and output

Provide two binary `256 × 256` NumPy `.npy` arrays. `observed.npy` marks observed floor; `unknown.npy` marks unobserved cells. The masks must be disjoint. The output is a binary `.npy` array of shape `[K, 256, 256]`. Observed labels are retained. The hard-merged result is thresholded at `>= 0.5`, following the retained evaluator.

## Weights and running inference

The [model repository](https://huggingface.co/Rudra1ssb/FlatLands) contains a model card and download links. With the dependencies already available, download the U-Net export from the project root:

```sh
curl -fL -o unet.safetensors https://huggingface.co/Rudra1ssb/FlatLands/resolve/main/unet.safetensors
```

Run inference with prepared maps:

```sh
python inference/infer.py --model unet --weights unet.safetensors \
  --observed observed.npy --unknown unknown.npy --output completion.npy
```

To use another export, download it from the model repository and match the filename to `--model`:

| Model argument | File |
| --- | --- |
| `unet` | `unet.safetensors` |
| `pconv_unet` | `pconv_unet.safetensors` |
| `diffusion` | `diffusion.safetensors` |
| `flow_matching` | `fm.safetensors` |
| `fm_xattn` | `fm_xattn.safetensors` |

Deterministic models return one completion. Generators default to four samples; `--samples`, `--steps`, `--seed`, `--guidance-scale` and `--device` control inference. The [project page](https://1ssb.github.io/Flat_Lands/) links the dataset, code and models.

## Dependencies

The code uses Python, PyTorch, NumPy, PyYAML and safetensors; see `requirements.txt`. The local checks used Python 3.12.15, PyTorch 2.15.0, NumPy 2.5.5, PyYAML 6.0.4 and safetensors 0.8.0. Dependency versions have not been validated in a clean environment.

See `THIRD_PARTY_NOTICES.md` for upstream attribution, modifications and dependency notices. The included CC BY-NC license is retained unchanged.

## Reproducibility and rights

The five state-only exports have passed strict loading and CPU smoke tests. On a synthetic input, archived and staged generator adapters matched at two sampling steps with one sample, using shared staged architectures and samplers. Full-sampler and paper-metric parity have not been established. The registered plain flow-matching checkpoint records training seed 0; the paper describes seed 42 for single-model runs. The retained sampler uses `unconditional + scale * (conditional - unconditional)`, where scale 1 is conditional-only; its scale convention differs from the parameterization printed in the paper. Historical settings and paper-result parity require further verification.

`flow_matching/LICENSE` contains a CC BY-NC 4.0 notice. Rights for the other code and trained weights, the scope of third-party notices, and terms for redistribution remain under review. The repository's dataset notice does not establish a code or weight license. See `PROVENANCE.md` for the source and modifications.
