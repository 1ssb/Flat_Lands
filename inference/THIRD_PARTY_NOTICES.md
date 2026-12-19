# Third-party notices

## Flow matching

The retained research baseline identifies Meta's Flow Matching library as upstream:
https://github.com/facebookresearch/flow_matching

Its source setup file carries this notice:

> Copyright (c) Meta Platforms, Inc. and affiliates.
> All rights reserved.

The accompanying CC BY-NC 4.0 license is preserved in `flow_matching/LICENSE`.
Upstream license: https://github.com/facebookresearch/flow_matching/blob/main/LICENSE

The release uses the research baseline's `ego_flow` sampler and model code; FM+XAttn also uses that sampler. The inference package narrows runtime modules and configs, replaces training-related initializers, adapts loaders for safetensors, and adds an optional guidance override and a CLI. See `PROVENANCE.md` and `SOURCE_FILES.tsv` for the recorded file relationships and changes.

This notice preserves attribution and license information; it does not relicense other files or establish that every component has the same upstream origin. The archived setup file's MIT classifier conflicts with its CC-by-NC header and license field; the classifier is not treated as permission to relicense the covered material under MIT.

## Dependencies and data

NumPy, PyTorch, PyYAML and safetensors are runtime dependencies and are not bundled here. Pillow is an optional dependency for the documented PNG conversion. Their own license files and bundled third-party notices apply.

No source dataset assets or checkpoints are included in this code directory. The dataset's source terms are listed at https://huggingface.co/datasets/Rudra1ssb/FlatLands/blob/main/LICENSES.md and are distinct from software license terms.
