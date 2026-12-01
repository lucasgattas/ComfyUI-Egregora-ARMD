# Changelog

## 0.2.0

- Version raised to 0.2.0 in `pyproject.toml`.
- Backbone coverage validated on SDXL-class, Z-Image Turbo and Krea 2 Turbo. Z-Image (non-turbo) and Flux 2 remain untested.
- Spatial tensor payloads are validated before being sliced into region batches.
- Documentation split: the README now covers install, quick start, nodes, parameters and limits; operational detail lives in `docs/`.

## 0.1.2

Regional conditioning and batching fixes.

- Negative prompts with text no longer risk out-of-memory errors or visual deformation when prompt lengths differ. Cross-attention is padded to the maximum length in the batch instead of repeating shorter prompts.
- `pooled_output` is preserved per region for SDXL-style conditioning, so each region can carry its own pooled style embedding.
- Conditioning tensors are no longer routed through extra CPU round-trips.
- Length-aware batching: regions are grouped by context crop size, then sorted by prompt length inside each group, which reduces cross-attention padding when prompts vary.
- Pooled tensors are shape-validated before injection, with a safe fallback instead of silent corruption.
- Exact-canvas fitting tolerates a 1 percent aspect-ratio difference, which avoids false mismatches from upstream resizing.
- `debug_runtime` logs region count, batch count, and region indices per batch.

## 0.1.0

First public release: region plan, regional conditioning, adaptive diffusion apply, region select, restore original size, and runtime payload nodes.
