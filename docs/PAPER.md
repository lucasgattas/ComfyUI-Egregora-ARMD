# The technical report

**ARMD: Adaptive Regional Mixture of Diffusers for Hallucination-Reduced Creative Upscaling**
Lucas Elias Gattás, 2026.

- DOI (this version): [10.5281/zenodo.19656761](https://doi.org/10.5281/zenodo.19656761)
- DOI (concept, always latest): [10.5281/zenodo.19656760](https://doi.org/10.5281/zenodo.19656760)
- Record: <https://zenodo.org/records/19656761>
- License: CC BY 4.0

## Abstract, condensed

Creative upscaling sits between faithful restoration and unconstrained synthesis: the large-scale identity of the input must survive while the model is allowed to invent local structure. Tiled pipelines make high resolution practical but expose a trade-off. Independent tiles suffer from seams, color drift, and unstable structural agreement, while shared-canvas methods derived from Mixture of Diffusers keep continuity but become semantically unstable when a single global prompt covers heterogeneous regions.

ARMD is presented as a training-free regional conditioning layer that keeps shared-canvas tiled denoising and replaces prompt uniformity with per-region prompts, together with weighted accumulation, optional VLM captioning, and optional spatial control payloads.

## What the report validates

Three scenes, each compared against a global-prompt Mixture of Diffusers baseline and a Divide-and-Enhance baseline, with and without ControlNet:

| Figure | Scene | What it isolates |
| --- | --- | --- |
| 1 | 1024 px source to 4096 px result | overall behaviour of the operator |
| 2, 3 | crops from the result | local detail and seam inspection |
| 4, 5 | portrait, simple background | texture invading face and backdrop under a global prompt |
| 6, 7 | artistic photography, plain light background | ghosting and background artifacts |
| 8, 9 | multi-element composition, open sky | global-prompt failure in large flat areas |
| 10 | blank-canvas 3 by 3 grid | the same mechanism used as a multi-prompt interface |
| 11 | operator diagram | pipeline shape |
| 12 | overlap and feather sweep | sensitivity to `region_overlap` and `blend_feather` |

Reported settings for the scene tests: LCM, beta scheduler, 6 steps, seed 111, denoise 0.5, tile ControlNet at 0.5 where shown, 2048 px source upscaled to 4096 px, regional prompts drafted with Qwen3-VL.

The claim the report makes is scoped to those comparisons: ARMD was the only tested method that avoided global-prompt hallucination, visible seams, and tile-to-tile color drift at the same denoise.

## Where the implementation is ahead of the report

The report version on Zenodo is 1.0. The node pack has moved since then:

- Z-Image Turbo and Krea 2 Turbo are validated in the current implementation
- Z-Image (non-turbo) and Flux 2 are expected to work and are not measured yet
- conditioning handling changed: cross-attention is padded to the batch maximum instead of repeated, and `pooled_output` is preserved per region

Treat the README backbone table as the current statement of what has been run, and the report as the statement of what has been measured against baselines. They answer different questions.

## Naming

`Region-Adaptive Sampling for Diffusion Transformers` (Liu et al., [arXiv:2502.10389](https://arxiv.org/abs/2502.10389), known as RAS) is a different method: it reuses cached noise for regions outside a focus area to reduce sampling steps. ARMD conditions regions with different prompts. The two are unrelated beyond the shared vocabulary, and they can be cited together only as neighbouring concerns.

Algorithmic lineage, MultiDiffusion and Mixture of Diffusers: [ATTRIBUTION.md](../ATTRIBUTION.md).

## Citation

```bibtex
@techreport{eliasgattas2026armd,
  author      = {Elias Gatt{\'a}s, Lucas},
  title       = {ARMD: Adaptive Regional Mixture of Diffusers for
                 Hallucination-Reduced Creative Upscaling},
  year        = {2026},
  doi         = {10.5281/zenodo.19656761},
  url         = {https://doi.org/10.5281/zenodo.19656761},
  institution = {Zenodo},
  type        = {Technical report},
  version     = {1.0}
}
```
