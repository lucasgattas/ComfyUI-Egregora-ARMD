# ComfyUI-Egregora-ARMD

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19656760.svg)](https://doi.org/10.5281/zenodo.19656760)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ARMD (Adaptive Regional Mixture of Diffusers) is a regional conditioning layer for ComfyUI. It keeps shared-canvas denoising and replaces a single global prompt with one prompt per region, so each part of the image can be described on its own terms instead of every prompt competing for the same pixels.

It is a ComfyUI-native operationalization of the regional diffusion idea behind Mixture of Diffusers, with the region geometry exposed in the graph: which area a prompt owns, which crop the model reads, and which pixels are written back are all visible nodes you can inspect and adjust.

<p align="center"><img src="docs/images/hero.webp" width="560" alt="1024 px input on top, ARMD result at 4K with ControlNet below"></p>

<p align="center"><sub>1024 px input (top) and the same scene at 4K with ARMD plus ControlNet (bottom), default settings, kl_optimal scheduler.</sub></p>

Use it for:

- creative upscaling of an existing image with per-region prompts, at denoise values where a global prompt starts to drift
- multi-prompt composition on an empty latent
- upscaling pipelines where one global prompt produces semantic drift in large flat areas, such as sky, water, or studio backdrops

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lucasgattas/ComfyUI-Egregora-ARMD
```

Then restart ComfyUI, or install `ComfyUI-Egregora-ARMD` through ComfyUI Manager. Nodes appear under the `Egregora-ARMD` category.

Requirements: Python 3.10 or newer, plus `numpy`, `opencv-python`, `PyWavelets`, and `torch` (already present in most ComfyUI installs). No model files are bundled.

## Quick start

Open one of the bundled workflows:

- `workflows/ARMD_UPSCALING_SDXL_Workflow.json` for creative upscaling from a source image
- `workflows/ARMD_TXT2IMG_SDXL_Workflow.json` for multi-prompt composition on an empty latent

Both follow the same shape: `Egregora Region Plan` → `Egregora Regional Conditioning` → `Egregora Adaptive Diffusion Apply` → `KSampler` → `VAE Decode (Tiled)` → `Egregora Restore Original Size`.

1. Load the workflow, set your image (or empty latent) and checkpoint.
2. Open `Egregora Region Plan` and choose region size. Connect its `region_order_text` output to a text display node to see the grid order.
3. In `Egregora Regional Conditioning`, write one prompt per line, in the order shown by `region_order_text`.
4. Queue. Use denoise below 1.0 for upscaling, denoise 1.0 for composition.

## How it works

Each region has three nested boxes:

- **core region**: the area the prompt owns. Core regions partition the latent canvas exactly, so every pixel has one semantic owner.
- **context region**: the core expanded by `region_overlap`. This is the crop the model reads, so a region still sees its neighbors instead of inventing structure in isolation.
- **write-back region**: the core expanded by `blend_feather`, with a linear ramp toward the edges. Predictions are accumulated into the shared canvas through these weights, so no region owns a hard boundary.

![ARMD operator sequence](docs/images/diagram.webp)

<p align="center"><sub>Operator sequence: input, canvas alignment and region plan, regional prompts, regional denoising wrapper, weighted accumulation. The optional ControlNet path feeds residuals into the wrapper.</sub></p>

`Egregora Adaptive Diffusion Apply` installs a UNet function wrapper on a clone of your model, so each denoising pass is sliced into context crops, batched, denoised with its own conditioning, and accumulated back through the write-back weights. Your base model stays untouched, so a regional branch and a non-regional branch can coexist in the same graph.

Geometry, batching, adapters, and conditioning normalization: [ARCHITECTURE.md](ARCHITECTURE.md).

## Supported backbones

| Backbone | Status | ControlNet |
| --- | --- | --- |
| SDXL-class | validated | recommended across region borders |
| Z-Image Turbo | validated | not required |
| Krea 2 Turbo | validated | not required |
| Z-Image (non-turbo) | not tested | not required |
| Flux 2 | not tested | not required |

Validated means a workflow was run end to end on that family with the results in the report. Set `compression` to the latent compression factor of your VAE, 8 for SDXL-class. ControlNet is optional in every case; it helps most where neighboring regions share structure, such as architecture, fabric, and faces at region borders.

## Nodes

| Node | Role | Key inputs | Outputs |
| --- | --- | --- | --- |
| 🧭 Egregora Region Plan | aligns the canvas and computes the region grid | `region_width`, `region_height`, `region_overlap`, `blend_feather`, `compression`, `alignment_mode`, optional `image` or `latent` | `aligned_image`, `regions_batch`, `regions_list`, `region_plan`, `region_count`, `region_order_text` |
| 🧠 Egregora Regional Conditioning | encodes one prompt per region | `clip`, `region_plan`, `positive_prompts`, optional `negative_prompts` | `regional_positive`, `regional_negative`, `placeholder_positive`, `placeholder_negative`, `prompt_count` |
| 🌐 Egregora Adaptive Diffusion Apply | patches the model with the regional mixer | `model`, `region_plan`, `regional_positive`, `regional_negative`, `region_batch_size`, `debug_runtime`, optional `runtime_payload_adapter` | `model` |
| 🔎 Egregora Region Select | returns one core crop by 1-based index | `region_plan`, `regions_list`, `region_index` | `region` |
| 📐 Egregora Restore Original Size | crops the padded result back to the original framing | `image`, `region_plan` | `restored_image` |
| 🧩 Egregora Spatial Tensor Pack | optional payload of images and latents, sliced per region | four `name_*` strings, optional `image_a`, `image_b`, `latent_a`, `latent_b` | `runtime_payload_adapter` |
| 📦 Egregora Static Payload Pack | optional payload of static string flags | `name_value_a`, `name_value_b`, `value_a`, `value_b` | `runtime_payload_adapter` |
| 🔗 Egregora Runtime Adapter Merge | combines up to three payload adapters | optional `adapter_a`, `adapter_b`, `adapter_c` | `runtime_payload_adapter` |

The three payload nodes are advanced plumbing for injecting extra per-region tensors or flags into the denoising pass. Plain upscaling and composition do not need them.

## Parameters that matter

| Parameter | Default | What it does |
| --- | --- | --- |
| `region_width`, `region_height` | 1024, 1024 | nominal region size in pixels. Smaller regions give finer prompt control and more passes. |
| `region_overlap` | 384 | context padding around the core. This is how much neighboring image the model sees, not a semantic overlap between prompt owners. |
| `blend_feather` | 64 | write-back smoothing. Fades the regional prediction near the core border so the handoff to the neighbor is gradual. This does not add context. |
| `compression` | 8 | latent ratio of your VAE: pixel size divided by latent size. Both bundled SDXL workflows use 8. A wrong value surfaces as an explicit latent shape mismatch, not as a quietly bad image. |
| `alignment_mode` | `pad_reflect` | `pad_reflect` extends the image to a compression-compatible size with bottom-right reflect padding, and `Egregora Restore Original Size` crops it back. `floor_crop` removes the excess pixels instead, which is destructive and cannot be restored. |
| `region_batch_size` | 4 | regions denoised per batch. Lower uses less VRAM and more passes. |
| `debug_runtime` | false | logs region count, batch count, and which region indices land in which batch. |

Starting point for upscaling a 1024 px source to 4096 px: region size 1024, `region_overlap` 384, `blend_feather` 64 to 96, and a region batch size that fits your VRAM. Scaling rules for other region sizes are in [docs/HOWTO.md](docs/HOWTO.md).

## Prompt format

`positive_prompts` is a newline-separated list in row-major plan order: the first line belongs to the top-left region, the last to the bottom-right. The count must match `region_count` exactly, or the node raises. `negative_prompts` accepts zero, one (broadcast to every region), or one per region.

Manual prompting is the intended mode. A vision-language model can write the first draft, one caption per core crop, and you edit from there.

<p align="center"><img src="docs/images/composition.webp" width="720" alt="Blank-canvas composition from nine regional prompts"></p>

<p align="center"><sub>Blank canvas at denoise 1.0: nine prompts in plan order on the left, the composed result on the right.</sub></p>

## Results

Three scenes, each upscaled with the settings reported in the paper. Every panel shows the source on top, then ARMD and ARMD with ControlNet.

| Portrait, simple background | Artistic photography, plain light background | Multi-element composition, open sky |
| --- | --- | --- |
| <img src="docs/images/test1.webp" width="300" alt="Test 1: portrait against a simple background, source, ARMD and ARMD with ControlNet"> | <img src="docs/images/test2.webp" width="300" alt="Test 2: artistic photograph against a plain light background, source, ARMD and ARMD with ControlNet"> | <img src="docs/images/test3.webp" width="300" alt="Test 3: multi-element composition with open sky, source, ARMD and ARMD with ControlNet"> |

The failure these scenes target is the one a single global prompt produces: texture described for one part of the frame reappears in flat areas where it does not belong, and overlapping tiles disagree on structure. The report compares each scene against a global-prompt Mixture of Diffusers baseline and a Divide-and-Enhance baseline, with and without ControlNet, at the same denoise. Figures 4 to 9 carry those baselines and the crop-level inspection; [docs/PAPER.md](docs/PAPER.md) maps every figure to the claim it supports.

## Known limits

- Validation is qualitative and based on the scenes in the report. A large controlled benchmark is not published yet.
- ControlNet support covers compatible spatial payloads and precomputed residuals. It does not cover every native ControlNet chain, and Z-Image ControlNet Union workflows need separate integration.
- `floor_crop` is destructive. `Egregora Restore Original Size` can only recover reflection padding.
- High resolutions still need tiled VAE encode and decode. ARMD coordinates regions, it does not make decoding cheaper.
- Backbones marked as not tested are expected to work for structural reasons, not because they were measured.

Model choice, prompt strategy, captioning, ControlNet setup, and error messages: [docs/HOWTO.md](docs/HOWTO.md).
How ARMD relates to tiled VAE, Divide-and-Enhance, and SeedVR2: [docs/NEIGHBORS.md](docs/NEIGHBORS.md).
The technical report and what the implementation added since publication: [docs/PAPER.md](docs/PAPER.md).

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
  type        = {Technical report}
}
```

The concept DOI `10.5281/zenodo.19656760` always resolves to the latest version.

## License and credits

MIT, see [LICENSE](LICENSE). Algorithmic lineage and references are in [ATTRIBUTION.md](ATTRIBUTION.md). Release history is in [CHANGELOG.md](CHANGELOG.md). Built inside the ComfyUI ecosystem, on top of work by the shared-canvas and tiled-diffusion community.
