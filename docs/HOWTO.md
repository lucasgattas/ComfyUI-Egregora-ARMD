# HOWTO

Operational guide for ComfyUI-Egregora-ARMD. For the mechanism itself, see [ARCHITECTURE.md](../ARCHITECTURE.md). For the report, see [PAPER.md](PAPER.md).

## 1. Pick a backbone and a denoise value

The denoise value decides how much of the source image survives, and it changes what the regional prompts are doing.

| Denoise | Behaviour | Prompt role |
| --- | --- | --- |
| 0.2 to 0.35 | detail and texture only | prompts barely matter |
| 0.4 to 0.6 | local reinterpretation, structure preserved | prompts decide material and detail per region |
| 0.6 to 0.8 | strong reinterpretation | prompts decide what each region becomes |
| 1.0 | pure synthesis from noise | prompts are the only source of content |

Regional prompting becomes the decisive variable as denoise rises. At low denoise, most tiled workflows look acceptable because they are not changing enough to expose their weaknesses.

Backbone notes:

- **SDXL-class**: validated. ControlNet helps across region borders, because neighboring regions can disagree on structure when the source is detailed.
- **Z-Image Turbo**: validated, and fast enough that iterating on prompts and region size is practical. ControlNet was not needed in the tested workflows.
- **Krea 2 Turbo**: validated. Same practical profile as Z-Image Turbo in the tested workflows.
- **Z-Image (non-turbo)** and **Flux 2**: not tested. The region geometry is backbone-independent, so the expected failure mode is a conditioning layout mismatch rather than the method itself not applying.

`compression` is the latent ratio of your VAE: pixel size divided by latent size. Both bundled SDXL workflows use 8. To measure it for another backbone, encode a 1024 by 1024 image in a throwaway graph, read the width of the resulting latent tensor, and divide 1024 by that width. A wrong value does not degrade the image quietly: `Egregora Adaptive Diffusion Apply` raises a latent shape mismatch against the expected canvas.

## 2. Size the region plan

`region_overlap` is context padding and `blend_feather` is write-back smoothing. Two rules of thumb:

- context overlap around 1/3 to 3/8 of the region size
- feather around 1/16 to 1/8 of the region size

| Region size | `region_overlap` | `blend_feather` |
| --- | --- | --- |
| 1024 | 384 | 64 to 96 |
| 768 | 256 | 48 to 64 |
| 512 | 192 | 32 to 48 |

![Overlap and feather sensitivity](images/sensitivity.webp)

<p align="center"><sub>The same nine blank-canvas prompts at four overlap and feather values. Low values keep the grid edges visible; high feather blends more smoothly but starts mixing neighboring content.</sub></p>

Region count grows with the canvas, so a 4096 px canvas with 1024 px regions is a 4 by 4 grid (16 regions), and with 512 px regions it is 8 by 8 (64 regions). More regions means finer prompt control, more passes, and a longer prompt list to write.

If seams are visible, raise `blend_feather` before raising `region_overlap`. If structures disagree across a border, raise `region_overlap` or add ControlNet. If a single region looks flat or repetitive, lower region size.

## 3. Alignment modes and canvas sources

`Egregora Region Plan` accepts `image`, `latent`, or both.

| Input | Canvas source | Behaviour |
| --- | --- | --- |
| IMAGE only | the image | padded or cropped to a compression-compatible size |
| LATENT only | the latent | a blank preview image is created for region inspection |
| IMAGE + LATENT | the latent | the image is fitted to that canvas when the aspect ratios are compatible |

Alignment modes:

- `pad_reflect` (default): pads bottom-right by reflection only as much as needed. `Egregora Restore Original Size` crops the result back to the original framing, and it is scale-aware, so it also works after a 2x or 4x pass.
- `floor_crop`: crops down to the nearest compatible size. Destructive, and `Egregora Restore Original Size` cannot bring the removed pixels back.

When the workflow is latent-driven, the pixel canvas is derived from the latent size times the compression factor. When an image and a latent are both present, the latent wins, and the image is only fitted if its aspect ratio is within a 1 percent tolerance, which avoids rejecting honest rounding differences from an upstream resize.

## 4. Write the prompts

`positive_prompts` is one non-empty line per region, in row-major order. Blank lines are ignored, and the count must equal `region_count` or the node raises.

A 3 by 3 plan, with the order shown by `region_order_text`:

```text
sky, high clouds
sky, open
sun and haze
mansion facade, stone
mansion roof and windows
garden hedge
grass and flowers
white sports car on grass
grass and gravel path
```

Describe what should exist in that region, not what the whole image is. Repeating a global phrase in every line defeats the point of the pack: the shared-canvas denoiser already carries global coherence, and the per-region line is where local control comes from.

Negatives:

- empty: every region gets an empty negative
- one line: broadcast to every region
- one line per region: full control

## 5. Use a captioner (optional)

Manual prompting is the intended mode. A vision-language model works well as a drafting tool:

1. build the region plan
2. inspect the core crops: `regions_list` is a list of core crops, and `Egregora Region Select` returns one by index
3. caption each crop, or batch the list through a captioner that accepts a batch
4. join the captions with newlines, in region order
5. edit the result before encoding

Any captioner that emits one caption per crop works, Florence-2 and Qwen3-VL were used in the tests. The conditioning mechanism does not depend on which one you pick.

## 6. ControlNet

ControlNet is optional. It helps most where neighboring regions share structure and where the source image has strong geometry: architecture, fabric, faces, vehicles, depth-heavy scenes.

It does not replace regional prompting. A global prompt plus ControlNet can still hallucinate locally, because ControlNet constrains structure, not semantics.

ARMD can regionalize compatible spatial tensors and precomputed residual dictionaries. It does not cover every native ControlNet chain, and Z-Image ControlNet Union workflows need separate integration. If your control chain is not compatible, use it outside the regional branch or skip it.

## 7. Batching order and debug output

Regions are grouped by identical context crop size, then sorted by prompt length inside each group. This keeps cross-attention padding small when prompts vary a lot in length, and it means the processing order can differ from the visual order.

This changes neither which crop a region reads nor where it writes back. To see the mapping, set `debug_runtime` to true; the mixer logs `region_count`, `batch_count`, and `region_indices_per_batch`.

`region_batch_size` is the memory and speed knob. Lower it when VRAM runs out; the region layout stays identical, only the number of passes changes.

## 8. Multi-pass upscaling

`Egregora Restore Original Size` scales the crop origin by the ratio between the decoded size and the aligned size, so it can be used inside a loop:

1. 1024 to 2048 with region size 1024
2. optionally re-plan on the 2048 result
3. 2048 to 4096 with region size 1024
4. restore at the end of each pass

Re-planning between passes lets you change region size and prompt count as the canvas grows. Keep `alignment_mode` on `pad_reflect` if you intend to restore framing.

## 9. Runtime payload nodes

Three nodes exist for injecting extra data into the regional pass, and you only need them when a workflow requires it:

- `Egregora Spatial Tensor Pack` carries images and latents, sliced per region with the same geometry as the latent
- `Egregora Static Payload Pack` carries string flags
- `Egregora Runtime Adapter Merge` combines up to three adapters, because `Egregora Adaptive Diffusion Apply` accepts a single payload input and rejects key collisions

## 10. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `expected N positive prompts, got M` | prompt lines do not match the region count | check the grid against `region_order_text` |
| region count mismatch on Apply | the plan connected to Conditioning is not the one on Apply | use the same `region_plan` output in both |
| canvas size error on Apply | latent dimensions do not match the plan | connect the same latent to Plan and to the sampler, or re-plan after resizing |
| visible seams | feather too low for the region size | raise `blend_feather` |
| structures disagree across a border | context too small, or prompts conflict semantically | raise `region_overlap`, add ControlNet, or make adjacent prompts agree on shared structures |
| color drift between regions | strong denoise with very different prompts | lower denoise, or harmonize the prompts |
| out of memory | too many regions per batch | lower `region_batch_size` |
| restored image has the padded size | no padding was applied, so there is nothing to crop | expected behaviour; check `alignment_mode` |
| cropped pixels lost | `floor_crop` was used | use `pad_reflect` |
