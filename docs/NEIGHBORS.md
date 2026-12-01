# Complementary tools

ARMD does one thing: it coordinates regional prompts during shared-canvas denoising. Several other tools live in the same pipeline for different reasons. This page says which problem each one solves, so you can decide what belongs in your graph.

## Tiled VAE encode and decode

Needed at high resolution. Tiling the VAE pass keeps memory practical when the canvas is much larger than what the VAE can decode in one go.

It does not coordinate regions semantically: it decodes whatever latent it receives, region disagreement included. ARMD reduces that disagreement before decode, which is why the two combine well and neither replaces the other.

Use tiled VAE decode whenever the final canvas exceeds what a plain decode can handle on your card.

## Divide-and-Enhance

Divide-and-Enhance treats tiles as image objects: split, process, enhance, recombine. It is useful for controlled tile export, tile-level refinement, and conservative enhancement where each tile can be handled as its own image.

ARMD treats regions as conditioning scopes inside one shared denoising canvas. The tile still reads a crop, but the prompt and the write-back are owned by the region, and the canvas stays shared across the whole pass.

Choose by intent:

- different prompts or different semantics per area, during diffusion: ARMD
- per-tile processing of an already generated image: Divide-and-Enhance
- both, when you want a coherent regional base and then local tile work

## SeedVR2 and other refinement upscalers

SeedVR2 is a restoration and refinement model. It does not take per-region prompts, so it addresses a different problem: recovering detail and consistency from an image that is already coherent.

A practical pipeline is ARMD first for layout and semantics, then a refinement pass for texture. The one rule that matters: refine the ARMD output, not the regional crops. Refining tiles separately reintroduces the tile-by-tile divergence that ARMD was there to prevent.

The same logic applies to any diffusion-free or video-oriented upscaler used as a final pass.

## ARMD plus refinement, in order

1. plan regions and write prompts
2. run ARMD at the denoise you want
3. decode tiled, restore framing
4. optionally run a refinement pass on the whole image
5. downscale or leave at target size

If a refinement pass is not needed, stop at step 3. ARMD alone is often enough at moderate denoise.
