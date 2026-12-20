# 0.3.0 development notes

This branch is experimental. The latest published fix is 0.2.1. The compatibility tables in the release README describe 0.2.x.

## First milestone

In Auto on stock MOSS flow with Euler or Euler ancestral, a starting sigma of exactly one gives finite LATENT samples zero weight. Keep the actual latent passed to ComfyUI, and allow progressive generation even when those samples contain structure. A later blend can still use that structure. Partial denoise retains full-resolution guidance cutoff. Custom noise scaling, unsupported solvers and Legacy do not gain this override.

Euler ancestral uses ComfyUI's own rectified-flow update and one seeded full-resolution noise stream. At reduced resolution each new draw is projected onto the current grid. The existing expansion still fills new high bands from the initial spectrum. This approximates the omitted history of ancestral noise in those bands. Identical seeds across native and progressive runs do not guarantee identical compositions.

## Local feasibility check

ComfyUI 0.49.0, AIMDO 0.6.2 enabled, MOSS SFT INT8 ConvRot, cached fox conditioning and compatible VAE. Seed 41804, 1024 square, 30 steps and CFG 5 unless indicated. One run each. Times are ComfyUI prompt times, sensitive to caching and model loading.

| Case | Seconds | Result |
|---|---:|---|
| Balanced Euler Simple empty | 10.97 | Matches 0.2.0 release pixels |
| Same with multiscale latent | 8.00 | Identical pixels |
| Balanced Euler ancestral Normal empty | 8.54 | 30 positive, 18 negative, 456 block skips |
| Same with multiscale latent | 8.65 | Identical pixels to preceding row |
| Ancestral Normal first half | 6.20 | 30 positive, 15 negative |
| Ancestral Normal 8 steps at 0.30 denoise, multiscale latent | 3.96 | 8 positive, 4 negative, no resolution changes |
| Native ancestral Normal | 17.46 | Completed |

The accelerated and native ancestral images retained the fox, two lemons and blue teapot with visibly different framing. This single prompt does not establish quality parity or representative performance. Before release, evaluate other scenes, scheduler shapes, non-square inputs and multistep solvers separately. The optional ComfyUI test checks native full-grid RF parity within roundoff, seeded replay, step indices and resolution changes.
