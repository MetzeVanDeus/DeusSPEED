# 0.3.0 development notes

The new solver pairings are experimental. Version 0.3.0 includes the AIMDO fix from 0.2.1. The README performance tables describe 0.2.0 Euler Simple.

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


## DPM++ 2M and scheduler checks before automatic routing

These timings include deliberately forced settings. See [the subsequent visual review](QUALITY.md) before choosing a scheduler.

Same local MOSS fixture and settings as above. Wall seconds include the ComfyUI queue request through availability of the decoded preview. These are exploratory single jobs per cell with 150 ms polling, different cache states and no text encoder load. The first Balanced call after starting the server took 12.20 s on Advanced and 11.64 s on Basic. Do not compare these numbers to sampling-only release tables.

| DPM++ 2M with Normal | Native | Balanced | Balanced first_half |
|---|---:|---:|---:|
| 41804 | 17.44 | 7.52 | 6.64 |
| 41805 | 17.36 | 8.50 | 5.20 |

The 7.52 s pass used a structured LATENT. Its decoded pixels equalled the empty run at sigma one. Both seeds kept the main fox, lemons and teapot but changed pose and framing. A 1152 × 704 Simple pass also completed. Native ComfyUI integrates each contiguous grid in one call. Expansion starts a new prediction history, so each grid starts at first order. The remaining steps on that grid retain the native multistep update. A single-grid unit test compares against native ComfyUI within floating point tolerance.

Karras produced pronounced grid patterns and blur with fixed step transitions on both seeds. Sigma matching moved the 30-step Balanced starts from 1/10/19 to 1/2/3. That improved clarity and cost 10.78 and 10.75 s versus 8.47 and 8.64 s with step timing. On 41805 full-resolution caching took 10.80 s and native took 17.42 s. Neither accelerated choice guarantees correct object counts. Sigma timing uses the closest active schedule index to each Simple noise level, with no synthetic extra steps.

An eight-step 0.30 redraw of the generated latent used eight positive and four negative evaluations. The generation plus redraw pair took 12.03 s at full redraw resolution versus 10.91 s with experimental source progression. The second run changed fine brushwork. At expansion, missing bands combine the supplied source at the previous grid's linear scale and the recovered initial noise, each weighted by the current flow time. The normal resolution correction then applies. This does not reconstruct the missing high-resolution denoising history. Default off. No claim about seam integrity or performance in real tiled work.

The full-resolution adapters ran at 12 steps on Normal with 12 positive, 8 negative and 152 skipped transformer blocks. LMS and iPNDM-V showed severe artifacts at this setting, including in the native controls. Neither individual cache isolated the problem. At 30 steps both accelerated renders were clear on this scene. Ordinary iPNDM and the four DPM++ 2M SDE variants completed, with varying contrast and texture. Treat these as compatibility checks only. No new model families were validated.
