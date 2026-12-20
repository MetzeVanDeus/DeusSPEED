# Changelog

## 0.2.0.dev0 · local preview

- Basic automatically routes a compatible partial MOSS Image sample to a guidance cutoff. The selected profile still controls text-to-image generation. Use one patched MODEL for both stages.
- Advanced adds workflow, guided_percent and generation_guidance **after** the JSON field. Older Advanced graphs retain legacy routing. Basic users who require the prior partial-denoise behavior should select legacy.
- Refinement keeps the supplied latent, noise, sampler, sigma schedule and all positive evaluations. No progressive scaling, feature reuse or cached negative approximation in this path.
- Optional generation cutoff in auto leaves the default preset unchanged.
- Per-call counters distinguish requested positive and negative branches from skipped work. Shape, conditioning, dtype or device changes invalidate reusable state.
- Added a joint MOSS Image and Ultimate SD Upscale example. No new runtime dependencies.

This preview is for local testing. Existing generation presets are unchanged. No claim of universal acceleration or pixel equivalence across installations.

## 0.1.1

Registry artwork and original four generation presets.
