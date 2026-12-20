# Changelog

## 0.3.0 · in development

- Add progressive MOSS Auto support for Euler ancestral and DPM++ 2M, including cutoff and refinement.
- Route stock MOSS sigma-one latents by actual mixing behavior. Keep Legacy available.
- Default MOSS Auto generation to a schedule check before changing resolution. Retain full-resolution caching on steep schedules. Advanced can force fixed steps. Both nodes offer sigma matching.
- Add experimental source progression to Advanced.
- Allow full-resolution MOSS Auto caching on additional single-evaluation solvers.

## 0.2.1 · AIMDO compatibility

- Fixed an `aimdo memory compile error` during MOSS generation with feature reuse. Only the feature anchor, cached difference and replay output allocate outside ComfyUI's per-block memory recording. The original transformer blocks still run under the compiler.
- No changes to presets, workflow sockets, sampling schedules or dependencies. Older ComfyUI builds without allocation recording keep their previous behavior.

## 0.2.0 · public beta

- Basic automatically routes a compatible partial MOSS Image sample to a guidance cutoff. The selected profile still controls text-to-image generation. Use one patched MODEL for both stages.
- Advanced adds workflow, guided_percent and generation_guidance **after** the JSON field. Older Advanced graphs retain legacy routing. Basic users who require the prior partial-denoise behavior should select legacy.
- Refinement keeps the supplied latent, noise, sampler, sigma schedule and all positive evaluations. No progressive scaling, feature reuse or cached negative approximation in this path.
- Optional generation cutoff in auto leaves the default preset unchanged.
- Per-call counters distinguish requested positive and negative branches from skipped work. Shape, conditioning, dtype or device changes invalidate reusable state.
- Added a joint MOSS Image and Ultimate SD Upscale example. No new runtime dependencies.

- Published [paired timing results](docs/BENCHMARKS.md) for native and twelve generation settings, plus redraw comparisons. Updated examples and upgrade guidance.

Only MOSS-Image SFT was exercised on GPU. Plain Euler required for the new cutoff paths. The other model adapters remain experimental. Cutoff can change composition, lettering and negative prompt adherence. Legacy generation settings are unchanged.

## 0.1.1

Registry artwork and original four generation presets.
