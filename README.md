# DeusSPEED

![Orange fox and DeusSPEED wordmark](assets/banner.png)

**Faster image generation, refinement and diffusion upscaling through one MODEL connection.**

[Releases](https://github.com/MetzeVanDeus/DeusSPEED/releases) · [Workflows](example_workflows/) · [Benchmarks and gallery](docs/BENCHMARKS.md) · [Changes](CHANGELOG.md)

**0.3.0 public beta** · Try **Balanced → auto → DPM++ 2M → Normal**. Leave **transition_basis** on **auto**. We saw poor results with Karras on this MOSS setup. Even native samples can have severe defects. [Visual checks and release criteria](docs/QUALITY.md). The published tables below cover Euler Simple on 0.2.0. See the [solver notes](docs/DEVELOPMENT.md) and [DPM++ 2M workflow](example_workflows/MOSS-DPMpp-2M.json).

**0.2.1** fixes an AIMDO memory compiler failure during MOSS feature reuse. Keep dynamic VRAM enabled and restart ComfyUI after updating. Existing workflows need no changes.

**Public beta · MOSS-Image SFT.** Start with **Balanced → auto → preset**. Connect the MODEL output to KSampler, Ultimate SD Upscale or both. Keep your prompt and latent wiring. The node clones the incoming model and decides how to accelerate each sampling call independently.

On eight MOSS scenes, Balanced averaged **2.43×** native sampling speed. Choosing `stop_after_two_thirds` raised that to **3.21×**. The fastest setting was **Extreme 67% at 7.26×**. Guidance cutoff can change the composition, even with a fixed seed.

![A watercolor fox and a photographic portrait across native sampling and the four profiles](docs/profiles.jpg)

## What changed in 0.2.0

- **One model, two paths.** Full generation keeps the existing presets. Compatible partial MOSS Euler passes keep the encoded latent at its original size and drop late negative evaluations. Each tile starts fresh.
- **Optional generation cutoff.** Stop spending work on negative predictions late in the trajectory. The two options also differ in how they handle early guidance.
- **Upgrade safely.** Existing Advanced graphs keep legacy routing. Basic defaults to auto. Choose legacy for the old partial-denoise handling.

## Measured generation performance

| Profile | Standard | 67% | 50% |
|---|---:|---:|---:|
| Native | 1.00× | — | — |
| Quality | 1.77× | 2.31× | 2.44× |
| Balanced | 2.43× | 3.21× | 3.65× |
| Fast | 3.97× | 5.28× | 5.03× |
| Extreme | 5.72× | 7.26× | 6.79× |

| Profile | Standard | 67% | 50% |
|---|---:|---:|---:|
| Native | 16.39 s | — | — |
| Quality | 9.27 s | 7.09 s | 6.73 s |
| Balanced | 6.75 s | 5.11 s | 4.49 s |
| Fast | 4.13 s | 3.11 s | 3.26 s |
| Extreme | 2.86 s | 2.26 s | 2.41 s |

Speed is native mean divided by profile mean. Cutoff percentages mark when guidance stops. Standard retains each preset’s original caching. **67%** keeps that cache through step 20. **50%** evaluates both branches on all first 15 steps. All three run 30 positive updates.

MOSS-Image SFT INT8 ConvRot, 1024 × 1024, Euler Simple, CFG 5, full denoise, CUDA Comfy Kitchen. Eight scenes × three warmed repetitions per cell on one RTX 4070 SUPER. Sampling excludes loading, conditioning and VAE decode. [See variability, VRAM, actual work and the prompt set](docs/BENCHMARKS.md). Results depend on the model, workload and backend.

![Same prompts with native and three Balanced policies for typography, clothing and still life](docs/cutoff.jpg)

## Start here

1. Extract the release so that `ComfyUI/custom_nodes/DeusSPEED/__init__.py` exists. Alternatively, use ComfyUI Manager's **Install via Git URL** with `https://github.com/MetzeVanDeus/DeusSPEED.git`, where permitted by your Manager settings.
2. Restart ComfyUI and search for **DeusSPEED**. It uses the PyTorch and tqdm dependencies already in ComfyUI. No installer, training, weights, external service or separate runtime required.
3. Insert the node after your model loader and model LoRAs, before **KSampler**. Leave the prompt, latent, VAE and seed connections alone.
4. For a first test, use an empty latent, **Euler**, **simple**, denoise **1.0**, 30 steps and **Balanced**. Use your checkpoint's usual CFG. Switch `enabled` off to compare with the original.
5. Check the ComfyUI console for the actual latent grids, skipped negative evaluations and skipped transformer block calls. Node caching can return an existing result if nothing changed. Change the seed between timing runs.

**Example workflows** • [DPM++ 2M + Normal](example_workflows/MOSS-DPMpp-2M.json) • [Generation + Ultimate SD Upscale](example_workflows/MOSS-Generate-and-Upscale.json) • [MOSS Basic](example_workflows/MOSS-Basic.json) · [MOSS Advanced](example_workflows/MOSS-Advanced.json)

Open a workflow and select your own MOSS SFT diffusion model, compatible text encoder and Flux 2 VAE in the loaders. See the [MOSS project](https://github.com/OpenMOSS/MOSS-Image/tree/main/comfyui) for native model setup. Examples use Preview Image. The benchmark used fixed prompt embeddings. Frontend QA used cached Qwen4 conditioning and a compatible local VAE. The exact encoder and VAE filenames in the graphs were unavailable during QA. The native encoder in the examples can give different images.

## Refinement and migration

Use **Basic → auto** with a MOSS Image flow model, Euler, Euler ancestral or DPM++ 2M, ordinary positive and negative conditioning, CFG above 1 and a partial decreasing schedule ending at zero. Start with eight steps, 0.30 denoise and CFG 5. Steps 1–4 use both predictions. Steps 5–8 use positive only. The sampler still performs eight updates. This changes the image and weakens late negative constraints. Review small text, faces, patterns and exclusions. Use native sampling when a constraint is critical.

The same rule applies independently to each supported sampler call, including encoded img2img, a second latent pass and sequential tiles. The node sees the schedule and latent, not the name of the caller. There is no cross-tile cache. No source correction is applied.

| Workflow | Behavior |
|---|---|
| auto | Default on Basic. Full-noise empty input uses the generation profile. A partial MOSS Image schedule uses guidance cutoff. At exactly sigma 1 stock MOSS gives finite latent samples zero weight, so structured latents also qualify. Other ambiguous full-noise inputs pass through. |
| legacy | Default on Advanced. Keeps the earlier profile logic, including its fallback to full-resolution caching when progressive sampling is unavailable. Select this on Basic to recover previous routing. |
| refinement | Explicitly request cutoff on compatible MOSS samples, including an ambiguous full-noise input. Full noise can itself discard the source. |
| native | Return the incoming model unchanged, including any patches already upstream. |

**Generation guidance** is an opt-in experiment under auto, for supported full-noise MOSS Image inputs. Leave it on preset to keep existing generation behavior. Try first_half with Balanced to evaluate both branches for the first half, then positive only. This overrides the guidance cache, keeping the profile's resolution and feature policy. The stop_after_two_thirds option uses the preset's guidance policy up to that point and drops the negative afterward. For 30 steps the cutoffs are 15 and 20 respectively. These options can change composition and lettering, even with the same seed. They do not change guided_percent for refinement.

**Advanced** appends workflow, guided_percent and generation_guidance after preset_json. Existing widget indices and generation presets are preserved. Choose auto or refinement to use the percentage. It rounds up to a whole number of guided updates. At 0 the sampler uses only the positive prediction, at 100 refinement stays native. At CFG 1, with no negative conditioning, or on one-step refinement, leave sampling alone. In refinement the guided percentage takes precedence over generation cache, resolution and protection widgets. JSON keys override widgets.

Automatic refinement is limited to the tested MOSS family. Use legacy only if you understand the earlier experimental adapters. Masks passed to the sampler, regional conditioning, references, controls, custom guidance and conflicting wrappers can trigger fallback. Plain USDU can composite tiles outside the sampler. Inpaint workflows may pass an actual sampler mask and are outside this support. Set fallback to error for strict compatibility checks. Statistics count branch requests and skipped blocks, not physical GPU launches when branches batch together.

The combined graph needs [Ultimate SD Upscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale) and an upscaler already installed. Select local diffusion, text encoder, VAE and upscale filenames. The sample starts at 512 square and shares one MODEL across generation and a 2× redraw. No checkpoints are bundled. For manual installs keep just one DeusSPEED copy in custom_nodes and restart ComfyUI after switching versions.


**What gets faster?** Ultimate SD Upscale is a [separate extension](https://github.com/ssitu/ComfyUI_UltimateSDUpscale). DeusSPEED accelerates compatible diffusion passes through its MODEL port. The neural upscaler, VAE and stitching retain their original work. In 16 paired 512² redraws the full node averaged **1.40 s → 1.24 s** at eight steps. A four-tile 1024² example ran slightly slower. See the [refinement results](docs/BENCHMARKS.md#refinement) for the 2K and 4K checks.

![Matched crops from diffusion upscaling with different evaluation budgets](docs/refinement.jpg)

## Resolution controls

**transition_basis** defaults to **auto**. On stock MOSS Auto generation it checks the actual noise schedule before sampling. Steep decay or little opportunity to save spatial work keeps the original sampler at full resolution with your selected caches. Other eligible runs use the existing step fractions. Check the console for the decision. The scheduler itself never changes.

Advanced **steps** forces fixed step fractions where progression is eligible. On Karras this can produce heavy blur and grid patterns. Basic accepts the earlier development value **steps** as an alias for Auto. On either node **sigma** explicitly matches Simple transition noise levels. Stages can collapse on short schedules. Neither manual override is a quality guarantee. Legacy routing and partial redraws have no automatic steep-schedule guard.

**source_progression** is an experimental Advanced setting, off by default. It restores source frequencies as the grid expands during partial denoise. Use Auto or Refinement with progressive and correction enabled, a matching unmasked MOSS latent, at least four steps, starting sigma in [0.05, 1), and Euler, Euler ancestral or DPM++ 2M. Feature caching stays off for refinement. Prefer the standard full-resolution pass for portraits, lettering and tiled work. This option can change detail. Setting guided_percent to 100 only restores guidance while this option is active.

**Structured noise** · A fractal input at LATENT does not alter the initial mixture at exactly sigma 1 under stock MOSS flow. A later blend can still use it. DeusSPEED does not reinterpret LATENT as sampler noise.

## Choose a profile

| Profile | Side lengths | Guidance refresh | Middle-block reuse | Fresh final steps |
| --- | --- | --- | --- | --- |
| Quality | 50%, 75%, 100% | Every 2 | Off | 6 |
| **Balanced** | 50%, 75%, 100% | Every 2 | Up to 1 step | 3 |
| Fast | 37.5%, 56.25%, 75%, 100% | Every 3 | Up to 1 step | 1 |
| Extreme | 37.5%, 56.25%, 75%, 100% | Every 4 | Up to 2 steps | 1 |

These are starting points. Use Quality for sensitive details and Extreme for initial exploration. For a clean comparison, use the original sampler with the node disabled. No profile changes the requested number of sampler updates. Cached updates use approximate predictions.

### Which setting should I try?

- **Final detail** · Use native for the original trajectory. Quality with standard guidance is my first accelerated choice for faces and fine structures.
- **Everyday** · Balanced standard preserves existing behavior. Try Balanced with `stop_after_two_thirds` for a faster compromise. `first_half` is faster again, with more risk of changing pose, contrast and layout.
- **Iteration** · Fast with the later cutoff. In these tests the later cutoff was faster than halfway for both Fast and Extreme.
- **Maximum speed** · Extreme with the later cutoff. Inspect faces, repeating geometry and texture before keeping a result.

The courier prompt specifies one person. Even native produced several views, and accelerated versions sometimes attached a map to a figure facing away. All the still lifes missed the requested count of three apples. Treat lettering and counts as checks to make on your own images.


## Compatibility

| Model | Status | Feature reuse |
| --- | --- | --- |
| Native MOSS-Image SFT | Euler Simple is the release baseline. [Experimental solver and scheduler pairs](docs/QUALITY.md) | Joint image and text stack |
| FLUX.1 and FLUX.2 | Experimental | Single-stream blocks |
| Qwen-Image | Experimental | Joint image and text updates |
| Wan 2.1 text-to-video | Experimental | Video stack, spatial expansion only |
| Other architectures | Advanced legacy, best effort | Guidance reuse only with ordinary positive and negative branches |

Use a recent ComfyUI build with sampler wrappers. The tested revision is [3345662](https://github.com/Comfy-Org/ComfyUI/commit/3345662d7ab15b79fad722a618152b8d3d4dc7a7). Older model implementations may lack the necessary block hooks. Only MOSS has been exercised with actual weights. Experimental paths can fail or change output quality.

- **Progression** supports MOSS Auto with Euler, Euler ancestral or DPM++ 2M. Use full denoise with a decreasing flow schedule from 1 to 0. Advanced defaults to Legacy for existing graphs. Select Auto to enable the new solvers.
- **Full-resolution caching** also supports stock MOSS Auto with LMS, iPNDM, iPNDM-V and DPM++ 2M SDE (including Heun and GPU variants). These keep native integration. For LMS or iPNDM-V try 30 steps. Both showed heavy artifacts at 12 steps even without acceleration in our Normal test. Other solvers such as regular Heun can call the model twice per step and bypass acceleration.
- **Schedulers** supply the actual sigmas. Starting below the model maximum can route to refinement even at denoise 1.0.
- **Guidance reuse** needs a negative branch. At CFG 1, ordinary ComfyUI skips it already. Distilled and very short schedules may gain little or nothing.
- **Complex workflows** with masks, controls, references, scheduled or regional conditioning, other sampler wrappers or conflicting guidance hooks can bypass acceleration. Avoid stacking with other caches. Unknown custom hooks are not guaranteed to be detected.
- **Memory** can increase from cached activations and the initial noise spectrum. Turn off feature reuse first if memory is tight. Full-size final steps still need to fit.
- **Fallback** defaults to warning and disabling unsupported paths. Strict mode raises instead. Runtime errors are surfaced, and failed generations are never silently rerun.

LoRA combinations remain unverified. Keep model LoRAs upstream. Auto bypasses unknown architectures. Only explicit two-branch CFG can benefit from negative skipping. Embedded guidance is not a substitute for a negative prediction.

## Troubleshooting

- **Missing loader values** · Choose installed files in every loader. The example filenames are examples only. The combined graph also requires an installed upscale model.
- **No speedup** · Check console counters, CFG, sampler, steps and mode. USDU can mute the normal log. An identical queued workflow may return cached images immediately.
- **Different text or anatomy** · Restore preset guidance, then try Quality. For a critical redraw use 100% guided in Advanced auto or bypass the node entirely.
- **Controls appear ignored** · Clear preset_json and check that Advanced is set to auto. Keep one installed copy. Native returns the incoming model, including any patches already upstream.
- **Bug reports** · Include the Comfy revision, backend, sampler settings and a minimal shareable graph. Remove private prompts, absolute paths and keys first.

## Advanced controls

| Control | Effect |
| --- | --- |
| architecture | Auto reads the model configuration. Generic keeps only guidance reuse. Force a family only when the latent layout and block interface match. |
| progressive | Enables spatial spectral expansion. Turn off to isolate caching. |
| scales / transitions | Comma-separated side fractions and transition fractions of total steps. For example, `0.5,0.75,1` with `0.3,0.6` means 9, 9 and 12 steps on a 30-step trajectory. Both lists must increase. |
| min_side | Lower bound in latent cells, capped by target dimensions. Rounding can collapse adjacent stages. |
| correction | Adjust the latent and incoming flow time at each expansion. Leave on unless comparing the math. |
| cfg_cache / cfg_interval | Reuse the last guidance difference between fresh evaluations. Increase the interval for more reuse. |
| features / leading / trailing | Cache the middle stack residual. Leading and trailing counts protect blocks at the two ends of the selected stack. |
| reuse | Maximum consecutive cached feature steps. Each branch and batch layout has a separate cache. |
| fresh_start / fresh_end | Protect the first steps of **each grid** and the last steps of the entire trajectory. Increasing either is a good first response to poor lettering or fine detail. |
| fallback / statistics | Choose warn or error for compatibility checks. Print work counters at completion. |
| preset_json | Paste a [preset](presets/) or a partial JSON object. Provided keys override widgets until cleared. Connect the STRING output to a text viewer to copy the resolved settings. |

Try `{"features":false,"cfg_cache":false}` for progression alone, or `{"progressive":false,"features":false}` for guidance alone. The node never reads an arbitrary file from a workflow.

## Under the hood

The sampler starts with the low frequencies of the supplied noise. A spatial orthonormal DCT preserves the current low bands and fills new bands from the original spectrum at the current noise level. For a linear grid ratio r and flow time t, the expansion multiplies both state and incoming time by r / (1 + (r − 1)t). The next target stays on the original schedule. DPM++ 2M runs natively within each grid and restarts prediction history at expansion. Euler ancestral uses the native flow update and projects each seeded noise draw onto the active grid. Packed MOSS and FLUX.2 latents are unpacked before the transform. Each grid change clears the caches.

Guidance reuse stores the difference of denoised predictions divided by sigma. Feature reuse saves the change across a contiguous group of transformer blocks. On a hit, those blocks are skipped and the saved change is added to the new input. Each sampling invocation owns its caches. No weights are modified or saved.

This implementation uses fixed schedules and dense attention. It does not implement sparse attention, adaptive cache thresholds or a fitted spectrum. The research behind the design includes [SPEED](https://github.com/howardhx/speed), [Coarse-to-Sparse Diffusion](https://weiweiwu007.github.io/c2s/), [First Block Cache](https://huggingface.co/docs/diffusers/api/cache) and [work on guidance errors in rendered text](https://arxiv.org/abs/2611.25382). See also [ComfyUI-SPEED](https://github.com/ruwwww/ComfyUI-SPEED) for a dedicated spectral sampler.

## Contributing a preset

Share the JSON, model family, sampler, scheduler, steps, CFG, dimensions and a matched baseline. Check your images and workflow metadata before posting. Please identify experimental configurations clearly.

Run `python -m unittest discover -s tests` from this folder for the CPU checks.

## License

DeusSPEED's original code is available under the [MIT License](LICENSE). Keep the copyright and license notice with copies or substantial portions of the code.

[ComfyUI](https://github.com/Comfy-Org/ComfyUI/blob/master/LICENSE) is distributed separately under GPL-3.0. Dependencies and model weights retain their own licenses.
