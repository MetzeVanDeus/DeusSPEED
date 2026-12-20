# DeusSPEED 0.2.0 · benchmark notes

[Quick start](../README.md) · [Timing rows](timings.csv) · [Stage counters](stages.csv)

## Generation

| Profile | Standard | 67% | 50% |
|---|---:|---:|---:|
| Native | 1.00× | — | — |
| Quality | 1.77× | 2.31× | 2.44× |
| Balanced | 2.43× | 3.21× | 3.65× |
| Fast | 3.97× | 5.28× | 5.03× |
| Extreme | 5.72× | 7.26× | 6.79× |

The unit of comparison is one scene with one seed. Each row below contains 24 timed runs. Sampling in seconds includes noise creation, Comfy sampling and synchronization. Total adds VAE decode. All timings exclude image export, conditioning setup and loading. The primary gain divides the native mean by the method mean. Paired is the arithmetic mean of the 24 individual ratios. The interval is a 95% percentile bootstrap of the ratio of means, resampling eight paired scenes 10,000 times after averaging within each scene. Repeats are timing observations, not new prompts. SD is the sample standard deviation across 24 runs.

|Profile|Mean|Median|SD|Total|Gain [95%]|Paired|Seconds saved|Time saved|vs standard|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Native|16.392|16.292|0.213|16.548|1.00× [1.00, 1.00]|1.00×|0.00|0.0%|—|
|Quality|9.271|9.219|0.159|9.429|1.77× [1.76, 1.78]|1.77×|7.12|43.4%|—|
|Quality 67%|7.085|7.062|0.071|7.242|2.31× [2.30, 2.33]|2.31×|9.31|56.8%|1.309×|
|Quality 50%|6.732|6.714|0.052|6.888|2.44× [2.43, 2.44]|2.43×|9.66|58.9%|1.377×|
|Balanced|6.750|6.726|0.069|6.908|2.43× [2.42, 2.44]|2.43×|9.64|58.8%|—|
|Balanced 67%|5.110|5.099|0.032|5.266|3.21× [3.20, 3.22]|3.21×|11.28|68.8%|1.321×|
|Balanced 50%|4.491|4.474|0.044|4.647|3.65× [3.64, 3.66]|3.65×|11.90|72.6%|1.503×|
|Fast|4.126|4.088|0.105|4.282|3.97× [3.94, 4.01]|3.97×|12.27|74.8%|—|
|Fast 67%|3.106|3.089|0.038|3.262|5.28× [5.23, 5.32]|5.28×|13.29|81.1%|1.328×|
|Fast 50%|3.256|3.248|0.039|3.412|5.03× [5.01, 5.07]|5.04×|13.14|80.1%|1.267×|
|Extreme|2.865|2.843|0.075|3.020|5.72× [5.66, 5.77]|5.72×|13.53|82.5%|—|
|Extreme 67%|2.259|2.254|0.021|2.415|7.26× [7.21, 7.30]|7.26×|14.13|86.2%|1.268×|
|Extreme 50%|2.414|2.383|0.092|2.570|6.79× [6.68, 6.88]|6.80×|13.98|85.3%|1.187×|

## Where the work went

All configurations made 30 positive calls. In a separate diagnostic run we counted physical forwards and actual transformer block entries with hooks. This setup ran the two branches separately. The timed runs checked the effective policy and counters against that trace. Cache hits skip blocks **within** an executed branch. Dropping a negative removes that branch entirely, including blocks it might otherwise have skipped. The last column compares executed token-block visits against the same preset with cutoff off. A visit is one image or conditioning token through one executed block. This proxy does not model quadratic attention, memory bandwidth, controller overhead or fused kernels.

|Profile|Peak allocated / reserved MiB|Negative calls / omitted|Blocks executed / bypassed on live calls|Million token-block visits|Extra calls removed by grid|Net blocks removed|Work saved|
|---|---:|---:|---:|---:|---|---:|---:|
|Native|5885 / 6034|30 / 0|2520 / 0|10.43|+0|+0|0.0%|
|Quality|5885 / 6034|22 / 8|2184 / 0|5.98|+0 / +0 / +0|+0|0.0%|
|Quality 67%|5885 / 6034|14 / 16|1848 / 0|4.60|+0 / +0 / +8|+336|23.1%|
|Quality 50%|5885 / 6034|15 / 15|1890 / 0|4.38|-3 / +0 / +10|+294|26.7%|
|Balanced|5885 / 6034|18 / 12|1560 / 456|4.34|+0 / +0 / +0|+0|0.0%|
|Balanced 67%|5885 / 6034|12 / 18|1308 / 456|3.30|+0 / +0 / +6|+252|23.9%|
|Balanced 50%|5885 / 6034|15 / 15|1206 / 684|2.89|-4 / -1 / +8|+354|33.3%|
|Fast|5885 / 6034|15 / 15|1244 / 646|2.43|+0 / +0 / +0 / +0|+0|0.0%|
|Fast 67%|5885 / 6034|9 / 21|1068 / 570|1.79|+0 / +0 / +2 / +4|+176|26.4%|
|Fast 50%|5885 / 6034|15 / 15|1206 / 684|1.80|-7 / +0 / +3 / +4|+38|26.0%|
|Extreme|5885 / 6034|10 / 20|806 / 874|1.68|+0 / +0 / +0 / +0|+0|0.0%|
|Extreme 67%|5885 / 6034|6 / 24|714 / 798|1.31|+0 / +0 / +1 / +3|+92|22.1%|
|Extreme 50%|5885 / 6034|15 / 15|826 / 1064|1.31|-9 / -1 / +2 / +3|-20|22.3%|

In the CSV files, scene and rep are zero-based, sec and total are seconds, alloc and reserve are MiB, pos and neg in timings are token lengths, flag is the contention indicator. In stages, pos and neg count branch evaluations, tokens count image plus text visits and work counts token-block visits. The profiles ending in 67 or 50 use the indicated cutoff.

Read signed call differences from smallest to largest grid. Positive means a saving. Quality and Balanced use 32², 48² and 64² latent grids for 9, 9 and 12 steps. Fast and Extreme use 24², 36², 48² and 64² for 12, 7, 5 and 6 steps. Native stays at 64². [Stage counters](stages.csv) use the fox conditioning length. The table above uses each prompt's token count and averages across scenes. Peaks use Torch's allocator over sampling and decode. The whole GPU also holds driver, desktop and other allocations.

At the later cutoff Balanced loses six negative calls, all at 64². That removes 252 block invocations while the number of feature bypasses stays fixed. The late calls are unusually expensive. A 64² grid contains four times the image tokens of a 32² grid. Dropping guidance also avoids delta handling on those steps. We did not separately time that arithmetic.

At halfway the early cache is off. An extra early negative can replace a later, more expensive negative. Extreme can even run **more** physical calls and still do less token-weighted work. Every transition clears shape-dependent state. No transition forces guidance back on after cutoff. Fresh final steps protect computations still being made. They cannot restore a missing branch.

## Visual inspection

![Native and four presets](profiles.jpg)

![Guidance changes](cutoff.jpg)

![Clock, architecture and forest at one image pixel per source pixel in the original file](details.jpg)

The images show the first measured repetition. Labels use average times over all scenes. The assistant inspected the 104 scene and policy combinations. Matching crops use the same coordinates without alignment or sharpening. Resized overviews and JPEG compression can hide small differences.

- **Fox and portrait** · Two lemons and left/right placement mostly survive. The fox grows larger. The portrait turns toward the camera. Extreme standard adds conspicuous grain to the face and coarse contrast to the scarf. These are different issues from changing the pose.
- **Courier and still life** · A major failure across methods. The courier appears in multiple poses, with hands or map hard to reconcile in some rear views. The bowl typically has four apples. Negative quality conditioning did not solve counting or anatomy.
- **Stairs and mountain railway** · Faster profiles soften or repeat railings and simplify the stone piers and foliage. The window, bench and basic train/waterfall arrangement remain recognizable. Extreme increases contrast in the forest.
- **Clock and poster** · The gold clock has striking reflections. At higher speed the gears resemble granular decoration, and side view is unreliable even at native. LUNA remained readable in the inspected thumbnails, while moon texture, carriage windows and bridge edges changed. This is one short word. The negative prompt targets common defects and watermarks. No controlled exclusion test was performed in this cohort.

The recommendations favor Balanced for general use and the later cutoff as an optional compromise. Visual judgments are qualitative. The cutoff changes early cache behavior in the halfway case, so this experiment compares user-facing policies rather than isolating duration alone.



Mean PSNR in dB to the same-seed native image across eight first-pass scenes, computed in 8-bit RGB. This penalizes composition changes even if the new image is equally good. No human preference study was performed.

Quality 15.42 · Quality 67% 15.50 · Quality 50% 15.48 · Balanced 15.59 · Balanced 67% 15.63 · Balanced 50% 15.59 · Fast 14.17 · Fast 67% 14.36 · Fast 50% 14.69 · Extreme 13.52 · Extreme 67% 13.71 · Extreme 50% 14.76

## Refinement

Ultimate SD Upscale invoked the patched MODEL on each diffusion pass. These prior validation results used the same cutoff algorithm. The release runtime preserves the validated refinement path. Starting from 256² inputs with mixed clean, noisy and JPEG degradations, 16 distinct sources each received one run per setting at 512², Euler Simple, denoise 0.30 and CFG 5. Empty positive and fixed quality negative. All times are complete warm USDU node seconds including neural enlargement, tile processing, VAE and stitching. No neural upscaler speedup is claimed.

|Steps + guided|Mean s|vs native eight|PSNR to native eight|High-pass change cosine|
|---|---:|---:|---:|---:|
|Native 8+8|1.398|1.00×|reference|1|
|Auto 8+4|1.243|1.12×|38.27|.986|
|Native 6+6|1.099|1.27×|34.60|.969|
|Advanced 6+2|.896|1.56×|34.62|.971|
|Native 4+4|.792|1.76×|33.96|.964|
|Auto 4+2|.705|1.98×|34.82|.973|

At fixed eight steps the improvement was **1.12×** [1.09, 1.16]. Fourteen pairs had full counter coverage and passed the load screen, giving 1.11×. The remaining pairs are included in the main estimate. Auto eight beat native six on similarity to eight on all 16 sources but cost more. The 1.56× and 1.98× figures combine **fewer user-selected steps** with cutoff. Use 33% in Advanced for two guided steps out of six. At four steps the incremental Auto gain over native four was 1.12×. Four of 16 Auto four cases fell below 34 dB. Detail cosine compares high-frequency changes from the neural-only upscale, using a 5×5 box high-pass. Neither metric measures preference or faithful recovery of unknown detail.

![USDU detail crops](refinement.jpg)

One separate poster source, **one run per cell**. Linear tiling with 32 pixels of padding. These are scale checks, sensitive to background load.

|Output|Tile|Steps|Native s|Auto s|Ratio|
|---|---:|---:|---:|---:|---:|
|1024²|512|8|5.96|6.09|0.98×|
|2048²|1024|8|20.99|16.50|1.27×|
|4096²|1024|4|51.61|42.45|1.22×|

A separate instrumented 1024² half-tile seam pass was essentially tied (6.41 vs 6.39 s) with a CPU load flag. Strong prompt-driven transformations at 0.50 denoise drifted considerably in two probes. Keep full guidance for exact exclusions.

## Reproduction

- Windows 11, RTX 4070 SUPER 12 GB, driver 610.88, PyTorch 2.14.1+cu130, Comfy Kitchen 0.2.44 CUDA active. [ComfyUI 3345662](https://github.com/Comfy-Org/ComfyUI/commit/3345662d7ab15b79fad722a618152b8d3d4dc7a7), Ultimate SD Upscale a5547db. MOSS SFT INT8 ConvRot checkpoint SHA-256 `b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f`. Compatible Flux 2 VAE SHA-256 `c3bdf94dc67ec69b30ea9fe1fa8340085679cae64d019f7c7e4a9921f1a7f17a`.
- Generation used direct Comfy Python sampling, batch one, 1024², 30 steps, Euler Simple, full denoise, CFG 5. CPU Torch generator with the listed seed, standard normal noise and a zero 1 × 128 × 64 × 64 latent. Unpatched model for native. Basic auto for every profile. Standard uses preset, 67% uses stop_after_two_thirds, 50% uses first_half.
- Eight fixed positive embeddings came from a local Qwen4 projection. Cached negative for all eight was “low quality, blurry, jpeg artifacts, watermark, signature”. The embedding files and projection are not distributed. Use the same local encoder across all comparisons. Results with a stock encoder can differ. The example workflows use conventional loaders. Frontend QA used the cached fox prompt and empty negative, plus the local VAE in place of the named file.
- Host setup took about 0.55 s for the loader routine and 0.69 s for projection of precomputed token states. These exclude initial language model inference and lazy GPU loads during warm-up. A separate diagnostic run per policy preceded the timed repetitions. The disabled node matched native and the four default profiles matched 0.1.1 exactly on the diagnostic latent.
- Sample scene order then policy order without replacement using Python random.Random(20201220), three rounds. Initial policy order is the order of the detailed table. CUDA synchronization before sampling, after sampling and after decode. No concurrent image scoring. No explicit per-run offload or compilation. The generation harness used a single process with resident weights. No transfer trace was recorded, so automatic movement inside Comfy may contribute to timings.


- Windows engine readings sampled roughly once a second. Flag any trial with summed other-process GPU engine maxima ≥5%, CPU ≥70%, free RAM ≤5500 MiB or missing coverage, allowing half a second at either end. All 312 observations remain in the main estimates, including 3 flagged. After-run snapshots spanned 69–80 °C, 2640–2715 MHz, 3577–3719 MiB of free VRAM and 11632–13995 MiB available RAM. These snapshots can miss brief peaks. There is no guarantee of exclusive GPU use.

|Profile|Unflagged native pairs|Speed ratio on those pairs|
|---|---:|---:|
|Native|23|1.00×|
|Quality|22|1.77×|
|Quality 67%|23|2.31×|
|Quality 50%|23|2.43×|
|Balanced|23|2.43×|
|Balanced 67%|23|3.21×|
|Balanced 50%|23|3.65×|
|Fast|22|3.99×|
|Fast 67%|23|5.28×|
|Fast 50%|23|5.04×|
|Extreme|23|5.72×|
|Extreme 67%|23|7.26×|
|Extreme 50%|23|6.78×|

### Positive prompts by seed

- **41804** · Whimsical watercolor on rough ivory paper. A small orange fox sits on the left of a wooden table and a cobalt blue teapot on the right. Between them are exactly two yellow lemons. Behind them, a round window opens onto a leafy green orchard. Soft morning light, loose brushwork, visible paper texture, illustrated storybook.
- **41805** · Photographic close portrait of an elderly woman with short silver curls and freckles, wearing a dark teal wool scarf, leaning against an olive wall. Soft side light from a window on the left, natural skin texture, shallow depth of field, 85mm film photograph.
- **41806** · Full length fashion illustration of an adult courier in a long crimson embroidered coat and tall black boots, holding a folded map in both hands. Brass buttons, ivory cuffs, leather satchel, cobbled street. Both boots in frame. Painterly realism.
- **41807** · Architectural photograph of a white concrete spiral staircase inside a square brutalist library atrium, three floors of glass railings, a single orange bench below a circular skylight. Low viewpoint, sharp afternoon shadows.
- **41808** · A wide gouache landscape of a mountain railway at sunrise. A short red passenger train crosses a tall arched stone viaduct on the left. On the right a white waterfall drops into a jade gorge. Mist between layers of pine forest, visible dry brush strokes, warm rim light and cool violet shadows.
- **41809** · Studio product photograph of a vintage brass mechanical alarm clock with an open dial exposing tiny interlocking gears, two bells and a silver hammer. Side view on dark slate, crisp reflections, soft cool rim light, macro detail.
- **41810** · Retro travel poster for a lunar railway. Large bold cream letters at the top spell "LUNA". A red passenger train curves across a black viaduct beneath an enormous yellow moon, deep teal sky, flat screen print, limited colors, strong geometric shapes.
- **41811** · A still life oil painting. A tall green glass bottle on the left, exactly three red apples in a shallow white bowl in the center, a silver spoon on the right. A blue striped towel drapes over the front edge of the wooden counter. Warm light from the right.
