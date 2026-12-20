# Which combinations look good?

Use Euler with Simple for the established MOSS reference. For the new DPM++ 2M path try Normal. Avoid Karras with this checkpoint and conditioning, including in native ComfyUI. The node never silently switches your scheduler.

## How we decide

- **Execution checked** means the graph completed with the intended route and counters. A successful queue can still produce an unusable picture.
- **Visually screened** means a reviewer compared specific matched outputs. Scope is limited to the listed cases.
- **Quality validated** for a new recommendation requires multiple scenes and seeds, at least one non-square case, and inspection at full size against native. Include faces, hands, lettering, counts, textures and hard edges. Reject systematic blur, grids or new severe failures. Record native failures too. Compare the actual latency with full-resolution caching before recommending progression.
- Unlisted combinations remain experimental. A result for one scheduler, checkpoint or step count does not transfer to another. No new solver pair has cleared the full quality gate in this development build.

## Why Auto kept the full grid

At 30 steps, Balanced normally starts its three stages at steps 1, 10 and 19. On the tested Karras trajectory, matching the noise levels of Simple moved these to 1, 2 and 3. The old grid kept discarding spatial detail into the low-noise part of the trajectory. Forcing noise matching avoided much of the damage but yielded almost no time advantage over removing progression in the initial fox checks.

On eligible stock MOSS Auto generation, the node compares each planned expansion with the schedule supplied by the sampler. If the corresponding grid is already reached before half the planned elapsed steps, or the matched grids save less than 10% of total spatial positions, it keeps the native full-resolution integrator. It does the same without a usable model reference table. The thresholds are heuristics. The check predicts neither visual quality nor wall time. Preset caches and the selected guidance policy remain active. Other eligible schedules keep fixed step timing. The check runs once per invocation.

## Matched review

MOSS SFT INT8 ConvRot, ComfyUI 0.49.0, AIMDO 0.6.2, local cached Qwen conditioning, empty negative and a compatible VAE. 1024 square, CFG 5, 30 steps, denoise 1. Native used the disabled node. Advanced forced the original Balanced progression. Basic Auto used the same profile. Each scene used a different seed from 41804 through 41811, held fixed across variants. One job per cell after warmup, rotating order. Queue submission through decoded preview availability, 100 ms polling. These exploratory times include host overhead and may vary with desktop load. They exclude online encoding and preview download.

| DPM++ 2M Karras | Mean seconds | Grids in latent units | Positive / negative | Block skips |
|---|---:|---|---|---:|
| Native | 17.83 | 64 | 30 / 30 expected | 0 |
| Forced steps | 8.32 | 32, 48, 64 | 30 / 18 | 456 |
| Auto | 10.80 | 64 | 30 / 17 | 494 |

Auto was 1.65 times as fast as native by the ratio of mean times. Spending 2.48 more seconds than forced progression removed conspicuous grid artifacts, but left the underlying scheduler failures intact. In a separate same-seed control, Basic Auto and Advanced with progression disabled produced identical decoded pixels.

| Scene | Visual inspection of DPM++ 2M Karras |
|---|---|
| Watercolor | Forced steps blurred the fox and introduced a regular grid. Auto retained native brushwork, including the indistinct face. |
| Portrait | Native and Auto both distorted facial features. Fixed steps added a mesh over the eyes. |
| Courier | All three drew a group instead of one courier. |
| Atrium | Auto retained the native dark spiral and skylight. Fixed steps smeared the railing and stairs. |
| Viaduct | Forest detail returned with Auto. The tiny train was easier to see in the flawed forced image. |
| Clock | Auto preserved fine metallic detail. Forced progression replaced it with a grid. |
| LUNA poster | Forced steps made the word more legible despite texture artifacts. Native and Auto both lost the outer letters. |
| Still life | Auto retained brush texture. Native and Auto both missed the requested count of three apples. |

The comparison measures the cost of a routing decision, not a universal improvement in prompt adherence.

## Scheduler controls

For the portrait, lettering, atrium and courier we changed only the DPM++ 2M scheduler to Normal for native and Auto. These four selected hard cases averaged 18.20 s native and 8.91 s Auto (2.04x). Normal restored a coherent face, readable LUNA lettering and a distinct spiral staircase in both paths. It still drew three couriers. Auto changed their poses and the way they held the map. Normal is the better starting point here. These are selected comparisons, not an independent validation cohort.

| Solver and schedule | Evidence | Decision |
|---|---|---|
| Euler Simple | Prior release benchmark and new fox execution with progression | Established baseline for this model |
| DPM++ 2M Normal | Four matched comparisons plus fox checks | Visually screened, promising |
| DPM++ 2M Karras | Eight matched triples | Avoid, including native |
| Euler ancestral Normal | Fox comparison only | Experimental |
| DPM++ 2M Simple | Wide execution check | Experimental |
| LMS and iPNDM-V Normal | Artifacts on 12 steps including native | Avoid short runs |
| Additional full-resolution adapters | See [execution notes](DEVELOPMENT.md) | Experimental |
| Exponential | Schedule routing unit test | No visual claim |
| Euler ancestral Karras | One clock pair, similar metallic texture with full-resolution caching | Experimental |
| Euler Karras | One atrium pair, dark and ghosted even in native | Avoid on this fixture |

Mean per-image RGB PSNR to native was 16.48 dB with forced steps and 30.90 dB with Auto on the eight DPM++ 2M Karras comparisons. Auto was closer on all eight. This measures reproduction of native pixels, including mistakes. It cannot establish artistic preference or semantic correctness.
