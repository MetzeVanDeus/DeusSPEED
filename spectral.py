"""Spatial DCT expansion for rectified-flow trajectories."""

import math

import torch
from tqdm.auto import trange

from .settings import schedule


def should_keep_full(shape, steps, settings, alignment, sigmas, reference):
    """Conservative MOSS guard. Compare schedule timing, not scheduler names."""
    if steps < 2 or reference is None or reference.numel() < 2:
        return True
    matched = layout(
        shape,
        steps,
        dict(settings, transition_basis="sigma"),
        alignment,
        sigmas,
        reference,
    )
    nominal = layout(shape, steps, settings, alignment)
    # If the corresponding noise level arrives in less than half the
    # intended interval, fixed steps would keep a coarse grid far too long.
    for i in range(1, steps):
        if nominal[i] != nominal[i - 1] and math.prod(
            matched[(i - 1) // 2]
        ) >= math.prod(nominal[i]):
            return True
    # Estimate spatial work only, without claiming a wall-clock speedup.
    area = math.prod(shape[-2:])
    return sum(area - math.prod(g) for g in matched) < 0.10 * steps * area


def layout(shape, steps, settings, alignment, sigmas=None, reference=None):
    scales, transitions = schedule(settings)
    starts = [0] + [min(steps - 1, round(x * steps)) for x in transitions]
    if (
        steps > 1
        and settings.get("transition_basis") == "sigma"
        and reference is not None
        and sigmas is not None
    ):
        # Match the noise levels at the corresponding Simple schedule steps.
        # Read the schedule once, never synchronize inside the sampling loop.
        actual = sigmas[:-1].detach().cpu().tolist()
        table = reference.detach().cpu().tolist()
        count = sum(v <= actual[0] for v in table)
        if count:
            for j in range(1, len(starts)):
                target = table[count - 1 - int(starts[j] * count / steps)]
                starts[j] = min(range(1, steps), key=lambda i: abs(actual[i] - target))
    result = []
    for i in range(steps):
        scale = scales[max(j for j, start in enumerate(starts) if i >= start)]
        result.append(
            tuple(
                min(
                    n,
                    alignment
                    * max(
                        math.ceil(settings["min_side"] / alignment),
                        round(n * scale / alignment),
                    ),
                )
                for n in shape[-2:]
            )
        )
    return result


def unpack(x):
    # Channel order is [channel, dy, dx], unlike pixel_shuffle with other pack orders.
    b, c, *rest, h, w = x.shape
    z = x.reshape(b, c // 4, 2, 2, -1, h, w).permute(0, 1, 4, 5, 2, 6, 3)
    return z.reshape(b, c // 4, *rest, 2 * h, 2 * w)


def pack(x):
    b, c, *rest, h, w = x.shape
    z = x.reshape(b, c, -1, h // 2, 2, w // 2, 2).permute(0, 1, 4, 6, 2, 3, 5)
    return z.reshape(b, c * 4, *rest, h // 2, w // 2)


class Spectrum:
    def __init__(self, noise, packed):
        self.packed = packed
        self.bases = {}
        self.initial = self.forward(noise)

    def basis(self, n):
        if n not in self.bases:
            v = torch.arange(n, device=self.device, dtype=torch.float32)
            m = torch.cos((math.pi / n) * v[:, None] * (v[None, :] + 0.5)) * math.sqrt(
                2 / n
            )
            m[0] *= math.sqrt(0.5)
            self.bases[n] = m
        return self.bases[n]

    def forward(self, x):
        self.device = x.device
        z = (unpack(x) if self.packed else x).float()
        return self.basis(z.size(-2)) @ z @ self.basis(z.size(-1)).T

    def expand(self, x, hw, sigma, source=None, scale=1):
        h, w = (v * (2 if self.packed else 1) for v in hw)
        bands = self.initial[..., :h, :w] * sigma
        if source is not None:
            # Orthonormal DCT signal magnitude scales with sqrt(pixel count).
            # Apply the pre-transition scale before the common gain correction.
            bands = bands + source[..., :h, :w] * ((1 - sigma) * scale)
        if x is not None:
            low = self.forward(x)
            bands[..., : low.size(-2), : low.size(-1)] = low
        y = self.basis(h).T @ bands @ self.basis(w)
        return pack(y) if self.packed else y


def euler(grids, packed, correction, ancestral=None, multistep=None, source=None):
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        full_area = math.prod(x.shape[-2:])
        if source is None:
            spectrum = Spectrum(x, packed)
            signal = None
        else:
            # Comfy already mixed the input, including any model noise scaling.
            spectrum = Spectrum(
                (x.float() - (1 - sigmas[0]) * source.float()) / sigmas[0], packed
            )
            signal = spectrum.forward(source)
        ones = x.new_ones([x.size(0)])
        dtype = x.dtype
        if ancestral is not None:
            # Draw once per nonterminal step from a single seeded stream.
            # Project the full-size draw onto the active orthonormal DCT grid.
            draw = ancestral.default_noise_sampler(
                x, seed=(extra_args or {}).get("seed")
            )
            full = tuple(x.shape[-2:])

            def noise(a, b):
                z = draw(a, b)
                if grids[i] == full:
                    return z
                # Reuse this invocation's DCT bases without retaining the draw.
                h, w = (v * (2 if packed else 1) for v in grids[i])
                coeff = spectrum.forward(z)[..., :h, :w]
                y = spectrum.basis(h).T @ coeff @ spectrum.basis(w)
                return (pack(y) if packed else y).to(dtype)

            def report(event):
                callback(dict(event, i=i, sigma=sigmas[i], sigma_hat=t))

        end = 0
        for i in trange(len(grids), disable=disable):
            if i < end:
                continue
            t = sigmas[i]
            if i == 0:
                scale = math.sqrt(math.prod(grids[i]) / full_area)
                x = spectrum.expand(
                    None, grids[i], t if signal is not None else 1, signal, scale
                ).to(dtype)
            elif grids[i] != grids[i - 1]:
                ratio = math.sqrt(math.prod(grids[i]) / math.prod(grids[i - 1]))
                gain = ratio / (1 + (ratio - 1) * t) if correction else 1
                scale = math.sqrt(math.prod(grids[i - 1]) / full_area)
                x = (spectrum.expand(x, grids[i], t, signal, scale) * gain).to(dtype)
                t = t * gain
            if multistep is not None:
                # Native 2M owns its prediction history for this entire grid.
                end = i + 1
                while end < len(grids) and grids[end] == grids[i]:
                    end += 1
                stage = sigmas[i : end + 1].clone()
                stage[0] = t

                def forward(event, offset=i):
                    index = offset + event["i"]
                    callback(dict(event, i=index, sigma=sigmas[index]))

                x = multistep(
                    model,
                    x,
                    stage,
                    extra_args=extra_args,
                    callback=forward if callback else None,
                    disable=True,
                )
                continue
            if ancestral is not None:
                # Keep ComfyUI's native rectified-flow renoising and noise_scale.
                x = ancestral.sample_euler_ancestral_RF(
                    model,
                    x,
                    torch.stack((t, sigmas[i + 1])),
                    extra_args=extra_args,
                    callback=report if callback else None,
                    disable=True,
                    noise_sampler=noise,
                )
                continue
            clean = model(x, t * ones, **(extra_args or {}))
            if callback:
                callback(
                    {
                        "x": x,
                        "i": i,
                        "sigma": sigmas[i],
                        "sigma_hat": t,
                        "denoised": clean,
                    }
                )
            x = x + (x - clean) / t * (sigmas[i + 1] - t)
        return x

    return sample
