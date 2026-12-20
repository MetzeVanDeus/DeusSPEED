"""ComfyUI integration. All mutable state is owned by a single sampling call."""

import copy
import logging
import math
import sys
from contextlib import nullcontext

import torch

from .spectral import euler, layout, should_keep_full

LOG = logging.getLogger("DeusSPEED")
HOOK = "sampler_calc_cond_batch_function"
STACKS = {
    "moss_image": ("layers", "single_block", ("img",)),
    "flux": ("single_blocks", "single_block", ("img",)),
    "flux2": ("single_blocks", "single_block", ("img",)),
    "qwen_image": ("transformer_blocks", "double_block", ("img", "txt")),
    "wan2.1": ("blocks", "double_block", ("img",)),
}


def warn(p, reason):
    if p["fallback"] == "error":
        raise ValueError("DeusSPEED: " + reason)
    LOG.warning("DeusSPEED: %s", reason)


def guided_steps(steps, percent):
    return (steps * percent + 99) // 100


def route(mode, sigmas, maximum, latent):
    if mode != "auto":
        return mode
    # The sampler passes a processed tensor, with no EmptyLatentImage provenance.
    # Partial schedules never need a device-wide scan. Full noise is ambiguous.
    if float(sigmas[0]) < maximum * (1 - 1e-5):
        return "refinement"
    if latent is not None and bool(torch.count_nonzero(latent)):
        return "encoded-full"
    return "generation"


class Run:
    def __init__(self, p, steps):
        self.p, self.steps = p, steps
        self.i = self.local = -1
        self.shape = self.delta = None
        self.cache = {}
        self.cfg_skips = self.block_skips = 0
        self.grids = []
        self.positive = self.negative = 0
        self.signature = None

    def advance(self, shape):
        self.i += 1
        if shape != self.shape:
            self.shape, self.local, self.delta = shape, -1, None
            self.cache.clear()
            self.grids.append(tuple(shape[-2:]))
        self.local += 1
        self.protected = (
            self.local < self.p["fresh_start"]
            or self.i >= self.steps - self.p["fresh_end"]
        )
        self.hit = (
            not self.protected
            and (self.local - self.p["fresh_start"] + 1) % (self.p["reuse"] + 1) != 0
        )

    def calc(self, args):
        from comfy.samplers import calc_cond_batch

        x, sigma = args["input"], args["sigma"]
        self.advance(x.shape)
        conds = args["conds"]
        self.positive += 1
        both = len(conds) == 2 and conds[1] is not None
        signature = (
            x.device,
            x.dtype,
            tuple(
                tuple(
                    c.get("uuid", id(c)) if isinstance(c, dict) else id(c)
                    for c in branch
                )
                if isinstance(branch, (list, tuple))
                else id(branch)
                for branch in conds
            ),
        )
        if self.signature != signature:
            self.delta = None
            self.cache.clear()
            self.hit = False
            self.signature = signature
        limit = self.p.get("limit")
        if limit is not None and (self.i >= limit or not self.p["cfg_cache"]):
            if both and self.i >= limit:
                self.cfg_skips += 1
                pos = calc_cond_batch(
                    args["model"], [conds[0], None], x, sigma, args["model_options"]
                )[0]
                return [pos, pos]
            self.negative += int(both)
            return calc_cond_batch(
                args["model"], conds, x, sigma, args["model_options"]
            )
        use_cfg = self.p["cfg_cache"] and len(conds) == 2 and conds[1] is not None
        skip = (
            use_cfg
            and not self.protected
            and self.delta is not None
            and (self.local - self.p["fresh_start"] + 1) % self.p["cfg_interval"] != 0
        )
        self.negative += int(both and not skip)
        selected = [conds[0], None] if skip else conds
        out = calc_cond_batch(args["model"], selected, x, sigma, args["model_options"])
        if use_cfg:
            # Comfy gives denoised x0 estimates. Cache the difference per unit sigma.
            t = sigma.reshape(-1, *([1] * (x.ndim - 1)))
            if skip:
                self.cfg_skips += 1
                return [out[0], out[0] - self.delta * t]
            self.delta = (out[0] - out[1]) / t.clamp_min(1e-8)
        return out

    def patch(self, network, family, opts):
        spec = STACKS.get(family)
        if not spec or not hasattr(network, spec[0]):
            return warn(self.p, "no compatible feature stack, disabling feature reuse")
        attr, kind, keys = spec
        start = self.p["leading"]
        end = len(getattr(network, attr)) - self.p["trailing"]
        if end <= start:
            return warn(
                self.p, "protected blocks cover this stack, disabling feature reuse"
            )
        # MOSS records a separate allocation scope per block. Our anchor,
        # residual and replay output outlive that scope. Keep only those
        # allocations outside recording, never the original block or its inputs.
        prefetch = sys.modules.get("comfy.model_prefetch")
        pause = getattr(prefetch, "pause_malloc_graph", nullcontext)
        replacements = {}
        for i in range(start, end):
            replacements[kind, i] = self.block(i, start, end, keys, pause)
        opts["patches_replace"] = {
            **opts.get("patches_replace", {}),
            "dit": replacements,
        }

    def block(self, i, start, end, keys, pause):
        def replace(args, extra):
            o = args["transformer_options"]
            # Negative and positive can be batched together or evaluated separately.
            key = (
                tuple(o.get("cond_or_uncond", ())),
                tuple(o.get("uuids", ())),
                tuple((args[k].shape, args[k].dtype, args[k].device) for k in keys),
            )
            if i == start:
                self.reuse = self.hit and key in self.cache
                if not self.reuse:
                    with pause():
                        self.anchor = {k: args[k].clone() for k in keys}
            if self.reuse:
                self.block_skips += 1
                if i == start:
                    with pause():
                        return {k: args[k] + self.cache[key][k] for k in keys}
                return {k: args[k] for k in keys}
            result = extra["original_block"](args)
            if i == end - 1:
                with pause():
                    self.cache[key] = {k: result[k] - self.anchor[k] for k in keys}
                self.anchor = None
            return result

        return replace


def incompatible(guider, options, mask):
    if mask is not None or options.get("context_handler") or options.get("multigpu"):
        return True
    if any(
        options.get(k)
        for k in (
            HOOK,
            "sampler_cfg_function",
            "sampler_pre_cfg_function",
            "sampler_post_cfg_function",
        )
    ):
        return True
    tr = options.get("transformer_options", {})
    if tr.get("patches_replace", {}).get("dit") or any(
        k in tr for k in ("easycache", "teacache")
    ):
        return True
    for branch in guider.conds.values():
        if not branch:
            continue
        if len(branch) != 1:
            return True
        c = branch[0]
        if any(
            c.get(k) is not None
            for k in (
                "area",
                "mask",
                "control",
                "hooks",
                "gligen",
                "timestep_start",
                "timestep_end",
                "reference_latents",
            )
        ):
            return True
        if set(c.get("model_conds", {})) & {
            "ref_kv",
            "ref_latents",
            "c_concat",
            "concat_latent_image",
        }:
            return True
    return False


def wrapper(p):
    def execute(executor, *args, **kwargs):
        from comfy import samplers
        from comfy.k_diffusion import sampling
        from comfy.model_sampling import CONST

        def bypass(reason):
            warn(p, reason + " — using original sampling")
            return executor(*args, **kwargs)

        if len(args) != 8 or kwargs or len(executor.wrappers) != 1:
            return bypass("unsupported sampler wrapper combination")
        guider, sigmas, extra, callback, noise, latent, mask, disable = args
        sampler = executor.class_obj
        fn = getattr(sampler, "sampler_function", None)
        # Audited one-model-call-per-step solvers can reuse features and CFG
        # while retaining their own full-resolution integration and RNG.
        cache_only = fn is not None and any(
            fn is getattr(sampling, name, None)
            for name in (
                "sample_lms",
                "sample_ipndm",
                "sample_ipndm_v",
                "sample_dpmpp_2m_sde",
                "sample_dpmpp_2m_sde_gpu",
                "sample_dpmpp_2m_sde_heun",
                "sample_dpmpp_2m_sde_heun_gpu",
            )
        )
        if type(sampler) is not samplers.KSAMPLER or (
            not cache_only
            and fn
            not in (
                sampling.sample_euler,
                sampling.sample_euler_ancestral,
                sampling.sample_dpmpp_2m,
            )
        ):
            return bypass("unsupported sampler or evaluation order")
        if type(guider) is not samplers.CFGGuider or noise.ndim not in (4, 5):
            return bypass("unsupported guider or latent")
        options = extra["model_options"].copy()
        if incompatible(guider, options, mask):
            return bypass("complex conditioning or conflicting hooks")
        steps = len(sigmas) - 1
        if steps < 1:
            return bypass("empty schedule")
        model = guider.inner_model
        family = getattr(model.model_config, "unet_config", {}).get(
            "image_model", "generic"
        )
        mode = p.get("workflow", "legacy")
        if mode == "native":
            return executor(*args, **kwargs)
        if mode == "auto" and family != "moss_image":
            if family not in STACKS or not sampler.max_denoise(guider, sigmas):
                return bypass("automatic refinement is validated only for MOSS Image")
            mode = "legacy"
        ms = model.model_sampling
        # Stock MOSS flow assigns the latent exactly zero weight at sigma 1.
        # Preserve the supplied tensor for ComfyUI and downstream processing.
        stock_flow = (
            family == "moss_image"
            and isinstance(ms, CONST)
            and getattr(ms, "noise_scaling", None) is not None
            and getattr(ms.noise_scaling, "__func__", None) is CONST.noise_scaling
        )
        if cache_only and (not stock_flow or mode != "auto" or sampler.extra_options):
            return bypass("additional caching adapters require stock MOSS Auto")
        automatic = mode in ("auto", "refinement")
        multistep = stock_flow and automatic and fn is sampling.sample_dpmpp_2m
        ancestral = (
            stock_flow
            and automatic
            and fn is sampling.sample_euler_ancestral
            and callable(getattr(sampling, "sample_euler_ancestral_RF", None))
            and callable(getattr(sampling, "default_noise_sampler", None))
        )
        progressive_solver = fn is sampling.sample_euler or ancestral or multistep
        single_eval = progressive_solver or cache_only
        ignored = (
            stock_flow and mode == "auto" and single_eval and float(sigmas[0]) == 1.0
        )
        path = route(mode, sigmas, float(ms.sigma_max), None if ignored else latent)
        if path == "encoded-full":
            return bypass(
                "nonempty full-noise latent, choose refinement explicitly if intended"
            )
        source_pass = False
        if path == "refinement":
            if (
                family != "moss_image"
                or noise.ndim != 4
                or not single_eval
                or sampler.extra_options
            ):
                return bypass(
                    "refinement requires MOSS Image and a compatible single-evaluation sampler"
                )
            if not (
                float(sigmas[-1]) == 0
                and bool(torch.isfinite(sigmas).all())
                and bool((sigmas[:-1] > sigmas[1:]).all())
            ):
                return bypass("requires finite decreasing sigmas ending at zero")
            source_pass = (
                p.get("source_progression", False)
                and p["progressive"]
                and stock_flow
                and progressive_solver
                and p["correction"]
                and latent is not None
                and latent.shape == noise.shape
                and 0.05 <= float(sigmas[0]) < 1.0
                and steps >= 4
            )
            if p.get("source_progression") and not source_pass:
                warn(
                    p,
                    "source progression requires a matching MOSS latent, progressive and correction enabled, a supported solver, at least four steps and starting sigma in [0.05, 1). Keeping full resolution.",
                )
            limit = guided_steps(steps, p["guided_percent"])
            if (
                limit >= steps
                or steps < 2
                or not math.isfinite(guider.cfg)
                or guider.cfg <= 1
                or not guider.conds.get("negative")
                or not guider.conds.get("positive")
            ):
                if p["statistics"]:
                    LOG.info(
                        "DeusSPEED | refinement | native guidance, no eligible skips"
                    )
                if not source_pass:
                    return executor(*args, **kwargs)
                limit = steps
            effective = dict(
                p, limit=limit, features=False, progressive=source_pass, cfg_cache=False
            )
        else:
            if steps <= p["fresh_start"] + p["fresh_end"]:
                return bypass("too few steps for this profile")
            if p["architecture"] != "auto":
                family = p["architecture"]
            effective = dict(p, progressive=False) if cache_only else p
            if cache_only and p["statistics"]:
                LOG.info("DeusSPEED | %s | full-resolution caching", fn.__name__)
            choice = p.get("generation_guidance", "preset")
            if choice != "preset":
                if (
                    path == "generation"
                    and family == "moss_image"
                    and noise.ndim == 4
                    and single_eval
                    and not sampler.extra_options
                    and guider.cfg > 1
                    and guider.conds.get("negative")
                    and float(sigmas[-1]) == 0
                    and bool((sigmas[:-1] > sigmas[1:]).all())
                ):
                    if choice == "first_half":
                        effective = dict(
                            effective, limit=(steps + 1) // 2, cfg_cache=False
                        )
                    else:
                        effective = dict(effective, limit=(2 * steps + 2) // 3)
                else:
                    warn(
                        p,
                        "generation cutoff requires supported automatic MOSS generation with CFG, retaining preset",
                    )
        run = Run(effective, steps)
        tr = options["transformer_options"] = options.get(
            "transformer_options", {}
        ).copy()
        if effective["features"]:
            run.patch(model.diffusion_model, family, tr)
        options[HOOK] = run.calc
        inner_args = (
            guider,
            sigmas,
            dict(extra, model_options=options),
            callback,
            noise,
            latent,
            mask,
            disable,
        )
        target = executor
        if effective["progressive"]:
            packed = family in ("moss_image", "flux2")
            align = 1 if packed else 2
            ms = model.model_sampling
            allowed = (
                family in STACKS
                and progressive_solver
                and not sampler.extra_options
                and isinstance(ms, CONST)
                and (source_pass or abs(float(sigmas[0]) - 1) < 1e-5)
                and float(sigmas[-1]) == 0
                and bool((sigmas[:-1] > sigmas[1:]).all())
                and (
                    source_pass
                    or path == "generation"
                    or latent is None
                    or not bool(torch.count_nonzero(latent))
                )
                and all(n % align == 0 for n in noise.shape[-2:])
                and (not packed or noise.size(1) == 128)
            )
            guard = (
                allowed
                and stock_flow
                and path == "generation"
                and p.get("transition_basis", "auto") == "auto"
                and should_keep_full(
                    noise.shape, steps, p, align, sigmas, getattr(ms, "sigmas", None)
                )
            )
            if guard:
                if p["statistics"]:
                    LOG.info(
                        "DeusSPEED | Auto kept full resolution (early noise decay or little spatial saving)"
                    )
            elif allowed:
                grids = layout(
                    noise.shape, steps, p, align, sigmas, getattr(ms, "sigmas", None)
                )
                if grids[0] != grids[-1]:
                    if p["statistics"]:
                        starts = [0] + [
                            j for j in range(1, steps) if grids[j] != grids[j - 1]
                        ]
                        LOG.info(
                            "DeusSPEED | %s | %s transitions | stage starts (1-based) %s",
                            fn.__name__,
                            p.get("transition_basis", "steps"),
                            [j + 1 for j in starts],
                        )
                    local = copy.copy(sampler)
                    local.sampler_function = euler(
                        grids,
                        packed,
                        p["correction"],
                        ancestral=sampling if ancestral else None,
                        multistep=fn if multistep else None,
                        source=latent if source_pass else None,
                    )
                    target = local.sample
                else:
                    warn(p, "latent already at minimum size, using full resolution")
            else:
                warn(
                    p,
                    "progression requires compatible full-denoise flow input and a progressive solver, using full resolution",
                )
        result = target(*inner_args)
        if p["statistics"]:
            LOG.info(
                "DeusSPEED | %s %s | %s | grids %s | positive %d negative %d skipped %d blocks skipped %d",
                family,
                path,
                "cutoff " + str(effective["limit"])
                if "limit" in effective
                else ("cache" if effective["cfg_cache"] else "full"),
                run.grids,
                run.positive,
                run.negative,
                run.cfg_skips,
                run.block_skips,
            )
        return result

    return execute
