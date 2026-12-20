import gc
import sys
import unittest
import weakref
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from test_core import pkg

e = pkg.engine


class Tests(unittest.TestCase):
    def test_widgets(self):
        a = pkg.Advanced.INPUT_TYPES()
        self.assertEqual(list(a["required"]), ["model", *pkg.DEFAULT])
        self.assertEqual(
            list(a["optional"]),
            [
                "preset_json",
                "workflow",
                "guided_percent",
                "generation_guidance",
                "transition_basis",
                "source_progression",
            ],
        )
        self.assertEqual(a["optional"]["workflow"][1]["default"], "legacy")
        self.assertEqual(
            list(pkg.Basic.INPUT_TYPES()["required"]), ["model", "profile", "enabled"]
        )
        self.assertEqual(pkg.Basic().apply(2, enabled=False), (2,))
        self.assertEqual(pkg.Basic().apply(3, workflow="native"), (3,))
        for v in [-1, 101, 1.5, True]:
            with self.assertRaises(ValueError):
                pkg.policy("auto", v)
        with self.assertRaises(ValueError):
            pkg.policy("magic", 50)

    def test_legacy_and_roundtrip(self):
        with patch.object(pkg, "patch", lambda model, settings: settings):
            settings, _serialized = pkg.Advanced().apply(
                None, preset_json='{"cfg_interval":5}'
            )
            self.assertEqual(settings["workflow"], "legacy")
            self.assertEqual(settings["cfg_interval"], 5)
            auto, j = pkg.Advanced().apply(None, workflow="auto", guided_percent=37)
            self.assertEqual(pkg.Advanced().apply(None, preset_json=j)[0], auto)
            self.assertEqual(pkg.Basic().apply(None)[0]["workflow"], "auto")

    def test_boundary(self):
        self.assertEqual(
            [e.guided_steps(n, 50) for n in range(1, 10)], [1, 1, 2, 2, 3, 3, 4, 4, 5]
        )
        self.assertEqual(e.guided_steps(6, 33), 2)
        self.assertEqual(e.guided_steps(8, 0), 0)
        self.assertEqual(e.guided_steps(8, 100), 8)

    def test_sigma_and_latent(self):
        z = torch.zeros(1, 4, 8, 8)
        with patch.object(torch, "count_nonzero", side_effect=AssertionError):
            self.assertEqual(e.route("auto", [0.3, 0], 1, z), "refinement")
            self.assertEqual(e.route("refinement", [1, 0], 1, z), "refinement")
        self.assertEqual(e.route("auto", [1, 0], 1, z), "generation")
        self.assertEqual(e.route("auto", [1, 0], 1, z + 1), "encoded-full")
        self.assertEqual(e.route("auto", [1, 0], 1, None), "generation")

    def test_tiles_batches_and_interruption(self):
        calls = []

        def fake(model, branches, x, t, options):
            calls.append(branches[1] is not None)
            return [x + 1, x - 1]

        with patch.dict(sys.modules, {"comfy.samplers": NS(calc_cond_batch=fake)}):
            for batch, negative in [(1, 2), (2, 3), (1, None)]:
                run = e.Run(dict(pkg.DEFAULT, cfg_cache=False, limit=2), 4)
                for i in range(4):
                    args = {
                        "input": torch.ones(batch, 4, 8, 8),
                        "sigma": torch.ones(batch),
                        "conds": [1, negative],
                        "model": None,
                        "model_options": {},
                    }
                    p, n = run.calc(args)
                    self.assertEqual(calls[-1], bool(negative and i < 2))
                    if i >= 2 and negative:
                        self.assertTrue(torch.equal(p, n))
                self.assertEqual(run.cfg_skips, 2 if negative else 0)
                self.assertFalse(run.cache)
                self.assertIsNone(run.delta)
            for error in (RuntimeError, KeyboardInterrupt):
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "comfy.samplers": NS(
                                calc_cond_batch=lambda *x, error=error: (
                                    _ for _ in ()
                                ).throw(error())
                            )
                        },
                    ),
                    self.assertRaises(error),
                ):
                    e.Run(dict(pkg.DEFAULT, cfg_cache=False, limit=1), 3).calc(args)
                self.assertEqual(e.Run(pkg.DEFAULT, 3).i, -1)

    def test_identity_change(self):
        def fake(m, c, x, s, o):
            return [x, x + 1]

        with patch.dict(sys.modules, {"comfy.samplers": NS(calc_cond_batch=fake)}):
            run = e.Run(pkg.DEFAULT, 8)
            for idx in (1, 1, 2):
                run.calc(
                    {
                        "input": torch.ones(1, 1),
                        "sigma": torch.ones(1),
                        "model": None,
                        "model_options": {},
                        "conds": [[{"uuid": idx}], [{"uuid": 4}]],
                    }
                )
            self.assertEqual(run.cfg_skips, 0)
            ref = weakref.ref(run.delta)
            del run
            gc.collect()
            self.assertIsNone(ref())

    def test_clone_and_replace(self):
        class Fake:
            def __init__(self):
                self.items = {"other": 1}

            def clone(self):
                m = Fake()
                m.items = self.items.copy()
                return m

            def remove_wrappers_with_key(self, k, key):
                self.items.pop(key, None)

            def add_wrapper_with_key(self, k, key, w):
                self.items[key] = w

        with patch.dict(
            sys.modules,
            {"comfy.patcher_extension": NS(WrappersMP=NS(SAMPLER_SAMPLE=1))},
        ):
            model = Fake()
            out = pkg.Basic().apply(model)[0]
            twice = pkg.Basic().apply(out)[0]
            self.assertEqual(model.items, {"other": 1})
            self.assertEqual(list(twice.items), ["other", "DeusSPEED"])

    def test_unsafe(self):
        for key in (
            "area",
            "control",
            "mask",
            "reference_latents",
            "hooks",
            "timestep_start",
        ):
            self.assertTrue(
                e.incompatible(NS(conds={"positive": [{key: 0}]}), {}, None)
            )
        for key in (e.HOOK, "sampler_post_cfg_function", "sampler_pre_cfg_function"):
            self.assertTrue(e.incompatible(NS(conds={}), {key: 1}, None))

    def test_routes_in_wrapper(self):

        class K:
            extra_options = None

        class G:
            pass

        class Miss:
            def __init__(self, sampler):
                self.class_obj = sampler
                self.wrappers = [1]

            def __call__(self, *args, **kw):
                hook = args[2]["model_options"].get(e.HOOK)
                return hook.__self__ if hook else None

        sampler = K()
        sampler.sampler_function = object()
        api = NS(KSAMPLER=K, CFGGuider=G)
        sm = NS(
            sample_euler=sampler.sampler_function,
            sample_euler_ancestral=object(),
            sample_dpmpp_2m=object(),
        )
        modules = {
            "comfy": NS(samplers=api),
            "comfy.k_diffusion": NS(sampling=sm),
            "comfy.model_sampling": NS(CONST=object),
        }
        g = G()
        g.cfg = 5.0
        g.conds = {"positive": [{}], "negative": [{}]}
        config = {"image_model": "moss_image"}
        g.inner_model = NS(
            model_config=NS(unet_config=config), model_sampling=NS(sigma_max=1.0)
        )
        opts = {"model_options": {}}

        def invoke(
            mode="auto", choice="preset", start=0.7, mask=None, latent=None, basis=None
        ):
            params = dict(
                pkg.DEFAULT,
                features=False,
                progressive=basis is not None,
                transition_basis=basis,
                statistics=False,
                **pkg.policy(mode, 50, choice),
            )
            return e.wrapper(params)(
                Miss(sampler),
                g,
                torch.linspace(start, 0, 9),
                opts,
                None,
                torch.zeros(1, 128, 64, 64) if basis else torch.zeros(1, 128, 4, 4),
                latent,
                mask,
                True,
            )

        with patch.dict(sys.modules, modules):
            self.assertEqual(invoke().p["limit"], 4)
            self.assertIsNot(invoke(), invoke())
            self.assertEqual(invoke(choice="first_half", start=1.0).p["limit"], 4)
            self.assertEqual(
                invoke(choice="stop_after_two_thirds", start=1.0).p["limit"], 6
            )
            self.assertNotIn("limit", invoke(start=1.0).p)
            self.assertNotIn("limit", invoke(mode="legacy").p)
            self.assertIsNone(invoke(mask=True))
            g.cfg = 1.0
            self.assertIsNone(invoke())
            g.cfg = 5.0
            config["image_model"] = "unknown"
            self.assertIsNone(invoke())
            config["image_model"] = "moss_image"

            class Flow:
                sigma_max = 1.0

                def noise_scaling(self):
                    pass

            modules["comfy.model_sampling"].CONST = Flow
            g.inner_model.model_sampling = Flow()
            # Steep relative to the model table. Auto must keep the native
            # integrator and CFG hook. An explicit override still progresses.
            g.inner_model.model_sampling.sigmas = torch.linspace(0.9, 1, 100)
            sampler.sample = lambda *a: "progressive"
            for solver in (sm.sample_euler, sm.sample_dpmpp_2m):
                sampler.sampler_function = solver
                self.assertTrue(invoke(start=1.0, basis="auto").p["cfg_cache"])
                self.assertEqual(invoke(start=1.0, basis="steps"), "progressive")
                self.assertEqual(invoke(start=1.0, basis="sigma"), "progressive")
            sampler.sampler_function = sm.sample_euler
            latent = torch.ones(1, 128, 4, 4)
            self.assertIsNotNone(invoke(start=1.0, latent=latent))
            self.assertIsNone(invoke(start=0.999999, latent=latent))
            sampler.sampler_function = sm.sample_euler_ancestral
            self.assertIsNone(invoke(start=1.0, latent=latent))
            sm.sample_euler_ancestral_RF = sm.default_noise_sampler = lambda: None
            self.assertEqual(
                invoke(choice="first_half", start=1.0, latent=latent).p["limit"], 4
            )
            self.assertEqual(invoke(latent=latent).p["limit"], 4)
            sampler.sampler_function = sm.sample_dpmpp_2m
            self.assertEqual(invoke(latent=latent).p["limit"], 4)
            self.assertEqual(
                invoke(choice="first_half", start=1.0, latent=latent).p["limit"], 4
            )
            sm.sample_ipndm = object()
            sampler.sampler_function = sm.sample_ipndm
            self.assertFalse(invoke(start=1.0).p["progressive"])
            self.assertEqual(invoke().p["limit"], 4)
            self.assertIsNone(invoke(mode="legacy"))
            sampler.extra_options = {"special": True}
            self.assertIsNone(invoke(start=1.0))
            sampler.extra_options = None
            sampler.sampler_function = sm.sample_euler_ancestral
            g.inner_model.model_sampling.noise_scaling = lambda: None
            self.assertIsNone(invoke(start=1.0, latent=latent))
            sampler.sampler_function = object()
            self.assertIsNone(invoke())
            self.assertEqual(opts, {"model_options": {}})
        with self.assertRaises(ValueError):
            pkg.policy("auto", 50, "bad")
