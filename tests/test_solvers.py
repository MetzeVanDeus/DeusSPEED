import unittest

import torch
from test_core import pkg, sp


class Solvers(unittest.TestCase):
    def test_controls(self):
        from unittest.mock import patch

        with patch.object(pkg, "patch", lambda model, settings: settings):
            basic = pkg.Basic().apply(None, transition_basis="sigma")[0]
            self.assertEqual(basic["transition_basis"], "sigma")
            self.assertEqual(pkg.Basic().apply(None)[0]["transition_basis"], "auto")
            self.assertEqual(
                pkg.Basic().apply(None, transition_basis="steps")[0][
                    "transition_basis"
                ],
                "auto",
            )
            self.assertEqual(
                pkg.Advanced().apply(None, workflow="auto")[0]["transition_basis"],
                "auto",
            )
            self.assertEqual(
                pkg.Advanced().apply(None, transition_basis="steps")[0][
                    "transition_basis"
                ],
                "steps",
            )
            opts, blob = pkg.Advanced().apply(
                None, workflow="auto", transition_basis="sigma", source_progression=True
            )
            self.assertEqual(opts, pkg.Advanced().apply(None, preset_json=blob)[0])
            self.assertTrue(opts["source_progression"])
            self.assertFalse(pkg.Advanced().apply(None)[0]["source_progression"])
            with self.assertRaises(ValueError):
                pkg.Advanced().apply(None, source_progression="false")
            with self.assertRaises(ValueError):
                pkg.Basic().apply(None, transition_basis="other")

    def test_steep_schedule_guard(self):
        # MOSS shift 5. Construct the actual Simple and Karras schedules.
        ts = torch.arange(1, 1001) / 1000
        table = 5 * ts / (1 + 4 * ts)
        shape = (1, 128, 64, 96)
        for steps in (12, 20, 30, 50):
            simple = torch.tensor(
                [table[-1 - int(i * 1000 / steps)] for i in range(steps)] + [0.0]
            )
            karras = torch.linspace(1.0, table[0] ** (1 / 7), steps) ** 7
            karras = torch.cat((karras, torch.zeros(1)))
            for preset in pkg.PRESETS.values():
                self.assertTrue(
                    sp.should_keep_full(shape, steps, preset, 1, karras, table)
                )
                self.assertFalse(
                    sp.should_keep_full(shape, steps, preset, 1, simple, table)
                )
        self.assertTrue(
            sp.should_keep_full((1, 128, 16, 16), steps, pkg.DEFAULT, 1, simple, table)
        )
        self.assertTrue(sp.should_keep_full(shape, steps, pkg.DEFAULT, 1, simple, None))

    def test_comfy_schedules(self):
        try:
            from comfy import model_sampling, samplers
        except ImportError:
            self.skipTest("requires ComfyUI")
        ms = model_sampling.ModelSamplingDiscreteFlow()
        ms.set_parameters(shift=5.0, multiplier=1.0)
        for name, guard in [
            ("simple", False),
            ("normal", False),
            ("karras", True),
            ("exponential", True),
        ]:
            sigmas = samplers.calculate_sigmas(ms, name, 30)
            self.assertEqual(
                sp.should_keep_full(
                    (1, 128, 64, 64), 30, pkg.DEFAULT, 1, sigmas, ms.sigmas
                ),
                guard,
                name,
            )

    def test_sigma_mapping(self):
        table = torch.linspace(0.01, 1, 100)
        simple = torch.cat([table.flip(0)[::10], torch.zeros(1)])
        p = dict(pkg.DEFAULT, transition_basis="sigma")
        shape = (1, 128, 64, 96)
        normal = sp.layout(shape, 10, pkg.DEFAULT, 1)
        self.assertEqual(sp.layout(shape, 10, p, 1, simple, table), normal)
        other = torch.tensor(
            [1.0, 0.7, 0.63, 0.55, 0.43, 0.40, 0.35, 0.3, 0.1, 0.05, 0]
        )
        grids = sp.layout(shape, 10, p, 1, other, table)
        self.assertEqual(grids, [(32, 48)] + [(48, 72)] * 4 + [(64, 96)] * 5)

    def test_native_dpm_and_stage_history(self):
        try:
            from comfy.k_diffusion.sampling import sample_dpmpp_2m
        except ImportError:
            self.skipTest("requires ComfyUI")
        x = torch.randn(1, 128, 8, 12)
        times = torch.tensor([1.0, 0.94, 0.86, 0.68, 0.51, 0.38, 0.18, 0.0])
        unchanged = times.clone()

        def model(x, t, **kw):
            return x * 0.2 + t.reshape(-1, 1, 1, 1) * 0.15

        expected = sample_dpmpp_2m(model, x, times, disable=True)
        full = [(8, 12)] * 7
        run = sp.euler(full, True, True, multistep=sample_dpmpp_2m)
        torch.testing.assert_close(
            run(model, x, times, disable=True), expected, atol=1e-5, rtol=1e-5
        )
        stages, seen = [], []

        def step(model, x, t, **kw):
            stages.append((tuple(x.shape[-2:]), len(t) - 1))
            self.assertTrue(bool((t[:-1] > t[1:]).all()))
            return sample_dpmpp_2m(model, x, t, **kw)

        grids = [(4, 6)] * 2 + [(6, 9)] * 3 + full[-2:]
        y = sp.euler(grids, True, True, multistep=step)(
            model,
            x,
            times,
            disable=True,
            callback=lambda e: seen.append((e["i"], float(e["sigma"]))),
        )
        self.assertEqual(stages, [((4, 6), 2), ((6, 9), 3), ((8, 12), 2)])
        self.assertEqual(seen, list(enumerate(times[:-1].tolist())))
        self.assertTrue(torch.equal(times, unchanged))
        self.assertTrue(torch.isfinite(y).all())

    def test_source_at_transitions(self):
        z = torch.randn(1, 128, 8, 12)
        t = torch.tensor([0.65, 0.53, 0.41, 0.22, 0.1, 0.0])
        x = 0.35 * z + 0.65 * torch.randn_like(z)
        grids = [(4, 6), (4, 6), (6, 9), (8, 12), (8, 12)]
        spec = sp.Spectrum(z, True)

        def clean(v, sigma, **kw):
            size = v.shape[-2:]
            return spec.expand(None, size, size[-1] / 12)

        y = sp.euler(grids, True, True, source=z)(clean, x, t, disable=True)
        torch.testing.assert_close(y, z, atol=2e-5, rtol=2e-5)
        # Preserve source signal even when the input contains zero noise.
        init = 0.35 * z

        def check(v, sigma, **kw):
            pred = clean(v, sigma)
            torch.testing.assert_close(v, (1 - sigma) * pred, atol=2e-5, rtol=2e-5)
            return pred

        sp.euler(grids, True, True, source=z)(check, init, t, disable=True)
