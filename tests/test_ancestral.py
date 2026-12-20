"""Optional parity check with ComfyUI on the Python path."""
import unittest
from types import SimpleNamespace as NS

import torch
from test_core import sp


class Ancestral(unittest.TestCase):
    def test_native_rf_and_progressive_noise(self):
        try:
            from comfy.k_diffusion import sampling
        except ImportError:
            self.skipTest("requires ComfyUI")
        if not hasattr(sampling, "sample_euler_ancestral_RF"):
            self.skipTest("requires ComfyUI rectified-flow Euler ancestral")

        def model(x, sigma, **extra):
            return x * 0.375

        model.inner_model = NS(
            model_patcher=NS(get_model_object=lambda key: NS(noise_scale=0.8))
        )
        x = torch.randn((1, 128, 8, 12), generator=torch.Generator().manual_seed(9))
        sigmas = torch.tensor([1., .92, .78, .5, .15, 0.])
        full = [(8, 12)] * 5
        expected = sampling.sample_euler_ancestral_RF(
            model, x.clone(), sigmas, extra_args={"seed": 7}, disable=True
        )

        def run(grids, seed):
            seen = []
            y = sp.euler(grids, True, True, ancestral=sampling)(
                model, x.clone(), sigmas, extra_args={"seed": seed},
                disable=True, callback=lambda step: seen.append(
                    (step["i"], tuple(step["x"].shape[-2:]))
                )
            )
            self.assertEqual(seen, list(enumerate(grids)))
            self.assertTrue(torch.isfinite(y).all())
            return y

        # The initial DCT round trip introduces floating-point roundoff.
        torch.testing.assert_close(run(full, 7), expected, atol=1e-5, rtol=1e-5)
        stages = [(4, 6)] * 2 + [(6, 9)] + full[-2:]
        result = run(stages, 7)
        self.assertTrue(torch.equal(result, run(stages, 7)))
        self.assertFalse(torch.equal(result, run(stages, 8)))
