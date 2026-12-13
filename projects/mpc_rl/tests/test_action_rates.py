"""Check the training action-rate modes without launching Isaac Sim."""

import unittest
from types import SimpleNamespace

import torch

from mpx_rl.action_rates import ACTION_RATE_FUNCS, SCTR_RATES
from mpx_rl.runtime import action_rate_options


class ActionRateTest(unittest.TestCase):
    def setUp(self):
        self.h = torch.tensor([0.0, 1e-4, 0.5, 1.0, 3.0, 1e25])
        self.term = SimpleNamespace(
            cfg=SimpleNamespace(nominal_only=False),
            bridge=SimpleNamespace(scale_sensitivity_cost=self.h),
            processed_actions=torch.ones(len(self.h), 15),
        )
        self.env = SimpleNamespace(action_manager=SimpleNamespace(get_term=lambda name: self.term))

    def test_per_environment_penalties(self):
        # Evaluate the literal formulas in double precision as a reference.
        h2 = self.h.double().square()
        expected = {
            "pse-hub": (1 + h2).sqrt() - 1,
            "cau": (1 + h2).log(),
            "wel": 1 - (-h2).exp(),
            "ge-mc": h2 / (1 + h2),
        }
        for mode, values in expected.items():
            with self.subTest(mode=mode):
                args = SimpleNamespace(action_rate=mode, action_rate_weight=-0.2)
                self.assertEqual(action_rate_options(args), (mode, -0.2))
                self.assertIn(mode, SCTR_RATES)
                actual = ACTION_RATE_FUNCS[mode](self.env)
                torch.testing.assert_close(actual, values.float(), rtol=1e-6, atol=0)

    def test_original_modes(self):
        self.term.previous_scales = torch.ones_like(self.term.processed_actions)
        self.term.processed_actions[:, 0] = 2.0
        h = self.term.bridge.scale_sensitivity_cost = torch.arange(len(self.h), dtype=torch.float32)
        expected = {
            "linear": torch.ones_like(h),
            "log": torch.full_like(h, 2.0).log().square(),
            "sctr": h,
            "sctr-reg": h / (1 + torch.linalg.vector_norm(h)),
        }
        for mode, values in expected.items():
            with self.subTest(mode=mode):
                torch.testing.assert_close(ACTION_RATE_FUNCS[mode](self.env), values)

    def test_nominal_only_skips_sensitivity(self):
        self.term.cfg.nominal_only = True
        self.term.bridge = None
        for mode, func in SCTR_RATES.items():
            with self.subTest(mode=mode):
                torch.testing.assert_close(func(self.env), torch.zeros_like(self.h))

    def test_bad_sensitivity_cannot_change_other_environments(self):
        for mode, func in SCTR_RATES.items():
            with self.subTest(mode=mode):
                self.term.bridge.scale_sensitivity_cost = torch.tensor([0.0, 0.5, 2.0])
                expected = func(self.env)
                self.term.bridge.scale_sensitivity_cost = torch.tensor([0.0, float("nan"), 0.5, float("inf"), 2.0])
                cost = func(self.env)
                torch.testing.assert_close(cost[::2], expected)
                torch.testing.assert_close(cost[1::2], torch.ones(2))
