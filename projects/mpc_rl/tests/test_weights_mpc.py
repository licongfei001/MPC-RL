"""Numerical contract tests, independent of Kit. Run using scripts/python.sh."""

import unittest
import argparse
import json
from pathlib import Path
import tempfile
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch
import jax
import jax.numpy as jnp
import numpy as np
import torch
import yaml

from mpx.config import config_go2_cen as cfg
from mpx.utils.mpc_wrapper_cen import CentroidalMPCWrapper
from mpx_rl.weights import (ACTION_DIM, ACTION_NAMES, FIXED_LAYOUT, LAYOUT, WEIGHT_LAYOUT,
                            WeightParameterization, actions_to_scales, nominal_matrices, scale_weights,
                            validate_nominal_diagonals, validate_scale_bounds)
from mpx_rl.bridge import BatchedWeightMPC
from mpx_rl.runtime import (
    OPTIONAL_TERRAINS, add_project_args, boxes_angle_option, contract, nominal_diagonals, push_enabled, restore_contract,
    selected_terrain_types, terrain_curriculum_options, weight_options,
)


class WeightMpcTest(unittest.TestCase):
    def test_action_scale_abi(self):
        self.assertEqual(ACTION_DIM, 48)
        self.assertEqual(len(set(ACTION_NAMES)), 48)
        self.assertEqual(ACTION_NAMES[24], "q.FL.hip")
        self.assertEqual(ACTION_NAMES[35], "q.RR.calf")
        self.assertEqual(ACTION_NAMES[36], "dq.FL.hip")
        self.assertEqual(ACTION_NAMES[-1], "dq.RR.calf")
        self.assertFalse(any(name.startswith(("contact.", "inactive_grf.")) for name in ACTION_NAMES))
        for limits in ((0, 4), (1, 4), (0.25, float("inf")), (0.25, 0.5)):
            with self.assertRaises(ValueError):
                validate_scale_bounds(*limits)
        np.testing.assert_array_equal(actions_to_scales(torch.zeros(ACTION_DIM)).numpy(), np.ones(ACTION_DIM))
        values = actions_to_scales(torch.tensor([-100., 0., 100.]), 0.1, 10.).numpy()
        np.testing.assert_allclose(values, [0.1, 1., 10.], rtol=1e-6)

    def test_linear_and_log_scale_parameterizations(self):
        for size in (12, 48):
            actions = torch.tensor([-100., 0., 100.]).unsqueeze(-1).expand(-1, size)
            linear = WeightParameterization(size, "linear", 5.0)
            torch.testing.assert_close(linear(actions)[:, 0], torch.tensor([0.2, 2.6, 5.0]))
            piecewise = WeightParameterization(size, "piecewise-log", 5.0)
            blp = WeightParameterization(size, "blp", 5.0)
            torch.testing.assert_close(blp(actions)[:, 0], torch.tensor([0.2, 1.0, 5.0]))
            interior = torch.linspace(-2.0, 2.0, size)
            torch.testing.assert_close(blp(interior), piecewise(interior))

    def test_group_scales_expand_in_mpc_order(self):
        expected = [1, 1, 2, 3, 3, 4, 7, 7, 8, 9, 9, 10] + [12] * 12 + [5, 5, 6] * 4 + [11] * 12
        group = WeightParameterization(12)
        scales = torch.arange(1, 13).expand(2, -1)
        torch.testing.assert_close(group.expand(scales), torch.tensor(expected).expand(2, -1))

    def test_solp_uses_orthonormal_zero_sum_basis_and_caps_each_sample(self):
        for size in (12, 48):
            solp = WeightParameterization(size, "solp", 5.0)
            self.assertEqual(solp.action_dim, size - 1)
            unit = torch.eye(size - 1, dtype=torch.float64)
            basis = (solp(unit * 0.1).log() / 0.1).T
            torch.testing.assert_close(basis.T @ basis, unit)
            torch.testing.assert_close(basis.sum(0), torch.zeros_like(basis[0]))
            self.assertAlmostEqual(basis[0, 0].item(), 2 ** -0.5)
            self.assertAlmostEqual(basis[1, 0].item(), -(2 ** -0.5))
            direction = torch.linspace(-1., 1., size - 1, dtype=unit.dtype)
            actions = torch.stack((direction * 0.01, direction * 100))
            logits = solp(actions).log()
            norms = (actions @ basis.T).abs().amax(dim=-1)
            torch.testing.assert_close(logits[0], (actions @ basis.T)[0])
            torch.testing.assert_close(logits.abs().amax(dim=-1), norms.clamp(max=solp.beta))
            torch.testing.assert_close(logits.sum(-1), torch.zeros_like(logits[:, 0]))
            torch.testing.assert_close(solp(torch.zeros_like(direction)), torch.ones_like(logits[0]))

    def test_nominal_weight_configuration(self):
        matrices = nominal_matrices(cfg.W)
        values = {key: np.diag(matrices[key]).tolist() for key, _ in WEIGHT_LAYOUT}
        validate_nominal_diagonals(values)
        for bad in ({}, dict(values, pos=[1]), dict(values, omega=[-1, 1, 1]),
                    dict(values, grf=[0] * 12), dict(values, q=[float("nan")] * 12),
                    dict(values, dq=[1]), dict(values, contact=[-1] * 12),
                    dict(values, inactive_grf=[0] * 12), dict(values, tau=[1] * 12)):
            with self.assertRaises(ValueError):
                validate_nominal_diagonals(bad)
        parser = argparse.ArgumentParser()
        add_project_args(parser)
        path = Path(__file__).resolve().parents[1] / "config/nominal_weights.yaml"
        actual = nominal_diagonals(parser.parse_args([]))
        for key, _ in WEIGHT_LAYOUT:
            np.testing.assert_allclose(actual[key], values[key])
        override = nominal_diagonals(parser.parse_args(["--nominal-weights", str(path)]))
        self.assertEqual(override, yaml.safe_load(path.read_text()))

    def test_checkpoint_restores_weight_and_observation_contract_and_rejects_model_change(self):
        parser = argparse.ArgumentParser()
        add_project_args(parser)
        args = parser.parse_args(["--history", "3", "--height-size", "0.4", "0.4"])
        args.critic_fusion, args.critic_mpc_trajectories = "temporal", True
        args.action_rate, args.action_rate_weight = "sctr", -0.2
        saved = contract(args)
        self.assertEqual(saved["controller"]["dynamics_model"], "cen")
        # Fixed penalties are saved/restored too, independently of policy weights.
        saved["nominal_diagonals"]["contact"] = [123.] * 12
        saved["nominal_diagonals"]["inactive_grf"] = [.03] * 12
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contract.json"
            path.write_text(json.dumps(saved))
            args.checkpoint = Path(tmp) / "model.pt"
            args.history, args.height_size = 1, [1.6, 1.0]
            args.critic_fusion, args.critic_mpc_trajectories = None, None
            args.action_rate, args.action_rate_weight = None, None
            restore_contract(args)
            self.assertEqual(args.history, 3)
            self.assertEqual(args.height_size, [0.4, 0.4])
            self.assertEqual(args.saved_nominal_diagonals, saved["nominal_diagonals"])
            self.assertEqual(args.critic_fusion, "temporal")
            self.assertTrue(args.critic_mpc_trajectories)
            self.assertEqual((args.action_rate, args.action_rate_weight), ("sctr", -0.2))
            saved["controller"]["model_sha256"] = "different-model"
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                restore_contract(args)

    def test_checkpoint_rejects_old_action_spaces_or_missing_controller(self):
        parser = argparse.ArgumentParser()
        add_project_args(parser)
        args = parser.parse_args([])
        with tempfile.TemporaryDirectory() as tmp:
            args.checkpoint = Path(tmp) / "model.pt"
            path = Path(tmp) / "contract.json"
            for change in ({"schema": 1, "action_names": list(ACTION_NAMES[:24])},
                           {"schema": 2, "action_names": list(ACTION_NAMES) + ["contact.FL.x"] * 12},
                           {"controller": {"dynamics_model": "srbd"}}, {"controller": None},
                           {"nominal_diagonals": {}}):
                saved = contract(args)
                saved.update(change)
                path.write_text(json.dumps(saved))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    restore_contract(args)

    def test_terrain_and_push_flags_round_trip_and_allow_checkpoint_overrides(self):
        parser = argparse.ArgumentParser()
        add_project_args(parser)
        defaults = parser.parse_args([])
        self.assertEqual(selected_terrain_types(defaults), ())
        self.assertIsNone(boxes_angle_option(defaults))
        self.assertFalse(push_enabled(defaults))
        self.assertEqual(terrain_curriculum_options(defaults), (True, 1.0))
        saved = contract(parser.parse_args([
            "--boxes", "--random-rough", "--boxes", "--push", "--no-terrain-curriculum",
            "--terrain-curriculum-speed", "3", "--boxes-angle", "30",
        ]))
        self.assertEqual(saved["terrain_types"], ["boxes", "random_rough"])
        self.assertTrue(saved["push"])
        self.assertFalse(saved["terrain_curriculum"])
        self.assertEqual(saved["terrain_curriculum_speed"], 3.0)
        self.assertEqual(saved["boxes_angle"], 30.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contract.json"
            path.write_text(json.dumps(saved))
            checkpoint = ["--checkpoint", str(path.with_name("model.pt"))]
            args = parser.parse_args(checkpoint)
            restore_contract(args)
            self.assertEqual(selected_terrain_types(args), ("boxes", "random_rough"))
            self.assertTrue(push_enabled(args))
            self.assertEqual(terrain_curriculum_options(args), (False, 3.0))
            self.assertEqual(boxes_angle_option(args), 30.0)
            rough = parser.parse_args([*checkpoint, "--terrain", "rough", "--boxes-angle", "15"])
            restore_contract(rough)
            self.assertEqual(boxes_angle_option(rough), 15.0)
            self.assertTrue(push_enabled(rough))
            override = parser.parse_args([
                *checkpoint, "--pyramid-stairs-inv", "--no-push", "--terrain-curriculum",
                "--terrain-curriculum-speed", "1.5",
            ])
            restore_contract(override)
            self.assertEqual(selected_terrain_types(override), ("pyramid_stairs_inv",))
            self.assertFalse(push_enabled(override))
            self.assertEqual(terrain_curriculum_options(override), (True, 1.5))
            self.assertIsNone(boxes_angle_option(override))

            del saved["terrain_types"], saved["push"], saved["terrain_curriculum"], saved["terrain_curriculum_speed"]
            del saved["boxes_angle"]
            path.write_text(json.dumps(saved))
            legacy = parser.parse_args(checkpoint)
            restore_contract(legacy)
            self.assertEqual(selected_terrain_types(legacy), OPTIONAL_TERRAINS)
            self.assertFalse(push_enabled(legacy))
            self.assertEqual(terrain_curriculum_options(legacy), (True, 1.0))
            self.assertIsNone(boxes_angle_option(legacy))

        for speed in ("0", "-1", "nan", "inf"):
            with self.subTest(speed=speed), self.assertRaisesRegex(ValueError, "--terrain-curriculum-speed"):
                terrain_curriculum_options(parser.parse_args(["--terrain-curriculum-speed", speed]))
        for angle in ("0", "-1", "90", "inf", "nan"):
            with self.subTest(angle=angle), self.assertRaisesRegex(ValueError, "--boxes-angle"):
                boxes_angle_option(parser.parse_args(["--boxes", "--boxes-angle", angle]))

    def test_checkpoint_restores_weight_parameterization_and_legacy_asymmetric_bounds(self):
        parser = argparse.ArgumentParser()
        add_project_args(parser)
        args = parser.parse_args(["--weight-size", "12", "--weight-param", "solp", "--scale-max", "7"])
        saved = contract(args)
        self.assertEqual(len(saved["action_names"]), 11)
        self.assertEqual(len(saved["scale_names"]), 12)
        self.assertNotIn("scale_min", saved)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "contract.json"
            path.write_text(json.dumps(saved))
            restored = argparse.Namespace(checkpoint=path.with_name("model.pt"))
            restore_contract(restored)
            weights = weight_options(restored)
            self.assertEqual((weights.weight_size, weights.weight_param, weights.scale_max), (12, "solp", 7))
            with self.assertRaisesRegex(ValueError, "weight_size"):
                restore_contract(argparse.Namespace(checkpoint=restored.checkpoint, weight_size=48))

            saved.update(action_names=list(ACTION_NAMES), scale_min=1e-5, scale_max=10000.0)
            for schema in (3, 4):
                saved["schema"] = schema
                path.write_text(json.dumps(saved))
                legacy = argparse.Namespace(checkpoint=restored.checkpoint, nominal_weights=None)
                restore_contract(legacy)
                self.assertEqual(legacy.legacy_observations, schema == 3)
                weights = weight_options(legacy)
                self.assertEqual((weights.weight_size, weights.weight_param), (48, "piecewise-log"))
                self.assertEqual((weights.scale_min, weights.scale_max), (1e-5, 10000.0))
                self.assertEqual(contract(legacy)["legacy_scale_min"], 1e-5)

    def test_default_bridge_uses_centroidal_config_and_solver_dimensions(self):
        bridge = BatchedWeightMPC(1, device="cpu")
        self.assertIsInstance(bridge.mpc, CentroidalMPCWrapper)
        self.assertIs(bridge.mpc.config, cfg)
        self.assertEqual(bridge.data.X0.shape, (1, cfg.N + 1, 25))
        self.assertEqual(bridge.data.U0.shape, (1, cfg.N, 24))
        self.assertEqual(set(bridge.nominal), {key for key, _ in WEIGHT_LAYOUT})

    def test_every_diagonal_has_its_own_scale_and_zero_weights_stay_zero(self):
        scales = jnp.arange(1, ACTION_DIM + 1, dtype=jnp.float32)
        nominal = dict(nominal_matrices(cfg.W), pos=cfg.W["pos"].at[0, 0].set(0), rot=cfg.W["rot"].at[2, 2].set(0))
        actual = jax.jit(scale_weights)(nominal, scales)
        start = 0
        for key, size in LAYOUT:
            expected = np.diag(np.diag(nominal[key]) * np.asarray(scales[start:start + size]))
            np.testing.assert_allclose(actual[key], expected)
            self.assertTrue(np.all(np.linalg.eigvalsh(actual[key]) >= 0))
            start += size
        self.assertEqual(float(actual["pos"][0, 0]), 0.0)
        self.assertEqual(float(actual["rot"][2, 2]), 0.0)

    def test_soft_penalties_stay_fixed_under_batched_policy_scales(self):
        nominal = nominal_matrices(cfg.W)
        scales = jnp.stack([jnp.ones(ACTION_DIM), jnp.linspace(.1, 10., ACTION_DIM)])
        actual = jax.jit(jax.vmap(lambda s: scale_weights(nominal, s)))(scales)
        for key, _ in FIXED_LAYOUT:
            np.testing.assert_array_equal(actual[key], jnp.stack([nominal[key]] * 2))
        # Force tracking changes, while the formerly shared inactive penalty does not.
        self.assertFalse(np.array_equal(actual["grf"][0], actual["grf"][1]))

    def test_real_batched_solver_weight_effect_and_masked_reset(self):
        # Exercise the actual centroidal solve and Torch/JAX exchange on CPU as
        # well as CUDA. A short horizon keeps this regression affordable.
        config = SimpleNamespace(**{key: value for key, value in vars(cfg).items() if not key.startswith("__")})
        config.N = 2
        ref = cfg.reference_generator
        ref_args = list(ref.args)
        ref_args[1] = config.N
        config.reference_generator = partial(ref.func, *ref_args, **ref.keywords)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        with patch("mpx_rl.bridge.config_go2", config):
            bridge = BatchedWeightMPC(2, device=device, return_trajectories=True)
        qpos = jnp.concatenate([cfg.p0, cfg.quat0, cfg.q0])
        foot = bridge.mpc.foot_positions(qpos)
        measured = tuple(torch.tensor(np.array(x), device=device).repeat(2, 1)
                         for x in (qpos, jnp.zeros(18), foot))
        commands = torch.tensor([[0.5, 0., 0.]] * 2, device=device)
        scales = torch.ones(2, ACTION_DIM, device=device)
        # Change only the fore-aft velocity penalty for environment 1.
        scales[1, 6] = 4.
        tau, joint_pos_ref, joint_vel_ref = bridge.solve(
            measured, commands, scales, torch.ones(2, dtype=torch.bool, device=device), return_joint_targets=True,
        )
        self.assertTrue(torch.isfinite(tau).all())
        self.assertGreater(joint_vel_ref.abs().max().item(), 1e-4)
        torch.testing.assert_close(joint_pos_ref, measured[0][:, 7:] + cfg.dt * joint_vel_ref)
        self.assertTrue(np.asarray(bridge.data.solver_valid).all())
        X, Y = bridge.trajectories
        self.assertEqual(X.shape, (2, config.N + 1, 25))
        self.assertEqual(Y.shape, (2, config.N, 42))
        self.assertTrue(torch.isfinite(X).all() and torch.isfinite(Y).all())
        torch.testing.assert_close(X[:, 1, 7:19], joint_pos_ref)
        torch.testing.assert_close(Y[:, 0, 6:18], joint_vel_ref)
        np.testing.assert_allclose(np.asarray(bridge.data.X0[:, 0]), X[:, bridge.mpc.shift].cpu().numpy())
        for key, _ in FIXED_LAYOUT:
            np.testing.assert_array_equal(bridge.data.W[key], jnp.stack([bridge.nominal[key]] * 2))
        self.assertGreater((tau[0] - tau[1]).abs().max().item(), 1e-4)
        nominal_vel = float(bridge.nominal["vel"][0, 0])
        np.testing.assert_allclose(np.array(bridge.data.W["vel"][:, 0, 0]), [nominal_vel, 4 * nominal_vel])
        bridge.solve(measured, commands, scales, torch.zeros(2, dtype=torch.bool, device=device))
        bridge.solve(measured, commands, scales, torch.tensor([True, False], device=device))
        np.testing.assert_allclose(np.array(bridge.data.time), [0.02, 0.06], atol=1e-6)
        self.assertEqual(bridge.reset_count.tolist(), [2, 1])
        # Compare the reset environment with a freshly reset environment: no old
        # trajectory, phase, liftoff or dual state may leak across episodes.
        reset_mask = torch.ones(2, dtype=torch.bool, device=device)
        first = bridge.solve(measured, commands, scales, reset_mask)
        second = bridge.solve(measured, commands, scales, reset_mask)
        torch.testing.assert_close(first, second)
        for key, _ in FIXED_LAYOUT:
            np.testing.assert_array_equal(bridge.data.W[key], jnp.stack([bridge.nominal[key]] * 2))

        # A shared linearization point gives a fourfold penalty for twice the
        # change, while the control still comes from the updated weights.
        previous = torch.ones_like(scales)
        previous[:, 6] = 1.5
        current = previous.clone()
        current[:, 6] += torch.tensor([0.125, 0.25], device=device)
        control = bridge.solve(measured, commands, current, reset_mask, previous_scales=previous)
        penalty = bridge.scale_sensitivity_cost
        self.assertTrue(torch.isfinite(penalty).all())
        self.assertGreater(penalty[0].item(), 0.)
        torch.testing.assert_close(penalty[1], 4 * penalty[0])
        bridge.solve(measured, commands, current, reset_mask, previous_scales=current)
        torch.testing.assert_close(bridge.scale_sensitivity_cost, torch.zeros_like(penalty))
        torch.testing.assert_close(control, bridge.solve(measured, commands, current, reset_mask))

        def state_only_solve(reference, parameter, weights, state, X, U, V):
            return X.at[:, 2].add(weights["pos"][2, 2]), U, V

        weights_from_scales = partial(scale_weights, bridge.nominal)
        unit_scales = jnp.ones(ACTION_DIM)
        delta_scales = jnp.zeros_like(unit_scales).at[2].set(0.125)
        weight_update = jax.jvp(weights_from_scales, (unit_scales,), (delta_scales,))
        data = bridge.mpc.make_data().replace(W=weights_from_scales(unit_scales + delta_scales))
        command = jnp.array([0.5, 0., 0., 0., 0., 0., cfg.robot_height])
        with patch.object(bridge.mpc, "_solve", state_only_solve):
            _, (_, penalty) = bridge.mpc.run(data, bridge.mpc.initial_state, command, weight_update=weight_update)
        self.assertEqual(float(penalty), 0.0)

        # All 48 learned state/input channels affect the actual objective.
        state = bridge.mpc.solver_state(bridge.mpc.initial_state)
        control = jnp.linspace(0.1, 1.0, 24)
        reference = {"p": jnp.ones((3, 3)), "quat": jnp.tile(jnp.array([0.5, 0.5, 0.5, 0.5]), (3, 1)),
                     "q": jnp.zeros((3, 12)), "dp": jnp.ones((3, 3)), "omega": jnp.ones((3, 3)),
                     "contact": jnp.ones((3, 4)), "grf": jnp.zeros((3, 12)), "foot": jnp.ones((3, 12))}
        reference["q"] = reference["q"].at[:].set(cfg.q0 + 0.1)
        sensitivity = jax.jit(jax.grad(lambda s: bridge.mpc.cost(
            scale_weights(bridge.nominal, s), reference, state, control, 0)))(jnp.ones(ACTION_DIM))
        self.assertTrue(np.isfinite(sensitivity).all())
        self.assertTrue((np.asarray(sensitivity) > 0).all(), np.asarray(sensitivity))

        # Unit scales preserve the original controller's nominal objective.
        original = bridge.mpc.cost(cfg.W, reference, state, control, 0)
        updated = bridge.mpc.cost(scale_weights(bridge.nominal, jnp.ones(ACTION_DIM)),
                                  reference, state, control, 0)
        np.testing.assert_allclose(updated, original)

        # With only soft residuals excited (foot error + forces at swing feet),
        # neither their value nor force curvature may depend on the policy.
        fixed_reference = {"p": jnp.tile(state[:3], (3, 1)), "quat": jnp.tile(state[3:7], (3, 1)),
                           "q": jnp.tile(state[7:19], (3, 1)), "dp": jnp.zeros((3, 3)),
                           "omega": jnp.zeros((3, 3)), "contact": jnp.zeros((3, 4)),
                           "grf": jnp.zeros((3, 12)), "foot": jnp.tile(foot + .01, (3, 1))}
        fixed_control = jnp.concatenate([jnp.zeros(12), jnp.linspace(.1, 1., 12)])
        cost = lambda s: bridge.mpc.cost(scale_weights(bridge.nominal, s), fixed_reference,
                                       state, fixed_control, 0)
        scales = jnp.linspace(.1, 10., ACTION_DIM)
        value, gradient = jax.jit(jax.value_and_grad(cost))(scales)
        self.assertGreater(float(value), 0.)
        np.testing.assert_allclose(value, cost(jnp.ones(ACTION_DIM)))
        np.testing.assert_array_equal(gradient, 0.)
        force_curvature = jax.jit(lambda s: bridge.mpc.hessian_approx(
            scale_weights(bridge.nominal, s), fixed_reference, state, fixed_control, 0)[1][12:, 12:])
        expected = np.asarray(bridge.nominal["inactive_grf"])
        np.testing.assert_allclose(force_curvature(scales), expected, atol=1e-7)
        np.testing.assert_allclose(force_curvature(jnp.ones(ACTION_DIM)), expected, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
