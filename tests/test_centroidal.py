"""Centroidal momentum, integration and functional MPC regression checks.

Run with: JAX_PLATFORMS=cpu python -m unittest discover -s tests -p test_centroidal.py
"""

from functools import partial
from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from mpx.config import config_go2
from mpx.utils import models
from mpx.utils.mpc_wrapper_cen import CentroidalMPCWrapper


class CentroidalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A short horizon exercises the real solver while keeping CPU tests small.
        config = SimpleNamespace(**{k: v for k, v in vars(config_go2).items() if not k.startswith('__')})
        config.N = 2
        ref_gen = config.reference_generator
        args = list(ref_gen.args)
        args[1] = config.N
        config.reference_generator = partial(ref_gen.func, *args, **ref_gen.keywords)
        cls.config = config
        cls.mpc = CentroidalMPCWrapper(config, limited_memory=True)
        cls.qpos = jnp.concatenate([config.p0, config.quat0, config.q0])
        cls.foot = cls.mpc.foot_positions(cls.qpos)
        cls.measurement = cls.mpc.initial_state.at[cls.mpc.foot_slice].set(cls.foot)
        cls.state = cls.mpc.solver_state(cls.measurement)
        cls.step = staticmethod(jax.jit(cls.mpc.dynamics))

    def test_momentum_and_velocity_match_native_mujoco(self):
        model = self.mpc.model
        data = mujoco.MjData(model)
        # Rotate/translate the base and articulate the joints to test both frames
        # and dependence on the full configuration, rather than nominal inertia.
        for angle in (0.0, 0.7):
            data.qpos = np.asarray(self.qpos)
            data.qpos[:3] += [1.1, -0.2, 0.1]
            data.qpos[3:7] = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
            data.qpos[7:] += np.linspace(-0.15, 0.15, self.config.n_joints)
            data.qvel = np.linspace(-0.2, 0.3, model.nv)
            mujoco.mj_forward(model, data)
            mujoco.mj_subtreeVel(model, data)
            _, matrix = models.centroidal_kinematics(model, self.mpc.mjx_model, jnp.asarray(data.qpos))
            momentum = matrix @ data.qvel
            expected = np.concatenate([
                model.body_subtreemass[1] * data.subtree_linvel[1], data.subtree_angmom[1],
            ])
            np.testing.assert_allclose(momentum, expected, atol=2e-6, rtol=2e-5)
            velocity = models.centroidal_velocity(matrix, momentum, jnp.asarray(data.qvel[6:]))
            np.testing.assert_allclose(velocity, data.qvel, atol=2e-6, rtol=2e-5)

    def test_freefall_masks_all_swing_forces(self):
        control = jnp.arange(self.config.n_joints + 12, dtype=jnp.float32)
        control = control.at[:self.config.n_joints].set(0)
        parameter = jnp.zeros((1, 4))
        result = self.step(self.state, control, 0, parameter=parameter)
        mass = self.mpc.model.body_subtreemass[1]
        np.testing.assert_allclose(result[-6:-3], mass * self.mpc.model.opt.gravity * self.config.dt, atol=1e-6)
        np.testing.assert_allclose(result[-3:], 0, atol=1e-7)
        np.testing.assert_allclose(result[2], self.state[2] - 9.81 * self.config.dt**2, atol=1e-7)
        np.testing.assert_allclose(result[7:19], self.state[7:19], atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(result[3:7]), 1, atol=1e-7)

    def test_contact_wrench_and_joint_integration(self):
        control = jnp.zeros(self.config.n_joints + 12).at[:12].set(0.2)
        forces = jnp.array([[2., -3., 20.], [100., 30., 40.], [-4., 2., 30.], [20., 50., 60.]])
        control = control.at[12:].set(forces.reshape(-1))
        parameter = jnp.array([[1., 0., 1., 0.]])
        result = self.step(self.state, control, 0, parameter=parameter)
        native = mujoco.MjData(self.mpc.model)
        native.qpos = np.asarray(self.qpos)
        mujoco.mj_forward(self.mpc.model, native)
        feet = native.geom_xpos[self.mpc.contact_id]
        active = np.asarray(forces) * np.asarray(parameter[0, :, None])
        expected_force = active.sum(axis=0) + self.mpc.model.body_subtreemass[1] * self.mpc.model.opt.gravity
        expected_moment = np.cross(feet - native.subtree_com[1], active).sum(axis=0)
        np.testing.assert_allclose(result[-6:], self.config.dt * np.r_[expected_force, expected_moment], atol=2e-6)
        np.testing.assert_allclose(result[7:19], self.state[7:19] + 0.2 * self.config.dt, atol=1e-7)

    def test_dynamics_jacobians_are_finite_and_inactive_forces_have_no_effect(self):
        control = jnp.zeros(24)
        parameter = jnp.array([[1., 0., 1., 0.]])
        dx, du = jax.jit(jax.jacfwd(self.mpc.dynamics, argnums=(0, 1)))(
            self.state, control, 0, parameter,
        )
        self.assertTrue(np.isfinite(dx).all())
        self.assertTrue(np.isfinite(du).all())
        np.testing.assert_array_equal(du[:, 15:18], 0)
        np.testing.assert_array_equal(du[:, 21:24], 0)

    def test_jitted_batched_reset_uses_measured_momentum(self):
        qpos = jnp.stack([self.qpos, self.qpos.at[0].add(1)])
        qvel = jnp.zeros((2, 18)).at[1, 0].set(0.3).at[1, 7].set(0.1)
        foot = jnp.stack([self.foot, self.foot + jnp.tile(jnp.array([1, 0, 0]), 4)])
        data = jax.vmap(lambda _: self.mpc.make_data())(jnp.arange(2))
        data = jax.jit(jax.vmap(self.mpc.reset))(data, qpos, qvel, foot)
        self.assertEqual(data.X0.shape, (2, self.config.N + 1, 25))
        self.assertEqual(data.U0.shape, (2, self.config.N, 24))
        self.assertEqual(data.V0.shape, data.X0.shape)
        np.testing.assert_allclose(data.X0[:, 0, :19], qpos)
        np.testing.assert_allclose(data.liftoff, foot)
        np.testing.assert_allclose(data.X0[0, 0, -6:], 0)
        self.assertGreater(float(jnp.linalg.norm(data.X0[1, 0, -6:])), 0)

    def test_srbd_style_torques_match_native_mujoco(self):
        control = jnp.zeros(24).at[:12].set(0.02)
        control = control.at[12:].set(jnp.tile(jnp.array([0.1, -0.2, 2.0]), 4))
        qvel = jnp.linspace(-0.03, 0.04, self.mpc.model.nv)
        measurement = self.measurement.at[self.mpc.qvel_slice].set(qvel)
        foot_ref = self.foot + jnp.tile(jnp.array([0.002, -0.001, 0.003]), 4)
        foot_velocity = jnp.tile(jnp.array([0.01, -0.02, 0.03]), 4)
        reference = {'foot': jnp.stack([foot_ref, foot_ref + self.config.dt * foot_velocity])}
        output = jax.jit(self.mpc.control_output)

        native = mujoco.MjData(self.mpc.model)
        native.qpos = np.asarray(self.qpos)
        native.qvel = np.asarray(qvel)
        mujoco.mj_forward(self.mpc.model, native)
        mass_matrix = np.empty((self.mpc.model.nv, self.mpc.model.nv))
        mujoco.mj_fullM(self.mpc.model, mass_matrix, native.qM)
        jacobians = []
        for geom_id in self.mpc.contact_id:
            jacobian = np.empty((3, self.mpc.model.nv))
            mujoco.mj_jacGeom(self.mpc.model, native, jacobian, None, geom_id)
            jacobians.append(jacobian)
        jacobian = np.concatenate(jacobians)
        foot = native.geom_xpos[self.mpc.contact_id].reshape(-1)
        action = (
            500.0 * (np.asarray(foot_ref) - foot)
            + 20.0 * (np.asarray(foot_velocity) - jacobian @ native.qvel)
        )
        swing_torque = (
            native.qfrc_bias + mass_matrix @ np.linalg.pinv(jacobian) @ action
            + jacobian.T @ action
        )[6:]
        for contact in ([1., 1., 1., 1.], [1., 0., 1., 0.], [0., 0., 0., 0.]):
            with self.subTest(contact=contact):
                mask = np.repeat(contact, 3)
                stance_torque = -(jacobian.T @ (np.asarray(control[12:]) * mask))[6:]
                expected = np.clip(
                    stance_torque * mask + swing_torque * (1 - mask),
                    self.config.min_torque, self.config.max_torque,
                )
                actual = output(
                    measurement, self.mpc.initial_X0, control[None, :],
                    reference, jnp.array([contact]),
                )
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    def test_jitted_batched_mpc_returns_finite_bounded_torques(self):
        data = jax.vmap(lambda _: self.mpc.make_data())(jnp.arange(2))
        measurements = jnp.stack([self.measurement, self.measurement])
        command = jnp.tile(jnp.array([0., 0., 0., 0., 0., 0., self.config.robot_height]), (2, 1))
        updated, tau = jax.jit(jax.vmap(self.mpc.run))(data, measurements, command)
        self.assertEqual(tau.shape, (2, self.config.n_joints))
        for value in (updated.X0, updated.U0, updated.V0, tau):
            self.assertTrue(np.isfinite(value).all())
        # Require the solve to change the seed, rather than silently falling back.
        self.assertGreater(float(jnp.linalg.norm(updated.U0[..., self.config.n_joints:])), 1.0)
        self.assertGreater(float(jnp.linalg.norm(updated.U0[..., :self.config.n_joints])), 1e-5)
        self.assertTrue(np.asarray(updated.solver_valid).all())
        self.assertTrue((np.abs(tau) <= self.config.max_torque).all())
        np.testing.assert_allclose(updated.time, 1 / self.config.mpc_frequency)

    def test_terminal_cost_does_not_depend_on_padded_control(self):
        data = self.mpc.make_data()
        command = jnp.array([0., 0., 0., 0., 0., 0., self.config.robot_height])
        reference, _, _ = self.mpc._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=self.measurement, foot=self.foot, input=command,
            liftoff=self.foot, contact=jnp.ones(4), current_time=data.time,
        )
        terminal = partial(self.mpc.cost, data.W, reference, self.state, t=self.config.N)
        zero_cost = terminal(jnp.zeros(24))
        np.testing.assert_allclose(terminal(jnp.arange(24, dtype=jnp.float32)), zero_cost)
        np.testing.assert_array_equal(jax.grad(terminal)(jnp.zeros(24)), 0)

    def test_stance_foot_slip_is_penalized(self):
        measurement = self.measurement.at[self.mpc.qvel_slice.start].set(0.2)
        state = self.mpc.solver_state(measurement)
        data = self.mpc.make_data()
        command = jnp.array([0., 0., 0., 0., 0., 0., self.config.robot_height])
        reference, _, _ = self.mpc._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=self.measurement, foot=self.foot, input=command,
            liftoff=self.foot, contact=jnp.ones(4), current_time=data.time,
        )
        # Isolate kinematic foot tracking from momentum and force costs.
        weights = {key: jnp.zeros_like(value) for key, value in data.W.items()}
        weights['contact'] = data.W['contact']
        reference = dict(reference, foot=jnp.tile(self.foot, (self.config.N + 1, 1)))
        cost = jax.jit(self.mpc.cost)
        swing = cost(weights, dict(reference, contact=jnp.zeros_like(reference['contact'])),
                     state, jnp.zeros(24), 0)
        stance = cost(weights, dict(reference, contact=jnp.ones_like(reference['contact'])),
                      state, jnp.zeros(24), 0)
        self.assertGreater(float(stance - swing), 100.0)

    def test_nonfinite_solver_result_retains_scheduled_support(self):
        original_solve = self.mpc._solve
        self.mpc._solve = lambda reference, parameter, W, state, X, U, V: (
            jnp.full_like(X, jnp.nan), jnp.full_like(U, jnp.inf), jnp.full_like(V, jnp.nan),
        )
        try:
            command = jnp.array([0., 0., 0., 0., 0., 0., self.config.robot_height])
            data, tau = jax.jit(self.mpc.run)(self.mpc.make_data(), self.measurement, command)
        finally:
            self.mpc._solve = original_solve
        np.testing.assert_allclose(data.X0[:, 7:19], jnp.tile(self.state[7:19], (self.config.N + 1, 1)))
        np.testing.assert_array_equal(data.U0[:, :12], 0)
        self.assertGreater(float(jnp.linalg.norm(data.U0[:, 12:])), 1.0)
        self.assertFalse(bool(data.solver_valid))
        np.testing.assert_array_equal(data.V0, 0)
        self.assertTrue(np.isfinite(tau).all())
        self.assertTrue((np.abs(tau) <= self.config.max_torque).all())

    def test_gauss_newton_curvature_is_finite_psd_and_terminal_control_is_unused(self):
        data = self.mpc.make_data()
        command = jnp.array([0.2, 0., 0., 0., 0., 0., self.config.robot_height])
        reference, _, _ = self.mpc._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=self.measurement, foot=self.foot, input=command,
            liftoff=self.foot, contact=jnp.ones(4), current_time=data.time,
        )
        curvature = jax.jit(self.mpc.hessian_approx)
        for t in (0, self.config.N):
            Q, R, M = curvature(data.W, reference, self.state, jnp.zeros(24), t)
            H = np.block([[Q, M], [M.T, R]])
            self.assertTrue(np.isfinite(H).all())
            np.testing.assert_allclose(H, H.T, atol=2e-4)
            eigenvalues = np.linalg.eigvalsh(H)
            self.assertGreater(float(eigenvalues.min()), -1e-6 * float(eigenvalues.max()))
            if t == self.config.N:
                np.testing.assert_array_equal(R, 0)
                np.testing.assert_array_equal(M, 0)

    def test_fddp_solver_returns_finite_trajectories(self):
        config = SimpleNamespace(**vars(self.config))
        config.solver_mode = 'fddp'
        mpc = CentroidalMPCWrapper(config, limited_memory=True)
        data = mpc.make_data()
        command = jnp.array([0., 0., 0., 0., 0., 0., config.robot_height])
        reference, parameter, _ = mpc._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=self.measurement, foot=self.foot, input=command,
            liftoff=self.foot, contact=jnp.ones(4), current_time=data.time,
        )
        X, U, V = mpc._solve(reference, parameter, data.W, self.state, data.X0, data.U0, data.V0)
        self.assertEqual(X.shape, (config.N + 1, 25))
        self.assertEqual(U.shape, (config.N, 24))
        for value in (X, U, V):
            self.assertTrue(np.isfinite(value).all())


if __name__ == '__main__':
    unittest.main()
