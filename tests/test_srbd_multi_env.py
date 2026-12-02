"""Regression checks for SRBD's measured-state and batched solver interfaces.

Run with: JAX_PLATFORMS=cpu python -m unittest discover -s tests
"""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from mpx.config import config_go2 as config
from mpx.utils.mpc_wrapper_srbd import SRBDMPCWrapper


class SRBDMultiEnvTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mpc = SRBDMPCWrapper(config, limited_memory=True)
        qpos = jnp.concatenate([config.p0, config.quat0, config.q0])
        foot = cls.mpc.foot_positions(qpos)
        cls.measurement = cls.mpc.initial_state.at[cls.mpc.foot_slice].set(foot)
        cls.qpos = jnp.stack([qpos, qpos.at[0].add(1.0)])
        cls.qvel = jnp.zeros((2, 6 + config.n_joints)).at[1, 0].set(0.1)
        cls.foot = jnp.stack([foot, foot + jnp.tile(jnp.array([1.0, 0.0, 0.0]), 4)])

    def reset_batch(self):
        data = jax.vmap(lambda _: self.mpc.make_data())(jnp.arange(2))
        return jax.jit(jax.vmap(self.mpc.reset))(
            data, self.qpos, self.qvel, self.foot,
        )

    def test_reset_extracts_base_state_and_keeps_environments_independent(self):
        data = self.reset_batch()
        self.assertEqual(data.X0.shape, (2, config.N + 1, 13))
        self.assertEqual(data.U0.shape, (2, config.N, 12))
        self.assertEqual(data.V0.shape, data.X0.shape)
        np.testing.assert_allclose(data.X0[:, 0, :7], self.qpos[:, :7])
        np.testing.assert_allclose(data.X0[:, 0, 7:], self.qvel[:, :6])
        np.testing.assert_allclose(data.liftoff, self.foot)

    def test_dynamics_accepts_solver_parameter_keyword_and_returns_13_states(self):
        # Zero contact forces must produce free fall, including with vmap/jit.
        state = self.mpc.solver_state(self.measurement)
        parameter = jnp.concatenate([jnp.zeros((1, 4)), self.foot[:1]], axis=1)
        step = jax.jit(jax.vmap(
            lambda x: self.mpc.dynamics(x, jnp.zeros(12), 0, parameter=parameter),
        ))
        result = step(jnp.stack([state, state]))
        self.assertEqual(result.shape, (2, 13))
        np.testing.assert_allclose(result[:, 9], -9.81 * config.dt, rtol=1e-6)
        np.testing.assert_allclose(
            result[:, 2], config.p0[2] - 9.81 * config.dt**2, rtol=1e-6,
        )

    def test_jitted_batched_mpc_returns_finite_joint_torques(self):
        data = self.reset_batch()
        measurement = jnp.tile(self.measurement, (2, 1))
        measurement = measurement.at[:, self.mpc.qpos_slice].set(self.qpos)
        measurement = measurement.at[:, self.mpc.qvel_slice].set(self.qvel)
        measurement = measurement.at[:, self.mpc.foot_slice].set(self.foot)
        command = jnp.tile(jnp.array([0., 0., 0., 0., 0., 0., config.robot_height]), (2, 1))
        updated, tau = jax.jit(jax.vmap(self.mpc.run))(data, measurement, command)
        self.assertEqual(tau.shape, (2, config.n_joints))
        for value in (updated.X0, updated.U0, updated.V0, tau):
            self.assertTrue(np.isfinite(value).all())
        self.assertTrue((np.abs(tau) <= config.max_torque).all())
        np.testing.assert_allclose(updated.time, 1 / config.mpc_frequency)


if __name__ == "__main__":
    unittest.main()
