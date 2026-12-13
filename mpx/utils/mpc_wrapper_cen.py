"""Articulated centroidal MPC with the measured-state API of whole-body MPC."""

from functools import partial
from dataclasses import fields

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx

from mpx.utils import models, mpc_utils, objectives
from mpx.utils.mpc_wrapper import MPCData, MPCWrapper as BaseMPCWrapper, build_solver_step


class CentroidalMPCData(MPCData):
    solver_valid: jax.Array


class CentroidalMPCWrapper(BaseMPCWrapper):
    """Optimize joint speeds and contact forces, then return joint torques.

    ``run(data, x0, command, contact=None)`` accepts the config's whole-body
    measured state. Solver states are [qpos, world linear momentum, world angular
    momentum about the CoM] (25 entries for 12 joints). Solver controls are
    [joint velocities, FL/FR/RL/RR world foot forces] (24 entries for 12 joints).
    With ``return_joint_targets=True``, the output is ``(torque, q_ref, dq_ref)``.
    Both make_data/reset/run and the inherited foot_positions support the same
    caller flow as MPCWrapper; reset and run can be composed with jit and vmap.
    """

    # Y = generalized velocities, foot positions and active world contact forces.
    @property
    def output_dim(self):
        return 6 + self.config.n_joints + 6 * self.config.n_contact

    def __init__(self, config, limited_memory=False):
        if config.n_contact != 4 or len(config.body_name) != 4:
            raise ValueError("CentroidalMPCWrapper requires four quadruped contacts and bodies")
        super().__init__(config, limited_memory)
        if (self.model.nq != 7 + config.n_joints
                or self.model.nv != 6 + config.n_joints
                or self.model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
                or self.model.jnt_bodyid[0] != 1):
            raise ValueError("CentroidalMPCWrapper requires one floating-base robot rooted at body 1")
        if any(idx < 0 for idx in self.contact_id + self.body_id):
            raise ValueError("Centroidal contact_frame/body_name entries must exist in the model")
        self._ref_gen = partial(
            mpc_utils.reference_generator_cen, self._ref_gen, self.model, self.mjx_model,
        )
        self.shift = min(self.shift, config.N)
        self.dynamics = partial(
            models.quadruped_centroidal_dynamics,
            self.model, self.mjx_model, self.contact_id, config.n_joints, config.dt,
        )
        self.foot_tracking_frame = getattr(config, "foot_tracking_frame", "world")
        if self.foot_tracking_frame not in ("world", "body"):
            raise ValueError("foot_tracking_frame must be 'world' or 'body'")
        self.cost = partial(
            objectives.quadruped_centroidal_obj,
            self.model, self.mjx_model, self.contact_id, config.n_joints, config.N,
            foot_tracking_frame=self.foot_tracking_frame,
        )
        self.hessian_approx = partial(
            objectives.quadruped_centroidal_hessian_gn,
            self.model, self.mjx_model, self.contact_id, config.n_joints, config.N,
            foot_tracking_frame=self.foot_tracking_frame,
        )
        # self.hessian_approx = None
        self.solver_mode, solve = build_solver_step(
            config, self.cost, self.dynamics, self.hessian_approx, limited_memory,
        )
        self._solve = jax.jit(solve)
        self.initial_X0 = jnp.tile(self.solver_state(self.initial_state), (config.N + 1, 1))
        support = -self.mjx_model.body_subtreemass[1] * self.mjx_model.opt.gravity / 4
        self.initial_U0 = jnp.tile(
            jnp.concatenate([jnp.zeros(config.n_joints), jnp.tile(support, 4)]),
            (config.N, 1),
        )
        self.initial_V0 = jnp.zeros_like(self.initial_X0)
        # Terrain orientation needs a nondegenerate support polygon even before
        # the caller's first reset. Zero liftoff points produce NaN references.
        self.initial_liftoff = self.initial_state[self.foot_slice]
        self._whole_body_interface = partial(
            mpc_utils.whole_body_interface,
            self.model, self.mjx_model, self.contact_id, self.body_id,
            config.mpc_frequency,
            jnp.eye(3 * config.n_contact) * getattr(config, 'cen_foot_kp', 500.0),
            jnp.eye(3 * config.n_contact) * getattr(config, 'cen_foot_kd', 20.0),
        )

    def make_data(self):
        data = super().make_data()
        return CentroidalMPCData(
            **{field.name: getattr(data, field.name) for field in fields(data)},
            solver_valid=jnp.asarray(True),
        )

    def solver_state(self, measured_state, *, momentum_matrix=None):
        """Convert measured generalized velocities to centroidal momentum."""
        qpos = measured_state[self.qpos_slice]
        if momentum_matrix is None:
            _, momentum_matrix = models.centroidal_kinematics(self.model, self.mjx_model, qpos)
        return jnp.concatenate([qpos, momentum_matrix @ measured_state[self.qvel_slice]])

    def reset(self, data, qpos, qvel, foot):
        qpos, qvel = jnp.ravel(qpos), jnp.ravel(qvel)
        _, momentum_matrix = models.centroidal_kinematics(self.model, self.mjx_model, qpos)
        state = jnp.concatenate([qpos, momentum_matrix @ qvel])
        return data.replace(
            X0=jnp.tile(state, (self.config.N + 1, 1)),
            U0=self.initial_U0, V0=self.initial_V0,
            time=jnp.asarray(0.0, dtype=data.time.dtype),
            contact_time=self.config.timer_t, liftoff=jnp.ravel(foot),
            solver_valid=jnp.asarray(True),
        )

    def control_output(self, x0, X, U, reference, parameter):
        """Convert world foot forces to joint torques as in the SRBD controller."""
        del X
        contact_now = parameter[0, :4]
        grf = U[0, self.config.n_joints:] * jnp.repeat(contact_now, 3)
        foot_velocity = (reference['foot'][1] - reference['foot'][0]) / self.config.dt
        torque, _ = self._whole_body_interface(
            x0[self.qpos_slice], x0[self.qvel_slice], grf,
            reference['foot'][0], foot_velocity, contact_now,
        )
        return jnp.clip(torque, self.config.min_torque, self.config.max_torque)

    def _output_trajectory(self, X, U, parameter):
        def output(state, control, contacts):
            qpos = state[self.qpos_slice]
            data, matrix = models.centroidal_kinematics(self.model, self.mjx_model, qpos)
            velocity = models.centroidal_velocity(matrix, state[qpos.size:], control[:self.config.n_joints])
            feet = data.geom_xpos[jnp.asarray(self.contact_id)].ravel()
            forces = control[self.config.n_joints:] * jnp.repeat(contacts, 3)
            return jnp.concatenate((velocity, feet, forces))

        return jax.vmap(output)(X[:-1], U, parameter[:self.config.N, :self.config.n_contact])

    def run(self, data, x0, input, contact=None, *, return_joint_targets=False, return_trajectories=False,
            weight_update=None):
        """Optionally pair the control with unshifted `(X, Y)` from this solve.

        Y contains 6 base and 12 joint velocities, 12 foot positions, and 12
        stance-masked foot forces per stage. Invalid plans yield zero trajectories.
        With weight_update=(previous_weights, delta_weights), also return the
        quadratic cost of the SQP input change linearized at the previous
        weights with the current MPC problem held fixed.
        """
        contact = self.default_contact if contact is None else jnp.asarray(contact)
        current_time = data.time + jnp.asarray(1 / self.mpc_frequency, dtype=data.time.dtype)
        _, contact_time = self._timer_run(
            data.duty_factor, data.step_freq, data.contact_time, 1 / self.mpc_frequency,
        )
        _, momentum_matrix = models.centroidal_kinematics(
            self.model, self.mjx_model, x0[self.qpos_slice],
        )
        reference, parameter, liftoff = self._ref_gen(
            duty_factor=data.duty_factor, step_freq=data.step_freq,
            step_height=data.step_height, t_timer=data.contact_time,
            x=x0, foot=x0[self.foot_slice], input=input, liftoff=data.liftoff,
            contact=contact, current_time=current_time, momentum_matrix=momentum_matrix,
        )
        state = self.solver_state(x0, momentum_matrix=momentum_matrix)
        # Seed the first solve with the scheduled gravity-support forces. Zero
        # forces produce a freefall trajectory before the first SQP update.
        support_U = jnp.concatenate([
            jnp.zeros((self.config.N, self.config.n_joints)), reference['grf'][:-1],
        ], axis=1)
        initial_U = jnp.where(data.time == 0, support_U, data.U0)

        def solve(weights):
            return self._solve(reference, parameter, weights, state, data.X0, initial_U, data.V0)

        if weight_update is not None:
            previous_weights, delta_weights = weight_update

            def solve_inputs(weights):
                X, U, V = solve(weights)
                return U, (X, V)

            prev_U, dU, (prev_X, prev_V) = jax.jvp(
                solve_inputs, (previous_weights,), (delta_weights,), has_aux=True,
            )
            sensitivity_cost = objectives.quadruped_centroidal_input_quadratic(
                self.model, self.mjx_model, self.contact_id, self.config.n_joints, self.config.N,
                previous_weights, reference, prev_X, prev_U, dU,
                foot_tracking_frame=self.foot_tracking_frame,
            )
            prev_valid = jnp.all(jnp.isfinite(prev_X)) & jnp.all(jnp.isfinite(prev_U)) & jnp.all(jnp.isfinite(prev_V))
            sensitivity_cost = jnp.where(prev_valid, sensitivity_cost, jnp.nan)

        X, U, V = solve(data.W)
        valid = jnp.all(jnp.isfinite(X)) & jnp.all(jnp.isfinite(U)) & jnp.all(jnp.isfinite(V))
        X, U, V = jax.lax.cond(
            valid, lambda: (X, U, V),
            lambda: (jnp.tile(state, (self.config.N + 1, 1)),
                     support_U, self.initial_V0),
        )
        # Keep the first warm-start step consistent with the applied control.
        next_state = self.dynamics(state, U[0], 0, parameter)
        X = X.at[1].set(next_state)
        tau = self.control_output(x0, X, U, reference, parameter)

        if return_trajectories:
            Y = self._output_trajectory(X, U, parameter)
            plan_valid = valid & jnp.all(jnp.isfinite(X)) & jnp.all(jnp.isfinite(Y))
            trajectories = (jnp.where(plan_valid, X, 0), jnp.where(plan_valid, Y, 0))

        def shift(trajectory):
            return jnp.concatenate([
                trajectory[self.shift:],
                jnp.repeat(trajectory[-1:], self.shift, axis=0),
            ], axis=0)

        data = data.replace(
            time=current_time, contact_time=contact_time, liftoff=liftoff,
            X0=shift(X), U0=shift(U), V0=shift(V),
            solver_valid=valid,
        )
        control = tau
        if return_joint_targets:
            # Take the joint references at the first step before shifting the horizon.
            n_joints = self.config.n_joints
            control = (tau, next_state[7:7 + n_joints], U[0, :n_joints])
        if return_trajectories:
            control = (control, trajectories)
        if weight_update is not None:
            control = (control, sensitivity_cost)
        return data, control


CENMPCWrapper = CentroidalMPCWrapper
MPCWrapper = CentroidalMPCWrapper
