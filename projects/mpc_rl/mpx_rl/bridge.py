"""Pure batched centroidal solves, DLPack exchange and masked warm-start resets."""

import jax
import jax.numpy as jnp
import numpy as np
import torch
import mujoco
from time import perf_counter
from pathlib import Path

from mpx.config import config_go2_cen as config_go2
from mpx.utils.mpc_wrapper_cen import CentroidalMPCWrapper
from .weights import LAYOUT, nominal_matrices, scale_weights, validate_nominal_diagonals


class BatchedWeightMPC:
    def __init__(self, num_envs, nominal_diagonals=None, device="cuda:0", *, return_trajectories=False):
        cache = Path(__file__).resolve().parents[3] / "jax_cache" / "mpc_rl"
        jax.config.update("jax_compilation_cache_dir", str(cache))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        self.mpc = CentroidalMPCWrapper(config_go2, limited_memory=True)
        self.nominal = nominal_matrices(config_go2.W)
        if nominal_diagonals is not None:
            validate_nominal_diagonals(nominal_diagonals)
            self.nominal = {key: jnp.diag(jnp.asarray(nominal_diagonals[key], dtype=jnp.float32)) for key, _ in LAYOUT}
        initial = self.mpc.make_data().replace(W=self.nominal)
        self.data = jax.vmap(lambda _: initial)(jnp.arange(num_envs))
        self.reset_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.solve_calls = 0
        self.last_solve_ms = 0.0
        self.solver_valid = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.scale_sensitivity_cost = None
        self.return_trajectories = return_trajectories
        self.trajectory_shapes = (initial.X0.shape, (config_go2.N, self.mpc.output_dim))
        self.trajectories = (tuple(torch.zeros((num_envs, *shape), device=device)
                                   for shape in self.trajectory_shapes) if return_trajectories else None)

        def reset_one(data, qpos, qvel, foot, reset):
            return jax.lax.cond(reset, lambda: self.mpc.reset(data, qpos, qvel, foot), lambda: data)

        def weights_from_scales(scales):
            return scale_weights(self.nominal, scales)

        def solve_one(data, qpos, qvel, foot, command, scales, previous_scales=None):
            measured = (self.mpc.initial_state.at[self.mpc.qpos_slice].set(qpos)
                        .at[self.mpc.qvel_slice].set(qvel).at[self.mpc.foot_slice].set(foot))
            # Commands are body/yaw-frame velocities, as expected by reference_generator.
            inp = jnp.array([command[0], command[1], 0., 0., 0., command[2], config_go2.robot_height])
            data = data.replace(W=weights_from_scales(scales))
            weight_update = None
            if previous_scales is not None:
                # Propagate Δs into the cost matrices, including zero tangents for fixed costs.
                weight_update = jax.jvp(weights_from_scales, (previous_scales,), (scales - previous_scales,))
            data, output = self.mpc.run(data, measured, inp, return_joint_targets=True,
                                        return_trajectories=return_trajectories, weight_update=weight_update)
            if previous_scales is not None:
                control, cost = output
                output = (control, jnp.where(jnp.any(scales != previous_scales), cost, 0.0))
            return data, output

        self._reset = jax.jit(jax.vmap(reset_one))
        self._solve = jax.jit(jax.vmap(solve_one))

    def solve(self, measurements, commands, scales, reset_mask, *, return_joint_targets=False, previous_scales=None):
        """Return control and populate scale_sensitivity_cost when previous_scales is supplied."""
        started = perf_counter()
        # Keep all producer tensors alive until JAX finishes; exchange stays on GPU.
        inputs = (*measurements, commands, scales, reset_mask)
        if previous_scales is not None:
            inputs += (previous_scales,)
        tensors = [x.detach().contiguous() for x in inputs]
        qpos, qvel, feet, cmd, scale, mask, *previous = [jax.dlpack.from_dlpack(x) for x in tensors]
        self.data = self._reset(self.data, qpos, qvel, feet, mask)
        self.data, control = self._solve(self.data, qpos, qvel, feet, cmd, scale, *previous)
        cost = None
        if previous_scales is not None:
            control, cost = control
        trajectories = None
        if self.return_trajectories:
            control, trajectories = control
        output = control if return_joint_targets else control[0]
        jax.block_until_ready((output, trajectories, cost, self.data.solver_valid))
        # The controller may already have substituted a finite support plan.
        self.solver_valid = torch.utils.dlpack.from_dlpack(self.data.solver_valid)
        if self.return_trajectories:
            # Convert only the optional, unshifted outputs. Warm starts stay in JAX.
            self.trajectories = jax.tree_util.tree_map(torch.utils.dlpack.from_dlpack, trajectories)
        self.scale_sensitivity_cost = None if cost is None else torch.utils.dlpack.from_dlpack(cost)
        self.last_solve_ms = (perf_counter() - started) * 1000
        self.reset_count += reset_mask.long()
        self.solve_calls += 1
        return jax.tree_util.tree_map(torch.utils.dlpack.from_dlpack, output)

    def validate_kinematics(self, measurements, tolerance=0.015):
        """One-time check of USD/MJCF geometry and the explicit DOF/foot mappings."""
        qpos, _, feet = measurements
        model = self.mpc.model
        data = mujoco.MjData(model)
        geom_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in config_go2.contact_frame]
        expected = []
        for position in qpos[:min(8, len(qpos))].cpu().numpy():
            data.qpos[:] = position
            mujoco.mj_kinematics(model, data)
            expected.append(data.geom_xpos[geom_ids].ravel().copy())
        error = np.max(np.abs(np.asarray(expected) - feet[:len(expected)].cpu().numpy()))
        if error > tolerance:
            raise RuntimeError(f"USD/MJCF foot kinematics mismatch {error:.6f} m > {tolerance} m")
        return float(error)
