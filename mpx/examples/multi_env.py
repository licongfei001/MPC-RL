import argparse
import math
import os
import sys
import time
from timeit import default_timer as timer

dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.abspath(os.path.join(dir_path, "..")))
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
# This example shares the GPU with the desktop/viewer. Set before importing JAX.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
if "XLA_CLIENT_MEM_FRACTION" not in os.environ:
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
# Config modules create JAX arrays at import time. The persistent cache must be
# configured before those first operations, otherwise JAX 0.4 keeps it disabled.
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "./jax_cache")

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

import mpx.config.config_go2_cen as config
import mpx.utils.mpc_wrapper as mpc_wrapper
from mpx.utils.batch_sim import MJXBatchSimulation, MujocoBatchSimulation
from mpx.utils.mpc_wrapper_srbd import SRBDMPCWrapper
from mpx.utils.mpc_wrapper_cen import CentroidalMPCWrapper
import mpx.utils.sim as sim_utils

gpus = [device for device in jax.devices() if device.platform == "gpu"]
if gpus:
    jax.config.update("jax_default_device", gpus[0])


def _set_viewer_texts(viewer, texts):
    """Use optional overlays when supported by the installed MuJoCo viewer."""
    set_texts = getattr(viewer, "set_texts", None)
    if set_texts is not None:
        set_texts(texts)


def _render_batch(viewer, model, data, scratch_data, qpos, offset, ghost_geoms):
    """Copy the batch to the viewer, keeping environment zero as the main robot."""
    positions = np.asarray(qpos) + offset
    with viewer.lock():
        data.qpos = positions[0]
        mujoco.mj_kinematics(model, data)
        for idx in range(1, len(positions)):
            scratch_data.qpos = positions[idx]
            mujoco.mj_kinematics(model, scratch_data)
            ghost_geoms[idx - 1] = sim_utils.render_ghost_robot(
                viewer, model, scratch_data, alpha=1, ghost_geoms=ghost_geoms[idx - 1]
            )
    viewer.sync()


def _disable_self_collision(model):
    """Keep robot/world contacts while filtering robot/robot collision pairs."""
    active = (model.geom_contype | model.geom_conaffinity) != 0
    world = model.geom_bodyid == 0
    model.geom_contype[active & world] = 2
    model.geom_conaffinity[active & world] = 1
    model.geom_contype[active & ~world] = 1
    model.geom_conaffinity[active & ~world] = 2


def main(
    headless=False,
    n_env=64,
    episode_length=10.0,
    n_episodes=10,
    command_mode="keyboard",
    command=(0.0, 0.0, 0.0),
    disable_self_collision=False,
    dynamics_model=None,
    sim_backend="mujoco",
    mpc_batch_size=None,
):
    if n_env < 1 or episode_length <= 0 or n_episodes < 1:
        raise ValueError("n_env, episode_length and n_episodes must be positive")
    sim_frequency = 500.0
    mpc_frequency = config.mpc_frequency
    dynamics_model = dynamics_model or getattr(config, "dynamics_model", "wb")
    if dynamics_model not in ("wb", "srbd", "cen"):
        raise ValueError(f"Unsupported dynamics model: {dynamics_model}")
    if sim_backend not in ("mujoco", "mjx"):
        raise ValueError(f"Unsupported simulation backend: {sim_backend}")
    if mpc_batch_size is None:
        mpc_batch_size = 1 if dynamics_model == "cen" else n_env
    if mpc_batch_size < 1:
        raise ValueError("mpc_batch_size must be positive")
    mpc_batch_size = min(n_env, mpc_batch_size)
    period = int(sim_frequency / mpc_frequency)
    print(
        f"JAX devices: {jax.devices()}; environments: {n_env}; "
        f"command mode: {command_mode}; dynamics: {dynamics_model}; physics: {sim_backend}; "
        f"MPC batch size: {mpc_batch_size}",
        flush=True,
    )
    robots_per_row = math.ceil(math.sqrt(n_env))
    grid = np.arange(n_env)
    offset_x = (grid % robots_per_row)[:n_env]
    offset_y = (grid // robots_per_row)[:n_env]
    offset = np.concatenate(
        [offset_x[:, None], offset_y[:, None], np.zeros((n_env, 5 + config.n_joints))],
        axis=-1,
    )

    model = mujoco.MjModel.from_xml_path(dir_path + "/../data/go2/scene_mjx.xml")
    if disable_self_collision:
        _disable_self_collision(model)
    data = mujoco.MjData(model)
    model.opt.timestep = 1 / sim_frequency

    wrapper = {
        "wb": mpc_wrapper.MPCWrapper,
        "srbd": SRBDMPCWrapper,
        "cen": CentroidalMPCWrapper,
    }[dynamics_model]
    mpc = wrapper(config, limited_memory=True)
    batch_mpc_data = jax.vmap(lambda _: mpc.make_data())(jnp.arange(n_env))

    def _solve_mpc(mpc_data, x0, command):
        if dynamics_model == "cen":
            mpc_data, (torque, _, joint_vel_ref) = mpc.run(
                mpc_data, x0, command, return_joint_targets=True,
            )
            return mpc_data, (torque, joint_vel_ref)
        mpc_data, torque = mpc.run(mpc_data, x0, command)
        return mpc_data, (torque, None)

    def _solve_batch(mpc_data, x0, command):
        # Bound the simultaneous environments, horizon stages and line-search
        # candidates materialized by articulated MPC, even for large n_env.
        return jax.lax.map(
            lambda args: _solve_mpc(*args), (mpc_data, x0, command),
            batch_size=mpc_batch_size,
        )

    solve_mpc = jax.jit(_solve_batch, donate_argnums=(0,))
    mpc_reset = jax.jit(jax.vmap(mpc.reset, in_axes=(0, 0, 0, 0)))

    data.qpos = jnp.concatenate([config.p0, config.quat0, config.q0])
    mujoco.mj_forward(model, data)

    contact_ids = sim_utils.geom_ids(model, config.contact_frame)
    active = (model.geom_contype | model.geom_conaffinity) != 0
    print(
        f"Robot collision geoms: {np.count_nonzero(active & (model.geom_bodyid != 0))}; "
        f"world collision geoms: {np.count_nonzero(active & (model.geom_bodyid == 0))}; "
        f"self collision: {not disable_self_collision}",
        flush=True,
    )

    def _set_inputs_helper(qpos, qvel, foot_pos, command):
        x0 = (
            mpc.initial_state
            .at[mpc.qpos_slice].set(qpos)
            .at[mpc.qvel_slice].set(qvel)
            .at[mpc.foot_slice].set(foot_pos)
        )
        inp = jnp.array([command[0], command[1], 0.0, 0.0, 0.0, command[2], config.robot_height])
        return x0, inp, foot_pos

    set_inputs = jax.jit(jax.vmap(_set_inputs_helper))

    def set_random_command(n_env, limits, key):
        keys = jax.random.split(key, len(limits))
        cmds = [
            jax.random.uniform(k, (n_env,), minval=low, maxval=high)
            for k, (low, high) in zip(keys, limits)
        ]
        return jnp.stack(cmds, axis=1)

    qpos0 = jnp.tile(jnp.concatenate([config.p0, config.quat0, config.q0]), (n_env, 1))
    simulation_class = MujocoBatchSimulation if sim_backend == "mujoco" else MJXBatchSimulation
    simulation = simulation_class(model, qpos0, contact_ids, config.n_joints)
    command_limits = [(-0.2, 0.5), (-0.1, 0.1), (-0.3, 0.3)]
    rng_key = jax.random.PRNGKey(0)
    action = jnp.zeros((n_env, config.n_joints))
    command_handle = sim_utils.KeyboardVelocityCommand(vx=command[0], vy=command[1], wz=command[2])

    def current_command():
        velocity = np.array([command_handle.vx, command_handle.vy, command_handle.wz])
        return jnp.broadcast_to(jnp.asarray(velocity), (n_env, 3))

    viewer = None
    scratch_data = mujoco.MjData(model)
    ghost_geoms = [None] * (n_env - 1)
    try:
        if not headless:
            viewer = mujoco.viewer.launch_passive(
                model, data,
                key_callback=command_handle.key_callback if command_mode == "keyboard" else None,
            )
            with viewer.lock():
                viewer.cam.lookat[:] = [offset[:, 0].mean(), offset[:, 1].mean(), config.robot_height]
                viewer.cam.distance = max(2.0, 1.5 * (robots_per_row - 1) + 2.0)
                viewer.cam.elevation = -35
            # Show the complete grid before waiting for the first compiled solve.
            _set_viewer_texts(viewer, (None, None, "Compiling batched MPC...", f"{n_env} Go2 environments"))
            _render_batch(viewer, model, data, scratch_data, qpos0, offset, ghost_geoms)

        # Warm up physics and the batched jitted MPC path before timing.
        print("Compiling batched simulation and MPC...", flush=True)
        warm_start = timer()
        if sim_backend == "mjx":
            simulation.compile(action)
            physics_data = getattr(simulation.data, "_impl", simulation.data)
            print(
                f"MJX contact capacity: {physics_data.ncon}; "
                f"constraint rows: {physics_data.nefc}",
                flush=True,
            )
        rng_key, subkey = jax.random.split(rng_key)
        warm_command = set_random_command(n_env, command_limits, subkey)
        simulation.step(action)
        qpos, qvel, foot = simulation.measurements()
        batch_x0, batch_input, batch_foot = set_inputs(qpos, qvel, foot, warm_command)
        batch_mpc_data = mpc_reset(batch_mpc_data, qpos, qvel, batch_foot)
        batch_mpc_data, control = solve_mpc(batch_mpc_data, batch_x0, batch_input)
        jax.block_until_ready(control)
        simulation.step(*control)
        simulation.synchronize()
        print(f"Warm-up complete: {timer() - warm_start:.2f} s", flush=True)

        for _ in range(n_episodes):
            rng_key, subkey = jax.random.split(rng_key)
            batch_command = (
                set_random_command(n_env, command_limits, subkey)
                if command_mode == "random" else current_command()
            )
            zeros = np.zeros if sim_backend == "mujoco" else jnp.zeros
            control = (zeros((n_env, config.n_joints)), None)
            simulation.reset(qpos0)
            simulation.step(*control)
            qpos, qvel, foot = simulation.measurements()
            batch_x0, batch_input, batch_foot = set_inputs(qpos, qvel, foot, batch_command)
            batch_mpc_data = mpc_reset(batch_mpc_data, qpos, qvel, batch_foot)
            wall_start = timer()
            last_report = wall_start
            simulation_ms = 0.0
            simulation_steps = 0
            render_ms = 0.0

            for t in range(int(episode_length * sim_frequency)):
                if viewer is not None and not viewer.is_running():
                    return
                if t % period == 0:
                    if command_mode == "keyboard":
                        batch_command = current_command()
                    batch_x0, batch_input, _ = set_inputs(*simulation.measurements(), batch_command)
                    start = timer()
                    batch_mpc_data, control = solve_mpc(batch_mpc_data, batch_x0, batch_input)
                    jax.block_until_ready(control)
                    stop = timer()
                    mpc_ms = 1e3 * (stop - start)
                    # Hold torque and velocity targets between MPC updates.
                    if sim_backend == "mujoco":
                        control = jax.tree_util.tree_map(np.asarray, control)

                step_start = timer()
                simulation.step(*control)
                simulation_steps += 1
                if (t + 1) % period == 0 or t == 0:
                    simulation.synchronize()
                    simulation_ms += 1e3 * (timer() - step_start)
                    render_start = timer()
                    if viewer is not None:
                        text = command_handle.overlay_text() if command_mode == "keyboard" else (
                            f"Command mode: {command_mode}", f"env 0 command: {np.asarray(batch_command[0])}",
                        )
                        _set_viewer_texts(viewer, (None, None, *text))
                        _render_batch(
                            viewer, model, data, scratch_data, simulation.qpos, offset, ghost_geoms
                        )
                    render_ms += 1e3 * (timer() - render_start)
                    now = timer()
                    if t == 0 or now - last_report >= 1.0:
                        qpos = np.asarray(simulation.qpos)
                        velocity = np.asarray(simulation.qvel[:, :3])
                        mpc_outputs = jax.tree_util.tree_leaves(control)
                        if not all(np.isfinite(a).all() for a in (qpos, velocity, *mpc_outputs)):
                            raise FloatingPointError("Non-finite batched robot state or MPC output")
                        rtf = ((t + 1) / sim_frequency) / (now - wall_start)
                        solver_status = (
                            f" | failed MPC solves {np.count_nonzero(~np.asarray(batch_mpc_data.solver_valid))}"
                            if hasattr(batch_mpc_data, "solver_valid") else ""
                        )
                        print(
                            f"sim {(t + 1) / sim_frequency:.3f}s | MPC {mpc_ms:.1f} ms | "
                            f"sim steps {simulation_ms:.1f} ms "
                            f"({simulation_ms / simulation_steps:.2f} ms/step, {simulation_steps} steps) | "
                            f"render {render_ms:.1f} ms | "
                            f"RTF {rtf:.3f}x | env 0 cmd {np.asarray(batch_command[0])} "
                            f"vel {velocity[0]} | height {qpos[:, 2].min():.3f}..{qpos[:, 2].max():.3f}"
                            f"{solver_status}",
                            flush=True,
                        )
                        last_report = now
                        simulation_ms = render_ms = 0.0
                        simulation_steps = 0
                else:
                    simulation_ms += 1e3 * (timer() - step_start)

                if viewer is not None:
                    # Limit fast runs to real time while retaining full simulation steps.
                    delay = wall_start + (t + 1) / sim_frequency - timer()
                    if delay > 0:
                        time.sleep(delay)

    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--n-env", type=int, default=4)
    parser.add_argument("--episode-length", type=float, default=10.0)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--mpc-batch-size", type=int, default=None,
        help="Simultaneous MPC solves (centroidal default: 1); increase for throughput at higher peak memory.",
    )
    parser.add_argument(
        "--sim-backend", choices=("mujoco", "mjx"), default="mujoco",
        help="Physics backend; native MuJoCo uses the same collision detection as the Talos example.",
    )
    parser.add_argument(
        "--dynamics-model", choices=("wb", "srbd", "cen"), default=None,
        help="MPC dynamics; defaults to config_go2.dynamics_model.",
    )
    parser.add_argument(
        "--disable-self-collision", action="store_true",
        help="Filter robot self collisions, retaining robot/ground contacts for faster locomotion simulation.",
    )
    parser.add_argument(
        "--command-mode", choices=("keyboard", "random", "constant"), default="keyboard",
        help="Keyboard controls all robots; random assigns a command to each environment per episode.",
    )
    parser.add_argument(
        "--command", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("VX", "VY", "WZ"),
        help="Initial keyboard velocity or constant velocity (m/s, m/s, rad/s).",
    )
    args = parser.parse_args()
    main(
        headless=args.headless,
        n_env=args.n_env,
        episode_length=args.episode_length,
        n_episodes=args.episodes,
        command_mode=args.command_mode,
        command=args.command,
        disable_self_collision=args.disable_self_collision,
        dynamics_model=args.dynamics_model,
        sim_backend=args.sim_backend,
        mpc_batch_size=args.mpc_batch_size,
    )
