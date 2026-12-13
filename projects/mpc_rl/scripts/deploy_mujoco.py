"""Isaac-trained weight policy -> centroidal MPC -> native MuJoCo sim2sim evaluation."""

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter, sleep


STEP_VEL_HOLD_SECONDS = 5
STEP_VEL_TESTS = {
    1: (0.0, 0.2, 0.4, 0.6, 0.4, 0.2, 0.0),
    2: (0.0, 0.2, 0.4, 0.6, 0.8, 0.6, 0.4, 0.2, 0.0),
    3: (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0),
}
PUSH_TEST_COMMANDS = {1: (0.0, 0.0, 0.0), 2: (0.2, 0.0, 0.0)}
PUSH_TEST_TIMES = (2, 4, 6, 8, 10)
PUSH_TEST_DURATION = PUSH_TEST_TIMES[-1] + 2


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu", help="Policy and MPC device; physics is native CPU MuJoCo")
    weight_group = cli.add_mutually_exclusive_group()
    weight_group.add_argument("--nominal", action="store_true", help="Use fixed MPC weights from config_go2_cen.W_NOMINAL")
    weight_group.add_argument("--initial-weight", action="store_true",
                              help="Use the fixed MPC weights saved at training start in contract.json")
    cli.add_argument("--duration", type=float,
                     help="Maximum simulated seconds per episode (20 by default, or the selected test's duration)")
    cli.add_argument("--episodes", type=int, default=1)
    cli.add_argument("--command", type=float, nargs=3, default=(0.2, 0., 0.), metavar=("VX", "VY", "WZ"),
                     help="Initial velocity command for runs without a scripted test")
    test_group = cli.add_mutually_exclusive_group()
    for test, speeds in STEP_VEL_TESTS.items():
        duration = len(speeds) * STEP_VEL_HOLD_SECONDS + 2
        test_group.add_argument(
            f"--step-vel-test-{test}", dest="step_vel_test", action="store_const", const=test,
            help=f"Flat-ground vx steps up to {max(speeds):g} m/s "
                 f"({STEP_VEL_HOLD_SECONDS} s per step, {duration} s total)",
        )
    for test, command in PUSH_TEST_COMMANDS.items():
        test_group.add_argument(
            f"--push-test-{test}", dest="push_test", action="store_const", const=test,
            help=f"Five horizontal pushes at vx={command[0]:g} m/s ({PUSH_TEST_DURATION} s total)",
        )
    cli.add_argument("--push-force", type=float, metavar="FRACTION",
                     help="Fraction of the configured training push range, 0 to 1 (default: 1 in push tests)")
    cli.add_argument("--terrain", choices=("flat", "rough", "stair", "slop", "full", "plane", "slope"), default="flat",
                     help="Generated terrain; plane aliases flat, slope aliases slop")
    cli.add_argument("--rough-height", type=float,
                     help="Maximum rough elevation above the section base in meters (rough: 0.06, full: 0.015)")
    cli.add_argument("--roughness", type=float, default=1.0,
                     help="Bump density, from 0.25 to 4; larger values create more closely spaced bumps")
    cli.add_argument("--stair-height", type=float, default=0.06, help="Rise per stair in meters")
    cli.add_argument("--stair-depth", type=float, default=0.3, help="Depth per stair in meters")
    cli.add_argument("--slope-angle", type=float,
                     help="Ramp angle in degrees, 0 < angle < 45 (slop: 10, full: about 5.71)")
    cli.add_argument("--terrain-width", type=float, default=3.0, help="Full course width in meters (default: 3)")
    cli.add_argument("--rough-length", type=float, default=3.0, help="Full course rough length in meters (default: 3)")
    cli.add_argument("--rough-grid-size", type=float, default=0.1,
                     help="Full course rough height sample spacing in meters (default: 0.1)")
    cli.add_argument("--rough-noise-step", type=float, default=0.005,
                     help="Full course rough height increment in meters (default: 0.005)")
    cli.add_argument("--boxes-length", type=float, default=2.0, help="Full course boxes length in meters (default: 2)")
    cli.add_argument("--box-size", type=float, default=1.0, help="Full course box grid size in meters (default: 1)")
    cli.add_argument("--box-height", type=float, default=0.015,
                     help="Full course maximum box height deviation in meters (default: 0.015)")
    cli.add_argument("--boxes-angle", type=float,
                     help="Full course box bevel angle from horizontal, in degrees (0 < angle < 90); "
                          "omit for vertical steps")
    cli.add_argument("--scene", type=Path, help="Custom complete Go2 MJCF scene, overrides generated terrain")
    cli.add_argument("--origin", type=float, nargs=3, default=(0., 0., 0.))
    cli.add_argument("--yaw", type=float, default=0.0)
    cli.add_argument("--start-height", type=float, help="Default is the training robot's initial height")
    cli.add_argument("--observation-noise", action="store_true", help="Apply the exported training noise distributions")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--realtime", action="store_true", help="Pace to simulation time; never skip physics/control steps")
    cli.add_argument("--warmup", type=int, default=3, help="Compile before resetting the evaluation episode")
    cli.add_argument("--output", type=Path, default=Path("artifacts/mpc_rl/mujoco/report.json"))
    cli.add_argument("--record-video", action="store_true",
                     help="Save video/<checkpoint stem>.mp4 under the checkpoint directory, including in headless mode")
    cli.add_argument("--trace-every", type=int, default=1, help="Save every Nth control step to JSONL")
    cli.add_argument("--plot-scales", action=argparse.BooleanOptionalAction, default=None,
                     help="Live scale/weight window; enabled by default with the MuJoCo viewer")
    cli.add_argument("--plot-window", type=float, default=10., help="Rolling plot window in simulated seconds")
    cli.add_argument("--plot-hz", type=float, default=10., help="Wall-clock display refresh rate, independent of control")
    cli.add_argument("--plot-close-on-finish", action="store_true", help="Close charts when evaluation finishes; otherwise retain final curves")
    return cli


def _configure_jax_cuda_root():
    if "CUDA_ROOT" in os.environ:
        return
    try:
        nvcc = find_spec("nvidia.cuda_nvcc")
    except ImportError:
        return
    if nvcc is None or nvcc.origin is not None or not nvcc.submodule_search_locations:
        return

    # JAX 0.4.35 reads cuda_nvcc.__file__, which is None for newer namespace wheels.
    for location in nvcc.submodule_search_locations:
        root = Path(location)
        if (root / "bin" / "ptxas").is_file() and (root / "nvvm" / "libdevice" / "libdevice.10.bc").is_file():
            os.environ["CUDA_ROOT"] = str(root)
            return


def main(args):
    step_vel_speeds = STEP_VEL_TESTS.get(args.step_vel_test)
    push_test = args.push_test
    push_force = args.push_force
    initial_command = args.command
    duration = args.duration
    if push_force is not None and not 0.0 <= push_force <= 1.0:
        raise ValueError("--push-force must be between 0 and 1")
    if push_force is not None and push_test is None:
        raise ValueError("--push-force requires --push-test-1 or --push-test-2")
    if step_vel_speeds:
        if args.terrain not in ("flat", "plane") or args.scene is not None:
            raise ValueError("Step velocity tests require generated flat terrain")
        test_duration = len(step_vel_speeds) * STEP_VEL_HOLD_SECONDS + 2
        if duration is not None and duration != test_duration:
            raise ValueError(f"--step-vel-test-{args.step_vel_test} requires --duration {test_duration}")
        duration = test_duration
        initial_command = (step_vel_speeds[0], 0.0, 0.0)
    elif push_test:
        if duration is not None and duration != PUSH_TEST_DURATION:
            raise ValueError(f"--push-test-{push_test} requires --duration {PUSH_TEST_DURATION}")
        duration = PUSH_TEST_DURATION
        initial_command = PUSH_TEST_COMMANDS[push_test]
        if push_force is None:
            push_force = 1.0
    elif duration is None:
        duration = 20.0
    if not all(math.isfinite(x) for x in (*initial_command, *args.origin, args.yaw, duration,
                                        args.stair_height, args.stair_depth)):
        raise ValueError("Numeric settings must be finite")
    if min(duration, args.episodes, args.warmup, args.trace_every) <= 0:
        raise ValueError("Duration, episodes, warmup and trace interval must be positive")
    if args.rough_height is not None and (not math.isfinite(args.rough_height) or args.rough_height <= 0):
        raise ValueError("rough-height must be finite and positive")
    if not math.isfinite(args.roughness) or not 0.25 <= args.roughness <= 4:
        raise ValueError("roughness must be finite and between 0.25 and 4")
    if min(args.stair_height, args.stair_depth) <= 0:
        raise ValueError("Stair height/depth must be positive")
    if args.slope_angle is not None and not 0 < args.slope_angle < 45:
        raise ValueError("slope-angle must be finite and between 0 and 45 degrees")
    if args.start_height is not None and (not math.isfinite(args.start_height) or args.start_height <= 0):
        raise ValueError("start-height must be finite and positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.plot_window, args.plot_hz)):
        raise ValueError("plot-window and plot-hz must be finite and positive")
    if args.record_video:
        from mpx_rl.video import find_ffmpeg, record_evaluation

        ffmpeg = find_ffmpeg()
        if args.headless and sys.platform == "linux":
            os.environ.setdefault("MUJOCO_GL", "egl")
    # Set the backend before importing project modules that allocate JAX arrays.
    os.environ["JAX_PLATFORMS"] = "cpu" if args.device == "cpu" else "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
    _configure_jax_cuda_root()
    import jax
    import numpy as np
    import torch
    import mujoco
    from mpx.config import config_go2_cen as config_go2
    from mpx_rl.actuation import go2_joint_armature
    from mpx_rl.runtime import DEFAULT_PUSH_VELOCITY_LIMIT, restore_contract, weight_options
    from mpx_rl.deployment import load_deployment_spec
    from mpx_rl.bridge import BatchedWeightMPC
    from mpx_rl.weights import config_weight_diagonals
    from mpx_rl.mujoco_deployment import (
        CheckpointPolicy, MujocoDeployment, ObservationHistory, make_model, rotation, terrain_defaults,
    )

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    video_path = checkpoint.parent / "video" / f"{checkpoint.stem}.mp4" if args.record_video else None
    if video_path is not None and args.output.resolve() == video_path.resolve():
        raise ValueError("--output and the recorded video must use different paths")
    checkpoint_args = argparse.Namespace(checkpoint=checkpoint)
    saved = restore_contract(checkpoint_args)
    weights = weight_options(checkpoint_args)
    spec = load_deployment_spec(checkpoint.parent, weights)
    motor = spec["motor"]
    armature_source = "training_export"
    if motor["armature"] == [0.0] * len(motor["joint_names"]):
        armature_by_joint = go2_joint_armature(config_go2.model_path)
        motor["armature"] = [armature_by_joint[name] for name in motor["joint_names"]]
        armature_source = "mjcf_legacy_zero_export"
        print("[MPX] Legacy deployment metadata has zero armature. Using the Go2 MJCF armature.", flush=True)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    control_dt, physics_dt = spec["control_dt"], spec["physics_dt"]
    decimation = round(control_dt / physics_dt)
    if not math.isclose(decimation * physics_dt, control_dt) or not math.isclose(control_dt, 1 / config_go2.mpc_frequency):
        raise ValueError("Deployment timing differs from the MPC configuration")
    if step_vel_speeds:
        steps_per_speed = round(STEP_VEL_HOLD_SECONDS / control_dt)
    scripted_test = bool(step_vel_speeds) or push_test is not None
    episode_steps = round(duration / control_dt) if scripted_test else math.ceil(duration / control_dt)
    if push_test:
        push_steps = [round(t / control_dt) for t in PUSH_TEST_TIMES]
        push_rng = np.random.default_rng(args.seed)
        push_velocity_limit = DEFAULT_PUSH_VELOCITY_LIMIT * push_force
    rough_height, slope_angle = terrain_defaults(args.terrain, args.rough_height, args.slope_angle)
    full_terrain = {}
    if args.terrain == "full" and args.scene is None:
        full_terrain = {
            "terrain_width": args.terrain_width, "rough_length": args.rough_length,
            "rough_grid_size": args.rough_grid_size, "rough_noise_step": args.rough_noise_step,
            "boxes_length": args.boxes_length, "box_size": args.box_size, "box_height": args.box_height,
            "boxes_angle": args.boxes_angle,
        }
    model = make_model(Path(config_go2.model_path), physics_dt, args.terrain, args.seed, rough_height, args.scene,
                       stair_height=args.stair_height, stair_depth=args.stair_depth, slope_angle=slope_angle,
                       spawn_origin=args.origin, spawn_yaw=args.yaw, roughness=args.roughness, **full_terrain)
    sim = MujocoDeployment(model, spec, args.origin)
    history = ObservationHistory(spec, args.seed, args.observation_noise)
    base_diagonals = saved["nominal_diagonals"]
    mode = "adaptive_weights"
    if args.nominal:
        base_diagonals = config_weight_diagonals(config_go2.W_NOMINAL)
        mode = "nominal"
    elif args.initial_weight:
        mode = "initial_weight"
    bridge = BatchedWeightMPC(1, base_diagonals, device=args.device)
    # Initialize JAX's CUDA solver before torch initializes cu118's libraries;
    # both distributions contain libcusolver.so.11 with different CUDA builds.
    policy = CheckpointPolicy(
        checkpoint, spec["observation_dim"], args.device, num_actions=weights.action_dim,
    ) if mode == "adaptive_weights" else None
    previous_action = np.zeros(weights.action_dim, dtype=np.float32)
    commands = np.asarray(initial_command, dtype=np.float32)
    zero = torch.zeros((1, weights.action_dim), device=args.device)
    unit_scales = torch.ones((1, weights.weight_size), device=args.device)
    reset = torch.ones(1, dtype=torch.bool, device=args.device)
    no_reset = torch.zeros_like(reset)

    def control(observation, reset_mask):
        if policy is None:
            action, scales = zero, unit_scales
        else:
            action = policy(observation)
            scales = weights(action)
        applied_scales = weights.expand(scales)
        measured = tuple(torch.tensor(x[None], device=args.device) for x in sim.measurements())
        command = torch.tensor(commands[None], device=args.device)
        control = bridge.solve(measured, command, applied_scales, reset_mask, return_joint_targets=True)
        torque, joint_pos_ref, joint_vel_ref = (value[0].cpu().numpy() for value in control)
        return action[0].cpu().numpy(), scales[0].cpu().numpy(), applied_scales, torque, (joint_pos_ref, joint_vel_ref)

    print(f"[MPX] Native MuJoCo {mujoco.__version__}; JAX {jax.devices()}; "
          f"obs={spec['observation_dim']}, MPC/policy={1/control_dt:g} Hz, physics={1/physics_dt:g} Hz", flush=True)
    print(f"[MPX] {weights.weight_param}: {weights.action_dim} actor outputs, "
          f"{weights.weight_size} scales in [{weights.scale_min:g}, {weights.scale_max:g}] "
          f"from {checkpoint.parent / 'contract.json'}", flush=True)
    print("[MPX] Compiling/warming up before measurement...", flush=True)
    sim.reset(args.yaw, args.start_height)
    warmup_start = perf_counter()
    for index in range(args.warmup):
        observation = history.append(sim.frame(commands, previous_action))
        previous_action, _, _, torque, joint_targets = control(observation, reset if index == 0 else no_reset)
        sim.step(torque, decimation, joint_targets=joint_targets)
    warmup_seconds = perf_counter() - warmup_start
    # Warm-up does not advance the evaluation's robot, policy history or gait phase.
    history = ObservationHistory(spec, args.seed, args.observation_noise)
    report_episodes, timings, mpc_times = [], [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if video_path is not None:
        video_path.parent.mkdir(exist_ok=True)
    trace_path = args.output.with_suffix(".jsonl")
    viewer = None
    monitor = None
    reset_requested = False

    def on_key(key):
        nonlocal reset_requested
        if key == 82:  # R
            reset_requested = True
        if scripted_test:
            return
        if key == 87: commands[0] += 0.1  # W
        elif key == 83: commands[0] -= 0.1  # S
        elif key == 65: commands[1] += 0.1  # A
        elif key == 68: commands[1] -= 0.1  # D
        elif key == 81: commands[2] += 0.1  # Q
        elif key == 69: commands[2] -= 0.1  # E
        elif key == 32: commands[:] = 0  # Space

    closed = False
    try:
        show_plot = not args.headless if args.plot_scales is None else args.plot_scales
        if show_plot:
            from mpx_rl.scale_monitor import ScaleMonitor
            from mpx_rl.weights import LAYOUT
            nominal = np.concatenate([np.diag(np.asarray(bridge.nominal[key])) for key, _ in LAYOUT])
            monitor = ScaleMonitor(nominal, (weights.scale_min, weights.scale_max), control_dt,
                                   window=args.plot_window, refresh_hz=args.plot_hz)
            print("[MPX] Live scale/weight charts run in a separate process.", flush=True)
        if not args.headless:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(model, sim.data, key_callback=on_key)
            viewer.cam.distance = 2.2
            viewer.cam.elevation = -20
            if scripted_test:
                print("[MPX] Scripted test. Press R to end the episode.", flush=True)
            else:
                print("[MPX] W/S: vx, A/D: vy, Q/E: yaw rate, Space: stop, R: end/reset episode", flush=True)
        video = nullcontext() if video_path is None else record_evaluation(ffmpeg, model, video_path, control_dt)
        with video as record_frame, trace_path.open("w") as trace, torch.inference_mode():
            for episode in range(args.episodes):
                sim.reset(args.yaw, args.start_height)
                history.reset()
                previous_action = np.zeros(weights.action_dim, dtype=np.float32)
                reset_requested = False
                xy_errors, yaw_errors, heights = [], [], []
                peak_effort = 0.0
                wall_start = perf_counter()
                reason = "duration"
                scheduled_pushes = {}
                if push_test:
                    deltas = push_rng.uniform(-push_velocity_limit, push_velocity_limit, (len(push_steps), 2))
                    scheduled_pushes = dict(zip(push_steps, deltas))
                for step in range(episode_steps):
                    if viewer is not None and not viewer.is_running():
                        reason, closed = "window_closed", True
                        break
                    if reset_requested:
                        reason = "manual_reset"
                        break
                    if step_vel_speeds:
                        speed_index = min(step // steps_per_speed, len(step_vel_speeds) - 1)
                        commands[0] = step_vel_speeds[speed_index]
                    started = perf_counter()
                    observation = history.append(sim.frame(commands, previous_action))
                    previous_action, scales, applied_scales, torque, joint_targets = control(
                        observation, reset if step == 0 else no_reset,
                    )
                    sim.step(torque, decimation, joint_targets=joint_targets)
                    elapsed = perf_counter() - started
                    timings.append(elapsed * 1000)
                    mpc_times.append(bridge.last_solve_ms)
                    push_delta = scheduled_pushes.get(step + 1)
                    if push_delta is not None and push_velocity_limit:
                        sim.push_horizontal(push_delta)
                    qpos, qvel, _ = sim.measurements()
                    velocity_b = rotation(qpos[3:7]).T @ qvel[:3]
                    xy_errors.append(float(np.linalg.norm(velocity_b[:2] - commands[:2])))
                    yaw_errors.append(float(abs(qvel[5] - commands[2])))
                    heights.append(float(qpos[2]))
                    peak_effort = max(peak_effort, sim.peak_step_effort)
                    if not all(np.isfinite(x).all() for x in (qpos, qvel, scales, torque, *joint_targets)):
                        raise FloatingPointError("Non-finite MuJoCo state or MPC output")
                    fallen = sim.fallen()
                    if monitor is not None:
                        monitor.publish(episode, (step + 1) * control_dt, applied_scales[0].cpu().numpy(),
                                        commands.tolist())
                    if step % args.trace_every == 0 or fallen or push_delta is not None:
                        row = {"episode": episode, "step": step, "sim_time": (step + 1) * control_dt,
                            "command": commands.tolist(), "qpos": qpos.tolist(), "qvel": qvel.tolist(),
                            "raw_action": previous_action.tolist(), "scales": scales.tolist(),
                            "mpc_torque": torque.tolist(), "motor_effort": sim.last_effort.tolist(),
                            "control_ms": elapsed * 1000, "mpc_ms": bridge.last_solve_ms, "fallen": fallen}
                        if push_delta is not None:
                            row["push_delta_v_xy"] = push_delta.tolist()
                        trace.write(json.dumps(row) + "\n")
                    if viewer is not None:
                        with viewer.lock():
                            viewer.cam.lookat[:] = sim.data.qpos[sim.root_qadr:sim.root_qadr + 3]
                        viewer.sync()
                    if record_frame is not None:
                        record_frame(sim.data, sim.data.xpos[sim.base])
                    if fallen:
                        reason = "fall"
                        break
                    if args.realtime:
                        remaining = wall_start + (step + 1) * control_dt - perf_counter()
                        if remaining > 0:
                            sleep(remaining)
                steps = len(xy_errors)
                result = {"episode": episode, "steps": steps, "sim_seconds": steps * control_dt,
                          "end_reason": reason, "mean_xy_error": float(np.mean(xy_errors)) if steps else None,
                          "mean_yaw_error": float(np.mean(yaw_errors)) if steps else None,
                          "min_base_height": min(heights) if steps else None, "peak_motor_effort": peak_effort}
                report_episodes.append(result)
                print("[MPX] " + json.dumps(result), flush=True)
                if closed:
                    break
    except BaseException:
        if monitor is not None:
            monitor.close()
        raise
    finally:
        if viewer is not None:
            viewer.close()
    if not timings:
        if monitor is not None:
            monitor.close()
        raise RuntimeError("No evaluation control steps completed")
    report = {"simulator": "native_mujoco", "mujoco_version": mujoco.__version__, "device": args.device,
              "mode": mode, "checkpoint": str(checkpoint),
              "observation_dim": spec["observation_dim"], **weights.metadata(), "scale_min": weights.scale_min,
              "foot_tracking_frame": bridge.mpc.foot_tracking_frame,
              "action_names": weights.action_names, "scale_names": weights.scale_names,
              "policy_joint_names": spec["policy_joint_names"], "motor_joint_names": spec["motor"]["joint_names"],
              "motor_armature": motor["armature"], "motor_armature_source": armature_source,
              "terrain": str(args.scene) if args.scene else args.terrain, "seed": args.seed,
              "initial_command": list(initial_command), "origin": list(args.origin), "initial_yaw": args.yaw,
              "rough_height": rough_height, "start_height": args.start_height or spec["default_base_height"],
              "roughness": args.roughness,
              "stair_height": args.stair_height, "stair_depth": args.stair_depth, "slope_angle": slope_angle,
              **full_terrain,
              "observation_noise": args.observation_noise, "control_dt": control_dt, "physics_dt": physics_dt,
              "warmup_seconds": warmup_seconds, "warmup_steps": args.warmup, "episodes": report_episodes,
              "control_mean_ms": float(np.mean(timings)), "control_p95_ms": float(np.percentile(timings, 95)),
              "mpc_mean_ms": float(np.mean(mpc_times)), "mpc_p95_ms": float(np.percentile(mpc_times, 95)),
              "deadline_misses": int(np.sum(np.asarray(timings) > 1000 * control_dt)),
              "mpc_reset_count_including_warmup": bridge.reset_count.tolist(), "trace": str(trace_path),
              "scale_plot_enabled": monitor is not None,
              "scale_plot_dropped_samples": monitor.dropped if monitor is not None else 0,
              "isaac_imported": any(name.startswith(("omni.", "isaacsim")) for name in __import__("sys").modules)}
    if step_vel_speeds:
        report["step_vel_test"] = args.step_vel_test
    if push_test:
        report.update(push_test=push_test, push_force=push_force, push_velocity_limit=push_velocity_limit)
    if video_path is not None:
        report["video"] = str(video_path)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[MPX] Saved {args.output} and {trace_path}; control P95 {report['control_p95_ms']:.2f} ms", flush=True)
    if video_path is not None:
        print(f"[MPX] Saved {video_path}", flush=True)
    if monitor is not None:
        monitor.finish(keep_open=not args.plot_close_on_finish)


if __name__ == "__main__":
    main(parser().parse_args())
