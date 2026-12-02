"""Batched Go2 MPC in Isaac Sim 4.2, without Isaac Lab.

The historical ``issac`` filename is retained. Run via run_multi_env_isaac.sh
in the Python 3.10 mpx_env environment; see docs/isaac_sim.md.
"""

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

# Set before JAX and SimulationApp, which also imports torch.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--n-env", type=int, default=1024)
    cli.add_argument("--episode-length", type=float, default=10.0)
    cli.add_argument("--episodes", type=int, default=1)
    cli.add_argument("--close-on-finish", action="store_true",
                     help="Close the GUI after the benchmark; by default it pauses and keeps the window open")
    cli.add_argument("--warmup-updates", type=int, default=5)
    cli.add_argument("--physics-hz", type=int, default=500)
    cli.add_argument("--dynamics-model", choices=("srbd", "wb", "cen"), default="srbd")
    cli.add_argument("--command-mode", choices=("random", "constant"), default="random")
    cli.add_argument("--command", nargs=3, type=float, default=(0.2, 0.0, 0.0))
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--spacing", type=float, default=3.0)
    cli.add_argument("--self-collision", action="store_true")
    cli.add_argument("--output", type=Path, default=Path("artifacts/isaac_sim/benchmark.json"))
    cli.add_argument("--target-env-steps-per-second", type=float, default=10000.0,
                     help="Aggregate MPC/control transitions per second, excluding policy learning")
    return cli


def main(args):
    if min(args.n_env, args.episodes, args.physics_hz, args.warmup_updates) < 1:
        raise ValueError("Environment, episode, frequency and warm-up counts must be positive")
    if min(args.episode_length, args.spacing, args.target_env_steps_per_second) <= 0:
        raise ValueError("Duration, spacing and throughput target must be positive")
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("Isaac Sim 4.2 requires Python 3.10; use run_multi_env_isaac.sh")
    if not args.headless and sys.platform.startswith("linux"):
        # Xlib requires thread support to be initialized before the first
        # display connection, including those opened by Kit's native plugins.
        import ctypes
        x11 = ctypes.CDLL("libX11.so.6", mode=ctypes.RTLD_GLOBAL)
        x11.XInitThreads.argtypes = []
        x11.XInitThreads.restype = ctypes.c_int
        if not x11.XInitThreads():
            raise RuntimeError("XInitThreads failed; cannot safely start the Isaac Sim GUI")
    from omni.isaac.kit import SimulationApp

    app = SimulationApp({"headless": args.headless, "multi_gpu": False,
                         "active_gpu": 0, "physics_gpu": 0})
    try:
        run(args, app)
    except BaseException:
        # Kit shutdown can terminate Python before a pending exception prints.
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        # This Kit release can exit with status 0 during plugin unloading.
        # Preserve failure status; the OS releases the CUDA/Kit resources.
        os._exit(1)
    finally:
        if app.is_running():
            app.close()


def run(args, app):
    import importlib.metadata
    import jax
    import numpy as np
    import torch

    from mpx.config import config_go2 as config
    from mpx.utils.isaac_sim import IsaacBatchSimulation, IsaacMPCBridge

    if not torch.cuda.is_available() or not any(d.platform == "gpu" for d in jax.devices()):
        raise RuntimeError("Both Isaac/PyTorch and JAX must have CUDA; CPU fallback invalidates this benchmark")
    if args.physics_hz % config.mpc_frequency:
        raise ValueError("physics-hz must be an integer multiple of the MPC frequency")
    decimation = int(args.physics_hz / config.mpc_frequency)
    updates = round(args.episode_length * config.mpc_frequency)
    if updates < 1:
        raise ValueError("episode-length must include at least one MPC update")
    jax.config.update("jax_compilation_cache_dir", str(Path("jax_cache/isaac").resolve()))
    simulation = IsaacBatchSimulation(config, args.n_env, args.physics_hz,
                                     args.spacing, args.self_collision, args.headless)
    bridge = IsaacMPCBridge(config, simulation, args.dynamics_model)
    generator = torch.Generator(device="cuda:0").manual_seed(args.seed)

    def commands():
        if args.command_mode == "constant":
            return torch.tensor(args.command, dtype=torch.float32, device="cuda:0").repeat(args.n_env, 1)
        low = torch.tensor([-0.2, -0.1, -0.3], device="cuda:0")
        high = torch.tensor([0.5, 0.1, 0.3], device="cuda:0")
        return low + (high - low) * torch.rand((args.n_env, 3), generator=generator, device="cuda:0")

    print(f"CUDA: {torch.cuda.get_device_name(0)}; JAX: {jax.devices()}; environments: {args.n_env}", flush=True)
    print("Warming up physics, DLPack and compiled batched MPC...", flush=True)
    start = perf_counter()
    simulation.reset()
    command = commands()
    bridge.reset()
    for _ in range(args.warmup_updates):
        tau = bridge.solve(command)
        for _ in range(decimation):
            simulation.step(tau)
    simulation.synchronize()
    warmup_s = perf_counter() - start
    print(f"Warm-up complete: {warmup_s:.2f}s", flush=True)

    mpc_ms, physics_ms, total_ms = [], [], []
    fallen = torch.zeros(args.n_env, dtype=torch.bool, device="cuda:0")
    min_height, max_height = float("inf"), float("-inf")
    velocity_error_sum = 0.0
    benchmark_start = perf_counter()
    for episode in range(args.episodes):
        simulation.reset()
        bridge.reset()
        command = commands()
        for step in range(updates):
            if not app.is_running():
                raise RuntimeError("Simulator closed before the benchmark completed")
            simulation.synchronize()
            start = perf_counter()
            tau = bridge.solve(command)
            simulation.synchronize()
            solved = perf_counter()
            for _ in range(decimation):
                simulation.step(tau)
            simulation.synchronize()
            stopped = perf_counter()
            mpc_ms.append(1000 * (solved - start))
            physics_ms.append(1000 * (stopped - solved))
            qpos, qvel, foot = simulation.measurements()
            if not all(torch.isfinite(x).all().item() for x in (qpos, qvel, foot, tau)):
                raise FloatingPointError("Non-finite state, foot position or torque")
            height = qpos[:, 2]
            upright = 1.0 - 2.0 * (qpos[:, 4] ** 2 + qpos[:, 5] ** 2)
            fallen |= (height < 0.12) | (upright < 0.5)
            min_height = min(min_height, height.min().item())
            max_height = max(max_height, height.max().item())
            velocity_error_sum += torch.linalg.vector_norm(qvel[:, :2] - command[:, :2], dim=1).mean().item()
            if not args.headless:
                simulation.world.render()
            simulation.synchronize()
            total_ms.append(1000 * (perf_counter() - start))
            if step % 50 == 0 or step == updates - 1:
                print(f"episode {episode + 1}, update {step + 1}/{updates} | "
                      f"MPC {mpc_ms[-1]:.2f}ms | physics {physics_ms[-1]:.2f}ms | "
                      f"fallen {fallen.float().mean().item():.1%}", flush=True)

    def stats(values):
        return {"mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
                "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}

    elapsed = perf_counter() - benchmark_start
    transitions = args.n_env * len(total_ms)
    throughput = transitions / elapsed
    fallen_fraction = fallen.float().mean().item()
    report = {
        "isaac_sim": "4.2.0", "python": sys.version.split()[0],
        "jax": jax.__version__, "torch": torch.__version__,
        "mujoco": importlib.metadata.version("mujoco"),
        "gpu": torch.cuda.get_device_name(0), "n_env": args.n_env,
        "dynamics_model": args.dynamics_model, "horizon": config.N,
        "horizon_dt_s": config.dt, "mpc_hz": config.mpc_frequency,
        "physics_hz": args.physics_hz, "decimation": decimation,
        "seed": args.seed, "command_mode": args.command_mode, "command": args.command,
        "self_collision": args.self_collision, "headless": args.headless,
        "episodes": args.episodes, "updates_per_episode": updates,
        "warmup_updates": args.warmup_updates, "warmup_s": warmup_s,
        "mpc_batch_ms": stats(mpc_ms), "physics_per_control_step_ms": stats(physics_ms),
        "total_control_step_ms": stats(total_ms), "wall_s": elapsed,
        "mpc_p95_within_realtime_budget": float(np.percentile(mpc_ms, 95)) <= 1000 / config.mpc_frequency,
        "mpc_solves_per_second": transitions / (sum(mpc_ms) / 1000),
        "control_env_steps_per_second": throughput,
        "physics_env_steps_per_second": transitions * decimation / elapsed,
        "real_time_factor": len(total_ms) / config.mpc_frequency / elapsed,
        "fallen_env_fraction": fallen_fraction,
        "base_height_range_m": [min_height, max_height],
        "mean_xy_velocity_error_m_per_s": velocity_error_sum / len(total_ms),
        "target_control_env_steps_per_second": args.target_env_steps_per_second,
        "throughput_target_met": throughput >= args.target_env_steps_per_second,
        "all_robots_survived": fallen_fraction == 0.0,
        "rl_training_validated": False,
        "assessment": "Throughput and closed-loop smoke test only; policy learning, reward, "
                      "domain randomization and asynchronous episode resets are not benchmarked.",
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "jax_memory_stats": jax.devices()[0].memory_stats(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved benchmark: {args.output}", flush=True)
    print(f"Benchmark complete: {args.episodes} episode(s), "
          f"{updates} MPC updates per episode, "
          f"{updates / config.mpc_frequency:.2f}s simulated per episode.", flush=True)
    if not args.headless and not args.close_on_finish:
        simulation.world.pause()
        print("Simulation paused; the GUI will remain open until you close its window. "
              "Use --episode-length / --episodes for a longer run, or "
              "--close-on-finish to exit automatically.", flush=True)
        while app.is_running():
            app.update()


if __name__ == "__main__":
    main(parser().parse_args())
