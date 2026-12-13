"""Checkpoint evaluation with the full policy -> parallel MPC -> PhysX path."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

from mpx_rl.runtime import add_project_args, build_cfg, restore_contract, runner_config, start_app


def main(args, app):
    import torch
    from omni.isaac.lab.envs import ManagerBasedRLEnv
    from rsl_rl.runners import OnPolicyRunner
    from mpx_rl.wrapper import CachedRslRlWrapper
    if args.checkpoint is not None:
        restore_contract(args)
    elif not args.nominal:
        raise ValueError("Specify --checkpoint or --nominal (fixed unit weights baseline)")
    cfg, agent = build_cfg(args)
    cfg.actions.mpc_weights.nominal_only = args.nominal
    # Evaluation can retain all train-time randomization for fair comparisons.
    if args.clean:
        cfg.observations.policy.enable_corruption = False
        cfg.events.base_external_force_torque = None
        cfg.events.push_robot = None
        cfg.curriculum.push_strength = None
    env = CachedRslRlWrapper(ManagerBasedRLEnv(cfg=cfg))
    try:
        if args.checkpoint is not None:
            from mpx_rl.deployment import save_deployment_spec
            save_deployment_spec(env, args.checkpoint.resolve().parent)
        rng_cpu, rng_cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        if not args.nominal:
            runner = OnPolicyRunner(env, runner_config(args, env, agent), log_dir=None, device=args.device)
            runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
            policy = runner.get_inference_policy(device=args.device)
            from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import export_policy_as_jit
            export_policy_as_jit(runner.alg.actor_critic, runner.obs_normalizer,
                                 path=str(args.checkpoint.resolve().parent / "exported"), filename="policy.pt")
        # Network construction must not change the environment's random stream
        # relative to the nominal baseline with the same seed.
        torch.set_rng_state(rng_cpu)
        torch.cuda.set_rng_state_all(rng_cuda)
        obs, _ = env.get_observations()
        term = env.unwrapped.action_manager.get_term("mpc_weights")
        weights = term.parameterization
        mpc_ms, policy_ms, total_ms, reward_sum, done_count, error_sum = [], [], [], 0.0, 0, 0.0
        trace, warmup_ms, valid_samples = [], 0.0, 0
        completed = 0
        with torch.inference_mode():
            for step in range(args.steps):
                if not app.is_running():
                    break
                torch.cuda.synchronize()
                start = perf_counter()
                command_before = env.unwrapped.command_manager.get_command("base_velocity").clone()
                actions = torch.zeros(env.num_envs, env.num_actions, device=env.device) if args.nominal else policy(obs)
                torch.cuda.synchronize()
                policy_done = perf_counter()
                obs, reward, done, _ = env.step(actions)
                torch.cuda.synchronize()
                elapsed = (perf_counter() - start) * 1000
                # First control step includes JAX compilation, reported separately.
                if step == 0:
                    compile_ms = elapsed
                if step < args.timing_warmup:
                    warmup_ms += elapsed
                else:
                    total_ms.append(elapsed)
                    mpc_ms.append(term.bridge.last_solve_ms)
                    policy_ms.append((policy_done - start) * 1000)
                reward_sum += reward.mean().item()
                done_count += done.sum().item()
                robot = env.unwrapped.scene["robot"]
                valid = ~done.bool()
                error_sum += (robot.data.root_lin_vel_b[valid, :2] - command_before[valid, :2]).norm(dim=1).sum().item()
                valid_samples += valid.sum().item()
                if not torch.isfinite(obs).all():
                    raise FloatingPointError("Non-finite observation during evaluation")
                if step % 10 == 0:
                    trace.append({"step": step, "scales_env0": term.processed_actions[0].tolist()})
                completed += 1
        if completed == 0:
            raise RuntimeError("Simulator closed before the first evaluation step")
        import numpy as np
        report = {"mode": "nominal" if args.nominal else "policy_mpc", "steps": completed,
                  "num_envs": env.num_envs, "first_step_including_compile_ms": compile_ms,
                  "timing_warmup_steps": args.timing_warmup, "warmup_total_ms": warmup_ms,
                  "control_batch_mean_ms": float(np.mean(total_ms)) if total_ms else None,
                  "control_batch_p95_ms": float(np.percentile(total_ms, 95)) if total_ms else None,
                  "mpc_batch_mean_ms": float(np.mean(mpc_ms)) if mpc_ms else None,
                  "mpc_batch_p95_ms": float(np.percentile(mpc_ms, 95)) if mpc_ms else None,
                  "policy_batch_mean_ms": float(np.mean(policy_ms)) if policy_ms else None,
                  "mpc_p95_within_20ms": bool(np.percentile(mpc_ms, 95) <= 20) if mpc_ms else None,
                  "control_p95_within_20ms": bool(np.percentile(total_ms, 95) <= 20) if total_ms else None,
                  "mean_step_reward": reward_sum / completed, "episode_ends": done_count,
                  "mean_xy_tracking_error": error_sum / valid_samples if valid_samples else None,
                  "mpc_batch_solves": term.bridge.solve_calls,
                  "foot_tracking_frame": term.bridge.mpc.foot_tracking_frame,
                  "mpc_reset_counts": term.bridge.reset_count.tolist(),
                  "weight_param": weights.weight_param, "action_names": weights.action_names,
                  "scale_names": weights.scale_names, "scale_trace": trace}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("[MPX] " + json.dumps({key: value for key, value in report.items() if key != "scale_trace"}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser)
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--timing-warmup", type=int, default=5, help="Initial steps excluded from timing statistics")
    parser.add_argument("--output", type=Path, default=Path("artifacts/mpc_rl/evaluation.json"))
    args, app = start_app(parser)
    try:
        if args.steps < 1 or args.timing_warmup < 1:
            raise ValueError("steps and timing-warmup must be positive")
        main(args, app)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        app.close()
