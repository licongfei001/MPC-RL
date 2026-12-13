"""One-stage PPO training of centroidal MPC weights; resume with --checkpoint PATH."""

import argparse
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

# Set before importing the launcher (which may import torch/JAX).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

from mpx_rl.runtime import (
    ACTION_RATES, CRITIC_FUSIONS, DEFAULT_ACTION_RATE_WEIGHT, add_project_args, build_cfg, contract, critic_options,
    restore_contract, runner_config, start_app,
)


def stop_tensorboard(process):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def start_tensorboard(log_dir, stack):
    if not Path("/.dockerenv").is_file():
        return

    try:
        process = subprocess.Popen([
            sys.executable, "-m", "tensorboard.main", "--logdir", str(log_dir.resolve()),
            "--host", "0.0.0.0", "--port", "6006",
        ])
    except OSError as error:
        print(f"[MPX] Could not start TensorBoard: {error}", file=sys.stderr, flush=True)
    else:
        stack.callback(stop_tensorboard, process)


def main(args, app):
    import torch
    from omni.isaac.lab.envs import ManagerBasedRLEnv
    from omni.isaac.lab.utils.io import dump_yaml
    from mpx_rl.runner import TerrainLoggingRunner
    from mpx_rl.wrapper import CachedRslRlWrapper

    if args.checkpoint:
        restore_contract(args)
    cfg, agent = build_cfg(args)
    if args.max_iterations is not None:
        agent.max_iterations = args.max_iterations
    if args.rollout_steps is not None:
        agent.num_steps_per_env = args.rollout_steps
    if args.entropy_coef is not None:
        agent.algorithm.entropy_coef = args.entropy_coef
    if args.istd is not None:
        agent.policy.init_noise_std = args.istd
    if agent.max_iterations < 1 or agent.num_steps_per_env < 2:
        raise ValueError("Need >= 1 iteration and >= 2 rollout steps")
    if args.num_envs * agent.num_steps_per_env < agent.algorithm.num_mini_batches:
        raise ValueError("Rollout has fewer samples than PPO minibatches")
    log_dir = args.log_dir
    log_root = Path(os.environ.get("MPX_TRAIN_LOG_ROOT", "logs/"))
    if log_dir is None:
        timestamp = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y%m%d_%H%M%S")
        log_dir = log_root / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "contract.json").write_text(json.dumps(contract(args), indent=2) + "\n")
    dump_yaml(str(log_dir / "env.yaml"), cfg)
    env = CachedRslRlWrapper(ManagerBasedRLEnv(cfg=cfg))
    with ExitStack() as stack:
        stack.callback(env.close)
        from mpx_rl.deployment import save_deployment_spec
        save_deployment_spec(env, log_dir)
        agent_cfg = runner_config(args, env, agent)
        dump_yaml(str(log_dir / "agent.yaml"), agent_cfg)
        if args.logger == "wandb":
            from mpx_rl.wandb_logging import WandbOnPolicyRunner, start_wandb

            run = stack.enter_context(start_wandb(args, agent_cfg, log_dir))
            runner = WandbOnPolicyRunner(env, agent_cfg, str(log_dir), args.device, wandb_run=run)
            stack.callback(runner.writer.close)
        else:
            runner = TerrainLoggingRunner(env, agent_cfg, log_dir=str(log_dir), device=args.device)
        runner.add_git_repo_to_log(__file__)
        if args.checkpoint:
            runner.load(str(args.checkpoint.resolve()))
        start_tensorboard(log_root, stack)
        term = env.unwrapped.action_manager.get_term("mpc_weights")
        weights = term.parameterization
        # Smoke tests verify actual actor parameters change, beyond running collection.
        initial = {name: value.detach().clone() for name, value in runner.alg.actor_critic.actor.named_parameters()}
        print(f"[MPX] Starting PPO with {weights.weight_param}: {env.num_actions} actor outputs, "
              f"{weights.weight_size} scales in [{weights.scale_min:g}, {weights.scale_max:g}]. "
              "first MPC calls compile JAX executables and can take several minutes.", flush=True)
        runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
        delta = sum((value - initial[name]).square().sum().item()
                    for name, value in runner.alg.actor_critic.actor.named_parameters()) ** 0.5
        if not delta > 0:
            raise RuntimeError("PPO did not update actor parameters")
        fusion, trajectories = critic_options(args)
        report = {"dynamics_model": "cen", "actor_parameter_l2_change": delta, "mpc_batch_solves": term.bridge.solve_calls,
                  "foot_tracking_frame": term.bridge.mpc.foot_tracking_frame,
                  "mpc_reset_counts": term.bridge.reset_count.tolist(), "num_envs": env.num_envs,
                  "num_observations": env.num_obs, "num_critic_observations": env.num_privileged_obs or env.num_obs,
                  "critic_fusion": fusion, "critic_mpc_trajectories": trajectories,
                  "num_actions": env.num_actions, "weight_size": weights.weight_size,
                  "weight_param": weights.weight_param, "scale_max": weights.scale_max,
                  "kinematics_error_m": term.kinematics_error,
                  "iterations_requested": agent.max_iterations, "seed": args.seed,
                  "finite_parameters": all(torch.isfinite(x).all().item() for x in runner.alg.actor_critic.parameters())}
        if not report["finite_parameters"]:
            raise FloatingPointError("Non-finite trained parameters")
        runner.save(str(log_dir / "model_final.pt"))
        (log_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print("[MPX] " + json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser)
    parser.add_argument("--initial-weight", choices=("ones", "nominal"), default="ones",
                        help="MPC baseline for new training (default: ones; --nominal-weights overrides it)")
    parser.add_argument("--max-iterations", type=int, default=10000)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--entropy-coef", type=float,
                        help="PPO entropy bonus coefficient (default: 0)")
    parser.add_argument("--istd", type=float,
                        help="PPO mean std (default: 0.3)")
    parser.add_argument("--action-rate", choices=ACTION_RATES,
                        help="MPC scale change penalty (disabled for new runs by default)")
    parser.add_argument("--action-rate-weight", type=float,
                        help=f"Non-positive penalty coefficient (default: {DEFAULT_ACTION_RATE_WEIGHT:g} when enabled)")
    parser.add_argument("--log-dir", type=Path, required=True,
                        help="必须在logs下 以特点命名 tb启动的目录是logs")
    parser.add_argument("--critic-fusion", choices=CRITIC_FUSIONS,
                        help="Use concat (default), split-mlp (group encoders), or temporal (Conv1d over each MPC "
                             "trajectory, requires --critic-mpc-trajectories)")
    parser.add_argument("--critic-mpc-trajectories", action=argparse.BooleanOptionalAction,
                        help="Include the previous MPC state and output horizons in the critic (default: off)")
    parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard",
                        help="Training logger (W&B also writes local TensorBoard events)")
    parser.add_argument("--wandb-project", help="W&B project (defaults to WANDB_PROJECT or the experiment name)")
    parser.add_argument("--wandb-entity", help="W&B team or username (defaults to the SDK configuration)")
    parser.add_argument("--wandb-name", help="W&B run name (defaults to WANDB_NAME or the log directory name)")
    args, app = start_app(parser)
    try:
        main(args, app)
    except BaseException:
        import traceback
        traceback.print_exc()
        # Sim 4.2 can swallow the Python failure exit code during Kit shutdown.
        os._exit(1)
    finally:
        app.close()
