"""Real PhysX contract check: inherited settings, history and asynchronous resets."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
from mpx_rl.runtime import (
    LOW_SPEED_TERRAINS, add_project_args, build_cfg, restore_contract, runner_config, selected_terrain_types, start_app,
    terrain_curriculum_options,
)


def main(args):
    import jax
    import numpy as np
    import torch
    from omni.isaac.lab.envs import ManagerBasedRLEnv
    from omni.isaac.lab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
    from mpx_rl.wrapper import CachedRslRlWrapper
    if args.checkpoint:
        restore_contract(args)
    cfg, agent = build_cfg(args)
    reference = UnitreeGo2RoughEnvCfg()
    terrain_types = selected_terrain_types(args)
    curriculum_enabled, curriculum_speed = terrain_curriculum_options(args)
    reduced_commands = not LOW_SPEED_TERRAINS.isdisjoint(terrain_types)
    push = bool(args.push) and not reduced_commands
    events = cfg.events.to_dict()
    expected_events = reference.events.to_dict()
    del expected_events["push_robot"]
    assert cfg.rewards.flat_orientation_l2.weight == (0.0 if reduced_commands else -2.5)
    if reduced_commands:
        expected_events["add_base_mass"] = None
        expected_events["base_external_force_torque"] = None
        expected_events["reset_base"]["params"]["pose_range"] = {}
        expected_events["reset_base"]["params"]["velocity_range"] = {}
        assert not cfg.observations.policy.enable_corruption
        velocity = cfg.commands.base_velocity
        assert velocity.ranges.lin_vel_x == velocity.ranges.lin_vel_y == (-0.5, 0.5)
        assert velocity.ranges.ang_vel_z == (-0.5, 0.5)
        assert velocity.heading_control_stiffness == 0.25
        assert velocity.ranges.heading == reference.commands.base_velocity.ranges.heading
    else:
        assert cfg.commands.base_velocity.ranges.to_dict() == reference.commands.base_velocity.ranges.to_dict()
        assert cfg.commands.base_velocity.heading_control_stiffness == reference.commands.base_velocity.heading_control_stiffness
    assert (events.pop("push_robot") is not None) == push
    assert events == expected_events
    assert (getattr(cfg.curriculum, "push_strength", None) is not None) == push
    actuator = cfg.scene.robot.actuators["base_legs"].to_dict()
    reference_actuator = reference.scene.robot.actuators["base_legs"].to_dict()
    assert all(actuator[key] == value for key, value in reference_actuator.items() if key != "armature")
    rewards = cfg.rewards.to_dict()
    adjusted_rewards = {"flat_orientation_l2", "feet_air_time", "action_rate_l2", "undesired_contacts"}
    assert all(rewards[key] == value for key, value in reference.rewards.to_dict().items()
               if key not in adjusted_rewards)
    if terrain_types:
        generator = cfg.scene.terrain.terrain_generator
        assert cfg.scene.terrain.terrain_type == "generator"
        assert tuple(generator.sub_terrains) == ("plane", *terrain_types)
        assert generator.curriculum
        assert cfg.scene.terrain.max_init_terrain_level == (0 if curriculum_enabled else None)
        assert (cfg.curriculum.terrain_levels is not None) == curriculum_enabled
        if curriculum_enabled:
            assert cfg.curriculum.terrain_levels.params["speed"] == curriculum_speed
    else:
        assert cfg.scene.terrain.terrain_type == "plane"
        assert cfg.curriculum.terrain_levels is None
    env = CachedRslRlWrapper(ManagerBasedRLEnv(cfg=cfg))
    try:
        terrain = env.unwrapped.scene.terrain
        if terrain_types:
            initial_levels = terrain.terrain_levels.clone()
            if curriculum_enabled:
                assert (initial_levels == 0).all().item()
        term = env.unwrapped.action_manager.get_term("mpc_weights")
        zero = torch.zeros(env.num_envs, env.num_actions, device=env.device)
        obs, _ = env.get_observations()
        before = obs.clone()
        again, _ = env.get_observations()
        torch.testing.assert_close(before, again)
        for _ in range(3):
            env.step(zero)
        # Trigger only environment 0's timeout through the normal step path.
        env.episode_length_buf[0] = env.max_episode_length - 1
        obs, reward, done, extras = env.step(zero)
        assert done[0].item() and not done[1:].any().item()
        assert extras["time_outs"][0].item()
        if terrain_types and not curriculum_enabled:
            torch.testing.assert_close(terrain.terrain_levels, initial_levels)
        # A reset history must repeat the new state, never carry frames from the old episode.
        manager = env.unwrapped.observation_manager
        for buffer in manager._group_obs_term_history_buffer["policy"].values():
            history = buffer.buffer[0]
            torch.testing.assert_close(history, history[:1].expand_as(history))
        env.step(zero)
        counts = term.bridge.reset_count.tolist()
        assert counts[0] == 2 and all(count == 1 for count in counts[1:])
        np.testing.assert_allclose(np.array(term.bridge.data.time), [0.02] + [0.1] * (env.num_envs - 1), atol=1e-6)
        assert torch.isfinite(obs).all().item() and torch.isfinite(reward).all().item()
        assert term.torque.abs().max().item() <= 25.0001
        assert env.unwrapped.scene["robot"].data.applied_torque.abs().max().item() <= 23.5001
        # Verify exported MLP matches the deterministic actor, if a checkpoint is provided.
        if args.checkpoint:
            from rsl_rl.runners import OnPolicyRunner
            runner = OnPolicyRunner(env, runner_config(args, env, agent), log_dir=None, device=args.device)
            runner.load(str(args.checkpoint.resolve()), load_optimizer=False)
            scripted = torch.jit.load(str(args.checkpoint.parent / "exported/policy.pt"), map_location=args.device)
            with torch.inference_mode():
                torch.testing.assert_close(scripted(obs), runner.get_inference_policy()(obs))
        report = {"settings_match_reference": True, "history_read_is_idempotent": True,
                  "timeout_bootstrap_flag_correct": True, "reset_history_cleared": True,
                  "independent_mpc_reset_counts": counts, "motor_torque_limits_respected": True,
                  "kinematics_error_m": term.kinematics_error, "num_observations": env.num_obs,
                  "export_matches_actor": bool(args.checkpoint), "jax_devices": [str(x) for x in jax.devices()]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("[MPX] " + json.dumps(report), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser)
    parser.add_argument("--output", type=Path, default=Path("artifacts/mpc_rl/env_checks.json"))
    args, app = start_app(parser)
    try:
        if args.num_envs < 2 or args.episode_length < 1:
            raise ValueError("check_env needs >= 2 environments and episode length >= 1 second")
        main(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        app.close()
