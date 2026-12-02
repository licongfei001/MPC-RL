"""Compare the portable observation/history adapter against the real Isaac Lab manager."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from mpx_rl.runtime import add_project_args, build_cfg, restore_contract, start_app


def check(args):
    import numpy as np
    import torch
    import mujoco
    from omni.isaac.lab.envs import ManagerBasedRLEnv
    from omni.isaac.lab.utils.math import quat_from_euler_xyz
    from mpx.config import config_go2_cen as config_go2
    from mpx_rl.actuation import go2_joint_armature
    from mpx_rl.wrapper import CachedRslRlWrapper
    from mpx_rl.deployment import save_deployment_spec
    from mpx_rl.mujoco_deployment import CheckpointPolicy, MujocoDeployment, ObservationHistory, make_model, rotation
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required")
    restore_contract(args)
    cfg, _ = build_cfg(args)
    cfg.scene.num_envs = 1
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.terrain_levels = None
    cfg.observations.policy.enable_corruption = False
    env = CachedRslRlWrapper(ManagerBasedRLEnv(cfg=cfg))
    try:
        # Store the clean parity fixture separately; do not replace training noise metadata.
        spec = save_deployment_spec(env, args.output.parent / f"parity_{args.history}")
        sim = MujocoDeployment(make_model(Path(config_go2.model_path), spec["physics_dt"]), spec)
        armature_by_joint = go2_joint_armature(config_go2.model_path)
        expected_armature = [armature_by_joint[name] for name in spec["motor"]["joint_names"]]
        np.testing.assert_allclose(sim.model.dof_armature[sim.motor_vadr], expected_armature)
        history = ObservationHistory(spec)
        robot = env.unwrapped.scene["robot"]
        manager = env.unwrapped.observation_manager
        manager.reset()
        errors = []
        for frame_index in range(4):
            state = robot.data.default_root_state.clone()
            state[:, :3] = env.unwrapped.scene.env_origins + torch.tensor([[0.2, -0.1, 0.45]], device=env.device)
            angles = torch.tensor([0.1 + 0.02 * frame_index, -0.15, 0.8], device=env.device)
            state[:, 3:7] = quat_from_euler_xyz(angles[:1], angles[1:2], angles[2:3])
            state[:, 7:13] = torch.tensor([[0.12, -0.08, 0.03, 0.2, -0.15, 0.3]], device=env.device)
            q = robot.data.default_joint_pos + frame_index * 0.01
            dq = torch.arange(12, device=env.device).unsqueeze(0) * 0.01
            robot.write_root_state_to_sim(state)
            robot.write_joint_state_to_sim(q, dq)
            env.unwrapped.scene.write_data_to_sim()
            env.unwrapped.sim.forward()
            env.unwrapped.scene.update(env.unwrapped.physics_dt)
            if "height_scanner" in spec:
                # Teleporting without a control step must invalidate the legacy scan cache.
                env.unwrapped.scene["height_scanner"].update(env.unwrapped.step_dt, force_recompute=True)
            command = np.array([0.2, -0.1, 0.15], dtype=np.float32)
            action = np.linspace(-0.3, 0.3, env.num_actions, dtype=np.float32) + frame_index * 0.01
            env.unwrapped.command_manager.get_command("base_velocity")[:] = torch.tensor(command, device=env.device)
            env.unwrapped.action_manager._action[:] = torch.tensor(action, device=env.device)
            actual = manager.compute_group("policy")[0].cpu().numpy()

            # Same measured pose, COM velocity, angular velocity and joint state.
            sim.data.qpos[sim.root_qadr:sim.root_qadr + 3] = (robot.data.root_pos_w[0] - env.unwrapped.scene.env_origins[0]).cpu().numpy()
            sim.data.qpos[sim.root_qadr + 3:sim.root_qadr + 7] = robot.data.root_quat_w[0].cpu().numpy()
            r = rotation(sim.data.qpos[sim.root_qadr + 3:sim.root_qadr + 7])
            omega_b = robot.data.root_ang_vel_b[0].cpu().numpy()
            com_velocity = robot.data.root_lin_vel_w[0].cpu().numpy()
            sim.data.qvel[sim.root_vadr:sim.root_vadr + 3] = com_velocity - np.cross(r @ omega_b, r @ sim.model.body_ipos[sim.base])
            sim.data.qvel[sim.root_vadr + 3:sim.root_vadr + 6] = omega_b
            sim.data.qpos[sim.policy_qadr] = robot.data.joint_pos[0].cpu().numpy()
            sim.data.qvel[sim.policy_vadr] = robot.data.joint_vel[0].cpu().numpy()
            mujoco.mj_forward(sim.model, sim.data)
            portable = history.append(sim.frame(command, action))
            np.testing.assert_allclose(portable, actual, rtol=1e-5, atol=2e-6)
            errors.append(float(np.max(np.abs(portable - actual))))

        policy = CheckpointPolicy(args.checkpoint, spec["observation_dim"], "cpu", num_actions=env.num_actions)
        export = args.checkpoint.parent / "exported/policy.pt"
        if not export.exists():
            raise FileNotFoundError("Exported policy missing; run play.py once for the numerical policy comparison")
        scripted = torch.jit.load(str(export), map_location="cpu").eval()
        with torch.inference_mode():
            expected = scripted(torch.tensor(actual[None]))
            prediction = policy(portable)
            torch.testing.assert_close(prediction, expected)
        report = {"history": args.history, "num_observations": spec["observation_dim"],
                  "observation_max_abs_errors": errors, "checkpoint_matches_exported_policy": True,
                  "motor_armature": spec["motor"]["armature"],
                  "nonzero_rotation_and_velocity": True, "source_joint_order": spec["policy_joint_names"]}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print("[MPX] " + json.dumps(report), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    add_project_args(cli)
    cli.add_argument("--output", type=Path, default=Path("artifacts/mpc_rl/mujoco/parity.json"))
    args, app = start_app(cli)
    try:
        check(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        app.close()
