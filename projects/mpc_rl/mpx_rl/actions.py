"""Isaac Lab action term: policy -> scales -> batched MPC -> motor effort."""

import math
import torch
from omni.isaac.lab.managers import ActionTerm, ActionTermCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.utils.math import quat_rotate_inverse

from .actuation import GO2_JOINT_NAMES as JOINT_NAMES, joint_velocity_effort
from .bridge import BatchedWeightMPC
from .weights import ACTION_DIM, DEFAULT_WEIGHT_PARAM, WeightParameterization

FOOT_NAMES = [f"{leg}_foot" for leg in ("FL", "FR", "RL", "RR")]


class MPCWeightAction(ActionTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.parameterization = WeightParameterization(
            cfg.weight_size, cfg.weight_param, cfg.scale_max, legacy_scale_min=cfg.legacy_scale_min,
        )
        if not math.isclose(env.step_dt, 0.02):
            raise ValueError("MPX Go2 config requires one MPC update every 0.02 s")
        self.joint_ids, names = self._asset.find_joints(JOINT_NAMES, preserve_order=True)
        self.foot_ids, feet = self._asset.find_bodies(FOOT_NAMES, preserve_order=True)
        if names != JOINT_NAMES or feet != FOOT_NAMES:
            raise ValueError(f"Robot layout differs from MPX: joints={names}, feet={feet}")
        self._raw = torch.zeros(env.num_envs, self.action_dim, device=env.device)
        self._scales = torch.ones(env.num_envs, cfg.weight_size, device=env.device)
        self._previous_scales = torch.ones_like(self._scales)
        self.torque = torch.zeros(env.num_envs, 12, device=env.device)
        self.joint_pos_ref = torch.zeros_like(self.torque)
        self.joint_vel_ref = torch.zeros_like(self.torque)
        self.pending_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.bridge = BatchedWeightMPC(env.num_envs, cfg.nominal_diagonals, device=env.device,
                                      return_trajectories=cfg.return_trajectories)
        self.kinematics_error = None

    @property
    def action_dim(self):
        return self.parameterization.action_dim

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._scales

    @property
    def previous_scales(self):
        return self._previous_scales

    def measurements(self):
        data = self._asset.data
        # Lab 1.4 exposes the link-origin velocity with the COM correction applied.
        root = data.root_link_state_w
        origins = self._env.scene.env_origins
        qpos = torch.cat((root[:, :3] - origins, root[:, 3:7], data.joint_pos[:, self.joint_ids]), dim=-1)
        qvel = torch.cat((root[:, 7:10], quat_rotate_inverse(root[:, 3:7], root[:, 10:13]),
                           data.joint_vel[:, self.joint_ids]), dim=-1)
        feet = (data.body_pos_w[:, self.foot_ids] - origins[:, None]).reshape(self.num_envs, 12)
        return qpos, qvel, feet

    def process_actions(self, actions):
        if not torch.isfinite(actions).all():
            raise FloatingPointError("Non-finite policy action")
        self._raw.copy_(actions)
        self._previous_scales.copy_(self._scales)
        if self.cfg.nominal_only:
            self._scales.fill_(1)
        else:
            self._scales.copy_(self.parameterization(actions))
        measured = self.measurements()
        if self.kinematics_error is None:
            self.kinematics_error = self.bridge.validate_kinematics(measured)
            print(f"[MPX] USD/MJCF foot error: {self.kinematics_error:.6f} m", flush=True)
        commands = self._env.command_manager.get_command("base_velocity")
        previous_scales = None
        if self.cfg.compute_scale_sensitivity and not self.cfg.nominal_only:
            previous_scales = self.parameterization.expand(self._previous_scales)
        self.torque, self.joint_pos_ref, self.joint_vel_ref = self.bridge.solve(
            measured, commands, self.parameterization.expand(self._scales), self.pending_reset,
            return_joint_targets=True, previous_scales=previous_scales,
        )
        finite = (torch.isfinite(self.torque) & torch.isfinite(self.joint_pos_ref)
                  & torch.isfinite(self.joint_vel_ref)).all()
        if previous_scales is not None:
            finite &= torch.isfinite(self.bridge.scale_sensitivity_cost).all()
        if not finite:
            raise FloatingPointError("Non-finite MPC torque, joint targets or scale sensitivity")
        self.pending_reset.zero_()

    def apply_actions(self):
        data = self._asset.data
        joint_pos = data.joint_pos[:, self.joint_ids]
        joint_vel = data.joint_vel[:, self.joint_ids]
        # Neutralize the inherited motor PD and send the joint feedback through its effort input.
        self._asset.set_joint_position_target(joint_pos, joint_ids=self.joint_ids)
        self._asset.set_joint_velocity_target(joint_vel, joint_ids=self.joint_ids)
        effort = joint_velocity_effort(self.torque, self.joint_vel_ref, joint_vel)
        self._asset.set_joint_effort_target(effort, joint_ids=self.joint_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw[ids] = 0
        self._scales[ids] = 1
        self._previous_scales[ids] = 1
        self.torque[ids] = 0
        self.joint_pos_ref[ids] = self._asset.data.joint_pos[ids][:, self.joint_ids]
        self.joint_vel_ref[ids] = self._asset.data.joint_vel[ids][:, self.joint_ids]
        # Reset lazily, after Isaac Lab has written the new measured state.
        self.pending_reset[ids] = True


@configclass
class MPCWeightActionCfg(ActionTermCfg):
    class_type: type = MPCWeightAction
    asset_name: str = "robot"
    weight_size: int = ACTION_DIM
    weight_param: str = DEFAULT_WEIGHT_PARAM
    scale_max: float = 4.0
    legacy_scale_min: float | None = None
    nominal_only: bool = False
    nominal_diagonals: dict[str, list[float]] | None = None
    return_trajectories: bool = False
    compute_scale_sensitivity: bool = False
