"""Go2 rough-terrain PPO with asymmetric MPC observations (Lab v1.4.1)."""

from copy import deepcopy
import torch
import omni.isaac.lab.sim as sim_utils
import omni.physics.tensors.impl.api as physx
from pxr import Usd, UsdPhysics
from omni.isaac.lab.managers import ManagerTermBase, ObservationTermCfg as ObsTerm, SceneEntityCfg
from omni.isaac.lab.utils import configclass
from omni.isaac.lab.managers import RewardTermCfg as RewTerm
from omni.isaac.lab.utils.math import quat_apply
from omni.isaac.lab.utils.noise import NoiseCfg, UniformNoiseCfg, uniform_noise
from omni.isaac.lab_tasks.manager_based.locomotion.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg
from omni.isaac.lab_tasks.manager_based.locomotion.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg

from mpx.config import config_go2_cen
from omni.isaac.lab.envs.mdp import undesired_contacts

from .actions import FOOT_NAMES, MPCWeightActionCfg
from .actuation import go2_joint_armature
from .contact import sum_contact_patches


def base_pose(env):
    """Local base position and scalar-first quaternion; explicit pose input."""
    robot = env.scene["robot"]
    return torch.cat((robot.data.root_pos_w - env.scene.env_origins, robot.data.root_quat_w), dim=-1)


def base_pose_noise(data, cfg):
    noisy = uniform_noise(data, cfg)
    return torch.cat((noisy[:, :3], torch.nn.functional.normalize(noisy[:, 3:], dim=-1)), dim=-1)


def contact_bit_flip(data, cfg):
    return torch.where(torch.rand_like(data) < cfg.probability, 1.0 - data, data)


@configclass
class ContactNoiseCfg(NoiseCfg):
    func = contact_bit_flip
    probability: float = 0.01


def foot_forces(env, sensor_cfg, delay_steps=0):
    sensor = env.scene.sensors[sensor_cfg.name]
    # The sensor history advances every physics tick. Index zero is the current sample.
    forces = sensor.data.net_forces_w_history[:, delay_steps, sensor_cfg.body_ids]
    pending = env.action_manager.get_term("mpc_weights").pending_reset
    return forces.masked_fill(pending[:, None, None], 0.0)


def foot_contact(env, sensor_cfg, delay_steps=0):
    forces = foot_forces(env, sensor_cfg, delay_steps)
    threshold = env.scene.sensors[sensor_cfg.name].cfg.force_threshold
    return (forces.norm(dim=-1) > threshold).to(forces.dtype)


def feet_air_time(env, command_name, sensor_cfg, target_air_time):
    """Score each touchdown by how closely its air time matches the MPC swing duration."""
    sensor = env.scene.sensors[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt, abs_tol=0.5 * env.physics_dt)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    swing_reward = (target_air_time - (last_air_time - target_air_time).abs()).clamp_min(0.0)
    moving = env.command_manager.get_command(command_name)[:, :2].norm(dim=1) > 0.1
    return (swing_reward * first_contact).sum(dim=1) * moving


def base_height_l2(env, sensor_cfg, target_height):
    """Compute the squared error of the base height above the scanned terrain."""
    ray_heights = env.scene.sensors[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid_hits = torch.isfinite(ray_heights)
    hit_count = valid_hits.sum(dim=1)
    terrain_height = ray_heights.masked_fill(~valid_hits, 0.0).sum(dim=1) / hit_count.clamp_min(1)
    terrain_height = torch.where(hit_count > 0, terrain_height, env.scene.env_origins[:, 2])
    base_height = env.scene["robot"].data.root_pos_w[:, 2] - terrain_height
    return (base_height - target_height).square()


def scale_rate_l2(env):
    """Sum the squared changes of the MPC weight scales."""
    term = env.action_manager.get_term("mpc_weights")
    return (term.processed_actions - term.previous_scales).square().sum(dim=1)


def log_scale_rate_l2(env):
    """Sum the squared changes of the natural log of the MPC weight scales."""
    term = env.action_manager.get_term("mpc_weights")
    return (term.processed_actions.log() - term.previous_scales.log()).square().sum(dim=1)


def sctr_scale_rate(env):
    """Weight the predicted MPC trajectory change by the MPC tracking metric."""
    term = env.action_manager.get_term("mpc_weights")
    if term.cfg.nominal_only:
        return torch.zeros_like(term.processed_actions[:, 0])
    return term.bridge.scale_sensitivity_cost


def sctr_reg_scale_rate(env):
    """Normalize SCTR costs by their L2 norm across environments."""
    cost = sctr_scale_rate(env)
    return cost / (1.0 + torch.linalg.vector_norm(cost))


class FootContactForce(ManagerTermBase):
    """Net world-axis normal and tangential terrain force on each foot."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        sensor_cfg = cfg.params["sensor_cfg"]
        sensor = env.scene.sensors[sensor_cfg.name]
        paths = sensor.body_physx_view.prim_paths
        feet = [paths[offset + foot_id] for offset in range(0, len(paths), sensor.num_bodies)
                for foot_id in sensor_cfg.body_ids]
        terrain = env.scene.stage.GetPrimAtPath(env.scene.terrain.cfg.prim_path)
        colliders = [str(prim.GetPath()) for prim in Usd.PrimRange(terrain) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if not colliders:
            raise RuntimeError("Cannot find collision shapes for the Go2 terrain contact forces")

        self._physics_view = physx.create_simulation_view("torch")
        self._physics_view.set_subspace_roots("/")
        # The list-of-sensor-patterns overload takes one filter list per pattern.
        filters_per_foot = [colliders] * len(feet)
        # The Go2 feet are spherical. Allow a shared budget for multiple patches
        # per foot on triangle-mesh terrain.
        self._view = self._physics_view.create_rigid_contact_view(feet, filters_per_foot, 32 * len(feet))
        sensor_index = {str(path): i for i, path in enumerate(self._view.sensor_paths)}
        self._indices = torch.tensor([sensor_index[str(path)] for path in feet], device=env.device)

    def __call__(self, env, sensor_cfg):
        normals = foot_forces(env, sensor_cfg)
        if env._sim_step_counter == 0:
            return normals.flatten(1)
        friction, _, counts, starts = self._view.get_friction_data(env.physics_dt)
        tangent = sum_contact_patches(friction, counts, starts).sum(dim=1)
        tangent = tangent[self._indices].reshape_as(normals)
        pending = env.action_manager.get_term("mpc_weights").pending_reset
        return (normals + tangent.masked_fill(pending[:, None, None], 0.0)).flatten(1)


def applied_joint_torque(env):
    term = env.action_manager.get_term("mpc_weights")
    torque = env.scene["robot"].data.applied_torque[:, term.joint_ids]
    return torque.masked_fill(term.pending_reset[:, None], 0.0)


def previous_mpc_trajectory(env, index):
    term = env.action_manager.get_term("mpc_weights")
    trajectory = term.bridge.trajectories[index].flatten(1)
    return trajectory.masked_fill(term.pending_reset[:, None], 0.0)

@configclass
class WeightActionsCfg:
    mpc_weights: MPCWeightActionCfg = MPCWeightActionCfg()


@configclass
class Go2MPCEnvCfg(UnitreeGo2RoughEnvCfg):
    legacy_observations: bool = False
    critic_mpc_trajectories: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.actions = WeightActionsCfg()
        self.scene.robot.actuators["base_legs"].armature = go2_joint_armature(config_go2_cen.model_path)
        self.observations.policy.base_pose = ObsTerm(func=base_pose)
        if not self.legacy_observations:
            self.configure_asymmetric_observations()
        self.scene.num_envs = 4096
        # Match multi_env_issac.py: 500 Hz physics, 50 Hz MPC/policy.
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.sim.physx.gpu_found_lost_pairs_capacity = 2 ** 22
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 2 ** 22
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2 ** 22
        # Use local shading with the inherited terrain-generation settings.
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.3, 0.25))
        self.scene.sky_light.spawn.texture_file = None
        self.commands.base_velocity.debug_vis = False
        self.rewards.flat_orientation_l2.weight = -2.5
        self.rewards.dof_acc_l2.weight = 0.0
        # self.rewards.dof_torques_l2.weight = 0.0
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.33)
        # self.rewards.base_height_l2 = RewTerm(
        #     func=base_height_l2,
        #     weight=-1.5,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner"), "target_height": 0.33},
        # )
        air_time_reward = self.rewards.feet_air_time
        air_time_reward.func = feet_air_time
        air_time_reward.params.pop("threshold")
        air_time_reward.params["target_air_time"] = (1.0 - config_go2_cen.duty_factor) / config_go2_cen.step_freq
        self.rewards.feet_air_time.weight=0.25
        self.rewards.action_rate_l2.weight = 0.0
        self.rewards.undesired_contacts = RewTerm(
            func=undesired_contacts,
            weight = 0.0,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=r"(FL|FR|RL|RR)_(thigh|calf)",
                ),
                "threshold":1.0,
            },
        )

    def configure_action_rate(self, mode, weight):
        term = self.rewards.action_rate_l2
        term.func = {
            "linear": scale_rate_l2,
            "log": log_scale_rate_l2,
            "sctr": sctr_scale_rate,
            "sctr-reg": sctr_reg_scale_rate,
        }[mode]
        term.weight = weight
        self.actions.mpc_weights.compute_scale_sensitivity = mode in ("sctr", "sctr-reg") and weight != 0.0

    def configure_asymmetric_observations(self):
        policy = self.observations.policy
        policy.height_scan = None
        feet = SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)
        policy.foot_contact = ObsTerm(func=foot_contact, params={"sensor_cfg": feet, "delay_steps": 1})
        critic = deepcopy(policy)
        critic.enable_corruption = False
        for term in vars(critic).values():
            if isinstance(term, ObsTerm):
                term.noise = None
        critic.foot_contact.params["delay_steps"] = 0
        critic.foot_contact_force = ObsTerm(func=FootContactForce, params={"sensor_cfg": deepcopy(feet)})
        critic.applied_joint_torque = ObsTerm(func=applied_joint_torque)
        if self.critic_mpc_trajectories:
            self.actions.mpc_weights.return_trajectories = True
            critic.mpc_state_trajectory = ObsTerm(func=previous_mpc_trajectory, params={"index": 0})
            critic.mpc_output_trajectory = ObsTerm(func=previous_mpc_trajectory, params={"index": 1})
        self.observations.critic = critic

        # Leave known commands and the policy's own previous action exact.
        policy.base_pose.noise = UniformNoiseCfg(func=base_pose_noise, n_min=-0.005, n_max=0.005)
        policy.foot_contact.noise = ContactNoiseCfg()


@configclass
class Go2MPCPPORunnerCfg(UnitreeGo2RoughPPORunnerCfg):
    experiment_name = "go2_centroidal_weights"
    # Same basic ELU MLP and PPO as the reference, smaller initial exploration
    # because each action changes the optimizer's objective rather than a joint target.
    def __post_init__(self):
        super().__post_init__()
        self.policy.init_noise_std = 0.3
        self.algorithm.entropy_coef = 0.0
