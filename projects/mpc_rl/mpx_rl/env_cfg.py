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

from omni.isaac.lab.envs import mdp
from omni.isaac.lab.managers import CurriculumTermCfg, EventTermCfg
from omni.isaac.lab.terrains import MeshPlaneTerrainCfg
from omni.isaac.lab.terrains.height_field import hf_terrains

from .actions import FOOT_NAMES, MPCWeightActionCfg
from .actuation import go2_joint_armature
from .contact import sum_contact_patches
from .runtime import DEFAULT_PUSH_VELOCITY_LIMIT, DEFAULT_TERRAIN_CURRICULUM_SPEED, LOW_SPEED_TERRAINS
from .training_terrain import BeveledBoxesTerrainCfg


def random_rough_curriculum(difficulty, cfg):
    """Increase the number of available rough-terrain height steps with difficulty."""
    low, high = cfg.noise_range
    steps = round(difficulty * (high - low) / cfg.noise_step)
    scaled_cfg = cfg.replace(noise_range=(low, low + steps * cfg.noise_step))
    return hf_terrains.random_uniform_terrain(difficulty, scaled_cfg)


def terrain_levels(env, env_ids, speed):
    """Adjust the terrain row at reset using the completed episode's travel distance."""
    terrain = env.scene.terrain
    position = env.scene["robot"].data.root_pos_w[env_ids, :2]
    distance = (position - terrain.env_origins[env_ids, :2]).norm(dim=1)
    completed = env.episode_length_buf[env_ids] > 0
    promotion_distance = 0.5 * terrain.cfg.terrain_generator.size[0] / speed
    move_up = completed & (distance > promotion_distance)
    command = env.command_manager.get_command("base_velocity")[env_ids, :2]
    move_down = completed & ~move_up & (distance < 0.5 * command.norm(dim=1) * env.max_episode_length_s)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()


def rotate_terrain_types(env, env_ids):
    """Visit every terrain type over successive episodes when there are too few robots."""
    terrain = env.scene.terrain
    columns = terrain.terrain_types[env_ids]
    next_columns = (columns + 1) % terrain.cfg.terrain_generator.num_cols
    columns = torch.where(env.episode_length_buf[env_ids] > 0, next_columns, columns)
    terrain.terrain_types[env_ids] = columns
    terrain.env_origins[env_ids] = terrain.terrain_origins[terrain.terrain_levels[env_ids], columns]


def push_strength(env, env_ids):
    """Ramp the horizontal velocity impulse to 0.2 m/s over 25,000 control steps."""
    limit = 0.2 * min(env.common_step_counter / 25_000, 1.0)
    push = env.event_manager.get_term_cfg("push_robot")
    push.params["velocity_range"] = {"x": (-limit, limit), "y": (-limit, limit)}
    return limit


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
        # self.rewards.dof_acc_l2.weight = 0.0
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

    def configure_terrain(self, terrain_types, small_terrain, *,
                          curriculum_enabled=True, curriculum_speed=DEFAULT_TERRAIN_CURRICULUM_SPEED,
                          boxes_angle=None):
        terrain = self.scene.terrain
        if not terrain_types:
            terrain.terrain_type = "plane"
            terrain.terrain_generator = None
            self.curriculum.terrain_levels = None
            return

        generator = terrain.terrain_generator
        generator.sub_terrains = {
            "plane": MeshPlaneTerrainCfg(),
            **{name: generator.sub_terrains[name] for name in terrain_types},
        }
        # for sub_terrain in generator.sub_terrains.values():
        #     sub_terrain.proportion = 1.0
        terrain_weights = {
            "plane": 0.1,
            "boxes": 0.3,
            "random_rough": 0.2,
            "hf_hyramid_slope": 0.2,
            "hf_hyramid_slope_inv": 0.2,
        }
        for name, sub_terrain in generator.sub_terrains.items():
            sub_terrain.proportion = terrain_weights.get(name, 1.0)

        if "boxes" in terrain_types:
            # Isaac Lab scales the box-height variation with row difficulty.
            generator.size = (8.5, 8.5)
            boxes = generator.sub_terrains["boxes"]
            if boxes_angle is not None:
                boxes = BeveledBoxesTerrainCfg(proportion=boxes.proportion, flat_patch_sampling=boxes.flat_patch_sampling,
                                              boxes_angle=boxes_angle)
                generator.sub_terrains["boxes"] = boxes
            boxes.grid_width = 0.3
            boxes.grid_height_range = (0.0, 0.05)
            boxes.holes = False
            boxes.platform_width = 2.0

        if "random_rough" in terrain_types:
            rough = generator.sub_terrains["random_rough"]
            rough.noise_range = (0.0, 0.05)
            rough.noise_step = 0.01
            rough.function = random_rough_curriculum

        # Both slope variants interpolate their slope magnitude by row difficulty.
        for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
            if name in terrain_types:
                generator.sub_terrains[name].slope_range = (0.0, 0.3)

        if not LOW_SPEED_TERRAINS.isdisjoint(terrain_types):
            self.rewards.flat_orientation_l2.weight = -0.1 # -0.5
            velocity = self.commands.base_velocity
            # velocity.ranges.lin_vel_x = (-0.5, 0.5)
            # velocity.ranges.lin_vel_y = (-0.5, 0.5)
            velocity.ranges.ang_vel_z = tuple(0.5 * bound for bound in velocity.ranges.ang_vel_z)
            velocity.heading_control_stiffness *= 0.5

            self.events.add_base_mass = None
            self.events.base_external_force_torque = None
            # Reset to the default root state at each terrain origin.
            self.events.reset_base.params["pose_range"] = {}
            self.events.reset_base.params["velocity_range"] = {}
            self.observations.policy.enable_corruption = False

        if small_terrain:
            generator.num_rows = 4
            generator.num_cols = 10
        # Isaac Lab assigns whole columns by proportion. Reserve equal room for every type.
        num_types = len(generator.sub_terrains)
        # max_cols = min(generator.num_cols, self.scene.num_envs)
        # generator.num_cols = num_types * max(1, max_cols // num_types)
        generator.num_cols = 10
        # Build the same ordered terrain grid for both training conditions.
        generator.curriculum = True
        terrain.max_init_terrain_level = 0 if curriculum_enabled else None
        self.curriculum.terrain_levels = (
            CurriculumTermCfg(func=terrain_levels, params={"speed": curriculum_speed})
            if curriculum_enabled else None
        )
        if self.scene.num_envs < num_types:
            self.curriculum.rotate_terrain_types = CurriculumTermCfg(func=rotate_terrain_types)

    def configure_push(self):
        velocity_range = (-DEFAULT_PUSH_VELOCITY_LIMIT, DEFAULT_PUSH_VELOCITY_LIMIT)
        self.events.push_robot = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": velocity_range, "y": velocity_range}},
        )
        self.curriculum.push_strength = CurriculumTermCfg(func=push_strength)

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
