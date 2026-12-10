"""Native MuJoCo sim2sim adapter. This module has no Isaac dependencies."""

from argparse import Namespace
from collections import deque
from math import atan, degrees
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from .actuation import GO2_JOINT_NAMES as MPC_JOINTS, joint_velocity_effort
from .box_terrain import box_bevel_rings, validate_boxes_angle

OBS_FUNCTIONS = {"base_lin_vel": "base_lin_vel", "base_ang_vel": "base_ang_vel",
                 "projected_gravity": "projected_gravity", "velocity_commands": "generated_commands",
                 "joint_pos": "joint_pos_rel", "joint_vel": "joint_vel_rel", "actions": "last_action",
                 "height_scan": "height_scan", "base_pose": "base_pose", "foot_contact": "foot_contact"}


def rotation(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, np.asarray(quaternion, dtype=np.float64))
    return result.reshape(3, 3)


def grid_pattern(scanner):
    # Use torch's float32 arange, indexing and flatten order exactly as Lab 1.4.
    x, y = [torch.arange(-size / 2, size / 2 + 1e-9, scanner["resolution"], dtype=torch.float32)
            for size in scanner["size"]]
    indexing = "xy" if scanner["ordering"] == "xy" else "ij"
    xx, yy = torch.meshgrid(x, y, indexing=indexing)
    return torch.stack((xx.flatten(), yy.flatten(), torch.zeros(xx.numel())), dim=-1).numpy().astype(np.float64)


class ObservationHistory:
    def __init__(self, spec, seed=42, noise=False):
        self.spec, self.noise = spec, noise
        self.rng = np.random.default_rng(seed)
        self.buffers = {term["name"]: deque(maxlen=term["history"]) for term in spec["terms"]}
        for term in spec["terms"]:
            if OBS_FUNCTIONS.get(term["name"]) != term["function"]:
                raise ValueError(f"Unsupported observation term: {term}")

    def reset(self):
        for history in self.buffers.values():
            history.clear()

    def append(self, frame):
        result = []
        for term in self.spec["terms"]:
            name = term["name"]
            value = np.asarray(frame[name], dtype=np.float32).copy()
            if value.size * term["history"] != term["output_dim"]:
                raise ValueError(f"Observation shape differs for {name}")
            noise = term["noise"]
            if self.noise and noise is not None:
                function = noise["func"].rsplit(":", 1)[-1]
                if function == "contact_bit_flip":
                    value = np.where(self.rng.random(value.shape) < noise["probability"], 1.0 - value, value)
                elif function in ("uniform_noise", "base_pose_noise") and noise["operation"] == "add":
                    value += self.rng.uniform(noise["n_min"], noise["n_max"], value.shape).astype(np.float32)
                    if function == "base_pose_noise":
                        value[3:] /= np.linalg.norm(value[3:])
                else:
                    raise ValueError(f"Unsupported deployment noise: {noise}")
            if term["clip"] is not None:
                value = np.clip(value, *term["clip"])
            if term["scale"] is not None:
                value *= np.asarray(term["scale"], dtype=np.float32)
            history = self.buffers[name]
            if not history:
                history.extend(value.copy() for _ in range(term["history"]))
            else:
                history.append(value.copy())
            result.extend(history)
        observation = np.concatenate(result).astype(np.float32)
        if observation.size != self.spec["observation_dim"] or not np.isfinite(observation).all():
            raise FloatingPointError("Invalid deployment observation")
        return observation


class CheckpointPolicy:
    def __init__(self, checkpoint, num_obs, device, num_actions=None):
        import yaml
        from rsl_rl.modules import ActorCritic, EmpiricalNormalization

        checkpoint = checkpoint.resolve()
        if num_actions is None:
            from .runtime import restore_contract, weight_options

            settings = Namespace(checkpoint=checkpoint)
            restore_contract(settings)
            num_actions = weight_options(settings).action_dim
        self.device = device
        self.num_actions = num_actions
        config = yaml.safe_load((checkpoint.parent / "agent.yaml").read_text())
        policy_cfg = config["policy"]
        if policy_cfg["class_name"] != "ActorCritic" and "critic_fusion" not in policy_cfg:
            raise ValueError("Only feedforward ActorCritic MLP checkpoints are supported")
        self.actor = ActorCritic(num_obs, 1, num_actions, actor_hidden_dims=policy_cfg["actor_hidden_dims"],
                                 critic_hidden_dims=[1], activation=policy_cfg["activation"]).actor.to(device).eval()
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        actor_state = {name.removeprefix("actor."): value for name, value in saved["model_state_dict"].items()
                       if name.startswith("actor.")}
        first = actor_state.get("0.weight")
        last = actor_state.get(f"{len(self.actor) - 1}.weight")
        if first is not None and first.ndim == 2 and first.shape[1] != num_obs:
            raise ValueError(f"{checkpoint} actor takes {first.shape[1]} observations, but deployment.json "
                             f"specifies {num_obs}. Use the metadata exported for this training run.")
        if last is not None and last.ndim == 2 and last.shape[0] != num_actions:
            raise ValueError(f"{checkpoint} actor outputs {last.shape[0]} values, but contract.json "
                             f"specifies {num_actions}. Use the contract saved with this checkpoint.")
        self.actor.load_state_dict(actor_state, strict=True)
        self.normalizer = torch.nn.Identity()
        if config["empirical_normalization"]:
            self.normalizer = EmpiricalNormalization(shape=[num_obs]).to(device).eval()
            self.normalizer.load_state_dict(saved["obs_norm_state_dict"], strict=True)

    def __call__(self, observation):
        tensor = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            result = self.actor(self.normalizer(tensor))
        if result.shape != (1, self.num_actions) or not torch.isfinite(result).all():
            raise FloatingPointError("Invalid policy action")
        return result


def terrain_defaults(terrain, rough_height, slope_angle):
    if rough_height is None:
        rough_height = 0.015 if terrain == "full" else 0.06
    if slope_angle is None:
        slope_angle = degrees(atan(0.1)) if terrain == "full" else 10.0
    return rough_height, slope_angle


def _add_ramp(asset, parent, name, start, end, half_width, height, uphill):
    vertices = [(x, y, 0) for x in (start, end) for y in (-half_width, half_width)]
    crest = end if uphill else start
    vertices.extend((crest, y, height) for y in (-half_width, half_width))
    ET.SubElement(asset, "mesh", name=name, vertex=" ".join(str(v) for vertex in vertices for v in vertex))
    ET.SubElement(parent, "geom", name=name, type="mesh", mesh=name,
                  rgba="0.45 0.5 0.4 1", friction="0.6 0.005 0.0001")


def _add_beveled_box(asset, course, name, x0, x1, y0, y1, height, lowest, gradient, bounds, rgba):
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    rings = box_bevel_rings((x0, x1, y0, y1), bounds, height, lowest, gradient, bottom=0.)
    rings[:, :, :2] -= (center_x, center_y)
    ET.SubElement(asset, "mesh", name=name, vertex=" ".join(map(str, rings.ravel())))
    ET.SubElement(course, "geom", name=name, type="mesh", mesh=name,
                  pos=f"{center_x} {center_y} 0", rgba=rgba, friction="0.6 0.005 0.0001")


def _add_full_terrain(asset, world, rng, spawn_origin, spawn_yaw, slope_angle, terrain_width,
                      rough_length, rough_height, rough_grid_size, rough_noise_step,
                      boxes_length, box_size, box_height, boxes_angle):
    rise = 0.5
    half_width = terrain_width / 2
    ramp_length = rise / np.tan(np.deg2rad(slope_angle))
    rough_start = 1.0 + ramp_length
    boxes_start = rough_start + rough_length
    descent_start = boxes_start + boxes_length
    course = ET.SubElement(world, "frame", pos=f"{spawn_origin[0]} {spawn_origin[1]} 0",
                           quat=f"{np.cos(spawn_yaw / 2)} 0 0 {np.sin(spawn_yaw / 2)}")
    _add_ramp(asset, course, "full_slope_up", 1.0, rough_start, half_width, rise, uphill=True)
    _add_ramp(asset, course, "full_slope_down", descent_start, descent_start + ramp_length,
              half_width, rise, uphill=False)

    # Sample discrete Isaac-style noise and return to the platform elevation at the patch edges.
    rows = max(3, int(np.ceil(terrain_width / rough_grid_size)) + 1)
    cols = max(3, int(np.ceil(rough_length / rough_grid_size)) + 1)
    max_level = int(np.nextafter(rough_height / rough_noise_step, np.inf))
    heights = np.zeros((rows, cols))
    heights[1:-1, 1:-1] = rng.integers(0, max_level + 1, size=(rows - 2, cols - 2))
    heights *= rough_noise_step / rough_height
    ET.SubElement(asset, "hfield", name="full_rough", nrow=str(rows), ncol=str(cols),
                  size=f"{rough_length / 2} {half_width} {rough_height} {rise}")
    ET.SubElement(course, "geom", name="full_rough", type="hfield", hfield="full_rough",
                  pos=f"{rough_start + rough_length / 2} 0 {rise}",
                  rgba="0.35 0.4 0.3 1", friction="0.6 0.005 0.0001")

    # Crop the final row and column so boxes cover the full rectangular section.
    x_edges = np.arange(0., boxes_length, box_size)
    y_edges = np.arange(0., terrain_width, box_size)
    x_edges = np.append(x_edges[x_edges < boxes_length], boxes_length) + boxes_start
    y_edges = np.append(y_edges[y_edges < terrain_width], terrain_width) - half_width
    box_tops = rise + rng.uniform(-box_height, box_height, size=(len(x_edges) - 1, len(y_edges) - 1))
    # Extend the higher boxes down to the lowest platform so ramps overlap
    # continuously where four cells meet.
    bounds = (x_edges[0], x_edges[-1], y_edges[0], y_edges[-1])
    lowest = box_tops.min()
    gradient = np.tan(np.deg2rad(boxes_angle)) if boxes_angle is not None else None
    for i, (x0, x1) in enumerate(zip(x_edges[:-1], x_edges[1:])):
        for j, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
            name = f"full_box_{i}_{j}"
            rgba = "0.6 0.55 0.45 1" if (i + j) % 2 == 0 else "0.5 0.45 0.35 1"
            height = box_tops[i, j]
            if gradient is not None and height > lowest:
                _add_beveled_box(asset, course, name, x0, x1, y0, y1, height, lowest, gradient, bounds, rgba)
            else:
                half_height = height / 2
                ET.SubElement(course, "geom", name=name, type="box",
                              pos=f"{(x0 + x1) / 2} {(y0 + y1) / 2} {half_height}",
                              size=f"{(x1 - x0) / 2} {(y1 - y0) / 2} {half_height}",
                              rgba=rgba, friction="0.6 0.005 0.0001")
    return heights


def make_model(robot_xml, physics_dt, terrain="flat", seed=42, rough_height=None, scene=None,
               *, stair_height=0.06, stair_depth=0.3, slope_angle=None,
               spawn_origin=(0., 0., 0.), spawn_yaw=0., roughness=1.0, terrain_width=3.0,
               rough_length=3.0, rough_grid_size=0.1, rough_noise_step=0.005,
               boxes_length=2.0, box_size=1.0, box_height=0.015, boxes_angle=None):
    """Build rough/full ahead of spawn or stairs/ramps along world +X."""
    if scene is not None:
        model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    else:
        terrain = {"plane": "flat", "slope": "slop"}.get(terrain, terrain)
        if terrain not in ("flat", "rough", "stair", "slop", "full"):
            raise ValueError(f"Unknown terrain: {terrain}")
        rough_height, slope_angle = terrain_defaults(terrain, rough_height, slope_angle)
        if not all(np.isfinite(x) and x > 0 for x in (rough_height, stair_height, stair_depth)):
            raise ValueError("Terrain heights and stair depth must be finite and positive")
        if not np.isfinite(slope_angle) or not 0 < slope_angle < 45:
            raise ValueError("slope-angle must be finite and between 0 and 45 degrees")
        if not np.isfinite(roughness) or not 0.25 <= roughness <= 4:
            raise ValueError("roughness must be finite and between 0.25 and 4")
        if terrain in ("rough", "full"):
            if len(spawn_origin) != 3 or not all(np.isfinite(x) for x in (*spawn_origin, spawn_yaw)):
                raise ValueError("Spawn origin and yaw must be finite")
        if terrain == "full":
            for name, value in (("terrain-width", terrain_width), ("rough-length", rough_length),
                                ("rough-grid-size", rough_grid_size), ("rough-noise-step", rough_noise_step),
                                ("boxes-length", boxes_length), ("box-size", box_size)):
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"--{name} must be finite and positive")
            if not np.isfinite(box_height) or not 0 <= box_height < 1:
                raise ValueError("--box-height must be finite and in [0, 1) meters")
            validate_boxes_angle(boxes_angle)
        root = ET.parse(robot_xml).getroot()
        compiler = root.find("compiler")
        meshdir = compiler.attrib.pop("meshdir", "")
        for mesh in root.findall("./asset/mesh"):
            mesh.set("file", str((robot_xml.parent / meshdir / mesh.get("file")).resolve()))
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        ET.SubElement(asset, "texture", name="mpx_floor_grid", type="2d", builtin="checker", mark="edge",
                      rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3", markrgb="0.8 0.8 0.8", width="300", height="300")
        ET.SubElement(asset, "material", name="mpx_floor_grid", texture="mpx_floor_grid",
                      texuniform="true", texrepeat="5 5")
        world = root.find("worldbody")
        ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
        ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.1", material="mpx_floor_grid",
                      friction="0.6 0.005 0.0001")
        if terrain == "rough":
            # The 10 m patch starts 1 m ahead of the robot's initial heading.
            center_x = spawn_origin[0] + 6 * np.cos(spawn_yaw)
            center_y = spawn_origin[1] + 6 * np.sin(spawn_yaw)
            # Resolve smaller bumps as density grows; keep the default 101 grid.
            samples = 2 * int(np.ceil(50 * max(1., roughness))) + 1
            ET.SubElement(asset, "hfield", name="terrain", nrow=str(samples), ncol=str(samples),
                          size=f"5 5 {rough_height} 0.1")
            ET.SubElement(world, "geom", name="rough_terrain", type="hfield", hfield="terrain",
                          pos=f"{center_x} {center_y} 0",
                          quat=f"{np.cos(spawn_yaw / 2)} 0 0 {np.sin(spawn_yaw / 2)}",
                          rgba="0.35 0.4 0.3 1", friction="0.6 0.005 0.0001")
        elif terrain == "stair":
            # Eight steps up, a landing, then eight steps back to the floor.
            count, start, half_width, landing = 8, 1.0, 1.5, 1.2
            for index in range(count):
                height = (index + 1) * stair_height
                for side, x in (("up", start + (index + 0.5) * stair_depth),
                                ("down", start + (2 * count - index - 0.5) * stair_depth + landing)):
                    ET.SubElement(world, "geom", name=f"stair_{side}_{index + 1}", type="box",
                                  pos=f"{x} 0 {height / 2}", size=f"{stair_depth / 2} {half_width} {height / 2}",
                                  rgba="0.5 0.45 0.35 1" if index % 2 else "0.6 0.55 0.45 1",
                                  friction="0.6 0.005 0.0001")
            ET.SubElement(world, "geom", name="stair_landing", type="box",
                          pos=f"{start + count * stair_depth + landing / 2} 0 {count * stair_height / 2}",
                          size=f"{landing / 2} {half_width} {count * stair_height / 2}",
                          rgba="0.6 0.55 0.45 1", friction="0.6 0.005 0.0001")
        elif terrain == "slop":
            # Solid wedges meet the floor exactly; no vertical lip at the entry.
            start, length, half_width, landing = 1.0, 3.0, 10.0, 1.2
            height = length * np.tan(np.deg2rad(slope_angle))
            descent_start = start + length + landing
            _add_ramp(asset, world, "slope_up", start, start + length, half_width, height, uphill=True)
            _add_ramp(asset, world, "slope_down", descent_start, descent_start + length,
                      half_width, height, uphill=False)
            ET.SubElement(world, "geom", name="slope_landing", type="box",
                          pos=f"{start + length + landing / 2} 0 {height / 2}",
                          size=f"{landing / 2} {half_width} {height / 2}",
                          rgba="0.5 0.55 0.45 1", friction="0.6 0.005 0.0001")
        elif terrain == "full":
            full_heights = _add_full_terrain(
                asset, world, np.random.default_rng(seed), spawn_origin, spawn_yaw, slope_angle, terrain_width,
                rough_length, rough_height, rough_grid_size, rough_noise_step,
                boxes_length, box_size, box_height, boxes_angle,
            )
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        if terrain == "rough":
            from scipy.ndimage import gaussian_filter
            rng = np.random.default_rng(seed)
            # Physical smoothing length is 0.15 m / roughness, independent of
            # the grid resolution, so larger values pack more bumps into 10 m.
            smoothing = .15 / roughness / (10 / (samples - 1))
            heights = gaussian_filter(rng.uniform(size=(samples, samples)), smoothing)
            # Raise the entire interior above the plane, including its valleys.
            # hfield samples are upward elevations from the geom's world z=0.
            heights = 0.25 + 0.75 * (heights - heights.min()) / np.ptp(heights)
            xx, yy = np.meshgrid(np.linspace(-5, 5, samples), np.linspace(-5, 5, samples))
            # Blend each edge into the surrounding plane over half a meter.
            edge_distance = np.minimum(5 - np.abs(xx), 5 - np.abs(yy))
            heights *= np.clip(edge_distance / 0.5, 0, 1)
            heights /= heights.max()  # The highest surface point is rough_height.
            model.hfield_data[:] = heights.ravel()
        elif terrain == "full":
            address = model.hfield_adr[model.hfield("full_rough").id]
            model.hfield_data[address:address + full_heights.size] = full_heights.ravel()
    model.opt.timestep = physics_dt
    # Isolate terrain rays and disable robot self collision, matching the source.
    static = model.body_rootid[model.geom_bodyid] == 0
    active = (model.geom_contype | model.geom_conaffinity) != 0
    model.geom_group[:] = np.where(static & active, 0, np.where(active, 3, 2))
    model.geom_contype[active & static] = 2
    model.geom_conaffinity[active & static] = 1
    model.geom_contype[active & ~static] = 1
    model.geom_conaffinity[active & ~static] = 2
    return model


def dc_motor_effort(torque, velocity, motor):
    limit = np.asarray(motor["effort_limit"])
    speed = np.asarray(motor["velocity_limit"])
    saturation = motor["saturation_effort"]
    maximum = np.clip(saturation * (1 - velocity / speed), 0, limit)
    minimum = np.clip(saturation * (-1 - velocity / speed), -limit, 0)
    return np.clip(torque, minimum, maximum)


class MujocoDeployment:
    def __init__(self, model, spec, origin=(0., 0., 0.)):
        self.model, self.spec = model, spec
        self.data = mujoco.MjData(model)
        self.origin = np.asarray(origin, dtype=np.float64)
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if self.base < 0:
            raise ValueError("Scene must contain the Go2 base body")
        root_joint = model.body_jntadr[self.base]
        if root_joint < 0 or model.jnt_type[root_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Go2 base must have a free joint")
        self.root_qadr, self.root_vadr = model.jnt_qposadr[root_joint], model.jnt_dofadr[root_joint]
        def joint_addresses(names, addresses):
            ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in names]
            if any(i < 0 for i in ids) or len(set(ids)) != 12:
                raise ValueError(f"Scene does not have the expected 12 joints: {names}")
            return addresses[ids]
        self.policy_qadr = joint_addresses(spec["policy_joint_names"], model.jnt_qposadr)
        self.policy_vadr = joint_addresses(spec["policy_joint_names"], model.jnt_dofadr)
        self.mpc_qadr = joint_addresses(MPC_JOINTS, model.jnt_qposadr)
        self.mpc_vadr = joint_addresses(MPC_JOINTS, model.jnt_dofadr)
        self.motor_qadr = joint_addresses(spec["motor"]["joint_names"], model.jnt_qposadr)
        self.motor_vadr = joint_addresses(spec["motor"]["joint_names"], model.jnt_dofadr)
        self.motor_from_mpc = [MPC_JOINTS.index(name) for name in spec["motor"]["joint_names"]]
        self.motor_ids = []
        for name in spec["motor"]["joint_names"]:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ids = np.flatnonzero(model.actuator_trnid[:, 0] == jid)
            if len(ids) != 1 or not np.allclose(model.actuator_gear[ids[0]], [1, 0, 0, 0, 0, 0]):
                raise ValueError(f"Expected one unit-gear torque motor for {name}")
            aid = int(ids[0])
            if model.actuator_gaintype[aid] != 0 or model.actuator_biastype[aid] != 0 or model.actuator_gainprm[aid, 0] != 1:
                raise ValueError("Deployment requires direct torque motors")
            self.motor_ids.append(aid)
        limits = np.asarray(spec["motor"]["effort_limit"])
        model.actuator_ctrllimited[self.motor_ids] = 1
        model.actuator_ctrlrange[self.motor_ids] = np.column_stack((-limits, limits))
        model.dof_armature[self.motor_vadr] = spec["motor"]["armature"]
        model.dof_frictionloss[self.motor_vadr] = spec["motor"]["friction"]
        model.dof_damping[self.motor_vadr] = 0.0
        self.feet = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, leg) for leg in ("FL", "FR", "RL", "RR")]
        if min(self.feet) < 0:
            raise ValueError("Scene must retain Go2's FL/FR/RL/RR foot geoms")
        if "height_scanner" in spec:
            scanner = spec["height_scanner"]
            if not scanner["attach_yaw_only"] or not np.allclose(scanner["direction"], [0, 0, -1]):
                raise ValueError("Deployment supports yaw-aligned vertical terrain scans")
            self.rays = grid_pattern(scanner) + np.asarray(scanner["offset"])
            self.ray_groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.contact_cfg = spec.get("foot_contact")
        if self.contact_cfg:
            order = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
            self.contact_feet = {self.feet[order.index(name)]: i
                                 for i, name in enumerate(self.contact_cfg["body_names"])}
            self.contact_history = deque(maxlen=self.contact_cfg["delay_steps"] + 1)
        self.last_effort = np.zeros(12)
        self.peak_step_effort = 0.0

    def reset(self, yaw=0., height=None):
        mujoco.mj_resetData(self.model, self.data)
        height = self.spec["default_base_height"] if height is None else height
        self.data.qpos[self.root_qadr:self.root_qadr + 3] = self.origin + [0, 0, height]
        self.data.qpos[self.root_qadr + 3:self.root_qadr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[self.policy_qadr] = self.spec["default_joint_pos"]
        self.data.qvel[self.policy_vadr] = self.spec["default_joint_vel"]
        self.last_effort[:] = 0
        self.peak_step_effort = 0.0
        if self.contact_cfg:
            self.contact_history.clear()
        mujoco.mj_forward(self.model, self.data)

    def push_horizontal(self, delta_velocity_xy):
        """Add a world-frame velocity increment to the free joint's horizontal translation."""
        self.data.qvel[self.root_vadr:self.root_vadr + 2] += delta_velocity_xy
        mujoco.mj_forward(self.model, self.data)

    def measurements(self):
        root = self.data.qpos[self.root_qadr:self.root_qadr + 7].copy()
        root[:3] -= self.origin
        qpos = np.concatenate((root, self.data.qpos[self.mpc_qadr]))
        qvel = np.concatenate((self.data.qvel[self.root_vadr:self.root_vadr + 6], self.data.qvel[self.mpc_vadr]))
        feet = (self.data.geom_xpos[self.feet] - self.origin).ravel()
        return tuple(np.asarray(x, dtype=np.float32) for x in (qpos, qvel, feet))

    def heights(self):
        root = self.data.qpos[self.root_qadr:self.root_qadr + 7]
        r = rotation(root[3:7])
        yaw = np.arctan2(r[1, 0], r[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        yaw_r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        starts = self.rays @ yaw_r.T + root[:3]
        heights = []
        geom = np.empty(1, dtype=np.int32)
        direction = np.array([0., 0., -1.])
        for start in starts:
            distance = mujoco.mj_ray(self.model, self.data, start, direction, self.ray_groups, True, -1, geom)
            if distance < 0:
                raise RuntimeError("Height scan missed terrain; check scene terrain geom group and scan bounds")
            heights.append(root[2] - (start[2] - distance) - self.spec["height_observation_offset"])
        return np.asarray(heights, dtype=np.float32)

    def frame(self, command, previous_action):
        qpos, qvel, _ = self.measurements()
        r = rotation(qpos[3:7])
        omega = qvel[3:6]
        # Lab base_lin_vel observes the root COM; MPC instead needs the link origin.
        com_velocity_b = r.T @ qvel[:3] + np.cross(omega, self.model.body_ipos[self.base])
        frame = {"base_lin_vel": com_velocity_b, "base_ang_vel": omega,
                "projected_gravity": r.T @ np.array([0., 0., -1.]), "velocity_commands": np.asarray(command),
                "joint_pos": self.data.qpos[self.policy_qadr] - self.spec["default_joint_pos"],
                "joint_vel": self.data.qvel[self.policy_vadr] - self.spec["default_joint_vel"],
                "actions": previous_action, "base_pose": qpos[:7]}
        if "height_scanner" in self.spec:
            frame["height_scan"] = self.heights()
        if self.contact_cfg:
            delay = self.contact_cfg["delay_steps"]
            frame["foot_contact"] = (self.contact_history[-1 - delay] if len(self.contact_history) > delay
                                     else np.zeros(4, dtype=np.float32))
        return frame

    def foot_contact(self):
        normal_forces = np.zeros((4, 3))
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact):
            foot1 = self.contact_feet.get(contact.geom1)
            foot2 = self.contact_feet.get(contact.geom2)
            if foot1 is None and foot2 is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            normal = wrench[0] * contact.frame[:3]
            if foot1 is not None:
                normal_forces[foot1] -= normal
            if foot2 is not None:
                normal_forces[foot2] += normal
        return (np.linalg.norm(normal_forces, axis=-1) > self.contact_cfg["force_threshold"]).astype(np.float32)

    def step(self, torque, decimation, *, joint_targets=None):
        torque = np.asarray(torque)[self.motor_from_mpc]
        if joint_targets is not None:
            _, joint_vel_ref = joint_targets
            joint_vel_ref = np.asarray(joint_vel_ref)[self.motor_from_mpc]
        if self.contact_cfg and self.contact_history:
            # mj_step recomputes the current sample using the new actuation.
            self.contact_history.pop()
        self.peak_step_effort = 0.0
        for _ in range(decimation):
            joint_vel = self.data.qvel[self.motor_vadr]
            effort = torque
            if joint_targets is not None:
                effort = joint_velocity_effort(torque, joint_vel_ref, joint_vel)
            self.last_effort = dc_motor_effort(effort, joint_vel, self.spec["motor"])
            self.peak_step_effort = max(self.peak_step_effort, float(abs(self.last_effort).max()))
            self.data.ctrl[self.motor_ids] = self.last_effort
            mujoco.mj_step(self.model, self.data)
            if self.contact_cfg:
                # mj_step leaves contact forces evaluated at the pre-integration state.
                self.contact_history.append(self.foot_contact())
        mujoco.mj_forward(self.model, self.data)
        if self.contact_cfg:
            self.contact_history.append(self.foot_contact())

    def fallen(self):
        qpos, _, _ = self.measurements()
        if qpos[2] < 0.12 or rotation(qpos[3:7])[2, 2] < 0.5:
            return True
        for index, contact in enumerate(self.data.contact):
            bodies = self.model.geom_bodyid[[contact.geom1, contact.geom2]]
            if self.base in bodies and np.any(self.model.body_rootid[bodies] == 0):
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, force)
                if np.linalg.norm(force[:3]) > 1.0:
                    return True
        return False
