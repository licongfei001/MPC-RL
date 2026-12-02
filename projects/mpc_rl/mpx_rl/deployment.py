"""Export actual resolved Isaac observations without importing Isaac at runtime."""

import json
from pathlib import Path


def load_deployment_spec(directory, weights):
    path = Path(directory) / "deployment.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; export it with scripts/export_deployment.py in Isaac Lab")
    spec = json.loads(path.read_text())
    if spec.get("schema") != 1:
        raise ValueError(f"Unsupported deployment metadata version in {path}")
    validate_deployment_weights(spec, weights, path)
    return spec


def validate_deployment_weights(spec, weights, path):
    if "weight_config" in spec and spec["weight_config"] != weights.metadata():
        raise ValueError(f"Weight settings in {path} differ from contract.json in the same directory")
    action = next((term for term in spec["terms"] if term["name"] == "actions"), None)
    if (action is None or action["function"] != "last_action" or action["history"] < 1
            or action["output_dim"] != weights.action_dim * action["history"]):
        raise ValueError(f"Previous-action observation in {path} must have {weights.action_dim} values per frame "
                         f"for {weights.weight_size} {weights.weight_param} scales")


def save_deployment_spec(env, directory):
    """Call after managers initialize; all DOF orders come from the live asset."""
    env = env.unwrapped
    weights = env.action_manager.get_term("mpc_weights").parameterization
    robot = env.scene["robot"]
    manager = env.observation_manager
    terms = []
    term_cfgs = dict(zip(manager.active_terms["policy"], manager._group_obs_term_cfgs["policy"]))
    for name, cfg, shape in zip(manager.active_terms["policy"], manager._group_obs_term_cfgs["policy"],
                                manager.group_obs_term_dim["policy"]):
        if cfg.modifiers or not cfg.flatten_history_dim:
            raise ValueError(f"Deployment does not support modifiers/unflattened history: {name}")
        terms.append({"name": name, "function": cfg.func.__name__, "history": max(1, cfg.history_length),
                      "output_dim": int(shape[0]), "clip": cfg.clip, "scale": cfg.scale,
                      "noise": cfg.noise.to_dict() if cfg.noise is not None else None})
    actuator = robot.actuators["base_legs"]
    joint_indices = actuator.joint_indices
    indices = (list(range(robot.num_joints))[joint_indices] if isinstance(joint_indices, slice)
               else [int(index) for index in joint_indices])
    def first_row(value):
        return value[0].detach().cpu().tolist()
    spec = {
        "schema": 1, "policy_joint_names": robot.joint_names,
        "default_joint_pos": first_row(robot.data.default_joint_pos),
        "default_joint_vel": first_row(robot.data.default_joint_vel),
        "default_base_height": float(robot.data.default_root_state[0, 2].item()),
        "observation_dim": int(manager.group_obs_dim["policy"][0]), "terms": terms,
        "weight_config": weights.metadata(),
        "physics_dt": env.physics_dt, "control_dt": env.step_dt,
        "motor": {"joint_names": [robot.joint_names[i] for i in indices],
                  "effort_limit": first_row(actuator.effort_limit),
                  "velocity_limit": first_row(actuator.velocity_limit),
                  "saturation_effort": float(actuator.cfg.saturation_effort),
                  "armature": first_row(robot.root_physx_view.get_dof_armatures()[:, indices]),
                  "friction": first_row(actuator.friction)},
    }
    if "height_scan" in term_cfgs:
        scanner = env.scene["height_scanner"].cfg
        spec["height_scanner"] = {"size": scanner.pattern_cfg.size, "resolution": scanner.pattern_cfg.resolution,
                                  "ordering": scanner.pattern_cfg.ordering, "direction": scanner.pattern_cfg.direction,
                                  "offset": scanner.offset.pos, "attach_yaw_only": scanner.attach_yaw_only}
        spec["height_observation_offset"] = term_cfgs["height_scan"].params.get("offset", 0.5)
    if "foot_contact" in term_cfgs:
        params = term_cfgs["foot_contact"].params
        sensor_cfg = params["sensor_cfg"]
        spec["foot_contact"] = {"delay_steps": params["delay_steps"], "body_names": list(sensor_cfg.body_names),
                                "force_threshold": env.scene[sensor_cfg.name].cfg.force_threshold}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "deployment.json"
    validate_deployment_weights(spec, weights, path)
    path.write_text(json.dumps(spec, indent=2) + "\n")
    return spec
