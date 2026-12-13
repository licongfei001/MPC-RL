"""Shared environment/contract configuration for training and inference."""

from argparse import BooleanOptionalAction
import json
import hashlib
import math
from pathlib import Path

from .action_rates import ACTION_RATE_FUNCS
from .box_terrain import validate_boxes_angle
from .weights import (
    ACTION_DIM, DEFAULT_SCALE_MAX, DEFAULT_WEIGHT_PARAM, WEIGHT_PARAMS,
    WEIGHT_SIZES, WeightParameterization, config_weight_diagonals, validate_nominal_diagonals,
)

CRITIC_FUSIONS = ("concat", "split-mlp", "temporal")
ACTION_RATES = tuple(ACTION_RATE_FUNCS)
DEFAULT_ACTION_RATE_WEIGHT = -0.01
DEFAULT_MPC_FAILURE_WEIGHT = -10.0
DEFAULT_TERRAIN_CURRICULUM_SPEED = 1.0
DEFAULT_PUSH_VELOCITY_LIMIT = 0.5
OPTIONAL_TERRAINS = (
    "boxes", "random_rough", "pyramid_stairs", "pyramid_stairs_inv", "hf_pyramid_slope", "hf_pyramid_slope_inv",
)
LOW_SPEED_TERRAINS = frozenset(("boxes", "random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv"))


def critic_options(args):
    fusion = getattr(args, "critic_fusion", None) or "concat"
    trajectories = bool(getattr(args, "critic_mpc_trajectories", False))
    if fusion not in CRITIC_FUSIONS:
        raise ValueError(f"Unknown critic fusion: {fusion}")
    if fusion == "temporal" and not trajectories:
        raise ValueError("--critic-fusion temporal requires --critic-mpc-trajectories")
    return fusion, trajectories


def action_rate_options(args):
    mode = getattr(args, "action_rate", None)
    weight = getattr(args, "action_rate_weight", None)
    if mode is None:
        if weight is not None:
            raise ValueError("--action-rate-weight requires an --action-rate mode")
        return None, None
    if mode not in ACTION_RATES:
        raise ValueError(f"Unknown action rate mode: {mode}")
    if weight is None:
        weight = DEFAULT_ACTION_RATE_WEIGHT
    if not math.isfinite(weight) or weight > 0:
        raise ValueError("--action-rate-weight must be finite and non-positive")
    return mode, weight


def mpc_failure_weight(args):
    weight = getattr(args, "mpc_failure_weight", None)
    if weight is None:
        return DEFAULT_MPC_FAILURE_WEIGHT
    if not math.isfinite(weight) or weight > 0:
        raise ValueError("--mpc-failure-weight must be finite and non-positive")
    return weight


def weight_options(args):
    return WeightParameterization(
        ACTION_DIM if args.weight_size is None else args.weight_size,
        DEFAULT_WEIGHT_PARAM if args.weight_param is None else args.weight_param,
        DEFAULT_SCALE_MAX if args.scale_max is None else args.scale_max,
    )


def selected_terrain_types(args):
    if getattr(args, "terrain", None) == "rough":
        return OPTIONAL_TERRAINS
    selected = getattr(args, "terrain_types", None) or ()
    return tuple(name for name in OPTIONAL_TERRAINS if name in selected)


def terrain_curriculum_options(args):
    enabled = getattr(args, "terrain_curriculum", None)
    speed = getattr(args, "terrain_curriculum_speed", None)
    if speed is None:
        speed = DEFAULT_TERRAIN_CURRICULUM_SPEED
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("--terrain-curriculum-speed must be finite and positive")
    return enabled is not False, speed


def boxes_angle_option(args):
    angle = validate_boxes_angle(getattr(args, "boxes_angle", None))
    return angle if "boxes" in selected_terrain_types(args) else None


def push_enabled(args):
    return bool(getattr(args, "push", False))


def add_project_args(parser):
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history", type=int, default=1, help="Frames per observation term; 1 disables history")
    parser.add_argument("--height-size", type=float, nargs=2, default=(1.6, 1.0), metavar=("X", "Y"))
    parser.add_argument("--height-resolution", type=float, default=0.1)
    parser.add_argument("--mpc-failure-weight", type=float,
                        help=f"Penalty for an invalid MPC plan (default: {DEFAULT_MPC_FAILURE_WEIGHT:g}, 0 disables)")
    parser.add_argument("--scale-max", type=float,
                        help=f"Upper scale bound gamma; lower bound is 1/gamma (default: {DEFAULT_SCALE_MAX:g})")
    parser.add_argument("--weight-size", type=int, choices=WEIGHT_SIZES,
                        help="Number of scale outputs, one per diagonal (72, default) or weight group (15)")
    parser.add_argument("--weight-param", choices=WEIGHT_PARAMS,
                        help=f"Map actor outputs to MPC scales (default: {DEFAULT_WEIGHT_PARAM})")
    parser.add_argument("--nominal-weights", type=Path,
                        help="YAML diagonals for pos/rot/vel/omega/grf/q/dq/foot_tracking/foot_slip")
    parser.add_argument("--terrain", choices=("rough", "plane"),
                        help="Include all rough terrains or start with plane only (default: plane)")
    for name in OPTIONAL_TERRAINS:
        parser.add_argument("--" + name.replace("_", "-"), action="append_const", const=name, dest="terrain_types",
                            help=f"Include {name} alongside the plane")
    parser.add_argument("--boxes-angle", type=float,
                        help="Bevel angle between box cells, in degrees (0 < angle < 90); "
                             "applies when using --boxes or --terrain rough")
    parser.add_argument("--terrain-curriculum", action=BooleanOptionalAction,
                        help="Advance terrain levels by performance (default: on for generated terrain). "
                             "When off, sample fixed levels from the full range at startup.")
    parser.add_argument("--terrain-curriculum-speed", type=float,
                        help="Divide the original promotion distance by this factor "
                             f"(default for new runs: {DEFAULT_TERRAIN_CURRICULUM_SPEED:g})")
    parser.add_argument("--push", action=BooleanOptionalAction,
                        help="Enable random horizontal pushes and their curriculum on any terrain (default: off)")
    parser.add_argument("--robot-usd", type=str, help="Optional local mirror of the official Go2 USD")
    parser.add_argument("--small-terrain", action="store_true", help="Use a smaller terrain grid for smoke tests")
    parser.add_argument("--episode-length", type=float, default=20.0)
    parser.add_argument("--checkpoint", type=Path)


def build_cfg(args):
    from .env_cfg import Go2MPCEnvCfg, Go2MPCPPORunnerCfg
    from omni.isaac.lab.sensors import patterns
    if min(args.num_envs, args.history, args.episode_length, args.height_resolution, *args.height_size) <= 0:
        raise ValueError("Environment count, history, duration and scanner sizes must be positive")
    weights = weight_options(args)
    if args.device not in ("cuda", "cuda:0"):
        raise ValueError("This single-GPU PhysX / DLPack implementation requires cuda:0")
    _, trajectories = critic_options(args)
    cfg = Go2MPCEnvCfg(legacy_observations=getattr(args, "legacy_observations", False),
                      critic_mpc_trajectories=trajectories)
    action_rate, action_rate_weight = action_rate_options(args)
    cfg.rewards.mpc_failure.weight = mpc_failure_weight(args)
    if action_rate is not None:
        cfg.configure_action_rate(action_rate, action_rate_weight)
    agent = Go2MPCPPORunnerCfg()
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = args.episode_length
    cfg.observations.policy.history_length = args.history
    cfg.observations.policy.flatten_history_dim = True
    if not cfg.legacy_observations:
        # Shared sensor/action terms keep the requested history. Privileged
        # forces/torques and the already time-indexed MPC horizon stay single-frame.
        critic = cfg.observations.critic
        for name, term in vars(cfg.observations.policy).items():
            if isinstance(term, type(cfg.observations.policy.base_pose)):
                getattr(critic, name).history_length = args.history
    cfg.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(
        resolution=args.height_resolution, size=list(args.height_size))
    action = cfg.actions.mpc_weights
    action.weight_size = weights.weight_size
    action.weight_param = weights.weight_param
    action.scale_max = weights.scale_max
    action.nominal_diagonals = nominal_diagonals(args)
    if args.robot_usd:
        cfg.scene.robot.spawn.usd_path = str(Path(args.robot_usd).resolve())
    terrain_curriculum, terrain_curriculum_speed = terrain_curriculum_options(args)
    cfg.configure_terrain(selected_terrain_types(args), args.small_terrain,
                          curriculum_enabled=terrain_curriculum, curriculum_speed=terrain_curriculum_speed,
                          boxes_angle=boxes_angle_option(args))
    if push_enabled(args):
        cfg.configure_push()
    return cfg, agent


def runner_config(args, env, agent):
    cfg = agent.to_dict()
    fusion, trajectories = critic_options(args)
    if fusion == "concat":
        return cfg

    manager = env.unwrapped.observation_manager
    tail = ["foot_contact_force", "applied_joint_torque"]
    trajectory_shapes = ()
    if trajectories:
        tail += ["mpc_state_trajectory", "mpc_output_trajectory"]
        trajectory_shapes = env.unwrapped.action_manager.get_term("mpc_weights").bridge.trajectory_shapes
    names = manager.active_terms["critic"]
    if names[-len(tail):] != tail:
        raise ValueError(f"Unexpected critic term order: {names}")
    dims = [int(shape[0]) for shape in manager.group_obs_term_dim["critic"]]
    cutoff = len(names) - len(tail)
    cfg["policy"].update(
        # RSL-RL 2.2.4 resolves policy classes with eval. This fixed expression
        # loads the project class without patching the vendored runner.
        class_name="__import__('mpx_rl.critic', fromlist=['EncodedActorCritic']).EncodedActorCritic",
        critic_fusion=fusion,
        critic_base_dim=sum(dims[:cutoff]),
        critic_dynamics_dim=sum(dims[cutoff:cutoff + 2]),
        critic_trajectory_shapes=[list(shape) for shape in trajectory_shapes],
    )
    return cfg


def nominal_diagonals(args):
    if hasattr(args, "saved_nominal_diagonals"):
        values = args.saved_nominal_diagonals
    elif args.nominal_weights:
        import yaml
        values = yaml.safe_load(args.nominal_weights.read_text())
    else:
        from mpx.config import config_go2_cen as config_go2
        initial_weight = getattr(args, "initial_weight", "ones")
        values = config_weight_diagonals(config_go2.W_NOMINAL if initial_weight == "nominal" else config_go2.W)
    validate_nominal_diagonals(values)
    return values


def controller_contract():
    from mpx.config import config_go2_cen as cfg
    result = {key: getattr(cfg, key) for key in ("dt", "N", "mpc_frequency", "robot_height", "duty_factor",
                                               "step_freq", "step_height", "use_terrain_estimation",
                                               "min_torque", "max_torque")}
    result["dynamics_model"] = "cen"
    result["foot_tracking_frame"] = cfg.foot_tracking_frame
    result["solver_mode"] = getattr(cfg, "solver_mode", "primal_dual")
    result["cen_foot_kp"] = getattr(cfg, "cen_foot_kp", 500.0)
    result["cen_foot_kd"] = getattr(cfg, "cen_foot_kd", 20.0)
    result["model_sha256"] = hashlib.sha256(Path(cfg.model_path).read_bytes()).hexdigest()
    return result


def contract(args):
    legacy = getattr(args, "legacy_observations", False)
    weights = weight_options(args)
    terrain_types = selected_terrain_types(args)
    terrain_curriculum, terrain_curriculum_speed = terrain_curriculum_options(args)
    saved = {
        "schema": 6, "isaac_sim": "4.2.0", "isaac_lab_tag": "v1.4.1", "rsl_rl": "2.2.4",
        "legacy_observations": legacy, "history": args.history, "height_size": list(args.height_size),
        "height_resolution": args.height_resolution, **weights.metadata(),
        "action_names": list(weights.action_names), "scale_names": list(weights.scale_names),
        "terrain": "rough" if terrain_types else "plane", "terrain_types": list(terrain_types),
        "terrain_curriculum": terrain_curriculum, "terrain_curriculum_speed": terrain_curriculum_speed,
        "boxes_angle": boxes_angle_option(args),
        "push": push_enabled(args), "small_terrain": args.small_terrain, "robot_usd": args.robot_usd,
        "episode_length": args.episode_length, "nominal_diagonals": nominal_diagonals(args),
        "controller": controller_contract(),
    }
    saved["critic_fusion"], saved["critic_mpc_trajectories"] = critic_options(args)
    saved["action_rate"], saved["action_rate_weight"] = action_rate_options(args)
    saved["mpc_failure_weight"] = mpc_failure_weight(args)
    return saved


def restore_contract(args):
    path = args.checkpoint.resolve().parent / "contract.json"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint observation/action contract missing: {path}")
    saved = json.loads(path.read_text())
    if saved.get("schema") != 6:
        raise ValueError("Expected a 72/15-scale checkpoint (schema 6). Older policies require retraining.")
    weights = WeightParameterization(saved["weight_size"], saved["weight_param"], saved["scale_max"])
    if saved["action_names"] != list(weights.action_names) or saved["scale_names"] != list(weights.scale_names):
        raise ValueError("Checkpoint actor/scale names differ from its weight parameterization")
    if saved.get("num_actions") != weights.action_dim:
        raise ValueError(f"{path} expects {saved.get('num_actions')} actor outputs, but its "
                         f"{weights.weight_param} mapping requires {weights.action_dim}")
    controller = controller_contract()
    if saved.get("controller") != controller:
        previous = saved.get("controller") or {}
        changed = [key for key in controller if previous.get(key) != controller[key]]
        raise ValueError(f"MPX model/controller differs from the checkpoint contract ({', '.join(changed)}). "
                         "Restore its configuration first.")
    args.legacy_observations = saved["legacy_observations"]
    for key in ("weight_size", "weight_param", "scale_max"):
        value = getattr(weights, key)
        override = getattr(args, key, None)
        if override is not None and override != value:
            raise ValueError(f"{key}={override!r} differs from the checkpoint contract ({value!r})")
        setattr(args, key, value)
    for key, legacy_default in (("critic_fusion", "concat"), ("critic_mpc_trajectories", False)):
        value = legacy_default if args.legacy_observations else saved[key]
        override = getattr(args, key, None)
        if override is not None and override != value:
            raise ValueError(f"{key}={override!r} differs from the checkpoint contract ({value!r})")
        setattr(args, key, value)
    critic_options(args)
    saved_action_rate = saved.get("action_rate")
    if getattr(args, "action_rate", None) is None:
        args.action_rate = saved_action_rate
    if args.action_rate == saved_action_rate and getattr(args, "action_rate_weight", None) is None:
        args.action_rate_weight = saved.get("action_rate_weight")
    action_rate_options(args)
    if getattr(args, "mpc_failure_weight", None) is None:
        args.mpc_failure_weight = saved.get("mpc_failure_weight", DEFAULT_MPC_FAILURE_WEIGHT)
    mpc_failure_weight(args)
    validate_nominal_diagonals(saved["nominal_diagonals"])
    args.saved_nominal_diagonals = saved["nominal_diagonals"]
    if getattr(args, "terrain", None) is None and getattr(args, "terrain_types", None) is None:
        args.terrain_types = saved.get("terrain_types")
        if args.terrain_types is None:
            args.terrain = saved["terrain"]
    if getattr(args, "boxes_angle", None) is None and "boxes" in selected_terrain_types(args):
        args.boxes_angle = saved.get("boxes_angle")
    boxes_angle_option(args)
    if getattr(args, "push", None) is None:
        args.push = saved.get("push", False)
    # Older checkpoints used the original, unscaled promotion distance.
    for key, default in (("terrain_curriculum", True), ("terrain_curriculum_speed", 1.0)):
        if getattr(args, key, None) is None:
            setattr(args, key, saved.get(key, default))
    terrain_curriculum_options(args)
    for key in ("history", "height_size", "height_resolution",
                "small_terrain", "robot_usd", "episode_length"):
        setattr(args, key, saved[key])
    return saved


def start_app(parser):
    # Import this only after environment variables in scripts/python.sh are set.
    from omni.isaac.lab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not args.headless:
        import ctypes
        x11 = ctypes.CDLL("libX11.so.6", mode=ctypes.RTLD_GLOBAL)
        if not x11.XInitThreads():
            raise RuntimeError("XInitThreads failed")
    app = AppLauncher(args).app
    return args, app
