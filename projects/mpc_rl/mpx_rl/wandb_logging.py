"""Publish the RSL-RL training scalars to W&B while writing local events."""

import os
from urllib.parse import urlsplit

from torch.utils.tensorboard import SummaryWriter

from .runner import TerrainLoggingRunner
from .runtime import push_enabled, selected_terrain_types, terrain_curriculum_options


def _configure_wandb_proxy():
    proxy = os.getenv("MPX_WANDB_PROXY", "").strip()
    if not proxy:
        return

    try:
        endpoint = urlsplit(proxy)
        if endpoint.scheme not in ("http", "https") or not endpoint.hostname or endpoint.port == 0:
            raise ValueError
    except ValueError:
        raise ValueError("MPX_WANDB_PROXY must be an HTTP(S) proxy URL such as http://proxy.example.com:3128") from None

    # Python HTTP clients and the wandb-core subprocess read standard proxy variables.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ[name] = proxy


def start_wandb(args, agent_cfg, log_dir):
    _configure_wandb_proxy()
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        raise RuntimeError("Install the W&B SDK with -m pip install -r projects/mpc_rl/requirements.txt") from exc

    terrain_types = selected_terrain_types(args)
    terrain_curriculum, terrain_curriculum_speed = terrain_curriculum_options(args)
    return wandb.init(
        project=args.wandb_project or os.getenv("WANDB_PROJECT") or agent_cfg["experiment_name"],
        entity=args.wandb_entity,
        name=args.wandb_name or os.getenv("WANDB_NAME") or log_dir.resolve().name,
        dir=str(log_dir),
        config={
            "agent": agent_cfg,
            "num_envs": args.num_envs,
            "terrain": "rough" if terrain_types else "plane",
            "terrain_types": ["plane", *terrain_types],
            "terrain_curriculum": bool(terrain_types) and terrain_curriculum,
            "terrain_curriculum_speed": terrain_curriculum_speed,
            "push": push_enabled(args),
            "history": args.history,
        },
        save_code=False,
        settings=wandb.Settings(console="off", disable_git=True),
    )


class _TrainingSummaryWriter(SummaryWriter):
    def __init__(self, log_dir):
        super().__init__(log_dir=log_dir, flush_secs=10)
        self.iteration_metrics = {}

    def add_scalar(self, tag, scalar_value, global_step=None, walltime=None, new_style=False, double_precision=False):
        # RSL-RL also writes reward and episode length against elapsed seconds.
        scalar_value = float(scalar_value)
        super().add_scalar(tag, scalar_value, global_step, walltime, new_style, double_precision)
        if not tag.endswith("/time"):
            self.iteration_metrics[tag] = scalar_value


class WandbOnPolicyRunner(TerrainLoggingRunner):
    def __init__(self, env, train_cfg, log_dir, device, *, wandb_run):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self.wandb_run = wandb_run
        # Use the runner's TensorBoard path to keep checkpoints and Git diffs local.
        self.logger_type = "tensorboard"
        self.writer = _TrainingSummaryWriter(log_dir)

    def log(self, locs, width=80, pad=35):
        super().log(locs, width, pad)
        self.wandb_run.log(self.writer.iteration_metrics, step=locs["it"], commit=True)
        self.writer.iteration_metrics.clear()
