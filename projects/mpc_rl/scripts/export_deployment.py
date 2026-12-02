"""One-time Isaac Lab export for checkpoints made before deployment metadata existed."""

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
from mpx_rl.runtime import add_project_args, build_cfg, restore_contract, start_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_project_args(parser)
    args, app = start_app(parser)
    try:
        from omni.isaac.lab.envs import ManagerBasedRLEnv
        from mpx_rl.wrapper import CachedRslRlWrapper
        from mpx_rl.deployment import save_deployment_spec
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required")
        restore_contract(args)
        cfg, _ = build_cfg(args)
        env = CachedRslRlWrapper(ManagerBasedRLEnv(cfg=cfg))
        try:
            spec = save_deployment_spec(env, args.checkpoint.resolve().parent)
            print(f"[MPX] Exported {spec['observation_dim']}-D deployment metadata to {args.checkpoint.parent}", flush=True)
        finally:
            env.close()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        app.close()
