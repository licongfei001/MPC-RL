"""RSL-RL training metrics for the terrain curriculum."""

import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner


class TerrainLoggingRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self._terrain = None
        scene_env = env.unwrapped
        if "terrain_levels" in scene_env.curriculum_manager.active_terms:
            self._terrain = scene_env.scene.terrain
            generator = self._terrain.cfg.terrain_generator
            self._terrain_names = tuple(generator.sub_terrains)
            proportions = np.array([cfg.proportion for cfg in generator.sub_terrains.values()], dtype=float)
            proportions /= proportions.sum()
            # Match Isaac Lab's ordered terrain generator, including its column offset.
            column_positions = np.arange(generator.num_cols) / generator.num_cols + 0.001
            column_types = np.searchsorted(proportions.cumsum(), column_positions, side="right")
            self._column_types = torch.as_tensor(
                column_types, dtype=torch.long, device=self._terrain.terrain_types.device
            )

    def log(self, locs, width=80, pad=35):
        if self._terrain is not None:
            levels = self._terrain.terrain_levels
            type_ids = self._column_types[self._terrain.terrain_types]
            totals = levels.new_zeros(len(self._terrain_names))
            counts = torch.zeros_like(totals)
            totals.scatter_add_(0, type_ids, levels)
            counts.scatter_add_(0, type_ids, torch.ones_like(levels))
            stats = torch.stack((totals, counts), dim=1).tolist()
            for name, (total, count) in zip(self._terrain_names, stats):
                if count:
                    self.writer.add_scalar(f"Curriculum/terrain_levels_by_type/{name}", total / count, locs["it"])
        super().log(locs, width, pad)
