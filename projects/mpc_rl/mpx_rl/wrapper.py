"""Prevent repeated get_observations calls from advancing observation history."""

from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper


class CachedRslRlWrapper(RslRlVecEnvWrapper):
    def get_observations(self):
        observations = self.unwrapped.obs_buf
        return observations["policy"], {"observations": observations}
