"""Prevent repeated get_observations calls from advancing observation history."""

from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import RslRlVecEnvWrapper


class CachedRslRlWrapper(RslRlVecEnvWrapper):
    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        # Lab computes physical rewards before resetting faulted environments.
        # A NaN terminal velocity must not contaminate the entire PPO rollout.
        rewards = rewards.masked_fill(dones.bool() & ~rewards.isfinite(), 0.0)
        return obs, rewards, dones, extras

    def get_observations(self):
        observations = self.unwrapped.obs_buf
        return observations["policy"], {"observations": observations}
