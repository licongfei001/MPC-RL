"""CPU coverage for packed PhysX forces and RSL-RL's critic integration."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from rsl_rl.runners import OnPolicyRunner

from mpx_rl.contact import sum_contact_patches
from mpx_rl.runtime import runner_config


class AsymmetricCriticTest(unittest.TestCase):
    def test_friction_patches_with_unordered_ranges_and_unused_buffer(self):
        forces = torch.tensor([(1., 2., 3.), (2., 3., 4.), (float("nan"),) * 3, (6., 7., 8.)])
        counts = torch.tensor([[1, 0], [2, 0]], dtype=torch.uint32)
        starts = torch.tensor([[3, 99], [0, 99]], dtype=torch.uint32)
        expected = torch.tensor([[(6., 7., 8.), (0., 0., 0.)], [(3., 5., 7.), (0., 0., 0.)]])
        torch.testing.assert_close(sum_contact_patches(forces, counts, starts), expected)

    def test_runner_uses_privileged_observations_and_optimizes_all_fusions(self):
        cfg = {
            "policy": {"class_name": "ActorCritic", "actor_hidden_dims": [16], "critic_hidden_dims": [16]},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 1},
            "num_steps_per_env": 2, "save_interval": 1, "empirical_normalization": False,
        }
        agent = SimpleNamespace(to_dict=lambda: deepcopy(cfg))
        shapes = ((4, 5), (3, 7))
        names = ["shared", "foot_contact_force", "applied_joint_torque", "mpc_state_trajectory",
                 "mpc_output_trajectory"]
        for fusion, trajectories in (("concat", False), ("concat", True), ("split-mlp", False),
                                     ("split-mlp", True), ("temporal", True)):
            with self.subTest(fusion=fusion, trajectories=trajectories):
                dims = [(8,), (12,), (12,)] + ([(20,), (21,)] if trajectories else [])
                actor_obs = torch.randn(4, 8)
                critic_obs = torch.randn(4, sum(dim[0] for dim in dims))
                manager = SimpleNamespace(active_terms={"critic": names[:len(dims)]},
                                          group_obs_term_dim={"critic": dims})
                term = SimpleNamespace(bridge=SimpleNamespace(trajectory_shapes=shapes))
                unwrapped = SimpleNamespace(observation_manager=manager,
                                            action_manager=SimpleNamespace(get_term=lambda _: term))
                env = SimpleNamespace(num_envs=4, num_actions=3, unwrapped=unwrapped,
                                      get_observations=lambda: (actor_obs, {"observations": {"critic": critic_obs}}))
                args = SimpleNamespace(critic_fusion=fusion, critic_mpc_trajectories=trajectories)
                runner = OnPolicyRunner(env, runner_config(args, env, agent))
                critic = runner.alg.actor_critic.critic
                before = [param.detach().clone() for param in critic.parameters()]
                with torch.inference_mode():
                    for _ in range(2):
                        runner.alg.act(actor_obs, critic_obs)
                        runner.alg.process_env_step(torch.randn(4), torch.zeros(4), {})
                    runner.alg.compute_returns(critic_obs)
                runner.alg.update()
                self.assertTrue(all(torch.isfinite(param).all() for param in critic.parameters()))
                self.assertTrue(all(not torch.equal(old, new) for old, new in zip(before, critic.parameters())))
