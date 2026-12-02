"""Trainable critic encoders for contact dynamics and the MPC horizon."""

import math

import torch
from torch import nn

from rsl_rl.modules import ActorCritic
from rsl_rl.utils import resolve_nn_activation


class CriticEncoder(nn.Module):
    def __init__(self, base_dim, dynamics_dim, trajectory_shapes, fusion, activation):
        super().__init__()
        self.input_dims = (base_dim, dynamics_dim, *(math.prod(shape) for shape in trajectory_shapes))
        self.dynamics = nn.Sequential(nn.Linear(dynamics_dim, 32), resolve_nn_activation(activation))
        self.trajectories = nn.ModuleList()
        for steps, channels in trajectory_shapes:
            if fusion == "temporal":
                encoder = TemporalEncoder(steps, channels, activation)
            else:
                encoder = nn.Sequential(nn.Linear(steps * channels, 64), resolve_nn_activation(activation))
            self.trajectories.append(encoder)

    def forward(self, observations):
        base, dynamics, *trajectories = observations.split(self.input_dims, dim=-1)
        encoded = [encoder(trajectory) for encoder, trajectory in zip(self.trajectories, trajectories)]
        return torch.cat((base, self.dynamics(dynamics), *encoded), dim=-1)


class TemporalEncoder(nn.Module):
    def __init__(self, steps, channels, activation):
        super().__init__()
        self.shape = (steps, channels)
        self.layers = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=3, padding=1),
            resolve_nn_activation(activation),
            nn.Flatten(start_dim=1),
            nn.Linear(32 * steps, 64),
            resolve_nn_activation(activation),
        )

    def forward(self, trajectory):
        time_series = trajectory.reshape(-1, *self.shape).transpose(1, 2)
        return self.layers(time_series).reshape(*trajectory.shape[:-1], 64)


class EncodedActorCritic(ActorCritic):
    def __init__(self, num_actor_obs, num_critic_obs, num_actions, *, critic_fusion,
                 critic_base_dim, critic_dynamics_dim, critic_trajectory_shapes, activation="elu", **kwargs):
        fused_dim = critic_base_dim + 32 + 64 * len(critic_trajectory_shapes)
        super().__init__(num_actor_obs, fused_dim, num_actions, activation=activation, **kwargs)
        encoder = CriticEncoder(critic_base_dim, critic_dynamics_dim, critic_trajectory_shapes,
                                critic_fusion, activation)
        if sum(encoder.input_dims) != num_critic_obs:
            raise ValueError(f"Critic encoder layout {encoder.input_dims} does not match {num_critic_obs} observations")
        self.critic = nn.Sequential(encoder, self.critic)
