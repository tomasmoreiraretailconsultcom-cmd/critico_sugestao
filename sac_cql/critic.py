"""
Discrete Critic (Q-Network) modules for SAC.
"""

from typing import Tuple

import torch
import torch.nn as nn


class DiscreteCritic(nn.Module):
    """Q-network outputting Q(s, a) for all discrete actions simultaneously."""

    def __init__(self, state_dim: int = 15, num_actions: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """Returns Q(s, .) for all actions, shape (B, num_actions)."""
        return self.net(states)

    def q_value(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Gathers Q(s, a) for given action indices, shape (B,)."""
        return self.forward(states).gather(1, actions.unsqueeze(-1).long()).squeeze(-1)


class TwinCritic(nn.Module):
    """Twin critics (Q1, Q2) to mitigate overestimation bias via min(Q1, Q2)."""

    def __init__(self, state_dim: int = 15, num_actions: int = 3):
        super().__init__()
        self.q1 = DiscreteCritic(state_dim, num_actions)
        self.q2 = DiscreteCritic(state_dim, num_actions)

    def forward(self, states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.q1(states), self.q2(states)

    def min_q(self, states: torch.Tensor) -> torch.Tensor:
        """Clipped double-Q: min(Q1(s, .), Q2(s, .))."""
        q1, q2 = self.forward(states)
        return torch.min(q1, q2)

    def q_values(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gathers (Q1(s, a), Q2(s, a)) for chosen actions."""
        return self.q1.q_value(states, actions), self.q2.q_value(states, actions)
