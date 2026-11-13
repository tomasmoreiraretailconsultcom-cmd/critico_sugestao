"""
Discrete Actor (Policy) network for SAC: pi_theta(a | s).
"""

from typing import NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ActorOutput(NamedTuple):
    distribution: Categorical
    probs: torch.Tensor
    log_probs: torch.Tensor
    entropy: torch.Tensor


class DiscreteActor(nn.Module):
    """Policy network outputting a categorical distribution over discrete actions."""

    def __init__(self, state_dim: int = 15, num_actions: int = 3, min_log_prob: float = -20.0):
        super().__init__()
        self.num_actions = num_actions
        self.min_log_prob = min_log_prob
        self.net = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, states: torch.Tensor) -> ActorOutput:
        probs = F.softmax(self.net(states), dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-8)).clamp(min=self.min_log_prob)
        dist = Categorical(probs=probs)
        return ActorOutput(dist, probs, log_probs, dist.entropy())

    @torch.no_grad()
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (action, log_prob) for a single state or batch."""
        if state.dim() == 1:
            state = state.unsqueeze(0)
        out = self.forward(state)
        action = out.probs.argmax(dim=-1) if deterministic else out.distribution.sample()
        log_prob = out.log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
        return action.squeeze(0), log_prob.squeeze(0)
