"""
Discrete Actor (Policy) network for SAC: pi_theta(a | s).
"""

from typing import List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ActorOutput(NamedTuple):
    distribution: Categorical
    probs: torch.Tensor       # (B, num_actions)
    log_probs: torch.Tensor   # (B, num_actions)
    entropy: torch.Tensor     # (B,)


class DiscreteActor(nn.Module):
    """Policy network outputting a categorical distribution over discrete actions."""

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dims: Sequence[int] = (256, 256, 256, 256, 256, 256),
        min_log_prob: float = -20.0,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.min_log_prob = min_log_prob

        dims = [state_dim] + list(hidden_dims)
        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-1], num_actions))

        self.net = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> ActorOutput:
        logits = self.net(states)
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs.clamp(min=1e-8)).clamp(min=self.min_log_prob)
        dist = Categorical(probs=probs)

        return ActorOutput(
            distribution=dist,
            probs=probs,
            log_probs=log_probs,
            entropy=dist.entropy(),
        )

    @torch.no_grad()
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (action, log_prob) for a single state or batch."""
        if state.dim() == 1:
            state = state.unsqueeze(0)

        output = self.forward(state)
        if deterministic:
            action = output.probs.argmax(dim=-1)
        else:
            action = output.distribution.sample()
        log_prob = output.log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)
        return action.squeeze(0), log_prob.squeeze(0)
