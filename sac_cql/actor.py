"""
Discrete Actor (Policy) network for SAC: pi_theta(a | s).
"""

from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from domain import HIDDEN_DIMS


class ActorOutput(NamedTuple):
    distribution: Categorical
    probs: torch.Tensor       # (B, num_actions)
    log_probs: torch.Tensor   # (B, num_actions)
    entropy: torch.Tensor     # (B,)


class DiscreteActor(nn.Module):
    """
    Policy network outputting categorical distribution over discrete actions:
      pi(a | s) = softmax(logits)
      H(pi) = - sum_a pi(a|s) * log pi(a|s)
    """

    def __init__(
        self,
        state_dim: int,
        num_actions: int,
        hidden_dims: Optional[List[int]] = None,
        min_log_prob: float = -20.0,
    ):
        super().__init__()
        hidden_dims = hidden_dims or HIDDEN_DIMS
        self.num_actions = num_actions
        self.min_log_prob = min_log_prob

        dims = [state_dim] + hidden_dims
        layers = []
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            layers.extend([nn.Linear(in_dim, out_dim), nn.ReLU()])
        layers.append(nn.Linear(dims[-1], num_actions))

        self.net = nn.Sequential(*layers)

    def forward(self, states: torch.Tensor) -> ActorOutput:
        logits = self.net(states)
        probs = F.softmax(logits, dim=-1)

        # Clamped log probabilities for numerical stability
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
        """Inference helper: returns (action, log_prob) as scalar tensors."""
        if state.dim() == 1:
            state = state.unsqueeze(0)

        output = self.forward(state)
        action = output.probs.argmax(dim=-1) if deterministic else output.distribution.sample()
        log_prob = output.log_probs.gather(1, action.unsqueeze(-1)).squeeze(-1)

        return action.squeeze(0), log_prob.squeeze(0)
