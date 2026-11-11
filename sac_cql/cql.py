"""
Conservative Q-Learning (CQL) regularizer for discrete actions.

Math:
  L_cql = alpha_cql * [ logsumexp_a(Q(s, a)) - Q(s, a_data) ]
  Pushes down Q-values for all actions while anchoring dataset actions.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn


class CQLRegularizer(nn.Module):
    def __init__(
        self,
        cql_alpha: float = 1.0,
        use_lagrange: bool = False,
        cql_target_threshold: float = 5.0,
    ):
        super().__init__()
        self.use_lagrange = use_lagrange
        self.cql_target_threshold = cql_target_threshold

        if use_lagrange:
            self.log_cql_alpha = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.register_buffer("fixed_cql_alpha", torch.tensor(cql_alpha, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        if self.use_lagrange:
            return self.log_cql_alpha.exp().clamp(min=0.0)
        return self.fixed_cql_alpha

    def penalty(self, q_values: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Raw CQL penalty: logsumexp(Q) - Q(s, a_data)."""
        logsumexp = torch.logsumexp(q_values, dim=-1)
        q_data = q_values.gather(1, actions.unsqueeze(-1).long()).squeeze(-1)
        return (logsumexp - q_data).mean()

    def forward(
        self,
        q1_values: torch.Tensor,
        q2_values: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (weighted_cql_loss, raw_penalty)."""
        p1 = self.penalty(q1_values, actions)
        p2 = self.penalty(q2_values, actions)
        raw = (p1 + p2) / 2.0
        cql_loss = self.alpha * (p1 + p2)
        return cql_loss, raw

    def lagrange_loss(self, raw_penalty: torch.Tensor) -> Optional[torch.Tensor]:
        """Dual loss: drives raw penalty towards cql_target_threshold."""
        if not self.use_lagrange:
            return None
        return -self.alpha * (raw_penalty.detach() - self.cql_target_threshold)
