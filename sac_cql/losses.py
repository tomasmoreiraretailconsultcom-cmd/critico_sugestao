"""
Discrete SAC + CQL loss computation.

Math:
  Bellman target:
    V(s') = sum_a pi(a|s') * [min_i Q_tgt_i(s', a) - alpha * log pi(a|s')]
    y = r + gamma * (1 - d) * V(s')
    L_critic = MSE(Q1(s, a), y) + MSE(Q2(s, a), y) + L_cql

  Actor loss:
    L_actor = E_s [ sum_a pi(a|s) * (alpha * log pi(a|s) - min_i Q_i(s, a)) ]
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F

from .actor import ActorOutput, DiscreteActor
from .cql import CQLRegularizer
from .critic import TwinCritic
from .entropy import EntropyTuner
from .target import TargetNetwork


@dataclass
class Batch:
    states: torch.Tensor       # (B, state_dim)
    actions: torch.Tensor      # (B,)
    rewards: torch.Tensor      # (B,)
    next_states: torch.Tensor  # (B, state_dim)
    dones: torch.Tensor        # (B,)


class LossOutput(NamedTuple):
    actor_loss: torch.Tensor
    critic_loss: torch.Tensor
    entropy_loss: Optional[torch.Tensor]
    cql_loss: Optional[torch.Tensor]
    lagrange_loss: Optional[torch.Tensor]
    q1_mean: float
    q2_mean: float
    entropy_mean: float
    alpha: float
    cql_alpha: Optional[float]
    cql_penalty: Optional[float]


class DiscreteSACCQLLoss:
    def __init__(
        self,
        actor: DiscreteActor,
        critic: TwinCritic,
        target_critic: TargetNetwork,
        entropy_tuner: EntropyTuner,
        cql: Optional[CQLRegularizer] = None,
        gamma: float = 0.99,
    ):
        self.actor = actor
        self.critic = critic
        self.target_critic = target_critic
        self.entropy_tuner = entropy_tuner
        self.cql = cql
        self.gamma = gamma

    def compute_critic_loss(self, batch: Batch):
        # Target value: V(s') = sum_a pi(a|s') * [min Q_tgt(s', a) - alpha * log pi(a|s')]
        with torch.no_grad():
            next_out: ActorOutput = self.actor(batch.next_states)
            q1_tgt, q2_tgt = self.target_critic.net(batch.next_states)
            min_q_tgt = torch.min(q1_tgt, q2_tgt)

            next_v = (
                next_out.probs * (min_q_tgt - self.entropy_tuner.alpha * next_out.log_probs)
            ).sum(dim=-1)
            target_q = batch.rewards + self.gamma * (1.0 - batch.dones) * next_v

        # Bellman error for both critics
        q1_pred, q2_pred = self.critic.q_values(batch.states, batch.actions)
        bellman_loss = F.mse_loss(q1_pred, target_q) + F.mse_loss(q2_pred, target_q)

        # Optional CQL penalty on state-action values
        cql_loss, cql_penalty, lagrange_loss = None, None, None
        if self.cql is not None:
            q1_all, q2_all = self.critic(batch.states)
            cql_loss, cql_penalty = self.cql(q1_all, q2_all, batch.actions)
            lagrange_loss = self.cql.lagrange_loss(cql_penalty)

        total_loss = bellman_loss + (cql_loss if cql_loss is not None else 0.0)
        return total_loss, cql_loss, cql_penalty, lagrange_loss

    def compute_actor_loss(self, batch: Batch):
        actor_out: ActorOutput = self.actor(batch.states)

        with torch.no_grad():
            min_q = self.critic.min_q(batch.states)

        # Policy objective: minimize E_pi [ alpha * log pi(a|s) - Q(s, a) ]
        actor_loss = (
            actor_out.probs * (self.entropy_tuner.alpha * actor_out.log_probs - min_q)
        ).sum(dim=-1).mean()

        return actor_loss, actor_out

    def compute_entropy_loss(self, actor_out: ActorOutput):
        return self.entropy_tuner.loss(actor_out.entropy)

    def __call__(self, batch: Batch) -> LossOutput:
        critic_loss, cql_loss, cql_raw, lagrange_loss = self.compute_critic_loss(batch)
        actor_loss, actor_out = self.compute_actor_loss(batch)
        entropy_loss = self.compute_entropy_loss(actor_out)

        with torch.no_grad():
            q1_all, q2_all = self.critic(batch.states)

        return LossOutput(
            actor_loss=actor_loss,
            critic_loss=critic_loss,
            entropy_loss=entropy_loss,
            cql_loss=cql_loss,
            lagrange_loss=lagrange_loss,
            q1_mean=q1_all.mean().item(),
            q2_mean=q2_all.mean().item(),
            entropy_mean=actor_out.entropy.mean().item(),
            alpha=self.entropy_tuner.alpha.item(),
            cql_alpha=self.cql.alpha.item() if self.cql is not None else None,
            cql_penalty=cql_raw.item() if cql_raw is not None else None,
        )
