"""
Discrete SAC + CQL loss computation.

Math:
  Bellman target:
    V(s') = sum_a pi(a|s') * [min_i Q_tgt_i(s', a) - alpha * log pi(a|s')]
    y = r + gamma * (1 - d) * V(s')
    L_critic = Huber(Q1(s, a), y) + Huber(Q2(s, a), y) + L_cql

  Actor loss:
    L_actor = E_s [ sum_a pi(a|s) * (alpha * log pi(a|s) - min_i Q_i(s, a)) ]
"""

from typing import Optional

import torch
import torch.nn.functional as F

from .actor import ActorOutput, DiscreteActor
from .buffer import Batch
from .cql import CQLRegularizer
from .critic import TwinCritic
from .entropy import EntropyTuner
from .target import TargetNetwork


class DiscreteSACCQLLoss:
    """Computes Actor, Critic (+ optional CQL), and Entropy losses for Discrete SAC."""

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
        with torch.no_grad():
            next_out = self.actor(batch.next_states)
            q1_tgt, q2_tgt = self.target_critic.net(batch.next_states)
            next_v = (next_out.probs * (torch.min(q1_tgt, q2_tgt) - self.entropy_tuner.alpha * next_out.log_probs)).sum(dim=-1)
            target_q = batch.rewards + self.gamma * (1.0 - batch.dones) * next_v

        q1_pred, q2_pred = self.critic.q_values(batch.states, batch.actions)
        bellman_loss = F.smooth_l1_loss(q1_pred, target_q) + F.smooth_l1_loss(q2_pred, target_q)

        if self.cql is None:
            return bellman_loss, None, None, None

        q1_all, q2_all = self.critic(batch.states)
        cql_loss, cql_penalty = self.cql(q1_all, q2_all, batch.actions)
        return bellman_loss + cql_loss, cql_loss, cql_penalty, self.cql.lagrange_loss(cql_penalty)

    def compute_actor_loss(self, batch: Batch):
        actor_out: ActorOutput = self.actor(batch.states)
        with torch.no_grad():
            min_q = self.critic.min_q(batch.states)
        actor_loss = (actor_out.probs * (self.entropy_tuner.alpha * actor_out.log_probs - min_q)).sum(dim=-1).mean()
        return actor_loss, actor_out

    def compute_entropy_loss(self, actor_out: ActorOutput):
        return self.entropy_tuner.loss(actor_out.entropy)
