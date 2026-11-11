"""
Polyak-averaged target network for stable Bellman targets:
  theta_tgt <- tau * theta_src + (1 - tau) * theta_tgt
"""

import copy
import torch.nn as nn


class TargetNetwork:
    def __init__(self, source: nn.Module, tau: float = 0.005):
        self.source = source
        self.tau = tau

        self.net = copy.deepcopy(source)
        for param in self.net.parameters():
            param.requires_grad = False

    def soft_update(self) -> None:
        """Polyak soft update: theta_tgt <- tau * theta_src + (1 - tau) * theta_tgt"""
        for tgt_p, src_p in zip(self.net.parameters(), self.source.parameters()):
            tgt_p.data.mul_(1.0 - self.tau).add_(src_p.data, alpha=self.tau)

    def hard_update(self) -> None:
        """Direct copy: theta_tgt <- theta_src"""
        self.net.load_state_dict(self.source.state_dict())

    def __call__(self, *args, **kwargs):
        return self.net(*args, **kwargs)
