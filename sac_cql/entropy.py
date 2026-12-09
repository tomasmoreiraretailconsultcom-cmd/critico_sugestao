"""
Learnable entropy temperature (alpha) for SAC.
"""

import math
import torch
import torch.nn as nn


class EntropyTuner(nn.Module):
    """
    Manages temperature alpha.
    Auto-tuning dual loss:
      L(alpha) = log(alpha) * (H(pi) - H_target)
    If entropy is below target, alpha increases to boost exploration.
    """

    def __init__(
        self,
        num_actions: int,
        initial_alpha: float = 0.2,
        target_entropy_ratio: float = 0.35,
        learnable: bool = True,
    ):
        super().__init__()
        max_entropy = math.log(num_actions)
        self.target_entropy = target_entropy_ratio * max_entropy

        init_val = math.log(max(initial_alpha, 1e-8))
        if learnable:
            self.log_alpha = nn.Parameter(torch.tensor(init_val, dtype=torch.float32))
        else:
            self.register_buffer("log_alpha", torch.tensor(init_val, dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        """Current alpha = exp(log_alpha)."""
        return self.log_alpha.exp().clamp(min=0.005, max=0.05)

    def loss(self, entropy: torch.Tensor) -> torch.Tensor:
        """Dual loss w.r.t log_alpha driving entropy towards target."""
        return (self.log_alpha * (entropy.detach() - self.target_entropy)).mean()
