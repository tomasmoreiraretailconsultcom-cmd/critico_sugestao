"""
Modular Experience Replay Buffer and Batch container for SAC + CQL.
"""

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch


@dataclass
class Batch:
    states: torch.Tensor       # (B, state_dim)
    actions: torch.Tensor      # (B,)
    rewards: torch.Tensor      # (B,)
    next_states: torch.Tensor  # (B, state_dim)
    dones: torch.Tensor        # (B,)


def _to_numpy(value: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Converts a tensor or array-like object to a NumPy array."""
    arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return arr.astype(dtype) if dtype is not None else arr


class ReplayBuffer:
    """Domain-agnostic circular experience replay buffer for Reinforcement Learning."""

    def __init__(
        self,
        state_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        capacity: int = 200_000,
        device: Union[torch.device, str] = "cpu",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.metadata = metadata or {}

        self.ptr = 0
        self.size = 0
        self.offline_size = 0
        self.online_size = 0
        self.num_actions_observed = 0

        self.states: Optional[np.ndarray] = None
        self.actions: Optional[np.ndarray] = None
        self.rewards: Optional[np.ndarray] = None
        self.next_states: Optional[np.ndarray] = None
        self.dones: Optional[np.ndarray] = None

        if self.state_dim is not None:
            self._allocate(self.state_dim, self.action_dim)

    def _allocate(self, state_dim: int, action_dim: Optional[int] = None) -> None:
        """Allocates NumPy storage arrays for circular buffer capacity."""
        self.state_dim = int(state_dim)
        self.action_dim = action_dim

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        if self.action_dim is None:
            self.actions = np.zeros((self.capacity,), dtype=np.int64)
        else:
            self.actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)

    def add(
        self,
        state: Union[np.ndarray, List[float], torch.Tensor],
        action: Union[int, np.ndarray, torch.Tensor],
        reward: Union[float, int],
        next_state: Union[np.ndarray, List[float], torch.Tensor],
        done: bool,
        is_online: bool = True,
    ) -> None:
        """Appends a single transition (s, a, r, s', d) into the buffer."""
        s_arr = _to_numpy(state, np.float32).ravel()
        ns_arr = _to_numpy(next_state, np.float32).ravel()

        if self.states is None:
            has_len = hasattr(action, "__len__") and not isinstance(action, (str, bytes))
            inferred_action_dim = len(action) if has_len else None
            self._allocate(state_dim=len(s_arr), action_dim=inferred_action_dim)

        if len(s_arr) != self.state_dim:
            raise ValueError(f"State dimension mismatch: expected {self.state_dim}, got {len(s_arr)}.")

        idx = self.ptr
        self.states[idx] = s_arr
        self.next_states[idx] = ns_arr
        self.rewards[idx] = float(reward)
        self.dones[idx] = 1.0 if done else 0.0

        if self.action_dim is None:
            act_idx = int(action)
            self.actions[idx] = act_idx
            self.num_actions_observed = max(self.num_actions_observed, act_idx + 1)
        else:
            self.actions[idx] = _to_numpy(action, np.float32).ravel()

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

        if is_online:
            self.online_size += 1
        else:
            self.offline_size += 1

    def extend(
        self,
        states: Union[np.ndarray, torch.Tensor],
        actions: Union[np.ndarray, torch.Tensor],
        rewards: Union[np.ndarray, torch.Tensor],
        next_states: Union[np.ndarray, torch.Tensor],
        dones: Union[np.ndarray, torch.Tensor],
        is_online: bool = False,
    ) -> int:
        """Appends a batch of transitions into the buffer."""
        s_arr = _to_numpy(states, np.float32)
        a_arr = _to_numpy(actions)
        r_arr = _to_numpy(rewards, np.float32).ravel()
        ns_arr = _to_numpy(next_states, np.float32)
        d_arr = _to_numpy(dones, np.float32).ravel()

        n = len(s_arr)
        for i in range(n):
            self.add(s_arr[i], a_arr[i], r_arr[i], ns_arr[i], bool(d_arr[i]), is_online=is_online)
        return n

    def sample(self, batch_size: int) -> Batch:
        """Randomly samples a mini-batch as Batch tensors on target device."""
        if self.size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")

        batch_size = min(batch_size, self.size)
        indices = np.random.randint(0, self.size, size=batch_size)
        act_dtype = torch.long if self.action_dim is None else torch.float32

        return Batch(
            states=torch.tensor(self.states[indices], dtype=torch.float32, device=self.device),
            actions=torch.tensor(self.actions[indices], dtype=act_dtype, device=self.device),
            rewards=torch.tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            next_states=torch.tensor(self.next_states[indices], dtype=torch.float32, device=self.device),
            dones=torch.tensor(self.dones[indices], dtype=torch.float32, device=self.device),
        )

    def save(self, file_path: str) -> None:
        """Saves buffer state, transitions, and metadata to a .pt checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        payload = {
            "states": torch.from_numpy(self.states[:self.size].copy()) if self.states is not None else None,
            "actions": torch.from_numpy(self.actions[:self.size].copy()) if self.actions is not None else None,
            "rewards": torch.from_numpy(self.rewards[:self.size].copy()) if self.rewards is not None else None,
            "next_states": torch.from_numpy(self.next_states[:self.size].copy()) if self.next_states is not None else None,
            "dones": torch.from_numpy(self.dones[:self.size].copy()) if self.dones is not None else None,
            "ptr": self.ptr,
            "size": self.size,
            "offline_size": self.offline_size,
            "online_size": self.online_size,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "num_actions_observed": self.num_actions_observed,
            "capacity": self.capacity,
            "metadata": self.metadata,
        }
        torch.save(payload, file_path)

    def load(self, file_path: str) -> None:
        """Loads buffer from a saved .pt checkpoint."""
        try:
            data = torch.load(file_path, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(file_path, map_location="cpu")

        self.state_dim = data["state_dim"]
        self.action_dim = data.get("action_dim", None)
        self.capacity = data["capacity"]
        self.metadata = data.get("metadata", {})
        self._allocate(self.state_dim, self.action_dim)

        loaded_size = int(data["size"])
        if loaded_size > 0:
            self.states[:loaded_size] = _to_numpy(data["states"])
            self.actions[:loaded_size] = _to_numpy(data["actions"])
            self.rewards[:loaded_size] = _to_numpy(data["rewards"])
            self.next_states[:loaded_size] = _to_numpy(data["next_states"])
            self.dones[:loaded_size] = _to_numpy(data["dones"])

        self.ptr = int(data["ptr"])
        self.size = loaded_size
        self.offline_size = int(data.get("offline_size", loaded_size))
        self.online_size = int(data.get("online_size", 0))
        self.num_actions_observed = int(data.get("num_actions_observed", 0))

    def summary(self) -> Dict[str, Any]:
        """Returns diagnostic summary of buffer occupancy and dimensions."""
        return {
            "size": self.size,
            "capacity": self.capacity,
            "offline_transitions": self.offline_size,
            "online_transitions": self.online_size,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "num_actions_observed": self.num_actions_observed,
            "metadata": self.metadata,
        }

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        s_dim = str(self.state_dim) if self.state_dim is not None else "Unset"
        return (
            f"<ReplayBuffer size={self.size}/{self.capacity} "
            f"state_dim={s_dim} actions_observed={self.num_actions_observed} "
            f"(offline={self.offline_size}, online={self.online_size})>"
        )
