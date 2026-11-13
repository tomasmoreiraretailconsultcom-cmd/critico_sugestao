"""
Modular Experience Replay Buffer and Batch container for SAC + CQL.
"""

from dataclasses import dataclass
import os
from typing import Any, List, Optional, Union

import numpy as np
import torch


@dataclass
class Batch:
    states: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_states: torch.Tensor
    dones: torch.Tensor


def _to_numpy(value: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    arr = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return arr.astype(dtype) if dtype is not None else arr


class ReplayBuffer:
    """Circular experience replay buffer for discrete-action Reinforcement Learning."""

    def __init__(
        self,
        state_dim: int = 15,
        capacity: int = 100_000,
        device: Union[torch.device, str] = "cpu",
    ):
        self.state_dim = int(state_dim)
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.ptr = self.size = self.offline_size = self.online_size = 0
        self._allocate(self.state_dim)

    def _allocate(self, state_dim: int) -> None:
        self.state_dim = int(state_dim)
        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

    def add(
        self,
        state: Union[np.ndarray, List[float], torch.Tensor],
        action: int,
        reward: float,
        next_state: Union[np.ndarray, List[float], torch.Tensor],
        done: bool,
        is_online: bool = True,
    ) -> None:
        """Appends a single transition (s, a, r, s', d) into the buffer."""
        s_arr = _to_numpy(state, np.float32).ravel()
        if len(s_arr) != self.state_dim:
            raise ValueError(f"State dimension mismatch: expected {self.state_dim}, got {len(s_arr)}.")

        idx = self.ptr
        self.states[idx] = s_arr
        self.next_states[idx] = _to_numpy(next_state, np.float32).ravel()
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.dones[idx] = float(bool(done))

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

        for s, a, r, ns, d in zip(s_arr, a_arr, r_arr, ns_arr, d_arr):
            self.add(s, int(a), float(r), ns, bool(d), is_online=is_online)
        return len(s_arr)

    def sample(self, batch_size: int) -> Batch:
        """Randomly samples a mini-batch as Batch tensors on target device."""
        if self.size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        idx = np.random.randint(0, self.size, size=min(batch_size, self.size))
        return Batch(
            states=torch.tensor(self.states[idx], dtype=torch.float32, device=self.device),
            actions=torch.tensor(self.actions[idx], dtype=torch.long, device=self.device),
            rewards=torch.tensor(self.rewards[idx], dtype=torch.float32, device=self.device),
            next_states=torch.tensor(self.next_states[idx], dtype=torch.float32, device=self.device),
            dones=torch.tensor(self.dones[idx], dtype=torch.float32, device=self.device),
        )

    def save(self, file_path: str) -> None:
        """Saves buffer state and transitions to a .pt checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        torch.save({
            "states": torch.from_numpy(self.states[:self.size].copy()),
            "actions": torch.from_numpy(self.actions[:self.size].copy()),
            "rewards": torch.from_numpy(self.rewards[:self.size].copy()),
            "next_states": torch.from_numpy(self.next_states[:self.size].copy()),
            "dones": torch.from_numpy(self.dones[:self.size].copy()),
            "ptr": self.ptr,
            "size": self.size,
            "offline_size": self.offline_size,
            "online_size": self.online_size,
            "state_dim": self.state_dim,
            "capacity": self.capacity,
        }, file_path)

    def load(self, file_path: str) -> None:
        """Loads buffer from a saved .pt checkpoint."""
        data = torch.load(file_path, map_location="cpu", weights_only=False)
        self.capacity = int(data["capacity"])
        self._allocate(int(data["state_dim"]))

        loaded = int(data["size"])
        if loaded > 0:
            self.states[:loaded] = _to_numpy(data["states"])
            self.actions[:loaded] = _to_numpy(data["actions"])
            self.rewards[:loaded] = _to_numpy(data["rewards"])
            self.next_states[:loaded] = _to_numpy(data["next_states"])
            self.dones[:loaded] = _to_numpy(data["dones"])

        self.ptr = int(data["ptr"])
        self.size = loaded
        self.offline_size = int(data.get("offline_size", loaded))
        self.online_size = int(data.get("online_size", 0))

    def __len__(self) -> int:
        return self.size
