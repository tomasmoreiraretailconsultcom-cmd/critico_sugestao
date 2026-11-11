"""
Modular Experience Replay Buffer for Discrete & Continuous SAC + CQL.

Pure, domain-agnostic reinforcement learning replay buffer:
  - Manages circular buffer storage for (s, a, r, s', d).
  - Dynamically accommodates any state dimension and any action size.
  - Native PyTorch device sampling returning sac_cql.Batch tensors.
  - Checkpoint persistence (save/load) with metadata support.
"""

import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from .losses import Batch


class ReplayBuffer:
    """
    Domain-agnostic circular experience replay buffer for Reinforcement Learning.
    """

    def __init__(
        self,
        state_dim: Optional[int] = None,
        action_dim: Optional[int] = None,  # None for discrete scalar actions (int64)
        capacity: int = 200_000,
        device: Union[torch.device, str] = "cpu",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.capacity = int(capacity)
        self.device = torch.device(device)
        self.metadata = metadata or {}

        # Tracking pointers
        self.ptr = 0
        self.size = 0
        self.offline_size = 0
        self.online_size = 0
        self.num_actions_observed = 0

        # Storage arrays (initialized immediately if state_dim known, else lazily)
        self.states: Optional[np.ndarray] = None
        self.actions: Optional[np.ndarray] = None
        self.rewards: Optional[np.ndarray] = None
        self.next_states: Optional[np.ndarray] = None
        self.dones: Optional[np.ndarray] = None

        if self.state_dim is not None:
            self._allocate(self.state_dim, self.action_dim)

    def _allocate(self, state_dim: int, action_dim: Optional[int] = None) -> None:
        """Allocates numpy memory for circular buffer storage."""
        self.state_dim = int(state_dim)
        self.action_dim = action_dim

        self.states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.next_states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)

        if self.action_dim is None:
            # Discrete scalar action indices: 0, 1, ..., |A|-1
            self.actions = np.zeros((self.capacity,), dtype=np.int64)
        else:
            # Vector / continuous actions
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
        """
        Appends a single transition (s_t, a_t, r_t, s_{t+1}, d_t) into the buffer.
        Dynamically infers state and action shapes if not pre-allocated.
        """
        if isinstance(state, torch.Tensor):
            s_arr = state.detach().cpu().numpy().astype(np.float32).ravel()
        else:
            s_arr = np.asarray(state, dtype=np.float32).ravel()

        if isinstance(next_state, torch.Tensor):
            ns_arr = next_state.detach().cpu().numpy().astype(np.float32).ravel()
        else:
            ns_arr = np.asarray(next_state, dtype=np.float32).ravel()

        # Lazy allocation on first observation
        if self.states is None:
            inferred_action_dim = None
            if hasattr(action, "__len__") and not isinstance(action, (str, bytes)):
                inferred_action_dim = len(action)
            self._allocate(state_dim=len(s_arr), action_dim=inferred_action_dim)

        if len(s_arr) != self.state_dim:
            raise ValueError(
                f"State dimension mismatch: buffer expected {self.state_dim}, got {len(s_arr)}."
            )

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
            self.actions[idx] = np.asarray(action, dtype=np.float32).ravel()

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
        """
        Appends a batch of transitions (states, actions, rewards, next_states, dones) into the buffer.
        """
        if isinstance(states, torch.Tensor):
            states = states.detach().cpu().numpy().astype(np.float32)
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()
        if isinstance(rewards, torch.Tensor):
            rewards = rewards.detach().cpu().numpy().astype(np.float32).ravel()
        if isinstance(next_states, torch.Tensor):
            next_states = next_states.detach().cpu().numpy().astype(np.float32)
        if isinstance(dones, torch.Tensor):
            dones = dones.detach().cpu().numpy().astype(np.float32).ravel()

        n = len(states)
        for i in range(n):
            self.add(
                state=states[i],
                action=actions[i],
                reward=rewards[i],
                next_state=next_states[i],
                done=bool(dones[i]),
                is_online=is_online,
            )
        return n

    def sample(self, batch_size: int) -> Batch:
        """
        Randomly samples a mini-batch of transitions formatted as sac_cql.Batch tensors on target device.
        """
        if self.size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")

        batch_size = min(batch_size, self.size)
        indices = np.random.randint(0, self.size, size=batch_size)

        act_tensor = (
            torch.tensor(self.actions[indices], dtype=torch.long, device=self.device)
            if self.action_dim is None
            else torch.tensor(self.actions[indices], dtype=torch.float32, device=self.device)
        )

        return Batch(
            states=torch.tensor(self.states[indices], dtype=torch.float32, device=self.device),
            actions=act_tensor,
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
            def _to_numpy(val):
                if isinstance(val, torch.Tensor):
                    return val.cpu().numpy()
                return np.asarray(val)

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
        """Returns structured diagnostic dictionary about buffer state."""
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
        s_dim_str = str(self.state_dim) if self.state_dim is not None else "Unset"
        return (
            f"<ReplayBuffer size={self.size}/{self.capacity} "
            f"state_dim={s_dim_str} actions_observed={self.num_actions_observed} "
            f"(offline={self.offline_size}, online={self.online_size})>"
        )
