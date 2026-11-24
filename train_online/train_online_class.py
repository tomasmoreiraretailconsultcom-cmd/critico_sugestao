"""
Phase 2 Online Training & Inference Engine for Discrete SAC + CQL.
Provides OnlineRLAgent for stochastic exploration, human-in-the-loop confidence
classification, experience ingestion, and continuous online updates.
"""

import os
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from domain import (
    ACTION_DESCRIPTIONS,
    ACTION_LABELS_PT,
    ACTION_NAMES,
    ACTION_TO_IDX,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    GAMMA,
    NUM_ACTIONS,
    REPLAY_BUFFER_FILENAME,
    ROOT_DIR,
    STATE_DIM,
    TAU,
    extract_state_vector,
)
from sac_cql.actor import DiscreteActor
from sac_cql.buffer import Batch, ReplayBuffer
from sac_cql.cql import CQLRegularizer
from sac_cql.critic import TwinCritic
from sac_cql.entropy import EntropyTuner
from sac_cql.losses import DiscreteSACCQLLoss
from sac_cql.target import TargetNetwork


class OnlineRLAgent:
    """Discrete SAC + CQL Agent for online learning and decision support."""

    def __init__(
        self,
        checkpoint_dir: str = CHECKPOINT_DIR,
        actor_filename: str = BEST_ACTOR_FILENAME,
        critic_filename: str = BEST_CRITIC_FILENAME,
        buffer_filename: str = REPLAY_BUFFER_FILENAME,
        learning_rate_actor: float = 1e-4,
        learning_rate_critic: float = 2e-4,
        learning_rate_alpha: float = 3e-4,
        cql_alpha: float = 0.0,
        gamma: float = GAMMA,
        tau: float = TAU,
        target_entropy_ratio: float = 0.35,
        device: Optional[str] = None,
    ):
        self.checkpoint_dir = checkpoint_dir if os.path.isabs(checkpoint_dir) else os.path.join(ROOT_DIR, checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.actor = DiscreteActor(STATE_DIM, NUM_ACTIONS).to(self.device)
        self.critic = TwinCritic(STATE_DIM, NUM_ACTIONS).to(self.device)
        self.target_critic = TargetNetwork(self.critic, tau=tau)
        self.entropy_tuner = EntropyTuner(NUM_ACTIONS, target_entropy_ratio=target_entropy_ratio).to(self.device)
        self.cql = CQLRegularizer(cql_alpha=cql_alpha, use_lagrange=False).to(self.device)
        self.loss_fn = DiscreteSACCQLLoss(self.actor, self.critic, self.target_critic, self.entropy_tuner, cql=self.cql, gamma=gamma)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=learning_rate_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=learning_rate_critic)
        self.alpha_opt = torch.optim.Adam([self.entropy_tuner.log_alpha], lr=learning_rate_alpha)

        self.buffer = ReplayBuffer(state_dim=STATE_DIM, capacity=100_000, device=self.device)
        self.load_checkpoints(actor_filename, critic_filename, buffer_filename)

        self.online_training_steps = 0
        self.metrics_history: List[Dict[str, float]] = []

    def _to_state_tensor(self, state: Union[Dict[str, Any], pd.Series, np.ndarray]) -> torch.Tensor:
        return torch.tensor(extract_state_vector(state), dtype=torch.float32, device=self.device).unsqueeze(0)

    def load_checkpoints(self, actor_file: str, critic_file: str, buffer_file: str) -> None:
        """Loads pretrained model weights and experience replay buffer if present."""
        for label, fname, loader in (
            ("Actor", actor_file, lambda p: self.actor.load_state_dict(torch.load(p, map_location=self.device, weights_only=True))),
            ("Critic", critic_file, lambda p: (self.critic.load_state_dict(torch.load(p, map_location=self.device, weights_only=True)), self.target_critic.hard_update())),
            ("Replay Buffer", buffer_file, lambda p: (self.buffer.load(p), setattr(self.buffer, "device", self.device))),
        ):
            path = os.path.join(self.checkpoint_dir, fname)
            if os.path.exists(path):
                loader(path)
                print(f"[OnlineRLAgent] Loaded {label} from: {path}")
            else:
                print(f"[OnlineRLAgent] Warning: {label} checkpoint not found at: {path}")

    def save_checkpoints(self, prefix: str = "online_") -> Dict[str, str]:
        """Saves current actor, critic, and replay buffer checkpoints."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        paths = {
            "actor": os.path.join(self.checkpoint_dir, f"{prefix}best_actor.pt"),
            "critic": os.path.join(self.checkpoint_dir, f"{prefix}best_critic.pt"),
            "buffer": os.path.join(self.checkpoint_dir, f"{prefix}replay_buffer.pt"),
        }
        torch.save(self.actor.state_dict(), paths["actor"])
        torch.save(self.critic.state_dict(), paths["critic"])
        self.buffer.save(paths["buffer"])
        return paths

    def act(self, state: Union[Dict[str, Any], pd.Series, np.ndarray], evaluate: bool = False) -> int:
        """Samples an action from pi_theta(.|s), or returns argmax if evaluate=True."""
        self.actor.eval()
        action, _ = self.actor.get_action(self._to_state_tensor(state), deterministic=evaluate)
        return int(action.item())

    def predict(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        certainty_threshold: float = 0.75,
        disqualification_prob: float = 0.10,
    ) -> Dict[str, Any]:
        """Runs policy inference and classifies Autonomous vs Supervisor Escalation."""
        state_vec = extract_state_vector(state)
        state_tensor = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)

        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            probs = self.actor(state_tensor).probs.squeeze(0).cpu().numpy()
            min_q = self.critic.min_q(state_tensor).squeeze(0).cpu().numpy()

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])

        episode_scale = None
        if isinstance(state, (dict, pd.Series)) and "episode_scale" in state and not pd.isna(state["episode_scale"]):
            episode_scale = float(state["episode_scale"])

        action_details = sorted(
            [
                {
                    "idx": idx,
                    "name": ACTION_NAMES[idx],
                    "label_pt": ACTION_LABELS_PT[idx],
                    "description": ACTION_DESCRIPTIONS[idx],
                    "prob": float(probs[idx]),
                    "q_value": float(min_q[idx]),
                    "expected_eur": round(float(min_q[idx]) * episode_scale, 2) if episode_scale is not None else None,
                }
                for idx in range(NUM_ACTIONS)
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        candidates = [a for a in action_details if a["prob"] >= disqualification_prob] or [action_details[0]]
        disqualified = [a for a in action_details if a not in candidates]

        return {
            "state_vector": state_vec,
            "best_action_idx": best_idx,
            "best_action_name": ACTION_NAMES[best_idx],
            "best_action_pt": ACTION_LABELS_PT[best_idx],
            "confidence": confidence,
            "is_autonomous": bool(confidence >= certainty_threshold),
            "certainty_threshold": certainty_threshold,
            "probabilities": {ACTION_NAMES[i]: round(float(probs[i]), 4) for i in range(NUM_ACTIONS)},
            "probabilities_pt": {ACTION_LABELS_PT[i]: round(float(probs[i]), 4) for i in range(NUM_ACTIONS)},
            "q_values": {ACTION_NAMES[i]: round(float(min_q[i]), 3) for i in range(NUM_ACTIONS)},
            "expected_eur": (
                {ACTION_NAMES[i]: round(float(min_q[i]) * episode_scale, 2) for i in range(NUM_ACTIONS)}
                if episode_scale is not None
                else None
            ),
            "candidates": candidates,
            "disqualified": disqualified,
        }

    def record_transition(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        action: Union[int, str],
        reward: float,
        next_state: Union[Dict[str, Any], pd.Series, np.ndarray],
        done: bool,
    ) -> Dict[str, Any]:
        """Stores an online experience tuple (s, a, r, s', d) into the ReplayBuffer."""
        ns_vec = extract_state_vector(next_state) if not done else np.zeros(STATE_DIM, dtype=np.float32)
        act_idx = ACTION_TO_IDX.get(action.upper(), 0) if isinstance(action, str) else int(action)
        self.buffer.add(extract_state_vector(state), act_idx, float(reward), ns_vec, bool(done), is_online=True)

        return {
            "buffer_total": len(self.buffer),
            "offline_size": self.buffer.offline_size,
            "online_size": self.buffer.online_size,
            "recorded_action": ACTION_NAMES.get(act_idx, str(act_idx)),
            "reward": float(reward),
            "done": bool(done),
        }

    def _update_networks(self, batch: Batch, max_grad_norm: float = 1.0) -> Dict[str, float]:
        """Runs one Critic, Actor, Alpha, and Polyak target update step."""
        critic_loss, _, _, _ = self.loss_fn.compute_critic_loss(batch)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_grad_norm)
        self.critic_opt.step()

        actor_loss, actor_out = self.loss_fn.compute_actor_loss(batch)
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm)
        self.actor_opt.step()

        alpha_loss = self.loss_fn.compute_entropy_loss(actor_out)
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        self.target_critic.soft_update()

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.entropy_tuner.alpha.item(),
            "entropy": actor_out.entropy.mean().item(),
        }

    def train_step(self, batch_size: int = 64, num_steps: int = 1) -> Dict[str, float]:
        """Executes off-policy SAC+CQL gradient updates on Critic, Actor, and Alpha."""
        if len(self.buffer) < batch_size:
            return {"error": f"Buffer size ({len(self.buffer)}) smaller than batch size ({batch_size})."}

        self.actor.train()
        self.critic.train()
        logs = [self._update_networks(self.buffer.sample(batch_size)) for _ in range(num_steps)]
        self.online_training_steps += num_steps

        metrics = {
            **{k: float(np.mean([m[k] for m in logs])) for k in ("critic_loss", "actor_loss", "alpha", "entropy")},
            "total_online_steps": self.online_training_steps,
            "buffer_total": len(self.buffer),
            "buffer_online": self.buffer.online_size,
        }
        self.metrics_history.append(metrics)
        return metrics

    def evaluate_test_set(
        self,
        test_csv_path: str = "data/dataset_1500_deliveries_batch.csv",
        certainty_threshold: float = 0.75,
        max_samples: int = 300,
    ) -> Dict[str, Any]:
        """Evaluates policy accuracy and autonomy ratio against a reference CSV dataset."""
        resolved_path = test_csv_path if os.path.isabs(test_csv_path) else os.path.join(ROOT_DIR, test_csv_path)
        if not os.path.exists(resolved_path):
            resolved_path = os.path.join(ROOT_DIR, "data", "dataset_1500_deliveries_batch.csv")
            if not os.path.exists(resolved_path):
                return {"error": f"Evaluation dataset not found at: {resolved_path}"}

        df = pd.read_csv(resolved_path)
        df.columns = df.columns.str.strip()
        if len(df) > max_samples:
            df = df.sample(max_samples, random_state=42)

        total = len(df)
        correct = auto_count = auto_correct = 0

        self.actor.eval()
        with torch.no_grad():
            for _, row in df.iterrows():
                pred = self.predict(row, certainty_threshold=certainty_threshold)
                if "action_idx" in row and not pd.isna(row["action_idx"]):
                    gt_idx = int(row["action_idx"])
                elif "action" in row and not pd.isna(row["action"]):
                    gt_idx = ACTION_TO_IDX.get(str(row["action"]).strip(), -1)
                else:
                    gt_idx = -1

                is_ok = int(pred["best_action_idx"] == gt_idx)
                correct += is_ok
                if pred["is_autonomous"]:
                    auto_count += 1
                    auto_correct += is_ok

        autonomy_ratio = auto_count / total if total else 0.0
        return {
            "total_samples": total,
            "overall_accuracy": round((correct / total if total else 0.0) * 100, 2),
            "autonomous_ratio": round(autonomy_ratio * 100, 2),
            "autonomous_accuracy": round((auto_correct / auto_count if auto_count else 0.0) * 100, 2),
            "supervisor_intervention_ratio": round((1.0 - autonomy_ratio) * 100, 2),
            "certainty_threshold": certainty_threshold,
        }
