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
    HIDDEN_DIMS,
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
        hidden_dims: List[int] = HIDDEN_DIMS,
        learning_rate_actor: float = 1e-4,
        learning_rate_critic: float = 2e-4,
        learning_rate_alpha: float = 3e-4,
        cql_alpha: float = 0.0,
        gamma: float = GAMMA,
        tau: float = TAU,
        target_entropy_ratio: float = 0.8,
        device: Optional[str] = None,
    ):
        self.checkpoint_dir = (
            checkpoint_dir if os.path.isabs(checkpoint_dir) else os.path.join(ROOT_DIR, checkpoint_dir)
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hidden_dims = hidden_dims

        self.actor = DiscreteActor(STATE_DIM, NUM_ACTIONS, hidden_dims=self.hidden_dims).to(self.device)
        self.critic = TwinCritic(STATE_DIM, NUM_ACTIONS, hidden_dims=self.hidden_dims).to(self.device)
        self.target_critic = TargetNetwork(self.critic, tau=tau)
        self.entropy_tuner = EntropyTuner(NUM_ACTIONS, target_entropy_ratio=target_entropy_ratio).to(self.device)
        self.cql = CQLRegularizer(cql_alpha=cql_alpha, use_lagrange=False).to(self.device)

        self.loss_fn = DiscreteSACCQLLoss(
            actor=self.actor,
            critic=self.critic,
            target_critic=self.target_critic,
            entropy_tuner=self.entropy_tuner,
            cql=self.cql,
            gamma=gamma,
        )

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=learning_rate_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=learning_rate_critic)
        self.alpha_opt = torch.optim.Adam([self.entropy_tuner.log_alpha], lr=learning_rate_alpha)

        self.buffer = ReplayBuffer(state_dim=STATE_DIM, capacity=100_000, device=self.device)
        self.load_checkpoints(actor_filename, critic_filename, buffer_filename)

        self.online_training_steps = 0
        self.metrics_history: List[Dict[str, float]] = []

    def _to_state_tensor(self, state: Union[Dict[str, Any], pd.Series, np.ndarray]) -> torch.Tensor:
        vec = extract_state_vector(state)
        return torch.tensor(vec, dtype=torch.float32, device=self.device).unsqueeze(0)

    def load_checkpoints(self, actor_file: str, critic_file: str, buffer_file: str) -> None:
        """Loads pretrained model weights and experience replay buffer if present."""
        actor_path = os.path.join(self.checkpoint_dir, actor_file)
        critic_path = os.path.join(self.checkpoint_dir, critic_file)
        buffer_path = os.path.join(self.checkpoint_dir, buffer_file)

        if os.path.exists(actor_path):
            self.actor.load_state_dict(torch.load(actor_path, map_location=self.device, weights_only=True))
            print(f"[OnlineRLAgent] Loaded Actor weights from: {actor_path}")
        else:
            print(f"[OnlineRLAgent] Warning: Actor checkpoint not found at: {actor_path}")

        if os.path.exists(critic_path):
            self.critic.load_state_dict(torch.load(critic_path, map_location=self.device, weights_only=True))
            self.target_critic.hard_update()
            print(f"[OnlineRLAgent] Loaded Critic weights from: {critic_path} (target network synced)")
        else:
            print(f"[OnlineRLAgent] Warning: Critic checkpoint not found at: {critic_path}")

        if os.path.exists(buffer_path):
            self.buffer.load(buffer_path)
            self.buffer.device = self.device
            print(f"[OnlineRLAgent] Loaded Replay Buffer ({len(self.buffer):,} transitions) from: {buffer_path}")
        else:
            print(f"[OnlineRLAgent] Warning: Replay buffer checkpoint not found at: {buffer_path}")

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

    def act(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        evaluate: bool = False,
    ) -> int:
        """Samples an action from pi_theta(.|s), or returns argmax if evaluate=True."""
        state_tensor = self._to_state_tensor(state)
        self.actor.eval()
        with torch.no_grad():
            actor_out = self.actor(state_tensor)
            if evaluate:
                action = torch.argmax(actor_out.probs, dim=-1)
            else:
                action = actor_out.distribution.sample()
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

        action_details = sorted(
            [
                {
                    "idx": idx,
                    "name": ACTION_NAMES[idx],
                    "label_pt": ACTION_LABELS_PT[idx],
                    "description": ACTION_DESCRIPTIONS[idx],
                    "prob": float(probs[idx]),
                    "q_value": float(min_q[idx]),
                }
                for idx in range(NUM_ACTIONS)
            ],
            key=lambda x: x["prob"],
            reverse=True,
        )

        candidates = [a for a in action_details if a["prob"] >= disqualification_prob]
        disqualified = [a for a in action_details if a["prob"] < disqualification_prob]
        if not candidates:
            candidates = [action_details[0]]
            disqualified = action_details[1:]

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
        s_vec = extract_state_vector(state)
        ns_vec = extract_state_vector(next_state) if not done else np.zeros(STATE_DIM, dtype=np.float32)
        act_idx = ACTION_TO_IDX.get(action.upper(), 0) if isinstance(action, str) else int(action)

        self.buffer.add(
            state=s_vec,
            action=act_idx,
            reward=float(reward),
            next_state=ns_vec,
            done=bool(done),
            is_online=True,
        )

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

        critic_losses: List[float] = []
        actor_losses: List[float] = []
        alphas: List[float] = []
        entropies: List[float] = []

        for _ in range(num_steps):
            batch = self.buffer.sample(batch_size=batch_size)
            step_metrics = self._update_networks(batch)
            self.online_training_steps += 1

            critic_losses.append(step_metrics["critic_loss"])
            actor_losses.append(step_metrics["actor_loss"])
            alphas.append(step_metrics["alpha"])
            entropies.append(step_metrics["entropy"])

        metrics = {
            "critic_loss": float(np.mean(critic_losses)),
            "actor_loss": float(np.mean(actor_losses)),
            "alpha": float(np.mean(alphas)),
            "entropy": float(np.mean(entropies)),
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
            fallback = os.path.join(ROOT_DIR, "data", "dataset_1500_deliveries_batch.csv")
            if not os.path.exists(fallback):
                return {"error": f"Evaluation dataset not found at: {resolved_path}"}
            resolved_path = fallback

        df = pd.read_csv(resolved_path)
        df.columns = df.columns.str.strip()
        if len(df) > max_samples:
            df = df.sample(max_samples, random_state=42)

        total = len(df)
        correct_count = 0
        autonomous_count = 0
        autonomous_correct_count = 0

        self.actor.eval()
        with torch.no_grad():
            for _, row in df.iterrows():
                pred = self.predict(row, certainty_threshold=certainty_threshold)
                if "action_idx" in row and not pd.isna(row["action_idx"]):
                    ground_truth_idx = int(row["action_idx"])
                elif "action" in row and not pd.isna(row["action"]):
                    ground_truth_idx = ACTION_TO_IDX.get(str(row["action"]).strip(), -1)
                else:
                    ground_truth_idx = -1

                is_correct = pred["best_action_idx"] == ground_truth_idx
                correct_count += int(is_correct)
                if pred["is_autonomous"]:
                    autonomous_count += 1
                    autonomous_correct_count += int(is_correct)

        accuracy = correct_count / total if total > 0 else 0.0
        autonomy_ratio = autonomous_count / total if total > 0 else 0.0
        autonomy_accuracy = autonomous_correct_count / autonomous_count if autonomous_count > 0 else 0.0

        return {
            "total_samples": total,
            "overall_accuracy": round(accuracy * 100, 2),
            "autonomous_ratio": round(autonomy_ratio * 100, 2),
            "autonomous_accuracy": round(autonomy_accuracy * 100, 2),
            "supervisor_intervention_ratio": round((1.0 - autonomy_ratio) * 100, 2),
            "certainty_threshold": certainty_threshold,
        }
