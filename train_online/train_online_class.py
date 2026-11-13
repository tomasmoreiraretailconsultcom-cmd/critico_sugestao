"""
Phase 2 Online Training & Inference Engine for Discrete SAC + CQL.

Conceptual Role:
----------------
The OnlineRLAgent serves as the autonomous decision brain and continuous learner
for the cold-chain logistics platform. It unifies:

1. Maximum-Entropy Reinforcement Learning (Discrete Soft Actor-Critic):
   - Balances expected return with policy entropy H(π(·|s)), encouraging broad,
     principled exploration during online simulation while preventing policy premature collapse.
   - Temperature parameter α is auto-tuned to maintain a target entropy ratio.
   - Online exploration is governed solely by stochastic sampling from the policy distribution
     a ~ π_θ(·|s) through Categorical distribution parameterized by learned logits and α,
     without heuristic ε-greedy or manual random perturbations.

2. Conservative Q-Learning (CQL Regularization):
   - While primarily designed for offline RL, a moderate CQL penalty is retained
     during online fine-tuning to prevent Q-value overestimation on out-of-distribution
     transitions before sufficient online experiences are accumulated.

3. Dual Operational Paradigms:
   - Paradigm A (Autonomous Simulation / Digital Twin):
     Samples actions stochastically (a ~ π_θ(·|s)) to generate diverse exploration trajectories,
     populates the experience replay buffer, and performs online gradient updates.
   - Paradigm B (Human-in-the-Loop Operational Dispatch):
     Computes the policy confidence C(s) = max_a π(a|s). When C(s) >= τ_certainty,
     the agent executes autonomously. When C(s) < τ_certainty, it escalates to the
     human supervisor, presenting candidate actions alongside Q-value expectations.
"""

import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure workspace root and site-packages are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for path in [CURRENT_DIR, ROOT_DIR]:
    if path not in sys.path:
        sys.path.insert(0, path)

site_packages = os.path.join(ROOT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_packages) and site_packages not in sys.path:
    sys.path.insert(0, site_packages)

import numpy as np
import pandas as pd
import torch

from domain import (
    STATE_DIM,
    NUM_ACTIONS,
    HIDDEN_DIMS,
    GAMMA,
    TAU,
    CHECKPOINT_DIR,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    REPLAY_BUFFER_FILENAME,
    ACTION_NAMES,
    ACTION_LABELS_PT,
    ACTION_DESCRIPTIONS,
    ACTION_TO_IDX,
    extract_state_vector,
)
from sac_cql import (
    DiscreteActor,
    TwinCritic,
    TargetNetwork,
    EntropyTuner,
    CQLRegularizer,
    DiscreteSACCQLLoss,
    Batch,
    ReplayBuffer,
)


class OnlineRLAgent:
    """
    Discrete SAC + CQL Agent for Online Exploration, Learning, and Decision Support.

    Architecture:
      - Policy Network π_θ(a|s): Maps 15-D state vector to Categorical distribution over 3 actions.
      - Twin Q-Critic Q_φ1(s, a), Q_φ2(s, a): Computes state-action values to mitigate overestimation.
      - Target Q-Critic: Slowly updated copy via Polyak averaging (τ = 0.005) for Bellman stability.
      - Entropy Tuner α: Automatically adapts temperature to satisfy E[-log π(a|s)] >= H_target.
      - CQL Regularizer: Lower-bounds Q-values against out-of-distribution state-action drift.
      - Unified Replay Buffer D: Stores both offline expert transitions and live online experiences.
    """

    # ==========================================================================
    # 1. INITIALIZATION & NEURAL ARCHITECTURE
    # ==========================================================================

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
        """
        Initializes the networks, optimizers, loss functions, and experience replay buffer.

        Args:
            checkpoint_dir: Directory containing pretrained offline checkpoints.
            actor_filename: Filename for the pretrained Actor weights.
            critic_filename: Filename for the pretrained Twin Critic weights.
            buffer_filename: Filename for the pre-populated Replay Buffer.
            hidden_dims: MLP layer widths for Actor and Critic (defaults to domain.HIDDEN_DIMS).
            learning_rate_actor: Optimizer learning rate for Actor policy network.
            learning_rate_critic: Optimizer learning rate for Twin Critic networks.
            learning_rate_alpha: Optimizer learning rate for entropy temperature α.
            cql_alpha: Conservative Q-Learning penalty weight (0.0 for pure online exploration).
            gamma: MDP discount factor for future returns.
            tau: Polyak soft-update rate for target networks.
            target_entropy_ratio: Desired policy entropy as a fraction of log(|A|).
            device: Computing device ('cuda' or 'cpu').
        """
        self.checkpoint_dir = checkpoint_dir if os.path.isabs(checkpoint_dir) else os.path.join(ROOT_DIR, checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hidden_dims = hidden_dims

        # 1. Core Neural Modules
        self.actor = DiscreteActor(
            state_dim=STATE_DIM,
            num_actions=NUM_ACTIONS,
            hidden_dims=self.hidden_dims,
        ).to(self.device)

        self.critic = TwinCritic(
            state_dim=STATE_DIM,
            num_actions=NUM_ACTIONS,
            hidden_dims=self.hidden_dims,
        ).to(self.device)

        self.target_critic = TargetNetwork(self.critic, tau=tau)

        self.entropy_tuner = EntropyTuner(
            num_actions=NUM_ACTIONS,
            target_entropy_ratio=target_entropy_ratio,
        ).to(self.device)

        self.cql = CQLRegularizer(
            cql_alpha=cql_alpha,
            use_lagrange=False,
        ).to(self.device)

        # 2. Composite Loss Function
        self.loss_fn = DiscreteSACCQLLoss(
            actor=self.actor,
            critic=self.critic,
            target_critic=self.target_critic,
            entropy_tuner=self.entropy_tuner,
            cql=self.cql,
            gamma=gamma,
        )

        # 3. Dedicated Optimizers
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=learning_rate_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=learning_rate_critic)
        self.alpha_opt = torch.optim.Adam([self.entropy_tuner.log_alpha], lr=learning_rate_alpha)

        # 4. Experience Replay Buffer & Pretrained Checkpoint Loading
        self.buffer = ReplayBuffer(state_dim=STATE_DIM, capacity=100_000, device=self.device)
        self.load_checkpoints(actor_filename, critic_filename, buffer_filename)

        # 5. Training Step Counters and History
        self.online_training_steps = 0
        self.metrics_history: List[Dict[str, float]] = []

    def load_checkpoints(self, actor_file: str, critic_file: str, buffer_file: str) -> None:
        """Loads offline pretrained weights and populated experience replay buffer."""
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
        """Saves current online models and updated buffer to checkpoint directory."""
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

    # ==========================================================================
    # 2. POLICY INFERENCE & AUTONOMY CLASSIFICATION
    # ==========================================================================

    def act(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        evaluate: bool = False,
    ) -> int:
        """
        Selects an action for online interaction.

        Mathematical Policy:
          - If evaluate=False: Samples stochastically from π_θ(·|s) via Categorical distribution
            (pure Maximum-Entropy Boltzmann exploration governed by temperature α).
          - If evaluate=True:  Selects greedy argmax_a π_θ(a|s) (deterministic exploitation).

        Args:
            state: Raw environment observation (dictionary, Series, or 15-D array).
            evaluate: Whether to use deterministic evaluation mode.

        Returns:
            action_idx: Integer action index in {0: PROGRESS/WAIT, 1: DEVIATE, 2: DESTROY}.
        """
        state_vec = extract_state_vector(state)
        state_tensor = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)

        self.actor.eval()
        with torch.no_grad():
            actor_out = self.actor(state_tensor)
            if evaluate:
                action_idx = int(torch.argmax(actor_out.probs, dim=-1).item())
            else:
                action_idx = int(actor_out.distribution.sample().item())

        return action_idx

    def predict(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        certainty_threshold: float = 0.75,
        disqualification_prob: float = 0.10,
    ) -> Dict[str, Any]:
        """
        Executes policy forward pass and classifies decision into Autonomous vs Supervisor Alert.

        Autonomy Boundary:
          - Confidence C(s) = max_a π_θ(a|s).
          - If C(s) >= certainty_threshold: Marked as Autonomous (agent proceeds without operator).
          - If C(s) < certainty_threshold:  Marked as Supervisor Escalation.
          - Candidate actions: {a | π_θ(a|s) >= disqualification_prob}.
          - Disqualified actions: {a | π_θ(a|s) < disqualification_prob}.

        Returns:
            Rich dictionary with policy probabilities, expected Q-values, and candidate filtering.
        """
        state_vec = extract_state_vector(state)
        state_tensor = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)

        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            actor_out = self.actor(state_tensor)
            probs = actor_out.probs.squeeze(0).cpu().numpy()
            q1, q2 = self.critic(state_tensor)
            min_q = torch.min(q1, q2).squeeze(0).cpu().numpy()

        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        is_autonomous = bool(confidence >= certainty_threshold)

        # Build candidate and disqualified action sets
        action_details = [
            {
                "idx": idx,
                "name": ACTION_NAMES[idx],
                "label_pt": ACTION_LABELS_PT[idx],
                "description": ACTION_DESCRIPTIONS[idx],
                "prob": float(probs[idx]),
                "q_value": float(min_q[idx]),
            }
            for idx in range(NUM_ACTIONS)
        ]
        action_details.sort(key=lambda x: x["prob"], reverse=True)

        candidates = [a for a in action_details if a["prob"] >= disqualification_prob]
        disqualified = [a for a in action_details if a["prob"] < disqualification_prob]

        # Guard: At least the top action is retained in candidate set
        if not candidates:
            candidates = [action_details[0]]
            disqualified = action_details[1:]

        return {
            "state_vector": state_vec,
            "best_action_idx": best_idx,
            "best_action_name": ACTION_NAMES[best_idx],
            "best_action_pt": ACTION_LABELS_PT[best_idx],
            "confidence": confidence,
            "is_autonomous": is_autonomous,
            "certainty_threshold": certainty_threshold,
            "probabilities": {ACTION_NAMES[i]: round(float(probs[i]), 4) for i in range(NUM_ACTIONS)},
            "probabilities_pt": {ACTION_LABELS_PT[i]: round(float(probs[i]), 4) for i in range(NUM_ACTIONS)},
            "q_values": {ACTION_NAMES[i]: round(float(min_q[i]), 3) for i in range(NUM_ACTIONS)},
            "candidates": candidates,
            "disqualified": disqualified,
        }

    # ==========================================================================
    # 3. EXPERIENCE INGESTION
    # ==========================================================================

    def record_transition(
        self,
        state: Union[Dict[str, Any], pd.Series, np.ndarray],
        action: Union[int, str],
        reward: float,
        next_state: Union[Dict[str, Any], pd.Series, np.ndarray],
        done: bool,
    ) -> Dict[str, Any]:
        """
        Stores an online experience tuple (s_t, a_t, r_t, s_{t+1}, d_t) into ReplayBuffer.

        Args:
            state: Origin state observation.
            action: Action taken (integer index or string label).
            reward: Transition reward computed via Carrier Operating Gross Margin model.
            next_state: Destination state observation.
            done: Episode termination flag.

        Returns:
            Buffer ingestion status and live transition counts.
        """
        s_vec = extract_state_vector(state)
        ns_vec = extract_state_vector(next_state) if not done else np.zeros(STATE_DIM, dtype=np.float32)

        if isinstance(action, str):
            act_idx = ACTION_TO_IDX.get(action.upper(), 0)
        else:
            act_idx = int(action)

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

    # ==========================================================================
    # 4. CONTINUOUS ONLINE OPTIMIZATION (SAC + CQL)
    # ==========================================================================

    def train_step(self, batch_size: int = 64, num_steps: int = 1) -> Dict[str, float]:
        """
        Executes one or more off-policy gradient updates on Actor, Critic, and Entropy Tuner.

        Optimization Flow:
          1. Critic Update:
             - Target: y = r + γ(1 - d) [ ∑_a' π(a'|s') (min_j Q_target_j(s', a') - α log π(a'|s')) ]
             - Loss: L_critic = MSE(Q_1(s, a), y) + MSE(Q_2(s, a), y) + α_cql * L_CQL
          2. Actor Update:
             - Loss: L_actor = E_s [ ∑_a π(a|s) (α log π(a|s) - min_j Q_j(s, a)) ]
          3. Temperature Auto-Tuning:
             - Loss: L_α = E_s [ -α ∑_a π(a|s) (log π(a|s) + H_target) ]
          4. Polyak Target Update:
             - Target Critic parameters soft-updated: φ_target ← τ φ + (1 - τ) φ_target

        Returns:
            Dictionary of average loss metrics across gradient steps.
        """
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

            # --- 1. Critic Update ---
            critic_loss, _, _, _ = self.loss_fn.compute_critic_loss(batch)
            self.critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_opt.step()

            # --- 2. Actor Update ---
            actor_loss, actor_out = self.loss_fn.compute_actor_loss(batch)
            self.actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()

            # --- 3. Entropy Temperature Auto-Tuning ---
            alpha_loss = self.loss_fn.compute_entropy_loss(actor_out)
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()

            # --- 4. Target Network Polyak Soft Update ---
            self.target_critic.soft_update()

            self.online_training_steps += 1
            critic_losses.append(critic_loss.item())
            actor_losses.append(actor_loss.item())
            alphas.append(self.entropy_tuner.alpha.item())
            entropies.append(actor_out.entropy.mean().item())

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

    # ==========================================================================
    # 5. BENCHMARK EVALUATION & POLICY DIAGNOSTICS
    # ==========================================================================

    def evaluate_test_set(
        self,
        test_csv_path: str = "data/dataset_1500_deliveries_batch.csv",
        certainty_threshold: float = 0.75,
        max_samples: int = 300,
    ) -> Dict[str, Any]:
        """
        Evaluates policy performance against a reference dataset.

        Metrics Calculated:
          - Overall Accuracy: Percentage of actions matching reference decisions.
          - Autonomy Ratio: Percentage of decisions where confidence >= certainty_threshold.
          - Autonomous Accuracy: Percentage of autonomous decisions that match reference decisions.
          - Supervisor Intervention Ratio: Percentage of decisions delegated to the supervisor.
        """
        resolved_path = test_csv_path if os.path.isabs(test_csv_path) else os.path.join(ROOT_DIR, test_csv_path)

        if not os.path.exists(resolved_path):
            alt_path = os.path.join(ROOT_DIR, "data", "dataset_1500_deliveries_batch.csv")
            if os.path.exists(alt_path):
                resolved_path = alt_path
            else:
                return {"error": f"Evaluation dataset not found at: {resolved_path}"}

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

                # Ground truth resolution
                if "action_idx" in row and not pd.isna(row["action_idx"]):
                    ground_truth_idx = int(row["action_idx"])
                elif "action" in row and not pd.isna(row["action"]):
                    ground_truth_idx = ACTION_TO_IDX.get(str(row["action"]).strip(), -1)
                else:
                    ground_truth_idx = -1

                is_correct = (pred["best_action_idx"] == ground_truth_idx)
                if is_correct:
                    correct_count += 1

                if pred["is_autonomous"]:
                    autonomous_count += 1
                    if is_correct:
                        autonomous_correct_count += 1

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
