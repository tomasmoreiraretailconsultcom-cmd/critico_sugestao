"""
Phase 2 Online Training Bootstrap for Discrete SAC + CQL.
Loads pretrained offline checkpoints and fine-tunes inside DeliveryEnvironment
via SAC maximum-entropy stochastic sampling.
"""

import os
import sys
import time
from typing import Any, Dict, List

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from domain import (
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    GAMMA,
    REPLAY_BUFFER_FILENAME,
    TAU,
    classify_episode_outcome,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent
from training_plots_utils import ONLINE_HISTORY_FILE, plot_online_metrics, save_history

# Configuration & Hyperparameters (Phase 2)
EPISODES = 10_000
BATCH_SIZE = 256
TRAIN_STEPS_PER_STEP = 1
LEARNING_RATE_ACTOR = 1e-4
LEARNING_RATE_CRITIC = 3e-4
LEARNING_RATE_ALPHA = 1e-4
CQL_ALPHA = 0.0
TARGET_ENTROPY_RATIO = 0.15
EPS_START = 0.15
EPS_END = 0.02
EPS_DECAY_EPISODES = 6_000

ONLINE_PREFIX = "online_"
SAVE_FREQ = 250
LOG_FREQ = 100
SEED = 42
VAL_EPISODES = 300
VAL_BASE_SEED = 5_000


def _evaluate_validation_return(
    agent: OnlineRLAgent, n_episodes: int = VAL_EPISODES, base_seed: int = VAL_BASE_SEED
) -> tuple[float, float]:
    """Evaluates deterministic policy mean scaled return and raw EUR across randomized client seeds."""
    val_env = DeliveryEnvironment(seed=base_seed, randomize_client=True)
    scaled_returns: List[float] = []
    raw_returns: List[float] = []
    for i in range(n_episodes):
        _, s = val_env.reset(seed=base_seed + i)
        ep_scaled, ep_raw = 0.0, 0.0
        while not val_env.is_done:
            a = agent.act(s, evaluate=True)
            _, scaled_r, _, info = val_env.step(a)
            ep_scaled += float(scaled_r)
            ep_raw += float(info["raw_reward"])
            s = info["state_dict"]
        scaled_returns.append(ep_scaled)
        raw_returns.append(ep_raw)
    return float(np.mean(scaled_returns)), float(np.mean(raw_returns))


def train_online() -> None:
    print("=" * 75)
    print("   DISCRETE SAC + CQL DIGITAL TWIN ONLINE TRAINING (PHASE 2)")
    print(f"   Weights: {BEST_ACTOR_FILENAME}, {BEST_CRITIC_FILENAME} | Buffer: {REPLAY_BUFFER_FILENAME}")
    print(f"   Episodes: {EPISODES} | Batch Size: {BATCH_SIZE} | CQL Alpha: {CQL_ALPHA}")
    print("=" * 75)

    agent = OnlineRLAgent(
        checkpoint_dir=CHECKPOINT_DIR,
        actor_filename=BEST_ACTOR_FILENAME,
        critic_filename=BEST_CRITIC_FILENAME,
        buffer_filename=REPLAY_BUFFER_FILENAME,
        cql_alpha=CQL_ALPHA,
        learning_rate_actor=LEARNING_RATE_ACTOR,
        learning_rate_critic=LEARNING_RATE_CRITIC,
        learning_rate_alpha=LEARNING_RATE_ALPHA,
        target_entropy_ratio=TARGET_ENTROPY_RATIO,
        gamma=GAMMA,
        tau=TAU,
    )
    env = DeliveryEnvironment(seed=SEED, randomize_client=True)

    best_val_scaled, init_val_eur = _evaluate_validation_return(agent)
    saved = agent.save_checkpoints(prefix=ONLINE_PREFIX)
    print(f" [Init Validation] Scaled Return: {best_val_scaled:+.4f} | Mean EUR: {init_val_eur:+.2f} EUR | Saved baseline -> {saved['actor']}")

    start_time = time.time()
    total_transitions = 0
    outcome_counts = {"DELIVERED": 0, "DEVIATED": 0, "CUT-LOSS": 0, "SPOILED": 0, "TIMEOUT": 0}
    keys = ("episode", "reward", "steps", "outcome", "final_quality", "critic_loss", "actor_loss")
    online_history: Dict[str, List[Any]] = {k: [] for k in keys}

    for ep in range(1, EPISODES + 1):
        _, state_info = env.reset()
        ep_reward, ep_steps = 0.0, 0
        ep_c_losses, ep_a_losses = [], []
        eps = max(EPS_END, EPS_START - (EPS_START - EPS_END) * (ep - 1) / max(1, EPS_DECAY_EPISODES))

        while not env.is_done:
            if env.rng.random() < eps:
                action = int(env.rng.integers(0, 3))
            else:
                action = agent.act(state_info, evaluate=False)
            _, reward, done, next_info = env.step(action)
            next_state = next_info["state_dict"]

            agent.record_transition(state_info, action, reward, next_state, done)
            metrics = agent.train_step(batch_size=BATCH_SIZE, num_steps=TRAIN_STEPS_PER_STEP)
            if "critic_loss" in metrics:
                ep_c_losses.append(metrics["critic_loss"])
                ep_a_losses.append(metrics["actor_loss"])

            ep_reward += reward
            ep_steps += 1
            total_transitions += 1
            state_info = next_state

        outcome = classify_episode_outcome(state_info, env.history)
        outcome_counts[outcome] += 1
        qual_final = float(state_info.get("actual_quality", 0.0))
        c_loss = float(np.mean(ep_c_losses)) if ep_c_losses else 0.0
        a_loss = float(np.mean(ep_a_losses)) if ep_a_losses else 0.0

        if ep % LOG_FREQ == 0 or ep == 1 or ep == EPISODES:
            print(
                f"Ep [{ep:05d}/{EPISODES:05d}] Steps: {ep_steps:02d} | Eps: {eps:.3f} "
                f"| Reward: {ep_reward:+6.2f} | Outcome: {outcome:<10} "
                f"| Final Qual: {qual_final:5.1f}% | CriticLoss: {c_loss:.4f} "
                f"| ActorLoss: {a_loss:.4f} | Buffer: {len(agent.buffer)}"
            )

        for k, v in zip(keys, (ep, float(ep_reward), ep_steps, outcome, qual_final, c_loss, a_loss)):
            online_history[k].append(v)

        if ep % SAVE_FREQ == 0 or ep == EPISODES:
            val_scaled, val_eur = _evaluate_validation_return(agent)
            if val_scaled >= best_val_scaled:
                best_val_scaled = val_scaled
                saved = agent.save_checkpoints(prefix=ONLINE_PREFIX)
                print(
                    f" [Saved Best Checkpoint] Val Scaled: {val_scaled:+.4f} (Best: {best_val_scaled:+.4f}) "
                    f"| Mean EUR: {val_eur:+.2f} EUR -> {saved['actor']}"
                )
            else:
                print(
                    f" [Skipped Checkpoint] Val Scaled: {val_scaled:+.4f} < Best: {best_val_scaled:+.4f} "
                    f"| Mean EUR: {val_eur:+.2f} EUR"
                )

    delivered = outcome_counts["DELIVERED"]
    deviated = outcome_counts["DEVIATED"]
    print("\n" + "=" * 75)
    print(f"ONLINE TRAINING COMPLETED in {time.time() - start_time:.1f}s | Transitions: {total_transitions}")
    print(
        f"Delivered: {delivered}/{EPISODES} ({delivered / EPISODES * 100:.1f}%) "
        f"| Deviated: {deviated} ({deviated / EPISODES * 100:.1f}%) "
        f"| Cut-Loss: {outcome_counts['CUT-LOSS']} | Spoiled: {outcome_counts['SPOILED']}"
    )
    print(f"Buffer: {len(agent.buffer)} (Online: {agent.buffer.online_size}) | Checkpoints: {CHECKPOINT_DIR}/{ONLINE_PREFIX}*")
    print("=" * 75)

    save_history(online_history, ONLINE_HISTORY_FILE)
    plot_online_metrics(online_history)


if __name__ == "__main__":
    train_online()
