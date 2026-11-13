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
    HIDDEN_DIMS,
    REPLAY_BUFFER_FILENAME,
    TAU,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent
from training_plots_utils import ONLINE_HISTORY_FILE, plot_online_metrics, save_history

# Configuration & Hyperparameters (Phase 2)
EPISODES = 20_000
BATCH_SIZE = 256
TRAIN_STEPS_PER_STEP = 1
LEARNING_RATE_ACTOR = 1e-4
LEARNING_RATE_CRITIC = 2e-4
LEARNING_RATE_ALPHA = 3e-4
CQL_ALPHA = 0.0
TARGET_ENTROPY_RATIO = 0.8

ONLINE_PREFIX = "online_"
SAVE_FREQ = 10
SEED = 42


def _classify_outcome(state_info: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    dist_rest = state_info.get("distance_remaining_km", 0.0)
    qual_final = state_info.get("actual_quality", 0.0)
    last_action = history[-1].get("action_name", "") if history else ""

    if dist_rest <= 0 and qual_final >= 25.0:
        return "DELIVERED"
    if last_action == "DESTROY":
        return "CUT-LOSS"
    if qual_final < 25.0:
        return "SPOILED"
    return "TIMEOUT"


def train_online() -> None:
    print("=" * 75)
    print("   DISCRETE SAC + CQL DIGITAL TWIN ONLINE TRAINING (PHASE 2)")
    print(f"   Architecture Dims:   {HIDDEN_DIMS}")
    print(f"   Offline Weights:     {BEST_ACTOR_FILENAME} & {BEST_CRITIC_FILENAME}")
    print(f"   Replay Buffer:       {REPLAY_BUFFER_FILENAME}")
    print(f"   Episodes:            {EPISODES}")
    print(f"   Batch Size:          {BATCH_SIZE}")
    print(f"   CQL Alpha:           {CQL_ALPHA}")
    print("=" * 75)

    agent = OnlineRLAgent(
        checkpoint_dir=CHECKPOINT_DIR,
        actor_filename=BEST_ACTOR_FILENAME,
        critic_filename=BEST_CRITIC_FILENAME,
        buffer_filename=REPLAY_BUFFER_FILENAME,
        hidden_dims=HIDDEN_DIMS,
        cql_alpha=CQL_ALPHA,
        learning_rate_actor=LEARNING_RATE_ACTOR,
        learning_rate_critic=LEARNING_RATE_CRITIC,
        learning_rate_alpha=LEARNING_RATE_ALPHA,
        target_entropy_ratio=TARGET_ENTROPY_RATIO,
        gamma=GAMMA,
        tau=TAU,
    )
    env = DeliveryEnvironment(seed=SEED)

    start_time = time.time()
    total_transitions = 0
    outcome_counts = {"DELIVERED": 0, "CUT-LOSS": 0, "SPOILED": 0, "TIMEOUT": 0}
    online_history: Dict[str, List[Any]] = {
        "episode": [],
        "reward": [],
        "steps": [],
        "outcome": [],
        "final_quality": [],
        "critic_loss": [],
        "actor_loss": [],
    }

    print("\n" + "=" * 75)
    print("   STARTING ONLINE SIMULATION TRAINING LOOP")
    print("=" * 75)

    for ep in range(1, EPISODES + 1):
        _, state_info = env.reset()
        ep_reward = 0.0
        ep_steps = 0
        ep_critic_losses: List[float] = []
        ep_actor_losses: List[float] = []

        while not env.is_done:
            action = agent.act(state_info, evaluate=False)
            _, reward, done, next_info = env.step(action)
            next_state = next_info["state_dict"]

            agent.record_transition(state_info, action, reward, next_state, done)
            metrics = agent.train_step(batch_size=BATCH_SIZE, num_steps=TRAIN_STEPS_PER_STEP)
            if "critic_loss" in metrics:
                ep_critic_losses.append(metrics["critic_loss"])
                ep_actor_losses.append(metrics["actor_loss"])

            ep_reward += reward
            ep_steps += 1
            total_transitions += 1
            state_info = next_state

        outcome = _classify_outcome(state_info, env.history)
        outcome_counts[outcome] += 1
        qual_final = float(state_info.get("actual_quality", 0.0))
        c_loss = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
        a_loss = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0

        print(
            f"Ep [{ep:03d}/{EPISODES:03d}] Steps: {ep_steps:02d} "
            f"| Reward: {ep_reward:+6.2f} | Outcome: {outcome:<10} "
            f"| Final Qual: {qual_final:5.1f}% | CriticLoss: {c_loss:.4f} "
            f"| ActorLoss: {a_loss:.4f} | Buffer: {len(agent.buffer)}"
        )

        online_history["episode"].append(ep)
        online_history["reward"].append(float(ep_reward))
        online_history["steps"].append(ep_steps)
        online_history["outcome"].append(outcome)
        online_history["final_quality"].append(qual_final)
        online_history["critic_loss"].append(c_loss)
        online_history["actor_loss"].append(a_loss)

        if ep % SAVE_FREQ == 0 or ep == EPISODES:
            saved = agent.save_checkpoints(prefix=ONLINE_PREFIX)
            print(f" [Saved Checkpoint] -> {saved['actor']}")

    elapsed = time.time() - start_time
    delivered = outcome_counts["DELIVERED"]
    print("\n" + "=" * 75)
    print("   ONLINE TRAINING BOOTSTRAP COMPLETED")
    print("=" * 75)
    print(f"Total Simulation Time:  {elapsed:.1f}s")
    print(f"Episodes Simulated:     {EPISODES}")
    print(f"Transitions Collected:  {total_transitions}")
    print(f"Successful Deliveries:  {delivered}/{EPISODES} ({delivered / EPISODES * 100:.1f}%)")
    print(f"Responsible Cut-Loss:   {outcome_counts['CUT-LOSS']}/{EPISODES}")
    print(f"Cargo Spoiled:          {outcome_counts['SPOILED']}/{EPISODES}")
    print(f"Final Buffer Capacity:  {len(agent.buffer)} (Online Samples: {agent.buffer.online_size})")
    print(f"Checkpoints Exported:   {CHECKPOINT_DIR}/{ONLINE_PREFIX}*")
    print("=" * 75)

    save_history(online_history, ONLINE_HISTORY_FILE)
    plot_online_metrics(online_history)


main = train_online

if __name__ == "__main__":
    train_online()
