"""
Phase 2 Online Training Bootstrap for Discrete SAC + CQL.

Loads pretrained offline weights from train_offline.py and fine-tunes the policy
via continuous interaction in the DeliveryEnvironment digital twin under the
Carrier Operating Gross Margin MDP.

Exploration Strategy:
---------------------
Online exploration is driven solely by SAC's Maximum-Entropy formulation:
    π_θ(a|s) = Categorical(probs=softmax(logits))
where stochastic action sampling (a ~ π_θ(·|s)) is governed by the policy distribution
and the auto-tuned entropy temperature α. No ad-hoc ε-greedy exploration, uniform
random coin flips, or heuristic crisis overrides are applied.
"""

import os
import sys
import time

# Ensure workspace root and site-packages are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for p in [CURRENT_DIR, ROOT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)
site_pkg = os.path.join(ROOT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_pkg) and site_pkg not in sys.path:
    sys.path.insert(0, site_pkg)

import numpy as np

from domain import (
    HIDDEN_DIMS,
    GAMMA,
    TAU,
    CHECKPOINT_DIR,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    REPLAY_BUFFER_FILENAME,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent

# ==============================================================================
# CONFIGURATION & HYPERPARAMETERS (ONLINE PHASE 2)
# ==============================================================================
# Pretrained Offline Checkpoints (Single Source of Truth from domain.py)
ACTOR_FILENAME = BEST_ACTOR_FILENAME
CRITIC_FILENAME = BEST_CRITIC_FILENAME
BUFFER_FILENAME = REPLAY_BUFFER_FILENAME

# Online Fine-Tuning & Exploration Hyperparameters
EPISODES = 20_000
BATCH_SIZE = 256
TRAIN_STEPS_PER_STEP = 1
LEARNING_RATE_ACTOR = 1e-4
LEARNING_RATE_CRITIC = 2e-4
LEARNING_RATE_ALPHA = 3e-4
CQL_ALPHA = 0.0               # Relaxed for unconstrained online exploration
TARGET_ENTROPY_RATIO = 0.8    # High exploration entropy

# Checkpoint Export & Cadence
ONLINE_PREFIX = "online_"
SAVE_FREQ = 10
SEED = 42


def train_online():
    print("=" * 75)
    print("   DISCRETE SAC + CQL DIGITAL TWIN ONLINE TRAINING (PHASE 2)")
    print(f"   Architecture Dims:   {HIDDEN_DIMS}")
    print(f"   Offline Weights:     {ACTOR_FILENAME} & {CRITIC_FILENAME}")
    print(f"   Replay Buffer:       {BUFFER_FILENAME}")
    print(f"   Episodes:            {EPISODES}")
    print(f"   Batch Size:          {BATCH_SIZE}")
    print(f"   CQL Alpha:           {CQL_ALPHA}")
    print("=" * 75)

    # 1. Instantiate Online Agent and Environment
    agent = OnlineRLAgent(
        checkpoint_dir=CHECKPOINT_DIR,
        actor_filename=ACTOR_FILENAME,
        critic_filename=CRITIC_FILENAME,
        buffer_filename=BUFFER_FILENAME,
        hidden_dims=HIDDEN_DIMS,
        cql_alpha=CQL_ALPHA,
        learning_rate_actor=LEARNING_RATE_ACTOR,
        learning_rate_critic=LEARNING_RATE_CRITIC,
        learning_rate_alpha=LEARNING_RATE_ALPHA,
        target_entropy_ratio=TARGET_ENTROPY_RATIO,
        gamma=GAMMA,
        tau=TAU,
    )

    env = DeliveryEnvironment(
        seed=SEED,
    )

    start_time = time.time()
    total_online_transitions = 0
    deliveries_succeeded = 0
    deliveries_aborted = 0
    deliveries_spoiled = 0
    online_history = {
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

    # 2. Online Training Loop
    for ep in range(1, EPISODES + 1):
        _, state_info = env.reset()
        ep_reward = 0.0
        ep_steps = 0
        ep_critic_losses = []
        ep_actor_losses = []

        while not env.is_done:
            # Maximum-Entropy action selection: stochastic sampling a ~ π_θ(·|s)
            action = agent.act(state_info, evaluate=False)

            # Step digital twin environment
            _, reward, done, next_info = env.step(action)
            ep_reward += reward
            ep_steps += 1
            total_online_transitions += 1

            # Store transition in replay buffer
            agent.record_transition(
                state=state_info,
                action=action,
                reward=reward,
                next_state=next_info["state_dict"],
                done=done,
            )

            # SAC+CQL online gradient update
            metrics = agent.train_step(
                batch_size=BATCH_SIZE,
                num_steps=TRAIN_STEPS_PER_STEP,
            )
            if "critic_loss" in metrics:
                ep_critic_losses.append(metrics["critic_loss"])
                ep_actor_losses.append(metrics["actor_loss"])

            state_info = next_info["state_dict"]

        # Track episode outcome
        dist_rest = state_info.get("distance_remaining_km", 0.0)
        qual_final = state_info.get("actual_quality", 0.0)
        last_action = env.history[-1].get("action_name", "") if env.history else ""

        if dist_rest <= 0 and qual_final >= 25.0:
            outcome = "DELIVERED"
            deliveries_succeeded += 1
        elif last_action == "DESTROY":
            outcome = "CUT-LOSS"
            deliveries_aborted += 1
        elif qual_final < 25.0:
            outcome = "SPOILED"
            deliveries_spoiled += 1
        else:
            outcome = "TIMEOUT"

        c_loss = float(np.mean(ep_critic_losses)) if ep_critic_losses else 0.0
        a_loss = float(np.mean(ep_actor_losses)) if ep_actor_losses else 0.0

        print(
            f"Ep [{ep:03d}/{EPISODES:03d}] "
            f"Steps: {ep_steps:02d} "
            f"| Reward: {ep_reward:+6.2f} "
            f"| Outcome: {outcome:<10} "
            f"| Final Qual: {qual_final:5.1f}% "
            f"| CriticLoss: {c_loss:.4f} "
            f"| ActorLoss: {a_loss:.4f} "
            f"| Buffer: {len(agent.buffer)}"
        )

        online_history["episode"].append(ep)
        online_history["reward"].append(float(ep_reward))
        online_history["steps"].append(int(ep_steps))
        online_history["outcome"].append(outcome)
        online_history["final_quality"].append(float(qual_final))
        online_history["critic_loss"].append(c_loss)
        online_history["actor_loss"].append(a_loss)

        # Periodic Checkpoint Saving
        if ep % SAVE_FREQ == 0 or ep == EPISODES:
            saved = agent.save_checkpoints(prefix=ONLINE_PREFIX)
            print(f" [Saved Checkpoint] -> {saved['actor']}")

    # 3. Summary
    elapsed = time.time() - start_time

    print("\n" + "=" * 75)
    print("   ONLINE TRAINING BOOTSTRAP COMPLETED")
    print("=" * 75)
    print(f"Total Simulation Time:  {elapsed:.1f}s")
    print(f"Episodes Simulated:     {EPISODES}")
    print(f"Transitions Collected:  {total_online_transitions}")
    print(f"Successful Deliveries:  {deliveries_succeeded}/{EPISODES} ({deliveries_succeeded/EPISODES*100:.1f}%)")
    print(f"Responsible Cut-Loss:   {deliveries_aborted}/{EPISODES}")
    print(f"Cargo Spoiled:          {deliveries_spoiled}/{EPISODES}")
    print(f"Final Buffer Capacity:  {len(agent.buffer)} (Online Samples: {agent.buffer.online_size})")
    print(f"Checkpoints Exported:   {CHECKPOINT_DIR}/{ONLINE_PREFIX}*")
    print("=" * 75)

    # Save online training history and export plots
    from training_plots_utils import save_history, plot_online_metrics, ONLINE_HISTORY_FILE
    save_history(online_history, ONLINE_HISTORY_FILE)
    plot_online_metrics(online_history)


main = train_online


if __name__ == "__main__":
    train_online()
