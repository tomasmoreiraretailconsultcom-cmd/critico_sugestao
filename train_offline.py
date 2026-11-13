"""
Offline Training Pipeline for Discrete SAC + CQL (Phase 1)
Trains purely on offline batch transitions D = {(s_t, a_t, r_t, s_{t+1}, d_t)}.
Saves initial model checkpoints and domain-agnostic ReplayBuffer for Phase 2.
"""

import os
import sys
import time
from typing import Tuple

# Ensure workspace root and site-packages are in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
site_pkg = os.path.join(ROOT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_pkg) and site_pkg not in sys.path:
    sys.path.insert(0, site_pkg)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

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
    REWARD_SCALE_DIVISOR,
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

# ==============================================================================
# CONFIGURATION & HYPERPARAMETERS (OFFLINE PHASE 1)
# ==============================================================================
DATASET_PATH = r"data/dataset_1500_deliveries_batch.csv"

# Training Epochs & Batching
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE_ACTOR = 1e-4
LEARNING_RATE_CRITIC = 2e-4
LEARNING_RATE_ALPHA = 1e-4

# Offline Conservative Policy Hyperparameters
CQL_ALPHA = 1.0
USE_LAGRANGE = False
INITIAL_ALPHA = 0.05
TARGET_ENTROPY_RATIO = 0.35

# Validation & Execution
VAL_SPLIT = 0.1
EVAL_FREQ = 5
SEED = 42
FORCE_CPU = False


# ==============================================================================
# OFFLINE DATASET LOADING
# ==============================================================================
def load_offline_dataset(csv_path: str, val_split: float = VAL_SPLIT, seed: int = SEED) -> Tuple[TensorDataset, TensorDataset, int, int]:
    """Loads offline transitions grouped by delivery order and splits into train/validation."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    unique_orders = list(df["order_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_orders)

    n_val = int(len(unique_orders) * val_split)
    val_orders = set(unique_orders[:n_val])
    train_orders = set(unique_orders[n_val:])

    def process_orders(target_orders):
        s_list, a_list, r_list, ns_list, d_list = [], [], [], [], []
        sub_df = df[df["order_id"].isin(target_orders)]

        for _, group in sub_df.groupby("order_id", sort=False):
            group = group.sort_values("step_day").reset_index(drop=True)
            n = len(group)

            for i in range(n):
                row = group.iloc[i]
                s = extract_state_vector(row)
                a = int(row["action_idx"])
                r = float(row.get("reward_scaled", row.get("reward", 0.0) / REWARD_SCALE_DIVISOR))
                is_last = row["is_last_step"]
                done = is_last.strip().lower() in ("true", "1") if isinstance(is_last, str) else bool(is_last)

                if done or i == n - 1:
                    ns = np.zeros(STATE_DIM, dtype=np.float32)
                    d_val = 1.0
                else:
                    next_row = group.iloc[i + 1]
                    ns = extract_state_vector(next_row)
                    d_val = 0.0

                s_list.append(s)
                a_list.append(a)
                r_list.append(r)
                ns_list.append(ns)
                d_list.append(d_val)

        return TensorDataset(
            torch.tensor(np.array(s_list), dtype=torch.float32),
            torch.tensor(np.array(a_list), dtype=torch.long),
            torch.tensor(np.array(r_list), dtype=torch.float32),
            torch.tensor(np.array(ns_list), dtype=torch.float32),
            torch.tensor(np.array(d_list), dtype=torch.float32),
        )

    train_ds = process_orders(train_orders)
    val_ds = process_orders(val_orders)
    return train_ds, val_ds, len(train_orders), len(val_orders)


# ==============================================================================
# MAIN OFFLINE TRAINING ROUTINE
# ==============================================================================
def train_offline():
    device = torch.device("cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu")
    print("=" * 70)
    print("   DISCRETE SAC + CQL OFFLINE TRAINING (PHASE 1)")
    print(f"   Device:             {device}")
    print(f"   Dataset:            {DATASET_PATH}")
    print(f"   Epochs:             {EPOCHS}")
    print(f"   Batch Size:         {BATCH_SIZE}")
    print(f"   Actor LR:           {LEARNING_RATE_ACTOR}")
    print(f"   Critic LR:          {LEARNING_RATE_CRITIC}")
    print(f"   CQL Alpha:          {CQL_ALPHA}")
    print("=" * 70)

    # 1. Load Data
    train_ds, val_ds, n_train_orders, n_val_orders = load_offline_dataset(DATASET_PATH, val_split=VAL_SPLIT, seed=SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Dataset: {len(train_ds)} train transitions ({n_train_orders} orders), {len(val_ds)} val transitions ({n_val_orders} orders).")

    # 2. Networks & Loss
    actor = DiscreteActor(STATE_DIM, NUM_ACTIONS, hidden_dims=HIDDEN_DIMS).to(device)
    critic = TwinCritic(STATE_DIM, NUM_ACTIONS, hidden_dims=HIDDEN_DIMS).to(device)
    target_critic = TargetNetwork(critic, tau=TAU)
    entropy_tuner = EntropyTuner(NUM_ACTIONS, initial_alpha=INITIAL_ALPHA, target_entropy_ratio=TARGET_ENTROPY_RATIO).to(device)
    cql = CQLRegularizer(cql_alpha=CQL_ALPHA, use_lagrange=USE_LAGRANGE).to(device)

    loss_fn = DiscreteSACCQLLoss(
        actor=actor,
        critic=critic,
        target_critic=target_critic,
        entropy_tuner=entropy_tuner,
        cql=cql,
        gamma=GAMMA,
    )

    # 3. Optimizers
    critic_opt = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE_CRITIC)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE_ACTOR)
    alpha_opt = torch.optim.Adam([entropy_tuner.log_alpha], lr=LEARNING_RATE_ALPHA)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_loss = float("inf")
    offline_history = {
        "epoch": [],
        "critic_loss": [],
        "val_loss": [],
        "actor_loss": [],
        "cql_loss": [],
        "expected_q": [],
        "entropy": [],
        "alpha": [],
    }

    # 4. Training Loop
    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        critic_losses, actor_losses, cql_losses, entropies, q_expectations = [], [], [], [], []

        actor.train()
        critic.train()

        for s, a, r, ns, d in train_loader:
            batch = Batch(
                states=s.to(device),
                actions=a.to(device),
                rewards=r.to(device),
                next_states=ns.to(device),
                dones=d.to(device),
            )

            # Critic Update (Bellman + CQL)
            critic_loss, cql_loss, _, _ = loss_fn.compute_critic_loss(batch)
            critic_opt.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            critic_opt.step()

            # Actor Update
            actor_loss, actor_out = loss_fn.compute_actor_loss(batch)
            actor_opt.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            actor_opt.step()

            # Entropy Update
            alpha_loss = loss_fn.compute_entropy_loss(actor_out)
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            # Target Critic Update
            target_critic.soft_update()

            with torch.no_grad():
                min_q = critic.min_q(batch.states)
                exp_q = (actor_out.probs * min_q).sum(dim=-1).mean().item()

            critic_losses.append(critic_loss.item())
            actor_losses.append(actor_loss.item())
            if cql_loss is not None:
                cql_losses.append(cql_loss.item())
            entropies.append(actor_out.entropy.mean().item())
            q_expectations.append(exp_q)

        # Validation Pass
        val_losses = []
        with torch.no_grad():
            for vs, va, vr, vns, vd in val_loader:
                vbatch = Batch(
                    states=vs.to(device),
                    actions=va.to(device),
                    rewards=vr.to(device),
                    next_states=vns.to(device),
                    dones=vd.to(device),
                )
                vc_loss, _, _, _ = loss_fn.compute_critic_loss(vbatch)
                val_losses.append(vc_loss.item())

        mean_val_loss = float(np.mean(val_losses))
        mean_critic_loss = float(np.mean(critic_losses))
        mean_actor_loss = float(np.mean(actor_losses))
        mean_cql_loss = float(np.mean(cql_losses)) if cql_losses else 0.0
        mean_entropy = float(np.mean(entropies))
        current_alpha = float(entropy_tuner.alpha.item())

        offline_history["epoch"].append(epoch)
        offline_history["critic_loss"].append(mean_critic_loss)
        offline_history["val_loss"].append(mean_val_loss)
        offline_history["actor_loss"].append(mean_actor_loss)
        offline_history["cql_loss"].append(mean_cql_loss)
        offline_history["expected_q"].append(float(np.mean(q_expectations)))
        offline_history["entropy"].append(mean_entropy)
        offline_history["alpha"].append(current_alpha)

        # Save Best Offline Checkpoint
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            torch.save(actor.state_dict(), os.path.join(CHECKPOINT_DIR, BEST_ACTOR_FILENAME))
            torch.save(critic.state_dict(), os.path.join(CHECKPOINT_DIR, BEST_CRITIC_FILENAME))

        if epoch % EVAL_FREQ == 0 or epoch == EPOCHS:
            print(
                f"Epoch [{epoch:03d}/{EPOCHS:03d}] "
                f"CriticLoss: {mean_critic_loss:.4f} "
                f"| ValLoss: {mean_val_loss:.4f} (Best: {best_val_loss:.4f}) "
                f"| ActorLoss: {mean_actor_loss:.4f} "
                f"| CQL: {mean_cql_loss:.4f} "
                f"| H: {mean_entropy:.3f} "
                f"| Alpha: {current_alpha:.4f}"
            )

    # Save populated ReplayBuffer for Phase 2 Online Training
    buffer = ReplayBuffer(state_dim=STATE_DIM, capacity=100_000)
    s, a, r, ns, d = train_ds.tensors
    buffer.extend(s, a, r, ns, d, is_online=False)
    buffer_save_path = os.path.join(CHECKPOINT_DIR, REPLAY_BUFFER_FILENAME)
    buffer.save(buffer_save_path)
    print(f"Initial ReplayBuffer saved to: {buffer_save_path} ({len(buffer)} offline transitions)")

    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"Phase 1 Offline Training completed in {elapsed:.1f}s.")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {CHECKPOINT_DIR}/")
    print("=" * 70)

    # Save metrics history and export offline training curves
    from training_plots_utils import save_history, plot_offline_metrics, OFFLINE_HISTORY_FILE
    save_history(offline_history, OFFLINE_HISTORY_FILE)
    plot_offline_metrics(offline_history)


if __name__ == "__main__":
    train_offline()
