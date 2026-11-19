"""
Offline Training Pipeline for Discrete SAC + CQL (Phase 1).
Trains purely on offline batch transitions and saves initial checkpoints and ReplayBuffer.
"""

import os
import time
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from domain import (
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    GAMMA,
    NUM_ACTIONS,
    REPLAY_BUFFER_FILENAME,
    REWARD_SCALE_DIVISOR,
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
from training_plots_utils import OFFLINE_HISTORY_FILE, plot_offline_metrics, save_history

# Configuration & Hyperparameters (Phase 1)
DATASET_PATH = r"data/dataset_1500_deliveries_batch.csv"
EPOCHS = 45
CRITIC_WARMUP_EPOCHS = 10
BATCH_SIZE = 64
CLASS_WEIGHT_POWER = 0.40
LEARNING_RATE_ACTOR = 1.5e-4
LEARNING_RATE_CRITIC = 3e-4
LEARNING_RATE_ALPHA = 3e-4

CQL_ALPHA = 0.15
USE_LAGRANGE = False
INITIAL_ALPHA = 0.08
TARGET_ENTROPY_RATIO = 0.40
TAU_OFFLINE = 0.01

VAL_SPLIT = 0.1
EVAL_FREQ = 5
SEED = 42
FORCE_CPU = False


def _build_tensor_dataset(df: pd.DataFrame, target_orders: Set[str]) -> TensorDataset:
    """Converts grouped order trajectories into a PyTorch TensorDataset."""
    s_list, a_list, r_list, ns_list, d_list = [], [], [], [], []
    zero_state = np.zeros(STATE_DIM, dtype=np.float32)

    for _, group in df[df["order_id"].isin(target_orders)].groupby("order_id", sort=False):
        group = group.sort_values("step_day").reset_index(drop=True)
        n = len(group)
        states = [extract_state_vector(group.iloc[i]) for i in range(n)]
        for i in range(n):
            row = group.iloc[i]
            is_last = row["is_last_step"]
            done = is_last.strip().lower() in ("true", "1") if isinstance(is_last, str) else bool(is_last)
            terminal = done or i == n - 1
            s_list.append(states[i])
            a_list.append(int(row["action_idx"]))
            r_list.append(float(row.get("reward_scaled", row.get("reward", 0.0) / REWARD_SCALE_DIVISOR)))
            ns_list.append(zero_state if terminal else states[i + 1])
            d_list.append(1.0 if terminal else 0.0)

    return TensorDataset(
        torch.tensor(np.array(s_list), dtype=torch.float32),
        torch.tensor(np.array(a_list), dtype=torch.long),
        torch.tensor(np.array(r_list), dtype=torch.float32),
        torch.tensor(np.array(ns_list), dtype=torch.float32),
        torch.tensor(np.array(d_list), dtype=torch.float32),
    )


def load_offline_dataset(
    csv_path: str, val_split: float = VAL_SPLIT, seed: int = SEED
) -> Tuple[TensorDataset, TensorDataset, int, int]:
    """Loads offline transitions grouped by delivery order and splits into train/validation."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    unique_orders = list(df["order_id"].unique())
    np.random.default_rng(seed).shuffle(unique_orders)
    n_val = int(len(unique_orders) * val_split)
    val_orders, train_orders = set(unique_orders[:n_val]), set(unique_orders[n_val:])

    return (
        _build_tensor_dataset(df, train_orders),
        _build_tensor_dataset(df, val_orders),
        len(train_orders),
        len(val_orders),
    )


def _to_batch(tensors: Tuple[torch.Tensor, ...], device: torch.device) -> Batch:
    s, a, r, ns, d = tensors
    return Batch(s.to(device), a.to(device), r.to(device), ns.to(device), d.to(device))


def _update_networks(
    batch: Batch,
    loss_fn: DiscreteSACCQLLoss,
    actor: DiscreteActor,
    critic: TwinCritic,
    target_critic: TargetNetwork,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    alpha_opt: torch.optim.Optimizer,
    max_grad_norm: float = 1.0,
    update_actor: bool = True,
) -> Dict[str, float]:
    """Performs one Critic, Actor (if enabled), Alpha, and Polyak target update step."""
    critic_loss, cql_loss, _, _ = loss_fn.compute_critic_loss(batch)
    critic_opt.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
    critic_opt.step()

    if update_actor:
        actor_loss, actor_out = loss_fn.compute_actor_loss(batch)
        actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        actor_opt.step()

        alpha_loss = loss_fn.compute_entropy_loss(actor_out)
        alpha_opt.zero_grad()
        alpha_loss.backward()
        alpha_opt.step()
    else:
        with torch.no_grad():
            actor_loss, actor_out = loss_fn.compute_actor_loss(batch)

    target_critic.soft_update()

    with torch.no_grad():
        expected_q = (actor_out.probs * critic.min_q(batch.states)).sum(dim=-1).mean().item()

    return {
        "critic_loss": critic_loss.item(),
        "actor_loss": actor_loss.item(),
        "cql_loss": cql_loss.item() if cql_loss is not None else 0.0,
        "entropy": actor_out.entropy.mean().item(),
        "expected_q": expected_q,
    }


def train_offline() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() and not FORCE_CPU else "cpu")
    print("=" * 70)
    print("   DISCRETE SAC + CQL OFFLINE TRAINING (PHASE 1)")
    print(f"   Device: {device} | Dataset: {DATASET_PATH}")
    print(f"   Epochs: {EPOCHS} (Warmup: {CRITIC_WARMUP_EPOCHS}) | Batch Size: {BATCH_SIZE} | Actor LR: {LEARNING_RATE_ACTOR} | Critic LR: {LEARNING_RATE_CRITIC} | CQL Alpha: {CQL_ALPHA}")
    print("=" * 70)

    train_ds, val_ds, n_train_orders, n_val_orders = load_offline_dataset(DATASET_PATH)
    train_actions = train_ds.tensors[1].numpy()
    action_counts = np.bincount(train_actions, minlength=NUM_ACTIONS).astype(np.float64)
    class_weights = 1.0 / np.power(np.maximum(action_counts, 1.0), CLASS_WEIGHT_POWER)
    sample_weights = torch.tensor(class_weights[train_actions], dtype=torch.double)
    train_sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=train_sampler)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Dataset: {len(train_ds)} train transitions ({n_train_orders} orders), {len(val_ds)} val transitions ({n_val_orders} orders).")

    actor = DiscreteActor(STATE_DIM, NUM_ACTIONS).to(device)
    critic = TwinCritic(STATE_DIM, NUM_ACTIONS).to(device)
    target_critic = TargetNetwork(critic, tau=TAU_OFFLINE)
    entropy_tuner = EntropyTuner(NUM_ACTIONS, initial_alpha=INITIAL_ALPHA, target_entropy_ratio=TARGET_ENTROPY_RATIO).to(device)
    cql = CQLRegularizer(cql_alpha=CQL_ALPHA, use_lagrange=USE_LAGRANGE).to(device)
    loss_fn = DiscreteSACCQLLoss(actor, critic, target_critic, entropy_tuner, cql=cql, gamma=GAMMA)

    critic_opt = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE_CRITIC)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE_ACTOR)
    alpha_opt = torch.optim.Adam([entropy_tuner.log_alpha], lr=LEARNING_RATE_ALPHA)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    best_val_loss = float("inf")
    best_macro_recall = -1.0
    keys = ("epoch", "critic_loss", "val_loss", "actor_loss", "cql_loss", "expected_q", "entropy", "alpha")
    offline_history: Dict[str, List[float]] = {k: [] for k in keys}

    start_time = time.time()
    for epoch in range(1, EPOCHS + 1):
        actor.train()
        critic.train()
        update_actor = epoch > CRITIC_WARMUP_EPOCHS
        step_logs = [
            _update_networks(
                _to_batch(tensors, device),
                loss_fn,
                actor,
                critic,
                target_critic,
                actor_opt,
                critic_opt,
                alpha_opt,
                update_actor=update_actor,
            )
            for tensors in train_loader
        ]

        actor.eval()
        critic.eval()
        with torch.no_grad():
            mean_val_loss = float(np.mean([
                loss_fn.compute_critic_loss(_to_batch(tensors, device))[0].item()
                for tensors in val_loader
            ]))
            val_states, val_actions = val_ds.tensors[0].to(device), val_ds.tensors[1].to(device)
            val_preds = actor(val_states).probs.argmax(dim=-1)
            recalls = [
                float((val_preds[val_actions == a] == a).float().mean().item())
                for a in range(NUM_ACTIONS)
                if (val_actions == a).any()
            ]
            macro_recall = float(np.mean(recalls))

        epoch_record = {
            "epoch": epoch,
            "val_loss": mean_val_loss,
            "alpha": float(entropy_tuner.alpha.item()),
            **{k: float(np.mean([m[k] for m in step_logs])) for k in ("critic_loss", "actor_loss", "cql_loss", "expected_q", "entropy")},
        }
        for k in keys:
            offline_history[k].append(epoch_record[k])

        if update_actor and min(recalls) > 0.40 and (
            macro_recall > best_macro_recall
            or (np.isclose(macro_recall, best_macro_recall, atol=1e-3) and mean_val_loss < best_val_loss)
        ):
            best_macro_recall = macro_recall
            best_val_loss = mean_val_loss
            torch.save(actor.state_dict(), os.path.join(CHECKPOINT_DIR, BEST_ACTOR_FILENAME))
            torch.save(critic.state_dict(), os.path.join(CHECKPOINT_DIR, BEST_CRITIC_FILENAME))

        if epoch % EVAL_FREQ == 0 or epoch == EPOCHS:
            print(
                f"Epoch [{epoch:03d}/{EPOCHS:03d}] "
                f"CriticLoss: {epoch_record['critic_loss']:.4f} "
                f"| ValLoss: {mean_val_loss:.4f} | MacroRec: {macro_recall * 100:.1f}% (Best: {best_macro_recall * 100:.1f}%) "
                f"| ActorLoss: {epoch_record['actor_loss']:.4f} "
                f"| CQL: {epoch_record['cql_loss']:.4f} "
                f"| H: {epoch_record['entropy']:.3f} "
                f"| Alpha: {epoch_record['alpha']:.4f}"
            )

    buffer = ReplayBuffer(state_dim=STATE_DIM, capacity=100_000)
    buffer.extend(*train_ds.tensors, is_online=False)
    buffer_save_path = os.path.join(CHECKPOINT_DIR, REPLAY_BUFFER_FILENAME)
    buffer.save(buffer_save_path)
    print(f"Initial ReplayBuffer saved to: {buffer_save_path} ({len(buffer)} offline transitions)")

    print("=" * 70)
    print(f"Phase 1 Offline Training completed in {time.time() - start_time:.1f}s.")
    print(f"Best Validation Loss: {best_val_loss:.4f} | Checkpoints: {CHECKPOINT_DIR}/")
    print("=" * 70)

    save_history(offline_history, OFFLINE_HISTORY_FILE)
    plot_offline_metrics(offline_history)


if __name__ == "__main__":
    train_offline()
