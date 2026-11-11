"""
training_plots_utils.py
Dedicated utility module for logging and visualizing Offline and Online RL training dynamics.
Plots Critic/Actor losses, CQL penalties, expected Q-value maximization,
episodic returns, fleet delivery success rates, and cargo preservation metrics.
"""

import json
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

# Ensure workspace root and site-packages are in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
site_pkg = os.path.join(ROOT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_pkg) and site_pkg not in sys.path:
    sys.path.insert(0, site_pkg)

import numpy as np

# Use Agg backend for headless / server / terminal rendering
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTS_DIR = os.path.join(ROOT_DIR, "plots")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "checkpoints")
OFFLINE_HISTORY_FILE = os.path.join(CHECKPOINTS_DIR, "offline_history.json")
ONLINE_HISTORY_FILE = os.path.join(CHECKPOINTS_DIR, "online_history.json")
ARTIFACTS_DIR = os.path.join(
    os.path.expanduser("~"),
    ".gemini",
    "antigravity",
    "brain",
    "36e21626-2789-4f12-8cac-a14fc52fc177",
)

# Ensure required directories exist
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)


def _sync_to_artifacts(filepath: str):
    """Optionally syncs generated plots to Antigravity brain artifact folder."""
    if os.path.exists(ARTIFACTS_DIR) and os.path.exists(filepath):
        try:
            shutil.copy(filepath, os.path.join(ARTIFACTS_DIR, os.path.basename(filepath)))
        except Exception:
            pass


# ==============================================================================
# 1. HISTORY SERIALIZATION & DESERIALIZATION UTILITIES
# ==============================================================================
class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy scalars and arrays."""
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_history(history: Dict[str, Any], filepath: str) -> str:
    """Saves a metric history dictionary to JSON."""
    resolved_path = filepath if os.path.isabs(filepath) else os.path.join(ROOT_DIR, filepath)
    os.makedirs(os.path.dirname(resolved_path), exist_ok=True)
    with open(resolved_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, cls=NumpyEncoder)
    print(f"[PlotUtils] History saved successfully to: {resolved_path}")
    return resolved_path


def load_history(filepath: str) -> Optional[Dict[str, Any]]:
    """Loads a metric history dictionary from JSON."""
    resolved_path = filepath if os.path.isabs(filepath) else os.path.join(ROOT_DIR, filepath)
    if not os.path.exists(resolved_path):
        return None
    with open(resolved_path, "r", encoding="utf-8") as f:
        return json.load(f)


def moving_average(values: List[float], window: int = 15) -> np.ndarray:
    """Computes symmetric or edge-padded rolling average for smooth trend visualization."""
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window) / window
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[:len(arr)]


# ==============================================================================
# 2. OFFLINE TRAINING PLOTS (PHASE 1: BATCH SAC + CQL)
# ==============================================================================
def plot_offline_metrics(
    history: Optional[Dict[str, Any]] = None,
    save_path: str = os.path.join(PLOTS_DIR, "offline_training_curves.png"),
) -> str:
    """
    Plots Offline RL dynamics:
      - Subplot 1: Critic Loss (Train vs Validation MSE + CQL penalty)
      - Subplot 2: Expected Policy Q-Value Maximization (Value Function)
      - Subplot 3: Actor Loss & Conservative CQL Loss
      - Subplot 4: Policy Entropy and Temperature (Alpha)
    """
    if history is None:
        history = load_history(OFFLINE_HISTORY_FILE)
    if not history:
        raise ValueError(f"No offline history provided and none found at {OFFLINE_HISTORY_FILE}")

    epochs = history.get("epoch", list(range(1, len(history.get("critic_loss", [])) + 1)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#FAFAFA")

    # --- Panel 1: Critic Losses (Train vs Val) ---
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    if "critic_loss" in history:
        ax1.plot(epochs, history["critic_loss"], label="Train Critic Loss", color="#1f77b4", lw=2, marker="o", ms=4)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], label="Validation Critic Loss", color="#ff7f0e", lw=2, ls="--", marker="s", ms=4)
    ax1.set_title("Offline Critic Loss (Bellman + CQL Regularization)", fontsize=12, fontweight="bold", pad=8)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Critic Loss (MSE + CQL)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", framealpha=0.9)

    # --- Panel 2: Expected Policy Q-Value Maximization ---
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    if "expected_q" in history:
        q_vals = history["expected_q"]
        ax2.plot(epochs, q_vals, label=r"Policy Expected $\mathbb{E}_{s \sim D, a \sim \pi}[\min(Q_1, Q_2)]$", color="#2ca02c", lw=2.5, marker="^", ms=5)
        # Highlight initial vs final Q-value
        if len(q_vals) > 1:
            ax2.annotate(
                f"Initial: {q_vals[0]:+.2f}",
                xy=(epochs[0], q_vals[0]),
                xytext=(epochs[0] + 0.5, q_vals[0] + 0.5),
                arrowprops=dict(facecolor="#555555", arrowstyle="->", lw=1),
                fontsize=9,
            )
            ax2.annotate(
                f"Peak: {max(q_vals):+.2f}",
                xy=(epochs[np.argmax(q_vals)], max(q_vals)),
                xytext=(epochs[np.argmax(q_vals)] - 2.5, max(q_vals) + 0.3),
                arrowprops=dict(facecolor="#2ca02c", arrowstyle="->", lw=1.5),
                fontsize=9,
                fontweight="bold",
                color="#1b631b",
            )
    elif "actor_loss" in history:
        # If expected_q not logged directly, -actor_loss serves as policy objective proxy
        q_proxy = [-l for l in history["actor_loss"]]
        ax2.plot(epochs, q_proxy, label="Policy Objective Proxy (-Actor Loss)", color="#2ca02c", lw=2.5)

    ax2.set_title("Offline Value Maximization (Estimated Policy Return)", fontsize=12, fontweight="bold", pad=8)
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Expected Value Proxy (Q-units)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", framealpha=0.9)

    # --- Panel 3: Actor Loss & CQL Regularization ---
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    if "actor_loss" in history:
        ax3.plot(epochs, history["actor_loss"], label="Actor Loss", color="#d62728", lw=2, marker="v", ms=4)
    if "cql_loss" in history:
        ax3.plot(epochs, history["cql_loss"], label="CQL Penalty Loss", color="#9467bd", lw=2, ls="-.", marker="d", ms=4)
    ax3.set_title("Actor Loss & Conservative Regularization", fontsize=12, fontweight="bold", pad=8)
    ax3.set_xlabel("Epoch", fontsize=10)
    ax3.set_ylabel("Loss Magnitude", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper right", framealpha=0.9)

    # --- Panel 4: Policy Entropy and Alpha ---
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    color_h = "#8c564b"
    color_a = "#e377c2"
    if "entropy" in history:
        ax4.plot(epochs, history["entropy"], label="Policy Entropy H(pi)", color=color_h, lw=2, marker="x", ms=5)
        ax4.set_ylabel("Entropy H(pi)", color=color_h, fontsize=10)
        ax4.tick_params(axis="y", labelcolor=color_h)

    if "alpha" in history:
        ax4_twin = ax4.twinx()
        ax4_twin.plot(epochs, history["alpha"], label=r"Temperature $\alpha$", color=color_a, lw=2, ls="--")
        ax4_twin.set_ylabel(r"Temperature $\alpha$", color=color_a, fontsize=10)
        ax4_twin.tick_params(axis="y", labelcolor=color_a)

    ax4.set_title("Entropy Tuning & Action Diversity (Phase 1)", fontsize=12, fontweight="bold", pad=8)
    ax4.set_xlabel("Epoch", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle("Offline SAC + CQL Training Dynamics (Phase 1 Batch Pretraining)", fontsize=15, fontweight="bold", y=0.97)
    fig.subplots_adjust(top=0.91, bottom=0.07, left=0.07, right=0.93, hspace=0.28, wspace=0.28)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    _sync_to_artifacts(save_path)
    print(f"[PlotUtils] Offline training curves exported: {save_path}")
    return save_path


# ==============================================================================
# 3. ONLINE TRAINING PLOTS (PHASE 2: DIGITAL TWIN INTERACTION)
# ==============================================================================
def plot_online_metrics(
    history: Optional[Dict[str, Any]] = None,
    save_path: str = os.path.join(PLOTS_DIR, "online_training_curves.png"),
) -> str:
    """
    Plots Online RL dynamics:
      - Subplot 1: Episodic Cumulative Reward Maximization + Moving Average
      - Subplot 2: Online Critic & Actor Loss Progression
      - Subplot 3: Fleet Delivery Outcome Breakdown (% Delivered vs Spoiled vs Cut-Loss)
      - Subplot 4: Final Cargo Arrival Quality & SLA Conservation
    """
    if history is None:
        history = load_history(ONLINE_HISTORY_FILE)
    if not history:
        raise ValueError(f"No online history provided and none found at {ONLINE_HISTORY_FILE}")

    episodes = history.get("episode", list(range(1, len(history.get("reward", [])) + 1)))
    n_episodes = len(episodes)
    win = max(10, min(80, n_episodes // 80))
    win_outcomes = max(50, min(350, n_episodes // 25))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#FAFAFA")

    # --- Panel 1: Reward Maximization Curve ---
    ax1 = axes[0, 0]
    ax1.set_facecolor("#FFFFFF")
    rewards = history.get("reward", [])
    if rewards:
        ax1.plot(episodes, rewards, color="#1f77b4", alpha=0.25, lw=1.0, label="Episodic Reward")
        smooth_r = moving_average(rewards, window=win)
        ax1.plot(episodes, smooth_r, color="#1f77b4", lw=2.5, label=f"Moving Avg (w={win})")
        ax1.axhline(0, color="#888888", ls=":", lw=1.0, alpha=0.7)

        # Baseline vs final comparison
        first_mean = np.mean(rewards[:max(3, n_episodes // 10)])
        last_mean = np.mean(rewards[-max(3, n_episodes // 10):])
        ax1.set_title(
            f"Online Reward Maximization (Start: {first_mean:+.1f} -> Final: {last_mean:+.1f})",
            fontsize=12,
            fontweight="bold",
            pad=8,
        )
    ax1.set_xlabel("Simulation Episode", fontsize=10)
    ax1.set_ylabel("Cumulative Episode Reward", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", framealpha=0.9)

    # --- Panel 2: Online Critic & Actor Loss Progression ---
    ax2 = axes[0, 1]
    ax2.set_facecolor("#FFFFFF")
    c_losses = history.get("critic_loss", [])
    a_losses = history.get("actor_loss", [])
    if c_losses:
        ax2.plot(episodes, c_losses, color="#ff7f0e", alpha=0.2, lw=0.8)
        ax2.plot(episodes, moving_average(c_losses, window=win), color="#ff7f0e", lw=2.2, label="Critic Loss (Smoothed)")
    if a_losses:
        ax2.plot(episodes, a_losses, color="#d62728", alpha=0.2, lw=0.8)
        ax2.plot(episodes, moving_average(a_losses, window=win), color="#d62728", lw=2.2, label="Actor Loss (Smoothed)")

    ax2.set_title("Online Policy & Value Losses (Continuous Adaptation)", fontsize=12, fontweight="bold", pad=8)
    ax2.set_xlabel("Simulation Episode", fontsize=10)
    ax2.set_ylabel("Loss", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9)

    # --- Panel 3: Rolling Delivery Outcome Distribution (Smoothed) ---
    ax3 = axes[1, 0]
    ax3.set_facecolor("#FFFFFF")
    outcomes = history.get("outcome", [])
    if outcomes:
        is_deliv = [1.0 if o == "DELIVERED" else 0.0 for o in outcomes]
        is_cut = [1.0 if o == "CUT-LOSS" else 0.0 for o in outcomes]
        is_spoil = [1.0 if o == "SPOILED" else 0.0 for o in outcomes]

        win_fast = max(10, min(30, n_episodes // 300))
        fast_deliv = moving_average(is_deliv, window=win_fast) * 100.0
        fast_cut = moving_average(is_cut, window=win_fast) * 100.0
        fast_spoil = moving_average(is_spoil, window=win_fast) * 100.0

        roll_deliv = moving_average(is_deliv, window=win_outcomes) * 100.0
        roll_cut = moving_average(is_cut, window=win_outcomes) * 100.0
        roll_spoil = moving_average(is_spoil, window=win_outcomes) * 100.0

        # High-frequency variation with low opacity (like reward / loss plots)
        ax3.plot(episodes, fast_deliv, color="#2ca02c", alpha=0.22, lw=0.9)
        ax3.plot(episodes, fast_cut, color="#ff7f0e", alpha=0.22, lw=0.9)
        ax3.plot(episodes, fast_spoil, color="#d62728", alpha=0.22, lw=0.9)

        # Macro trend smoothed with no opacity
        ax3.plot(episodes, roll_deliv, label=f"Delivered (%) [w={win_outcomes}]", color="#2ca02c", lw=2.5, alpha=1.0)
        ax3.plot(episodes, roll_cut, label=f"Responsible Cut-Loss (%) [w={win_outcomes}]", color="#ff7f0e", lw=2.0, ls="--", alpha=1.0)
        ax3.plot(episodes, roll_spoil, label=f"Spoiled / Rejected (%) [w={win_outcomes}]", color="#d62728", lw=2.0, ls="-.", alpha=1.0)
        ax3.set_ylim(-2, 105)

    ax3.set_title(f"Rolling Fleet Delivery Outcomes (Smoothed w={win_outcomes})", fontsize=12, fontweight="bold", pad=8)
    ax3.set_xlabel("Simulation Episode", fontsize=10)
    ax3.set_ylabel("Percentage (%)", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="center right", framealpha=0.9)

    # --- Panel 4: Cargo Arrival Quality Trend ---
    ax4 = axes[1, 1]
    ax4.set_facecolor("#FFFFFF")
    qualities = history.get("final_quality", [])
    if qualities:
        ax4.scatter(episodes, qualities, color="#17becf", alpha=0.4, s=16, label="Episode Final Quality")
        smooth_q = moving_average(qualities, window=win)
        ax4.plot(episodes, smooth_q, color="#0f7380", lw=2.5, label=f"Trend (w={win})")
        ax4.axhline(75.0, color="#2ca02c", ls=":", lw=1.2, label="Premium Threshold (75%)")
        ax4.axhline(25.0, color="#d62728", ls=":", lw=1.2, label="Rejection Floor (25%)")
        ax4.set_ylim(-5, 105)

    ax4.set_title("Cargo Preservation Quality at Destination", fontsize=12, fontweight="bold", pad=8)
    ax4.set_xlabel("Simulation Episode", fontsize=10)
    ax4.set_ylabel("Final Biological Quality (%)", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="lower left", framealpha=0.9)

    fig.suptitle("Online SAC + CQL Fine-Tuning Dynamics (Phase 2 Digital Twin)", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    _sync_to_artifacts(save_path)
    print(f"[PlotUtils] Online training curves exported: {save_path}")
    return save_path
