"""
training_plots_utils.py
Utility module for logging and visualizing Offline and Online RL training dynamics.
"""

import json
import os
from typing import Any, Dict, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(ROOT_DIR, "plots")
CHECKPOINTS_DIR = os.path.join(ROOT_DIR, "checkpoints")
OFFLINE_HISTORY_FILE = os.path.join(CHECKPOINTS_DIR, "offline_history.json")
ONLINE_HISTORY_FILE = os.path.join(CHECKPOINTS_DIR, "online_history.json")


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for NumPy scalars and arrays."""

    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def _resolve_path(filepath: str) -> str:
    return filepath if os.path.isabs(filepath) else os.path.join(ROOT_DIR, filepath)


def save_history(history: Dict[str, Any], filepath: str) -> str:
    """Saves a metric history dictionary to JSON."""
    resolved = _resolve_path(filepath)
    os.makedirs(os.path.dirname(resolved), exist_ok=True)
    with open(resolved, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, cls=NumpyEncoder)
    print(f"[PlotUtils] History saved successfully to: {resolved}")
    return resolved


def load_history(filepath: str) -> Optional[Dict[str, Any]]:
    """Loads a metric history dictionary from JSON, or None if missing."""
    resolved = _resolve_path(filepath)
    if not os.path.exists(resolved):
        return None
    with open(resolved, "r", encoding="utf-8") as f:
        return json.load(f)


def moving_average(values: Sequence[float], window: int = 15) -> np.ndarray:
    """Computes edge-padded rolling average for smooth trend visualization."""
    arr = np.asarray(values, dtype=float)
    if len(arr) < window:
        return arr
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    padded = np.pad(arr, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")[:len(arr)]


def _style_axis(
    ax: plt.Axes,
    title: str,
    ylabel: str,
    xlabel: str = "Epoch",
    legend_loc: Optional[str] = "upper right",
) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    if legend_loc:
        ax.legend(loc=legend_loc, framealpha=0.9)


def _load_or_raise(history: Optional[Dict[str, Any]], default_file: str, label: str) -> Dict[str, Any]:
    if history is None:
        history = load_history(default_file)
    if not history:
        raise ValueError(f"No {label} history provided and none found at {default_file}")
    return history


def plot_offline_metrics(
    history: Optional[Dict[str, Any]] = None,
    save_path: str = os.path.join(PLOTS_DIR, "offline_training_curves.png"),
) -> str:
    """Plots Phase 1 Offline SAC + CQL training curves to a 2x2 PNG figure."""
    history = _load_or_raise(history, OFFLINE_HISTORY_FILE, "offline")
    epochs = history.get("epoch", list(range(1, len(history.get("critic_loss", [])) + 1)))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#FAFAFA")

    # Panel 1: Critic Losses
    ax1 = axes[0, 0]
    if "critic_loss" in history:
        ax1.plot(epochs, history["critic_loss"], label="Train Critic Loss", color="#1f77b4", lw=2, marker="o", ms=4)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], label="Validation Critic Loss", color="#ff7f0e", lw=2, ls="--", marker="s", ms=4)
    _style_axis(ax1, "Offline Critic Loss (Bellman + CQL Regularization)", "Critic Loss (MSE + CQL)")

    # Panel 2: Expected Policy Q-Value Maximization
    ax2 = axes[0, 1]
    if "expected_q" in history:
        q_vals = history["expected_q"]
        ax2.plot(
            epochs, q_vals,
            label=r"Policy Expected $\mathbb{E}_{s \sim D, a \sim \pi}[\min(Q_1, Q_2)]$",
            color="#2ca02c", lw=2.5, marker="^", ms=5,
        )
        if len(q_vals) > 1:
            peak_idx = int(np.argmax(q_vals))
            ax2.annotate(
                f"Initial: {q_vals[0]:+.2f}",
                xy=(epochs[0], q_vals[0]),
                xytext=(epochs[0] + 0.5, q_vals[0] + 0.5),
                arrowprops=dict(facecolor="#555555", arrowstyle="->", lw=1),
                fontsize=9,
            )
            ax2.annotate(
                f"Peak: {max(q_vals):+.2f}",
                xy=(epochs[peak_idx], max(q_vals)),
                xytext=(epochs[peak_idx] - 2.5, max(q_vals) + 0.3),
                arrowprops=dict(facecolor="#2ca02c", arrowstyle="->", lw=1.5),
                fontsize=9, fontweight="bold", color="#1b631b",
            )
    elif "actor_loss" in history:
        q_proxy = [-loss for loss in history["actor_loss"]]
        ax2.plot(epochs, q_proxy, label="Policy Objective Proxy (-Actor Loss)", color="#2ca02c", lw=2.5)
    _style_axis(
        ax2,
        "Offline Value Maximization (Estimated Policy Return)",
        "Expected Value Proxy (Q-units)",
        legend_loc="lower right",
    )

    # Panel 3: Actor Loss & CQL Regularization
    ax3 = axes[1, 0]
    if "actor_loss" in history:
        ax3.plot(epochs, history["actor_loss"], label="Actor Loss", color="#d62728", lw=2, marker="v", ms=4)
    if "cql_loss" in history:
        ax3.plot(epochs, history["cql_loss"], label="CQL Penalty Loss", color="#9467bd", lw=2, ls="-.", marker="d", ms=4)
    _style_axis(ax3, "Actor Loss & Conservative Regularization", "Loss Magnitude")

    # Panel 4: Policy Entropy & Alpha
    ax4 = axes[1, 1]
    if "entropy" in history:
        ax4.plot(epochs, history["entropy"], label="Policy Entropy H(pi)", color="#8c564b", lw=2, marker="x", ms=5)
        ax4.tick_params(axis="y", labelcolor="#8c564b")
    if "alpha" in history:
        ax4_twin = ax4.twinx()
        ax4_twin.plot(epochs, history["alpha"], label=r"Temperature $\alpha$", color="#e377c2", lw=2, ls="--")
        ax4_twin.set_ylabel(r"Temperature $\alpha$", color="#e377c2", fontsize=10)
        ax4_twin.tick_params(axis="y", labelcolor="#e377c2")
    _style_axis(ax4, "Entropy Tuning & Action Diversity (Phase 1)", "Entropy H(pi)", legend_loc=None)
    ax4.yaxis.label.set_color("#8c564b")

    fig.suptitle("Offline SAC + CQL Training Dynamics (Phase 1 Batch Pretraining)", fontsize=15, fontweight="bold", y=0.97)
    fig.subplots_adjust(top=0.91, bottom=0.07, left=0.07, right=0.93, hspace=0.28, wspace=0.28)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[PlotUtils] Offline training curves exported: {save_path}")
    return save_path


def plot_online_metrics(
    history: Optional[Dict[str, Any]] = None,
    save_path: str = os.path.join(PLOTS_DIR, "online_training_curves.png"),
) -> str:
    """Plots Phase 2 Online SAC + CQL training dynamics to a 2x2 PNG figure."""
    history = _load_or_raise(history, ONLINE_HISTORY_FILE, "online")
    episodes = history.get("episode", list(range(1, len(history.get("reward", [])) + 1)))
    n_episodes = len(episodes)
    win = max(10, min(80, n_episodes // 80))
    win_outcomes = max(50, min(350, n_episodes // 25))
    win_fast = max(10, min(30, n_episodes // 300))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("#FAFAFA")

    # Panel 1: Reward Maximization
    ax1 = axes[0, 0]
    rewards = history.get("reward", [])
    reward_title = "Online Reward Maximization"
    if rewards:
        ax1.plot(episodes, rewards, color="#1f77b4", alpha=0.25, lw=1.0, label="Episodic Reward")
        ax1.plot(episodes, moving_average(rewards, window=win), color="#1f77b4", lw=2.5, label=f"Moving Avg (w={win})")
        ax1.axhline(0, color="#888888", ls=":", lw=1.0, alpha=0.7)
        span = max(3, n_episodes // 10)
        reward_title = (
            f"Online Reward Maximization (Start: {np.mean(rewards[:span]):+.1f} -> Final: {np.mean(rewards[-span:]):+.1f})"
        )
    _style_axis(ax1, reward_title, "Cumulative Episode Reward", xlabel="Simulation Episode", legend_loc="upper left")

    # Panel 2: Critic & Actor Losses
    ax2 = axes[0, 1]
    c_losses = history.get("critic_loss", [])
    a_losses = history.get("actor_loss", [])
    if c_losses:
        ax2.plot(episodes, c_losses, color="#ff7f0e", alpha=0.2, lw=0.8)
        ax2.plot(episodes, moving_average(c_losses, window=win), color="#ff7f0e", lw=2.2, label="Critic Loss (Smoothed)")
    if a_losses:
        ax2.plot(episodes, a_losses, color="#d62728", alpha=0.2, lw=0.8)
        ax2.plot(episodes, moving_average(a_losses, window=win), color="#d62728", lw=2.2, label="Actor Loss (Smoothed)")
    _style_axis(ax2, "Online Policy & Value Losses (Continuous Adaptation)", "Loss", xlabel="Simulation Episode")

    # Panel 3: Rolling Delivery Outcome Distribution
    ax3 = axes[1, 0]
    outcomes = history.get("outcome", [])
    if outcomes:
        outcome_specs = [
            ("DELIVERED", f"Delivered to Primary (%) [w={win_outcomes}]", "#2ca02c", "-", 2.5),
            ("DEVIATED", f"Diverted to Secondary (%) [w={win_outcomes}]", "#1f77b4", ":", 2.0),
            ("CUT-LOSS", f"Responsible Cut-Loss (%) [w={win_outcomes}]", "#ff7f0e", "--", 2.0),
            ("SPOILED", f"Spoiled / Rejected (%) [w={win_outcomes}]", "#d62728", "-.", 2.0),
        ]
        for target, label, color, ls, lw in outcome_specs:
            indicator = [100.0 if o == target else 0.0 for o in outcomes]
            ax3.plot(episodes, moving_average(indicator, window=win_fast), color=color, alpha=0.22, lw=0.9)
            ax3.plot(episodes, moving_average(indicator, window=win_outcomes), label=label, color=color, lw=lw, ls=ls)
        ax3.set_ylim(-2, 105)
    _style_axis(
        ax3,
        f"Rolling Fleet Delivery Outcomes (Smoothed w={win_outcomes})",
        "Percentage (%)",
        xlabel="Simulation Episode",
        legend_loc="center right",
    )

    # Panel 4: Cargo Arrival Quality Trend
    ax4 = axes[1, 1]
    qualities = history.get("final_quality", [])
    if qualities:
        ax4.scatter(episodes, qualities, color="#17becf", alpha=0.4, s=16, label="Episode Final Quality")
        ax4.plot(episodes, moving_average(qualities, window=win), color="#0f7380", lw=2.5, label=f"Trend (w={win})")
        ax4.axhline(70.0, color="#2ca02c", ls=":", lw=1.2, label="Primary Buyer Threshold (70%)")
        ax4.axhline(20.0, color="#d62728", ls=":", lw=1.2, label="Secondary Buyer Floor (20%)")
        ax4.set_ylim(-5, 105)
    _style_axis(
        ax4,
        "Cargo Preservation Quality at Destination",
        "Final Biological Quality (%)",
        xlabel="Simulation Episode",
        legend_loc="lower left",
    )

    fig.suptitle("Online SAC + CQL Fine-Tuning Dynamics (Phase 2 Digital Twin)", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[PlotUtils] Online training curves exported: {save_path}")
    return save_path
