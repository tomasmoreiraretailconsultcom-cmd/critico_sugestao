"""
Paired Baseline & RL Policy Evaluation inside DeliveryEnvironment.
Compares Fixed (Always WAIT), Heuristic (Rule-Based), Offline SAC+CQL, and
Online SAC+CQL across 500 paired out-of-sample episodes.
"""

import os
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from domain import (
    ACTION_NAMES,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    REPLAY_BUFFER_FILENAME,
    ROOT_DIR,
    compute_decay_rate,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent

NUM_EPISODES = 500
BASE_EVAL_SEED = 10_000
CSV_OUTPUT_PATH = os.path.join(ROOT_DIR, "data", "baseline_comparison.csv")
PLOT_OUTPUT_PATH = os.path.join(ROOT_DIR, "plots", "baseline_comparison.png")


def fixed_wait_policy(_state: Dict[str, Any]) -> int:
    """Fixed baseline that always selects action 0 (WAIT)."""
    return 0


def heuristic_rule_policy(state: Dict[str, Any]) -> int:
    """Deterministic domain-rule policy derived from _select_behavior_action."""
    dist_remaining = float(state["distance_remaining_km"])
    if dist_remaining <= 0.0:
        return 0

    temp = float(state["temperature"])
    humidity = float(state["humidity"])
    quality = float(state["actual_quality"])
    disruption = int(state["disruption_active"])
    timeoff_sla = float(state["timeoff_sla_days"])
    est_arrival_q = float(state["estimated_arrival_quality"])
    transport_v = float(state["transport_avg_velocity"])
    speed_ratio = transport_v / 50.0

    wait_daily_km = 410.0 * speed_ratio
    deviate_daily_km = 620.0 * speed_ratio
    days_wait = int(np.ceil(dist_remaining / wait_daily_km))
    days_deviate = int(np.ceil(dist_remaining / deviate_daily_km))

    decay = compute_decay_rate(temp, humidity)
    qual_deviate = max(0.0, quality - days_deviate * decay)

    # 1. Cargo is already spoiled or doomed even under express bypass (DESTROY)
    if quality < 25.0 or (temp > 18.0 and qual_deviate < 25.0) or (qual_deviate < 20.0 and dist_remaining > 250.0):
        return 2

    # 2. Thermal/decay/arrival quality emergency where DEVIATE saves days and preserves viable cargo
    if (temp > 7.5 or decay >= 6.0 or est_arrival_q < 25.0) and days_deviate < days_wait and qual_deviate >= 25.0:
        return 1

    # 3. Active roadblock or SLA deficit where DEVIATE recovers schedule
    if disruption == 1:
        return 1
    if timeoff_sla < 0.0 and days_deviate < days_wait:
        return 1

    return 0


def _classify_outcome(state_info: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    """Classifies episode terminal outcome consistently with online training."""
    if state_info.get("distance_remaining_km", 0.0) <= 0 and state_info.get("actual_quality", 0.0) >= 25.0:
        return "DELIVERED"
    if history and history[-1].get("action_name", "") == "DESTROY":
        return "CUT-LOSS"
    if state_info.get("actual_quality", 0.0) < 25.0:
        return "SPOILED"
    return "TIMEOUT"


def evaluate_policy(
    policy_name: str,
    policy_fn: Callable[[Dict[str, Any]], int],
    seeds: Sequence[int],
) -> Tuple[Dict[str, Any], List[float]]:
    """Evaluates a policy across paired seeds inside DeliveryEnvironment."""
    env = DeliveryEnvironment(max_transit_days=15, seed=BASE_EVAL_SEED)
    raw_rewards: List[float] = []
    scaled_rewards: List[float] = []
    final_qualities: List[float] = []
    step_counts: List[int] = []
    outcomes = {"DELIVERED": 0, "CUT-LOSS": 0, "SPOILED": 0, "TIMEOUT": 0}
    action_counts = {0: 0, 1: 0, 2: 0}

    for ep_seed in seeds:
        _, state = env.reset(seed=int(ep_seed))
        ep_raw_reward = 0.0
        ep_scaled_reward = 0.0
        ep_steps = 0

        while not env.is_done:
            action = int(policy_fn(state))
            action_counts[action] = action_counts.get(action, 0) + 1
            _, scaled_r, _, info = env.step(action)
            ep_raw_reward += float(info["raw_reward"])
            ep_scaled_reward += float(scaled_r)
            ep_steps += 1
            state = info["state_dict"]

        outcome = _classify_outcome(state, env.history)
        outcomes[outcome] += 1
        raw_rewards.append(ep_raw_reward)
        scaled_rewards.append(ep_scaled_reward)
        final_qualities.append(float(state["actual_quality"]))
        step_counts.append(ep_steps)

    n = len(seeds)
    total_actions = max(1, sum(action_counts.values()))
    summary = {
        "policy": policy_name,
        "episodes": n,
        "mean_raw_reward_eur": round(float(np.mean(raw_rewards)), 2),
        "std_raw_reward_eur": round(float(np.std(raw_rewards)), 2),
        "median_raw_reward_eur": round(float(np.median(raw_rewards)), 2),
        "mean_scaled_reward": round(float(np.mean(scaled_rewards)), 4),
        "std_scaled_reward": round(float(np.std(scaled_rewards)), 4),
        "delivered_pct": round(outcomes["DELIVERED"] / n * 100.0, 2),
        "cut_loss_pct": round(outcomes["CUT-LOSS"] / n * 100.0, 2),
        "spoiled_pct": round(outcomes["SPOILED"] / n * 100.0, 2),
        "timeout_pct": round(outcomes["TIMEOUT"] / n * 100.0, 2),
        "mean_final_quality_pct": round(float(np.mean(final_qualities)), 2),
        "mean_steps": round(float(np.mean(step_counts)), 2),
        "wait_pct": round(action_counts[0] / total_actions * 100.0, 2),
        "deviate_pct": round(action_counts[1] / total_actions * 100.0, 2),
        "destroy_pct": round(action_counts[2] / total_actions * 100.0, 2),
    }
    return summary, raw_rewards


def _print_comparison_table(df: pd.DataFrame, raw_rewards_by_policy: Dict[str, List[float]]) -> None:
    """Prints a formatted evaluation table and paired margin deltas to the console."""
    headers = [
        ("Policy", 22, "<"),
        ("Mean EUR", 10, ">"),
        ("Std EUR", 9, ">"),
        ("Scaled R", 9, ">"),
        ("DELIV%", 7, ">"),
        ("CUT%", 6, ">"),
        ("SPOIL%", 7, ">"),
        ("TIME%", 6, ">"),
        ("Qual%", 6, ">"),
        ("Steps", 6, ">"),
        ("WAIT%", 6, ">"),
        ("DEV%", 6, ">"),
        ("DEST%", 6, ">"),
    ]
    header_line = " | ".join(f"{title:{align}{width}}" for title, width, align in headers)
    sep = "-" * len(header_line)

    print("\n" + "=" * len(header_line))
    print(f"PAIRED POLICY EVALUATION ({NUM_EPISODES} Out-of-Sample Episodes, Seeds {BASE_EVAL_SEED}..{BASE_EVAL_SEED + NUM_EPISODES - 1})")
    print("=" * len(header_line))
    print(header_line)
    print(sep)

    for _, row in df.iterrows():
        cols = [
            f"{row['policy']:<22}",
            f"{row['mean_raw_reward_eur']:+10.2f}",
            f"{row['std_raw_reward_eur']:9.2f}",
            f"{row['mean_scaled_reward']:+9.4f}",
            f"{row['delivered_pct']:7.2f}",
            f"{row['cut_loss_pct']:6.2f}",
            f"{row['spoiled_pct']:7.2f}",
            f"{row['timeout_pct']:6.2f}",
            f"{row['mean_final_quality_pct']:6.2f}",
            f"{row['mean_steps']:6.2f}",
            f"{row['wait_pct']:6.2f}",
            f"{row['deviate_pct']:6.2f}",
            f"{row['destroy_pct']:6.2f}",
        ]
        print(" | ".join(cols))

    print("=" * len(header_line))

    fixed_arr = np.asarray(raw_rewards_by_policy["Fixed (Always WAIT)"], dtype=float)
    heur_arr = np.asarray(raw_rewards_by_policy["Heuristic (Rule-Based)"], dtype=float)
    print("Paired Margin Deltas (EUR / episode):")
    for rl_name in ("Offline SAC + CQL", "Online SAC + CQL"):
        rl_arr = np.asarray(raw_rewards_by_policy[rl_name], dtype=float)
        diff_fixed = rl_arr - fixed_arr
        diff_heur = rl_arr - heur_arr
        win_fixed = float(np.mean(diff_fixed > 0.0) * 100.0)
        win_heur = float(np.mean(diff_heur > 0.0) * 100.0)
        print(
            f"  - {rl_name:<18} vs Fixed WAIT: {np.mean(diff_fixed):+8.2f} EUR "
            f"(win/tie-excl: {win_fixed:5.1f}%) | vs Heuristic: {np.mean(diff_heur):+8.2f} EUR "
            f"(outperforms on {win_heur:5.1f}% of episodes)"
        )
    print("=" * len(header_line) + "\n")


def plot_baseline_comparison(
    df: pd.DataFrame,
    raw_rewards_by_policy: Dict[str, List[float]],
    save_path: str = PLOT_OUTPUT_PATH,
) -> str:
    """Exports a 2x2 comparison figure across margin, outcomes, actions, and quality."""
    policies = df["policy"].tolist()
    short_labels = [p.replace(" (", "\n(") for p in policies]
    x = np.arange(len(policies))
    colors = ["#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.patch.set_facecolor("#FAFAFA")

    # Panel 1: Mean Financial Margin (EUR) with +/- 1 SEM error bars
    ax1 = axes[0, 0]
    means = df["mean_raw_reward_eur"].to_numpy()
    sems = np.array([
        np.std(raw_rewards_by_policy[p], ddof=1) / np.sqrt(len(raw_rewards_by_policy[p]))
        for p in policies
    ])
    bars1 = ax1.bar(x, means, yerr=sems, capsize=5, color=colors, edgecolor="#222222", alpha=0.9)
    ax1.axhline(0.0, color="#666666", ls=":", lw=1.0)
    for bar, mean_val, sem_val in zip(bars1, means, sems):
        y_pos = mean_val + sem_val + 25.0 if mean_val >= 0 else mean_val - sem_val - 45.0
        ax1.text(bar.get_x() + bar.get_width() / 2.0, y_pos, f"{mean_val:+.1f} EUR", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9)
    ax1.set_title("Mean Financial Margin per Delivery (EUR, +/- 1 SEM)", fontsize=12, fontweight="bold", pad=8)
    ax1.set_ylabel("Mean Raw Reward (EUR)", fontsize=10)
    ax1.set_ylim(min(0.0, float(np.min(means - sems))) - 120.0, float(np.max(means + sems)) + 160.0)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 2: Outcome Rates (%)
    ax2 = axes[0, 1]
    outcome_cols = [
        ("delivered_pct", "DELIVERED", "#2ca02c"),
        ("cut_loss_pct", "CUT-LOSS", "#ff7f0e"),
        ("spoiled_pct", "SPOILED", "#d62728"),
        ("timeout_pct", "TIMEOUT", "#9467bd"),
    ]
    width = 0.2
    for idx, (col, label, color) in enumerate(outcome_cols):
        offset = (idx - 1.5) * width
        vals = df[col].to_numpy()
        bars = ax2.bar(x + offset, vals, width=width, label=label, color=color, edgecolor="#222222", alpha=0.9)
        for bar, val in zip(bars, vals):
            if val >= 1.0:
                ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9)
    ax2.set_title("Delivery Outcome Distribution (%)", fontsize=12, fontweight="bold", pad=8)
    ax2.set_ylabel("Percentage of Episodes (%)", fontsize=10)
    ax2.set_ylim(0, 110)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 3: Action Distribution (%)
    ax3 = axes[1, 0]
    wait_vals = df["wait_pct"].to_numpy()
    dev_vals = df["deviate_pct"].to_numpy()
    dest_vals = df["destroy_pct"].to_numpy()
    ax3.bar(x, wait_vals, label=ACTION_NAMES[0], color="#1f77b4", edgecolor="#222222", alpha=0.9)
    ax3.bar(x, dev_vals, bottom=wait_vals, label=ACTION_NAMES[1], color="#ff7f0e", edgecolor="#222222", alpha=0.9)
    ax3.bar(x, dest_vals, bottom=wait_vals + dev_vals, label=ACTION_NAMES[2], color="#d62728", edgecolor="#222222", alpha=0.9)
    for i in range(len(policies)):
        ax3.text(x[i], wait_vals[i] / 2.0, f"{wait_vals[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if dev_vals[i] >= 5.0:
            ax3.text(x[i], wait_vals[i] + dev_vals[i] / 2.0, f"{dev_vals[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if dest_vals[i] >= 5.0:
            ax3.text(x[i], wait_vals[i] + dev_vals[i] + dest_vals[i] / 2.0, f"{dest_vals[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(short_labels, fontsize=9)
    ax3.set_title("Policy Action Distribution (% of Steps)", fontsize=12, fontweight="bold", pad=8)
    ax3.set_ylabel("Action Share (%)", fontsize=10)
    ax3.set_ylim(0, 108)
    ax3.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax3.grid(True, axis="y", linestyle=":", alpha=0.6)

    # Panel 4: Episodic Margin Boxplot & Mean Final Quality Overlay
    ax4 = axes[1, 1]
    box_data = [raw_rewards_by_policy[p] for p in policies]
    bp = ax4.boxplot(box_data, positions=x, widths=0.45, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
    for median in bp["medians"]:
        median.set_color("#111111")
        median.set_linewidth(2.0)
    ax4.axhline(0.0, color="#666666", ls=":", lw=1.0)
    ax4.set_xticks(x)
    ax4.set_xticklabels(short_labels, fontsize=9)
    ax4.set_title("Episodic Margin Spread (Boxplot) & Mean Final Quality", fontsize=12, fontweight="bold", pad=8)
    ax4.set_ylabel("Episode Margin (EUR)", fontsize=10)
    ax4.grid(True, axis="y", linestyle=":", alpha=0.6)

    ax4_twin = ax4.twinx()
    qual_vals = df["mean_final_quality_pct"].to_numpy()
    ax4_twin.plot(x, qual_vals, color="#0f7380", marker="D", lw=2.2, ms=7, label="Mean Final Quality (%)")
    for xi, qv in zip(x, qual_vals):
        ax4_twin.annotate(f"{qv:.1f}%", xy=(xi, qv), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#0f7380")
    ax4_twin.set_ylabel("Mean Final Quality (%)", color="#0f7380", fontsize=10)
    ax4_twin.tick_params(axis="y", labelcolor="#0f7380")
    ax4_twin.set_ylim(0, 105)
    ax4_twin.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    fig.suptitle(
        f"Cold-Chain Policy Benchmark ({NUM_EPISODES} Paired Out-of-Sample Episodes)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"[EvaluateBaselines] Comparison chart exported: {save_path}")
    return save_path


def main() -> None:
    start_time = time.time()
    seeds = [BASE_EVAL_SEED + i for i in range(NUM_EPISODES)]

    offline_agent = OnlineRLAgent(
        checkpoint_dir=CHECKPOINT_DIR,
        actor_filename=BEST_ACTOR_FILENAME,
        critic_filename=BEST_CRITIC_FILENAME,
        buffer_filename=REPLAY_BUFFER_FILENAME,
    )
    online_agent = OnlineRLAgent(
        checkpoint_dir=CHECKPOINT_DIR,
        actor_filename="online_best_actor.pt",
        critic_filename="online_best_critic.pt",
        buffer_filename="online_replay_buffer.pt",
    )

    policy_specs: List[Tuple[str, Callable[[Dict[str, Any]], int]]] = [
        ("Fixed (Always WAIT)", fixed_wait_policy),
        ("Heuristic (Rule-Based)", heuristic_rule_policy),
        ("Offline SAC + CQL", lambda s: offline_agent.act(s, evaluate=True)),
        ("Online SAC + CQL", lambda s: online_agent.act(s, evaluate=True)),
    ]

    summaries: List[Dict[str, Any]] = []
    raw_rewards_by_policy: Dict[str, List[float]] = {}

    for policy_name, policy_fn in policy_specs:
        summary, ep_raw_rewards = evaluate_policy(policy_name, policy_fn, seeds)
        summaries.append(summary)
        raw_rewards_by_policy[policy_name] = ep_raw_rewards

    df = pd.DataFrame(summaries)
    _print_comparison_table(df, raw_rewards_by_policy)

    os.makedirs(os.path.dirname(os.path.abspath(CSV_OUTPUT_PATH)), exist_ok=True)
    df.to_csv(CSV_OUTPUT_PATH, index=False)
    print(f"[EvaluateBaselines] Results CSV saved to: {CSV_OUTPUT_PATH}")

    plot_baseline_comparison(df, raw_rewards_by_policy, save_path=PLOT_OUTPUT_PATH)
    print(f"[EvaluateBaselines] Completed in {time.time() - start_time:.2f}s.")


if __name__ == "__main__":
    main()
