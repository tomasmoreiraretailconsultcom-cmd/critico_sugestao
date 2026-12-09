"""
Generates data/dataset_deliveries_batch.csv by rolling out a noisy expert
behavioral policy across stratified order profiles and domain-randomized
client business constraints inside DeliveryEnvironment.
"""

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from domain import (
    ACTION_NAMES,
    NOMINAL_HUMIDITY_MAX,
    NOMINAL_HUMIDITY_MIN,
    NOMINAL_TEMP_MAX,
    NOMINAL_TEMP_MIN,
    ClientBusinessRules,
    compute_freight_value,
    sample_random_client_rules,
    select_heuristic_action,
)
from train_online.environment import DeliveryEnvironment

VELOCITY_POOL = [30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]


def _sample_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return round(float(rng.uniform(low, high)), 1)


def _sample_order_profile(
    order_idx: int,
    n_orders: int,
    rng: np.random.Generator,
    boxes: int,
    freight_val: float,
    rules: ClientBusinessRules,
) -> Dict[str, Any]:
    """Samples initial delivery parameters across nominal, borderline, and corner-case strata."""
    temp = _sample_uniform(rng, NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)
    humidity = _sample_uniform(rng, NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)
    days_in_transit = 0
    frac = order_idx / max(1, n_orders)

    if frac <= 0.50:
        dist_total = _sample_uniform(rng, 850.0, 2200.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice([40.0, 50.0, 65.0, 75.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(int(np.ceil(dist_total / daily_cap)) + rng.integers(1, 4), 3, 12))
        quality = _sample_uniform(rng, 94.0, 99.5)
    elif frac <= 0.62:
        dist_total = _sample_uniform(rng, 450.0, 1800.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice(VELOCITY_POOL))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(1, 3), 3, 10))
        sub_type = rng.choice(["deep_freeze", "scorching_heat", "bone_dry", "mold_saturation"])
        if sub_type == "deep_freeze":
            temp = _sample_uniform(rng, -5.0, 1.0)
            humidity = _sample_uniform(rng, 40.0, 60.0)
            quality = _sample_uniform(rng, 80.0, 95.0)
        elif sub_type == "scorching_heat":
            temp = _sample_uniform(rng, 25.0, 40.0)
            humidity = _sample_uniform(rng, 85.0, 98.0)
            quality = _sample_uniform(rng, 55.0, 95.0)
        elif sub_type == "bone_dry":
            temp = _sample_uniform(rng, 8.0, 16.0)
            humidity = _sample_uniform(rng, 15.0, 35.0)
            quality = _sample_uniform(rng, 70.0, 90.0)
        else:
            temp = _sample_uniform(rng, 12.0, 22.0)
            humidity = _sample_uniform(rng, 95.0, 100.0)
            quality = _sample_uniform(rng, 60.0, 85.0)
    elif frac <= 0.72:
        dist_total = _sample_uniform(rng, 500.0, 1600.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice([40.0, 50.0, 65.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(1, 3), 3, 10))
        days_in_transit = int(rng.integers(1, 5))
        temp = _sample_uniform(rng, 22.0, 38.0)
        humidity = _sample_uniform(rng, 70.0, 95.0)
        quality = round(float(rng.choice([0.0, rng.uniform(0.0, max(22.0, rules.secondary_min_quality + 8.0))])), 1)
    elif frac <= 0.82:
        # Borderline quality around primary and secondary buyer thresholds
        dist_total = _sample_uniform(rng, 300.0, 1800.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice(VELOCITY_POOL))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(0, 3), 2, 12))
        anchor = float(rng.choice([rules.primary_min_quality, rules.secondary_min_quality]))
        quality = round(float(np.clip(anchor + rng.uniform(-12.0, 12.0), 0.0, 99.0)), 1)
        if rng.random() < 0.40:
            temp = _sample_uniform(rng, 3.8, 14.0)
    elif frac <= 0.89:
        dist_total = _sample_uniform(rng, 800.0, 1600.0)
        dist_remaining = round(float(rng.choice([0.0, rng.uniform(5.0, 80.0)])), 1)
        transport_v = float(rng.choice(VELOCITY_POOL))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(rng.integers(4, 9))
        days_in_transit = int(np.clip(round(dist_total / daily_cap), 2, deadline_sla + 1))
        quality = _sample_uniform(rng, 75.0, 98.0) if rng.random() < 0.60 else _sample_uniform(rng, 10.0, 68.0)
    elif frac <= 0.95:
        dist_total = _sample_uniform(rng, 900.0, 2200.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice(VELOCITY_POOL))
        deadline_sla = int(rng.integers(1, 3)) if rng.random() < 0.60 else int(rng.integers(13, 16))
        quality = _sample_uniform(rng, 92.0, 99.0)
    else:
        dist_total = _sample_uniform(rng, 1200.0, 2400.0)
        transport_v = float(rng.choice([30.0, 85.0, 90.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        days_in_transit = int(rng.integers(4, 12))
        dist_remaining = round(float(max(100.0, dist_total - (days_in_transit * daily_cap * 0.85))), 1)
        deadline_sla = int(days_in_transit + rng.integers(1, 5))
        quality = _sample_uniform(rng, 70.0, 95.0)

    return {
        "order_id": f"ENC_{order_idx:04d}",
        "step_day": 1,
        "month": int(rng.integers(1, 13)),
        "day": int(rng.integers(1, 29)),
        "initial_distance_km": dist_total,
        "distance_remaining_km": dist_remaining,
        "transport_avg_velocity": transport_v,
        "deadline_sla_days": deadline_sla,
        "days_in_transit": days_in_transit,
        "qty_boxes": boxes,
        "freight_value": freight_val,
        "temperature": temp,
        "humidity": humidity,
        "actual_quality": quality,
        "min_quality_threshold": rules.primary_min_quality,
        "secondary_min_quality": rules.secondary_min_quality,
        "is_deviated": 0,
    }


def _select_behavior_action(
    state: Dict[str, Any], rng: np.random.Generator, rules: ClientBusinessRules
) -> int:
    """Noisy expert behavioral policy with 25% uniform counterfactual exploration."""
    if rng.random() < 0.25:
        return int(rng.integers(0, 3))
    return select_heuristic_action(state, rules=rules)


def generate_dataset(
    output_path: str = "data/dataset_deliveries_batch.csv",
    n_orders: int = 12000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    env = DeliveryEnvironment(max_transit_days=15, seed=seed)
    records: List[Dict[str, Any]] = []

    for order_idx in range(1, n_orders + 1):
        rules = sample_random_client_rules(rng)
        boxes = int(rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        profile = _sample_order_profile(
            order_idx, n_orders, rng, boxes, compute_freight_value(boxes, rules), rules
        )
        _, state = env.reset(order_dict=profile, client_rules=rules)

        while not env.is_done and state["step_day"] <= 15:
            action = _select_behavior_action(state, rng, rules=rules)
            _, scaled_r, is_done, info = env.step(action)
            raw_r = info["raw_reward"]

            records.append({
                "order_id": state["order_id"],
                "client_name": state["client_name"],
                "step_day": state["step_day"],
                "month": state["month"],
                "day": state["day"],
                "days_in_transit": state["days_in_transit"],
                "deadline_sla_days": state["deadline_sla_days"],
                "timeoff_sla_days": state["timeoff_sla_days"],
                "distance_remaining_km": round(state["distance_remaining_km"], 1),
                "initial_distance_km": state["initial_distance_km"],
                "transport_avg_velocity": state["transport_avg_velocity"],
                "qty_boxes": state["qty_boxes"],
                "freight_value": state["freight_value"],
                "episode_scale": state["episode_scale"],
                "temperature": state["temperature"],
                "humidity": state["humidity"],
                "actual_quality": round(state["actual_quality"], 1),
                "estimated_arrival_quality": state["estimated_arrival_quality"],
                "min_quality_threshold": state["min_quality_threshold"],
                "secondary_min_quality": state["secondary_min_quality"],
                "primary_freight_ratio": state["primary_freight_ratio"],
                "secondary_freight_ratio": state["secondary_freight_ratio"],
                "rejection_penalty_ratio": state["rejection_penalty_ratio"],
                "destroy_fee_ratio": state["destroy_fee_ratio"],
                "wait_daily_cost_ratio": state["wait_daily_cost_ratio"],
                "deviate_fee_ratio": state["deviate_fee_ratio"],
                "sla_daily_penalty_ratio": state["sla_daily_penalty_ratio"],
                "primary_quality_margin": state["primary_quality_margin"],
                "secondary_quality_margin": state["secondary_quality_margin"],
                "projected_wait_ratio": state["projected_wait_ratio"],
                "projected_deviate_ratio": state["projected_deviate_ratio"],
                "is_last_step": is_done,
                "action": ACTION_NAMES[action],
                "action_idx": action,
                "reward": raw_r,
                "reward_scaled": scaled_r,
            })
            state = info["state_dict"]

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} transitions across {n_orders} domain-randomized orders.")
    print(f"Saved to: {output_path}")
    print("\nAction Distribution:")
    print(df["action"].value_counts())
    return df


if __name__ == "__main__":
    generate_dataset()
