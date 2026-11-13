"""
Generates data/dataset_1500_deliveries_batch.csv by rolling out a noisy expert
behavioral policy across stratified order profiles inside DeliveryEnvironment.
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
    compute_decay_rate,
    compute_freight_value,
)
from train_online.environment import DeliveryEnvironment

VELOCITY_POOL = [30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]


def _sample_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return round(float(rng.uniform(low, high)), 1)


def _sample_order_profile(
    order_idx: int, rng: np.random.Generator, boxes: int, freight_val: float
) -> Dict[str, Any]:
    """Samples initial delivery parameters across nominal and corner-case strata."""
    temp = _sample_uniform(rng, NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)
    humidity = _sample_uniform(rng, NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)
    days_in_transit = 0

    if order_idx <= 870:
        dist_total = _sample_uniform(rng, 850.0, 2200.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice([40.0, 50.0, 65.0, 75.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(int(np.ceil(dist_total / daily_cap)) + rng.integers(1, 4), 3, 12))
        quality = _sample_uniform(rng, 94.0, 99.5)
        disruption_active = int(rng.random() < 0.10)
    elif order_idx <= 1020:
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
        disruption_active = int(rng.random() < 0.12)
    elif order_idx <= 1170:
        dist_total = _sample_uniform(rng, 500.0, 1600.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice([40.0, 50.0, 65.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(1, 3), 3, 10))
        days_in_transit = int(rng.integers(1, 5))
        temp = _sample_uniform(rng, 22.0, 38.0)
        humidity = _sample_uniform(rng, 70.0, 95.0)
        quality = round(float(rng.choice([0.0, rng.uniform(0.0, 25.0)])), 1)
        disruption_active = int(rng.random() < 0.15)
    elif order_idx <= 1270:
        dist_total = _sample_uniform(rng, 800.0, 1600.0)
        dist_remaining = round(float(rng.choice([0.0, rng.uniform(5.0, 80.0)])), 1)
        transport_v = float(rng.choice(VELOCITY_POOL))
        daily_cap = max(100.0, transport_v * 8.0)
        deadline_sla = int(rng.integers(4, 9))
        days_in_transit = int(np.clip(round(dist_total / daily_cap), 2, deadline_sla + 1))
        quality = _sample_uniform(rng, 80.0, 98.0) if rng.random() < 0.75 else _sample_uniform(rng, 0.0, 25.0)
        disruption_active = 0
    elif order_idx <= 1380:
        dist_total = _sample_uniform(rng, 900.0, 2200.0)
        dist_remaining = dist_total
        transport_v = float(rng.choice(VELOCITY_POOL))
        deadline_sla = int(rng.integers(1, 3)) if rng.random() < 0.60 else int(rng.integers(13, 16))
        quality = _sample_uniform(rng, 92.0, 99.0)
        disruption_active = int(rng.random() < 0.15)
    else:
        dist_total = _sample_uniform(rng, 1200.0, 2400.0)
        transport_v = float(rng.choice([30.0, 85.0, 90.0]))
        daily_cap = max(100.0, transport_v * 8.0)
        days_in_transit = int(rng.integers(4, 12))
        dist_remaining = round(float(max(100.0, dist_total - (days_in_transit * daily_cap * 0.85))), 1)
        deadline_sla = int(days_in_transit + rng.integers(1, 5))
        quality = _sample_uniform(rng, 70.0, 95.0)
        disruption_active = int(rng.random() < 0.15)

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
        "disruption_active": disruption_active,
    }


def _select_behavior_action(state: Dict[str, Any], rng: np.random.Generator) -> int:
    """Noisy expert behavioral policy for offline batch transition generation."""
    dist_remaining = float(state["distance_remaining_km"])
    if dist_remaining <= 0.0:
        return 0

    temp = float(state["temperature"])
    humidity = float(state["humidity"])
    quality = float(state["actual_quality"])
    disruption = int(state["disruption_active"])
    timeoff_sla = float(state["timeoff_sla_days"])
    transport_v = float(state["transport_avg_velocity"])
    speed_ratio = transport_v / 50.0

    wait_daily_km = 410.0 * speed_ratio
    deviate_daily_km = 620.0 * speed_ratio
    days_wait = int(np.ceil(dist_remaining / wait_daily_km))
    days_deviate = int(np.ceil(dist_remaining / deviate_daily_km))

    decay = compute_decay_rate(temp, humidity)
    qual_wait = max(0.0, quality - days_wait * decay)
    qual_deviate = max(0.0, quality - days_deviate * decay)

    # 1. Cargo is already spoiled or doomed even under express bypass (DEVIATE)
    if quality < 25.0 or (temp > 18.0 and qual_deviate < 25.0) or (qual_deviate < 20.0 and dist_remaining > 250.0):
        return 2 if rng.random() < 0.94 else (1 if rng.random() < 0.5 else 0)

    # 2. Thermal emergency / drift where DEVIATE saves days and preserves viable cargo
    if (temp > 7.5 or decay >= 6.0) and days_deviate < days_wait and qual_deviate >= 25.0:
        return 1 if rng.random() < 0.90 else 0

    # 3. Active roadblock or SLA deficit where DEVIATE recovers schedule
    if disruption == 1:
        return 1 if rng.random() < 0.85 else 0
    if timeoff_sla < 0.0 and days_deviate < days_wait:
        return 1 if rng.random() < 0.80 else 0

    return 0 if rng.random() < 0.92 else (1 if rng.random() < 0.80 else 2)


def generate_dataset(
    output_path: str = "data/dataset_1500_deliveries_batch.csv",
    n_orders: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    env = DeliveryEnvironment(max_transit_days=15, seed=seed)
    records: List[Dict[str, Any]] = []

    for order_idx in range(1, n_orders + 1):
        boxes = int(rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        profile = _sample_order_profile(order_idx, rng, boxes, compute_freight_value(boxes))
        _, state = env.reset(order_dict=profile)

        while not env.is_done and state["step_day"] <= 15:
            action = _select_behavior_action(state, rng)
            _, scaled_r, is_done, info = env.step(action)
            raw_r = info["raw_reward"]

            records.append({
                "order_id": state["order_id"],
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
                "temperature": state["temperature"],
                "humidity": state["humidity"],
                "actual_quality": round(state["actual_quality"], 1),
                "disruption_active": state["disruption_active"],
                "estimated_arrival_quality": state["estimated_arrival_quality"],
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
    print(f"Generated {len(df)} transitions across {n_orders} orders.")
    print(f"Saved to: {output_path}")
    print("\nAction Distribution:")
    print(df["action"].value_counts())
    return df


if __name__ == "__main__":
    generate_dataset()
