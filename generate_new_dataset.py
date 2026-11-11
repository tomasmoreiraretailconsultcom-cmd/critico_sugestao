"""
Script to generate dataset_1500_deliveries_batch.csv with:
- Full 15-dimensional state representation under Carrier Operating Gross Margin MDP
- Contract freight value tariff: freight_value = 300.0 + (3.0 * qty_boxes)
- Physical step operating costs and contract terminal settlement
- Coupled thermal and relative humidity decay rate: compute_decay_rate(temp, humidity)
- 1.0% daily stochastic reefer breakdown probability (~5.8% failure rate per multi-day journey)
- Stratified corner-case and edge-case injection:
  * Zero / near-zero distance remaining (customer dock arrivals)
  * Zero / critical cargo quality (salvage / quarantine cut-loss demonstrations)
  * Maximum temperature (up to 40°C) and lowest temperature (down to -5°C)
  * Lowest humidity (15-35%) and highest humidity (95-100%)
  * Contractual SLA stress (almost no SLA deadline vs excessive SLA deadline)
  * Full velocity spectrum (30 km/h tractor crawl to 90 km/h high-speed express)
  * Elapsed transit days (0 days initial dispatch up to 12 days mid-transit handoffs)
"""

import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
site_pkg = os.path.join(CURRENT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_pkg) and site_pkg not in sys.path:
    sys.path.insert(0, site_pkg)

import numpy as np
import pandas as pd

from domain import (
    ACTION_NAMES,
    compute_reward,
    compute_freight_value,
    extract_state_vector,
    compute_decay_rate,
    NOMINAL_TEMP_SETPOINT,
    NOMINAL_TEMP_MIN,
    NOMINAL_TEMP_MAX,
    NOMINAL_HUMIDITY_SETPOINT,
    NOMINAL_HUMIDITY_MIN,
    NOMINAL_HUMIDITY_MAX,
    THERMAL_DRIFT_PROB,
    REEFER_BREAKDOWN_PROB,
)


def generate_dataset(output_path="data/dataset_1500_deliveries_batch.csv", n_orders=1500, seed=42):
    rng = np.random.default_rng(seed)
    records = []

    # Transport capabilities across the fleet:
    # 30-40 km/h: Heavy Tractor / Multi-Trailer / Mountain corridor
    # 50 km/h: Standard Reefer
    # 65-75 km/h: Express Van / Reefer Sprinter / Intermodal
    # 85-90 km/h: High-Priority Dual-Driver Express
    velocity_pool = [30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]

    for order_idx in range(1, n_orders + 1):
        order_id = f"ENC_{order_idx:04d}"
        month = int(rng.integers(1, 13))
        start_day = int(rng.integers(1, 29))
        boxes = int(rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        freight_val = compute_freight_value(boxes)

        # ------------------------------------------------------------------
        # Stratified Order Profiles (Nominal 58% + Diverse Corner Cases 42%)
        # ------------------------------------------------------------------
        if order_idx <= 870:
            # 1. Nominal Standard Deliveries (58%)
            dist_total = round(float(rng.uniform(850.0, 2200.0)), 1)
            dist_remaining = dist_total
            transport_v = float(rng.choice([40.0, 50.0, 65.0, 75.0]))
            daily_cap = max(100.0, transport_v * 8.0)
            nominal_days = int(np.ceil(dist_total / daily_cap))
            deadline_sla = int(np.clip(nominal_days + rng.integers(1, 4), 3, 12))
            days_in_transit = 0
            temp = round(float(rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
            humidity = round(float(rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
            quality = round(float(rng.uniform(94.0, 99.5)), 1)
            disruption_active = 1 if rng.random() < 0.10 else 0

        elif order_idx <= 1020:
            # 2. Thermal & Hygrometric Extremes (10%)
            dist_total = round(float(rng.uniform(600.0, 1800.0)), 1)
            dist_remaining = dist_total
            transport_v = float(rng.choice(velocity_pool))
            daily_cap = max(100.0, transport_v * 8.0)
            deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(1, 3), 3, 10))
            days_in_transit = 0
            sub_type = rng.choice(["deep_freeze", "scorching_heat", "bone_dry", "mold_saturation"])
            if sub_type == "deep_freeze":
                temp = round(float(rng.uniform(-5.0, 1.0)), 1)
                humidity = round(float(rng.uniform(40.0, 60.0)), 1)
                quality = round(float(rng.uniform(80.0, 95.0)), 1)
            elif sub_type == "scorching_heat":
                temp = round(float(rng.uniform(25.0, 40.0)), 1)
                humidity = round(float(rng.uniform(85.0, 98.0)), 1)
                quality = round(float(rng.uniform(45.0, 80.0)), 1)
            elif sub_type == "bone_dry":
                temp = round(float(rng.uniform(8.0, 16.0)), 1)
                humidity = round(float(rng.uniform(15.0, 35.0)), 1)
                quality = round(float(rng.uniform(70.0, 90.0)), 1)
            else:  # mold_saturation
                temp = round(float(rng.uniform(12.0, 22.0)), 1)
                humidity = round(float(rng.uniform(95.0, 100.0)), 1)
                quality = round(float(rng.uniform(60.0, 85.0)), 1)
            disruption_active = 1 if rng.random() < 0.12 else 0

        elif order_idx <= 1170:
            # 3. Critical Spoilage / Zero Quality Cut-Loss (10%)
            dist_total = round(float(rng.uniform(500.0, 1600.0)), 1)
            dist_remaining = dist_total
            transport_v = float(rng.choice([40.0, 50.0, 65.0]))
            daily_cap = max(100.0, transport_v * 8.0)
            deadline_sla = int(np.clip(round(dist_total / daily_cap) + rng.integers(1, 3), 3, 10))
            days_in_transit = int(rng.integers(1, 5))
            temp = round(float(rng.uniform(22.0, 38.0)), 1)
            humidity = round(float(rng.uniform(70.0, 95.0)), 1)
            quality = round(float(rng.choice([0.0, rng.uniform(0.0, 25.0)])), 1)
            disruption_active = 1 if rng.random() < 0.15 else 0

        elif order_idx <= 1270:
            # 4. Zero / Near-Zero Distance Remaining (Customer Dock Arrival) (~7%)
            dist_total = round(float(rng.uniform(800.0, 1600.0)), 1)
            dist_remaining = round(float(rng.choice([0.0, rng.uniform(5.0, 80.0)])), 1)
            transport_v = float(rng.choice(velocity_pool))
            daily_cap = max(100.0, transport_v * 8.0)
            deadline_sla = int(rng.integers(4, 9))
            days_in_transit = int(np.clip(round(dist_total / daily_cap), 2, deadline_sla + 1))
            temp = round(float(rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
            humidity = round(float(rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
            quality = round(float(rng.uniform(80.0, 98.0) if rng.random() < 0.75 else rng.uniform(0.0, 25.0)), 1)
            disruption_active = 0

        elif order_idx <= 1380:
            # 5. SLA Deadline Extremes (Overdue / No buffer vs Excessive Buffer) (~7%)
            is_overdue = rng.random() < 0.60
            dist_total = round(float(rng.uniform(900.0, 2200.0)), 1)
            dist_remaining = dist_total
            transport_v = float(rng.choice(velocity_pool))
            daily_cap = max(100.0, transport_v * 8.0)
            days_in_transit = 0
            temp = round(float(rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
            humidity = round(float(rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
            quality = round(float(rng.uniform(92.0, 99.0)), 1)
            if is_overdue:
                deadline_sla = int(rng.integers(1, 3))
            else:
                deadline_sla = int(rng.integers(13, 16))
            disruption_active = 1 if rng.random() < 0.15 else 0

        else:
            # 6. Velocity Extremes & Mid-Journey Dispatches (~8%)
            dist_total = round(float(rng.uniform(1200.0, 2400.0)), 1)
            transport_v = float(rng.choice([30.0, 85.0, 90.0]))
            daily_cap = max(100.0, transport_v * 8.0)
            days_in_transit = int(rng.integers(4, 12))
            dist_remaining = round(float(max(100.0, dist_total - (days_in_transit * daily_cap * 0.85))), 1)
            deadline_sla = int(days_in_transit + rng.integers(1, 5))
            temp = round(float(rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
            humidity = round(float(rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
            quality = round(float(rng.uniform(70.0, 95.0)), 1)
            disruption_active = 1 if rng.random() < 0.15 else 0

        episode_steps = []
        is_done = False
        step_day = 1
        curr_day = start_day

        while not is_done and step_day <= 15:
            daily_cap = max(100.0, transport_v * 8.0)
            days_needed = int(np.ceil(dist_remaining / daily_cap)) if dist_remaining > 0 else 0
            timeoff_sla = round(float((deadline_sla - days_in_transit) - days_needed), 1)
            curr_decay_rate = compute_decay_rate(temp, humidity)
            lookahead_q = round(float(max(0.0, quality - (days_needed * curr_decay_rate))), 1)

            curr_state = {
                "order_id": order_id,
                "step_day": step_day,
                "month": month,
                "day": curr_day,
                "days_in_transit": days_in_transit,
                "deadline_sla_days": deadline_sla,
                "timeoff_sla_days": timeoff_sla,
                "initial_distance_km": dist_total,
                "distance_remaining_km": dist_remaining,
                "transport_avg_velocity": transport_v,
                "qty_boxes": boxes,
                "freight_value": freight_val,
                "temperature": temp,
                "humidity": humidity,
                "actual_quality": quality,
                "disruption_active": disruption_active,
                "estimated_arrival_quality": lookahead_q,
            }

            # Behavioral policy for offline dataset (expert dispatch with noise & edge-case handling)
            if dist_remaining <= 0.0:
                action = 0
            elif (temp > 20.0 and lookahead_q <= 5.0) or (quality < 25.0) or (lookahead_q == 0.0 and dist_remaining > 300.0):
                # Critical spoilage or dead cargo: cut losses with DESTROY
                action = 2 if rng.random() < 0.92 else (1 if rng.random() < 0.5 else 0)
            elif disruption_active == 1:
                action = 1 if rng.random() < 0.82 else 0
            elif timeoff_sla < 0.0:
                action = 1 if rng.random() < 0.75 else 0
            else:
                action = 0 if rng.random() < 0.90 else (1 if rng.random() < 0.75 else 2)

            speed_ratio = transport_v / 50.0

            # State transition
            if action == 1:  # DEVIATE
                advance = float(rng.uniform(580.0, 660.0)) * speed_ratio
                next_disrupt = 0
            elif action == 2:  # DESTROY
                advance = 0.0
                next_disrupt = 0
            else:  # WAIT
                if disruption_active == 1:
                    advance = float(rng.uniform(0.0, 50.0)) * speed_ratio
                    next_disrupt = 0 if rng.random() < 0.35 else 1
                else:
                    advance = float(rng.uniform(380.0, 440.0)) * speed_ratio
                    next_disrupt = 1 if rng.random() < 0.10 else 0

            next_dist = max(0.0, dist_remaining - advance) if action != 2 else float(dist_remaining)
            next_days = days_in_transit + 1
            next_cal_day = (curr_day % 30) + 1

            # Thermal & Hygrometric evolution (3 Operational Modes with Thermal Inertia)
            roll = float(rng.random())
            if roll < REEFER_BREAKDOWN_PROB:
                # Mode 3: Catastrophic Breakdown (1.0% daily risk)
                next_temp = round(float(rng.uniform(22.0, 38.0)), 1)
                next_humidity = round(float(rng.choice([rng.uniform(20.0, 40.0), rng.uniform(93.0, 100.0)])), 1)
            elif roll < (REEFER_BREAKDOWN_PROB + THERMAL_DRIFT_PROB):
                # Mode 2: Thermal Drift / Partial Cooling Loss (4.0% daily risk)
                next_temp = round(float(rng.uniform(3.6, 7.5)), 1)
                next_humidity = round(float(rng.choice([rng.uniform(70.0, 84.0), rng.uniform(93.0, 98.0)])), 1)
            else:
                # Mode 1: Nominal Controlled Cooling with Thermal Inertia (95.0% probability)
                target_t = float(temp) * 0.7 + NOMINAL_TEMP_SETPOINT * 0.3 + float(rng.normal(0.0, 0.25))
                next_temp = round(float(np.clip(target_t, NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
                target_h = float(humidity) * 0.7 + NOMINAL_HUMIDITY_SETPOINT * 0.3 + float(rng.normal(0.0, 0.7))
                next_humidity = round(float(np.clip(target_h, NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)

            step_decay = compute_decay_rate(next_temp, next_humidity)
            next_quality = max(0.0, quality - step_decay) if action != 2 else 0.0

            next_days_needed = int(np.ceil(next_dist / daily_cap)) if next_dist > 0 else 0
            next_timeoff = round(float((deadline_sla - next_days) - next_days_needed), 1)
            next_lookahead = round(float(max(0.0, next_quality - (next_days_needed * step_decay))), 1)

            next_state = {
                "order_id": order_id,
                "step_day": step_day + 1,
                "month": month,
                "day": next_cal_day,
                "days_in_transit": next_days,
                "deadline_sla_days": deadline_sla,
                "timeoff_sla_days": next_timeoff,
                "initial_distance_km": dist_total,
                "distance_remaining_km": round(next_dist, 1),
                "transport_avg_velocity": transport_v,
                "qty_boxes": boxes,
                "freight_value": freight_val,
                "temperature": next_temp,
                "humidity": next_humidity,
                "actual_quality": round(next_quality, 1),
                "disruption_active": next_disrupt,
                "estimated_arrival_quality": next_lookahead,
            }

            # Check termination
            is_done = (next_dist <= 0.0) or (action == 2) or (next_days >= 15)

            # Compute Carrier Gross Margin reward
            raw_r, scaled_r = compute_reward(curr_state, action, next_state, done=is_done)

            episode_steps.append({
                "order_id": order_id,
                "step_day": step_day,
                "month": month,
                "day": curr_day,
                "days_in_transit": days_in_transit,
                "deadline_sla_days": deadline_sla,
                "timeoff_sla_days": timeoff_sla,
                "distance_remaining_km": round(dist_remaining, 1),
                "initial_distance_km": dist_total,
                "transport_avg_velocity": transport_v,
                "qty_boxes": boxes,
                "freight_value": freight_val,
                "temperature": temp,
                "humidity": humidity,
                "actual_quality": round(quality, 1),
                "disruption_active": disruption_active,
                "estimated_arrival_quality": lookahead_q,
                "is_last_step": is_done,
                "action": ACTION_NAMES[action],
                "action_idx": action,
                "reward": raw_r,
                "reward_scaled": scaled_r,
            })

            dist_remaining = next_dist
            days_in_transit = next_days
            curr_day = next_cal_day
            temp = next_temp
            humidity = next_humidity
            quality = next_quality
            disruption_active = next_disrupt
            step_day += 1

        records.extend(episode_steps)

    df = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} transitions across {n_orders} orders.")
    print(f"Saved to: {output_path}")
    print("\nAction Distribution:")
    print(df["action"].value_counts())
    print("\nTransport Average Velocity Distribution:")
    print(df["transport_avg_velocity"].value_counts().sort_index())
    print("\nTemperature Range:", df["temperature"].min(), "to", df["temperature"].max())
    print("Humidity Range:", df["humidity"].min(), "to", df["humidity"].max())
    print("Quality Range:", df["actual_quality"].min(), "to", df["actual_quality"].max())
    print("Remaining Distance Range:", df["distance_remaining_km"].min(), "to", df["distance_remaining_km"].max())
    print("Initial Distance Range:", df["initial_distance_km"].min(), "to", df["initial_distance_km"].max())
    print("Freight Value Range:", df["freight_value"].min(), "to", df["freight_value"].max())
    print("Reward (EUR) Range:", df["reward"].min(), "to", df["reward"].max())
    print("Reward Scaled Range:", df["reward_scaled"].min(), "to", df["reward_scaled"].max())
    return df


if __name__ == "__main__":
    generate_dataset()
