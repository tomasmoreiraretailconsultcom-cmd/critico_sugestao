"""
Shared Domain Module for Cold-Chain Supply Chain Decision System.
Implements the canonical Carrier Operating Gross Margin MDP with a 15-dimensional
normalized state space, environmental physics, and economic settlement.
"""

import os
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Network & Action Dimensions (Shared Single Source of Truth)
STATE_DIM = 15
NUM_ACTIONS = 3

# Core MDP & Checkpoint Constants
GAMMA = 0.99
TAU = 0.005
REWARD_SCALE_DIVISOR = 500.0

CHECKPOINT_DIR = "checkpoints"
BEST_ACTOR_FILENAME = "best_actor.pt"
BEST_CRITIC_FILENAME = "best_critic.pt"
REPLAY_BUFFER_FILENAME = "replay_buffer.pt"

# Normalization Constants (15-D Canonical State Space)
NORM_MONTH = 12.0
NORM_DAY = 31.0
NORM_DAYS_IN_TRANSIT = 15.0
NORM_DEADLINE_SLA = 15.0
NORM_TIMEOFF_SLA = 10.0
CLIP_TIMEOFF_MIN = -1.5
CLIP_TIMEOFF_MAX = 1.5
NORM_DISTANCE_KM = 2500.0
NORM_INITIAL_DISTANCE_KM = 2500.0
NORM_TRANSPORT_AVG_VELOCITY = 100.0
NORM_QTY_BOXES = 1200.0
NORM_FREIGHT_VALUE = 5000.0
NORM_TEMPERATURE = 40.0
NORM_HUMIDITY = 100.0
NORM_ACTUAL_QUALITY = 100.0
NORM_ESTIMATED_ARRIVAL_QUALITY = 100.0
NORM_MIN_QUALITY_THRESHOLD = 100.0

# Buyer Quality Thresholds & Secondary Buyer Diversion Constants
PRIMARY_BUYER_QUALITY_THRESHOLD = 70.0
SECONDARY_BUYER_QUALITY_THRESHOLD = 20.0
SECONDARY_ROUTE_DIST_MIN_KM = 150.0
SECONDARY_ROUTE_DIST_MAX_KM = 600.0

# Environmental Physics & Reliability Constants
NOMINAL_TEMP_SETPOINT = 1.8
NOMINAL_TEMP_MIN = 0.0
NOMINAL_TEMP_MAX = 3.5

NOMINAL_HUMIDITY_SETPOINT = 88.5
NOMINAL_HUMIDITY_MIN = 85.0
NOMINAL_HUMIDITY_MAX = 92.0

THERMAL_DRIFT_PROB = 0.04
REEFER_BREAKDOWN_PROB = 0.01

FEATURE_NAMES = [
    "month", "day", "days_in_transit", "deadline_sla_days", "timeoff_sla_days",
    "distance_remaining_km", "initial_distance_km", "transport_avg_velocity",
    "qty_boxes", "freight_value", "temperature", "humidity",
    "actual_quality", "estimated_arrival_quality", "min_quality_threshold",
]

ACTION_NAMES = {0: "WAIT", 1: "DEVIATE", 2: "DESTROY"}
ACTION_LABELS_PT = {0: "ESPERAR", 1: "DESVIAR", 2: "DESTRUIR"}
ACTION_DESCRIPTIONS = {
    0: "Proceed along planned route under standard operating protocols.",
    1: "Stop current route and divert cargo to a secondary buyer with a lower quality threshold (discounted freight, one-time rerouting fee).",
    2: "Terminate delivery immediately and discard degraded cargo.",
}
ACTION_TO_IDX = {
    "WAIT": 0, "DEVIATE": 1, "DESTROY": 2,
    "ESPERAR": 0, "DESVIAR": 1, "DESTRUIR": 2,
    0: 0, 1: 1, 2: 2,
}


def compute_decay_rate(temperature: float, humidity: float) -> float:
    """Computes daily biological freshness decay rate (%/day) from temperature and humidity."""
    if temperature > 18.0:
        thermal_decay = 25.0
    elif temperature > 7.5:
        thermal_decay = 6.3 + (temperature - 7.5) * 1.8
    elif temperature > 3.5:
        thermal_decay = 1.5 + (temperature - 3.5) * 1.2
    elif temperature < 0.0:
        thermal_decay = 3.0
    else:
        thermal_decay = 1.5

    if humidity < 85.0:
        humidity_penalty = (85.0 - humidity) * 0.12
    elif humidity > 92.0:
        humidity_penalty = (humidity - 92.0) * 0.25
    else:
        humidity_penalty = 0.0

    return round(float(thermal_decay + humidity_penalty), 2)


def compute_derived_features(
    distance_remaining_km: float,
    transport_avg_velocity: float,
    deadline_sla_days: float,
    days_in_transit: float,
    temperature: float,
    humidity: float,
    actual_quality: float,
) -> Tuple[float, float]:
    """Computes dynamic SLA slack (days) and lookahead arrival quality (%)."""
    daily_capacity = max(100.0, float(transport_avg_velocity) * 8.0)
    days_needed = int(np.ceil(distance_remaining_km / daily_capacity)) if distance_remaining_km > 0 else 0
    timeoff_sla = round(float((deadline_sla_days - days_in_transit) - days_needed), 1)
    decay_rate = compute_decay_rate(temperature, humidity)
    estimated_arrival_quality = round(float(max(0.0, actual_quality - days_needed * decay_rate)), 1)
    return timeoff_sla, estimated_arrival_quality


def compute_freight_value(qty_boxes: Union[int, float]) -> float:
    """Calculates primary buyer contract freight tariff: 300.0 + 3.00 * qty_boxes."""
    return round(300.0 + 3.00 * float(qty_boxes), 2)


def compute_secondary_freight_value(qty_boxes: Union[int, float]) -> float:
    """Calculates secondary buyer lower-margin freight tariff: 100.0 + 1.50 * qty_boxes."""
    return round(100.0 + 1.50 * float(qty_boxes), 2)


def compute_direct_cost(action: int, state: Dict[str, Any]) -> float:
    """Calculates daily operating cost or one-time rerouting fee (EUR) for the given action."""
    qty_boxes = float(state.get("qty_boxes", 500.0))
    action_idx = int(action)
    if action_idx == 0:
        return round(20.0 + 0.04 * qty_boxes, 2)
    if action_idx == 1:
        return round(170.0 + 0.06 * qty_boxes, 2)
    return 0.0


def compute_terminal_reward(
    state: Dict[str, Any], action: int, next_state: Dict[str, Any]
) -> Tuple[float, float]:
    """Calculates terminal contract settlement (raw EUR, scaled RL reward)."""
    qty_boxes = float(next_state.get("qty_boxes", state.get("qty_boxes", 500.0)))
    action_idx = int(action)
    if action_idx == 2:
        raw_reward = -(100.0 + 0.20 * qty_boxes)
    elif action_idx == 1:
        quality = float(next_state.get("actual_quality", 0.0))
        min_quality = float(next_state.get("min_quality_threshold", SECONDARY_BUYER_QUALITY_THRESHOLD))
        secondary_freight = float(next_state.get("freight_value", compute_secondary_freight_value(qty_boxes)))
        if quality >= min_quality:
            raw_reward = secondary_freight * (0.70 + 0.30 * (quality / 100.0))
        else:
            raw_reward = -(500.0 + 1.50 * qty_boxes)
    else:
        dist_remaining = float(next_state.get("distance_remaining_km", 0.0))
        quality = float(next_state.get("actual_quality", 0.0))
        min_quality = float(next_state.get("min_quality_threshold", PRIMARY_BUYER_QUALITY_THRESHOLD))
        days_in_transit = float(next_state.get("days_in_transit", 0.0))
        deadline_sla = float(next_state.get("deadline_sla_days", 0.0))
        freight_value = float(next_state.get("freight_value", compute_freight_value(qty_boxes)))

        if dist_remaining <= 0.0 and quality >= min_quality:
            sla_penalty = (30.0 + 0.15 * qty_boxes) * max(0.0, days_in_transit - deadline_sla)
            raw_reward = (freight_value * (quality / 100.0)) - sla_penalty
        else:
            raw_reward = -(500.0 + 1.50 * qty_boxes)

    return round(raw_reward, 2), round(raw_reward / REWARD_SCALE_DIVISOR, 4)


def compute_reward(
    state: Dict[str, Any], action: int, next_state: Dict[str, Any], done: bool = False
) -> Tuple[float, float]:
    """Computes step or terminal transition reward (raw EUR, scaled RL reward)."""
    cost = compute_direct_cost(action, state)
    action_idx = int(action)
    if done:
        raw_reward, _ = compute_terminal_reward(state, action_idx, next_state)
        if action_idx != 2:
            raw_reward -= cost
    else:
        raw_reward = -cost
    return round(raw_reward, 2), round(raw_reward / REWARD_SCALE_DIVISOR, 4)


def select_heuristic_action(state: Dict[str, Any]) -> int:
    """Deterministic domain-rule policy for primary vs. secondary buyer diversion."""
    dist_remaining = float(state["distance_remaining_km"])
    temp = float(state["temperature"])
    humidity = float(state["humidity"])
    quality = float(state["actual_quality"])
    transport_v = float(state["transport_avg_velocity"])
    qty_boxes = float(state["qty_boxes"])
    freight_value = float(state["freight_value"])
    days_in_transit = float(state["days_in_transit"])
    deadline_sla = float(state["deadline_sla_days"])
    primary_thresh = float(state.get("min_quality_threshold", PRIMARY_BUYER_QUALITY_THRESHOLD))

    decay = compute_decay_rate(temp, humidity)
    qual_after_1 = max(0.0, quality - decay)

    if qual_after_1 < SECONDARY_BUYER_QUALITY_THRESHOLD:
        return 2

    daily_cap = max(100.0, transport_v * 8.0)
    days_wait = int(np.ceil(dist_remaining / daily_cap)) if dist_remaining > 0.0 else 1

    qual_wait = max(0.0, quality - days_wait * decay)
    daily_wait_cost = compute_direct_cost(0, state)
    reroute_fee = compute_direct_cost(1, state)
    secondary_freight = compute_secondary_freight_value(qty_boxes)

    expected_deviate_margin = secondary_freight * (0.70 + 0.30 * (qual_after_1 / 100.0)) - reroute_fee
    if qual_wait >= primary_thresh and (days_in_transit + days_wait) < 15:
        late_days = max(0.0, (days_in_transit + days_wait) - deadline_sla)
        sla_penalty = (30.0 + 0.15 * qty_boxes) * late_days
        expected_wait_margin = freight_value * (qual_wait / 100.0) - sla_penalty - daily_wait_cost * days_wait
    else:
        expected_wait_margin = -(500.0 + 1.50 * qty_boxes) - daily_wait_cost * days_wait

    if qual_wait < primary_thresh or expected_deviate_margin > expected_wait_margin:
        return 1

    return 0


def classify_episode_outcome(state_info: Dict[str, Any], history: Sequence[Dict[str, Any]]) -> str:
    """Classifies terminal episode outcome across training and evaluation."""
    last_action = history[-1].get("action_name", "") if history else ""
    quality = float(state_info.get("actual_quality", 0.0))
    min_thresh = float(state_info.get("min_quality_threshold", PRIMARY_BUYER_QUALITY_THRESHOLD))

    if last_action == "DESTROY":
        return "CUT-LOSS"
    if last_action == "DEVIATE":
        return "DEVIATED" if quality >= min_thresh else "SPOILED"
    if float(state_info.get("distance_remaining_km", 0.0)) <= 0.0 and quality >= min_thresh:
        return "DELIVERED"
    if quality < min_thresh:
        return "SPOILED"
    return "TIMEOUT"


def extract_state_vector(data: Union[pd.Series, Dict[str, Any], np.ndarray]) -> np.ndarray:
    """Extracts and normalizes the canonical 15-dimensional observation vector."""
    if isinstance(data, np.ndarray) and data.shape == (STATE_DIM,):
        return data.astype(np.float32)

    def _get(key: str, default: float = 0.0) -> float:
        val = data[key] if isinstance(data, (dict, pd.Series)) and key in data else None
        if val is not None and not pd.isna(val):
            try:
                return float(val)
            except (ValueError, TypeError):
                pass
        return default

    days_transit = _get("days_in_transit", 0.0)
    deadline_sla = _get("deadline_sla_days", 5.0)
    dist_remaining = _get("distance_remaining_km", 1000.0)
    transport_v = _get("transport_avg_velocity", 50.0)
    boxes = _get("qty_boxes", 500.0)
    temp = _get("temperature", NOMINAL_TEMP_SETPOINT)
    humidity = _get("humidity", NOMINAL_HUMIDITY_SETPOINT)
    quality = _get("actual_quality", 95.0)
    min_quality_threshold = _get("min_quality_threshold", PRIMARY_BUYER_QUALITY_THRESHOLD)

    derived_timeoff, derived_lookahead = compute_derived_features(
        dist_remaining, transport_v, deadline_sla, days_transit, temp, humidity, quality
    )
    timeoff = _get("timeoff_sla_days", derived_timeoff)
    lookahead_q = _get("estimated_arrival_quality", derived_lookahead)

    return np.array([
        _get("month", 6.0) / NORM_MONTH,
        _get("day", 15.0) / NORM_DAY,
        days_transit / NORM_DAYS_IN_TRANSIT,
        deadline_sla / NORM_DEADLINE_SLA,
        np.clip(timeoff / NORM_TIMEOFF_SLA, CLIP_TIMEOFF_MIN, CLIP_TIMEOFF_MAX),
        dist_remaining / NORM_DISTANCE_KM,
        _get("initial_distance_km", max(dist_remaining, 1000.0)) / NORM_INITIAL_DISTANCE_KM,
        transport_v / NORM_TRANSPORT_AVG_VELOCITY,
        boxes / NORM_QTY_BOXES,
        _get("freight_value", compute_freight_value(boxes)) / NORM_FREIGHT_VALUE,
        temp / NORM_TEMPERATURE,
        humidity / NORM_HUMIDITY,
        quality / NORM_ACTUAL_QUALITY,
        lookahead_q / NORM_ESTIMATED_ARRIVAL_QUALITY,
        min_quality_threshold / NORM_MIN_QUALITY_THRESHOLD,
    ], dtype=np.float32)


def denormalize_state_vector(vec: np.ndarray) -> Dict[str, float]:
    """Converts a normalized 15-dimensional vector back into domain values."""
    return {
        "month": int(round(float(vec[0] * NORM_MONTH))),
        "day": int(round(float(vec[1] * NORM_DAY))),
        "days_in_transit": int(round(float(vec[2] * NORM_DAYS_IN_TRANSIT))),
        "deadline_sla_days": int(round(float(vec[3] * NORM_DEADLINE_SLA))),
        "timeoff_sla_days": round(float(vec[4] * NORM_TIMEOFF_SLA), 1),
        "distance_remaining_km": round(float(vec[5] * NORM_DISTANCE_KM), 1),
        "initial_distance_km": round(float(vec[6] * NORM_INITIAL_DISTANCE_KM), 1),
        "transport_avg_velocity": round(float(vec[7] * NORM_TRANSPORT_AVG_VELOCITY), 1),
        "qty_boxes": int(round(float(vec[8] * NORM_QTY_BOXES))),
        "freight_value": round(float(vec[9] * NORM_FREIGHT_VALUE), 2),
        "temperature": round(float(vec[10] * NORM_TEMPERATURE), 1),
        "humidity": round(float(vec[11] * NORM_HUMIDITY), 1),
        "actual_quality": round(float(vec[12] * NORM_ACTUAL_QUALITY), 1),
        "estimated_arrival_quality": round(float(vec[13] * NORM_ESTIMATED_ARRIVAL_QUALITY), 1),
        "min_quality_threshold": round(float(vec[14] * NORM_MIN_QUALITY_THRESHOLD), 1),
    }
