"""
Shared Domain Module for Cold-Chain Supply Chain Decision System.
Implements the canonical Context-Conditioned Carrier Operating Gross Margin MDP
with a 22-dimensional scale-invariant normalized state space, environmental physics,
variable per-client business rules, and economic settlement.
"""

from dataclasses import asdict, dataclass
import os
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Network & Action Dimensions (Shared Single Source of Truth)
STATE_DIM = 22
NUM_ACTIONS = 3

# Core MDP & Checkpoint Constants
GAMMA = 0.99
TAU = 0.005
MIN_EPISODE_SCALE = 100.0

CHECKPOINT_DIR = "checkpoints"
BEST_ACTOR_FILENAME = "best_actor.pt"
BEST_CRITIC_FILENAME = "best_critic.pt"
REPLAY_BUFFER_FILENAME = "replay_buffer.pt"

# Normalization Constants (22-D Canonical Scale-Invariant State Space)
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
NORM_TEMPERATURE = 40.0
NORM_HUMIDITY = 100.0
NORM_ACTUAL_QUALITY = 100.0
NORM_ESTIMATED_ARRIVAL_QUALITY = 100.0
NORM_MIN_QUALITY_THRESHOLD = 100.0
CLIP_ECONOMIC_RATIO_MAX = 2.0

# Secondary Buyer Diversion Constants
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


@dataclass(frozen=True)
class ClientBusinessRules:
    """Configurable per-client economic and quality business rules."""

    name: str = "Default"
    # Primary & Secondary Freight Revenue (base + per-box margin)
    primary_base_fee: float = 300.0
    primary_margin_per_box: float = 3.00
    secondary_base_fee: float = 100.0
    secondary_margin_per_box: float = 1.50
    # Operating & Action Costs
    wait_daily_base_cost: float = 20.0
    wait_daily_cost_per_box: float = 0.04
    deviate_base_fee: float = 170.0
    deviate_fee_per_box: float = 0.06
    destroy_base_fee: float = 100.0
    destroy_fee_per_box: float = 0.20
    # Penalties & Buyer Quality Thresholds
    rejection_base_penalty: float = 500.0
    rejection_penalty_per_box: float = 1.50
    sla_late_base_penalty: float = 30.0
    sla_late_penalty_per_box: float = 0.15
    primary_min_quality: float = 70.0
    secondary_min_quality: float = 20.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClientBusinessRules":
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


DEFAULT_CLIENT_RULES = ClientBusinessRules()

CLIENT_PRESETS: Dict[str, ClientBusinessRules] = {
    "Default": DEFAULT_CLIENT_RULES,
    "Fruit Retail": ClientBusinessRules(
        name="Fruit Retail",
        primary_base_fee=350.0,
        primary_margin_per_box=4.00,
        secondary_base_fee=120.0,
        secondary_margin_per_box=1.80,
        wait_daily_base_cost=25.0,
        wait_daily_cost_per_box=0.05,
        deviate_base_fee=180.0,
        deviate_fee_per_box=0.07,
        destroy_base_fee=110.0,
        destroy_fee_per_box=0.22,
        rejection_base_penalty=750.0,
        rejection_penalty_per_box=2.50,
        sla_late_base_penalty=80.0,
        sla_late_penalty_per_box=0.35,
        primary_min_quality=78.0,
        secondary_min_quality=25.0,
    ),
}


def sample_random_client_rules(rng: np.random.Generator) -> ClientBusinessRules:
    """Samples diverse client business rules for domain-randomized RL training."""
    if rng.random() < 0.15:
        return DEFAULT_CLIENT_RULES

    primary_margin = float(np.exp(rng.uniform(np.log(1.0), np.log(20.0))))
    primary_base = primary_margin * float(rng.uniform(50.0, 150.0))

    secondary_margin = primary_margin * float(rng.uniform(0.25, 0.78))
    secondary_base = primary_base * float(rng.uniform(0.20, 0.55))

    wait_cost_per_box = primary_margin * float(rng.uniform(0.005, 0.030))
    wait_base_cost = primary_base * float(rng.uniform(0.03, 0.12))

    deviate_fee_per_box = primary_margin * float(rng.uniform(0.010, 0.055))
    deviate_base_fee = primary_base * float(rng.uniform(0.25, 0.85))

    destroy_fee_per_box = primary_margin * float(rng.uniform(0.03, 0.16))
    destroy_base_fee = primary_base * float(rng.uniform(0.20, 0.65))

    rejection_pen_per_box = primary_margin * float(rng.uniform(0.25, 1.30))
    rejection_base_pen = primary_base * float(rng.uniform(0.75, 2.50))

    sla_pen_per_box = primary_margin * float(rng.uniform(0.02, 0.15))
    sla_base_pen = primary_base * float(rng.uniform(0.05, 0.30))

    primary_min_q = round(float(rng.uniform(55.0, 88.0)), 1)
    secondary_min_q = round(float(rng.uniform(10.0, min(45.0, primary_min_q - 15.0))), 1)

    return ClientBusinessRules(
        name="Randomized Client",
        primary_base_fee=round(primary_base, 2),
        primary_margin_per_box=round(primary_margin, 3),
        secondary_base_fee=round(secondary_base, 2),
        secondary_margin_per_box=round(secondary_margin, 3),
        wait_daily_base_cost=round(wait_base_cost, 2),
        wait_daily_cost_per_box=round(wait_cost_per_box, 4),
        deviate_base_fee=round(deviate_base_fee, 2),
        deviate_fee_per_box=round(deviate_fee_per_box, 4),
        destroy_base_fee=round(destroy_base_fee, 2),
        destroy_fee_per_box=round(destroy_fee_per_box, 4),
        rejection_base_penalty=round(rejection_base_pen, 2),
        rejection_penalty_per_box=round(rejection_pen_per_box, 3),
        sla_late_base_penalty=round(sla_base_pen, 2),
        sla_late_penalty_per_box=round(sla_pen_per_box, 4),
        primary_min_quality=primary_min_q,
        secondary_min_quality=secondary_min_q,
    )


FEATURE_NAMES = [
    "month", "day", "days_in_transit", "deadline_sla_days", "timeoff_sla_days",
    "distance_remaining_km", "initial_distance_km", "transport_avg_velocity",
    "qty_boxes", "temperature", "humidity",
    "actual_quality", "estimated_arrival_quality",
    "min_quality_threshold", "secondary_min_quality",
    "primary_freight_ratio", "secondary_freight_ratio",
    "rejection_penalty_ratio", "destroy_fee_ratio",
    "wait_daily_cost_ratio", "deviate_fee_ratio", "sla_daily_penalty_ratio",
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


def _resolve_rules(rules: Optional[ClientBusinessRules]) -> ClientBusinessRules:
    return rules if rules is not None else DEFAULT_CLIENT_RULES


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


def compute_freight_value(
    qty_boxes: Union[int, float], rules: Optional[ClientBusinessRules] = None
) -> float:
    """Calculates primary buyer contract freight tariff under active client rules."""
    r = _resolve_rules(rules)
    return round(r.primary_base_fee + r.primary_margin_per_box * float(qty_boxes), 2)


def compute_secondary_freight_value(
    qty_boxes: Union[int, float], rules: Optional[ClientBusinessRules] = None
) -> float:
    """Calculates secondary buyer lower-margin freight tariff under active client rules."""
    r = _resolve_rules(rules)
    return round(r.secondary_base_fee + r.secondary_margin_per_box * float(qty_boxes), 2)


def compute_episode_economics(
    qty_boxes: Union[int, float], rules: Optional[ClientBusinessRules] = None
) -> Dict[str, float]:
    """
    Computes episode-constant EUR stakes, scale-invariant normalization factor S_ep,
    and dimensionless economic ratios relative to S_ep.
    """
    r = _resolve_rules(rules)
    boxes = float(qty_boxes)

    primary_freight = round(r.primary_base_fee + r.primary_margin_per_box * boxes, 2)
    secondary_freight = round(r.secondary_base_fee + r.secondary_margin_per_box * boxes, 2)
    wait_daily_cost = round(r.wait_daily_base_cost + r.wait_daily_cost_per_box * boxes, 2)
    deviate_fee = round(r.deviate_base_fee + r.deviate_fee_per_box * boxes, 2)
    destroy_fee = round(r.destroy_base_fee + r.destroy_fee_per_box * boxes, 2)
    rejection_penalty = round(r.rejection_base_penalty + r.rejection_penalty_per_box * boxes, 2)
    sla_daily_penalty = round(r.sla_late_base_penalty + r.sla_late_penalty_per_box * boxes, 2)

    episode_scale = round(
        max(primary_freight, secondary_freight, rejection_penalty, MIN_EPISODE_SCALE), 2
    )

    def _ratio(val: float) -> float:
        return round(float(np.clip(val / episode_scale, 0.0, CLIP_ECONOMIC_RATIO_MAX)), 6)

    return {
        "primary_freight": primary_freight,
        "secondary_freight": secondary_freight,
        "wait_daily_cost": wait_daily_cost,
        "deviate_fee": deviate_fee,
        "destroy_fee": destroy_fee,
        "rejection_penalty": rejection_penalty,
        "sla_daily_penalty": sla_daily_penalty,
        "episode_scale": episode_scale,
        "primary_freight_ratio": _ratio(primary_freight),
        "secondary_freight_ratio": _ratio(secondary_freight),
        "rejection_penalty_ratio": _ratio(rejection_penalty),
        "destroy_fee_ratio": _ratio(destroy_fee),
        "wait_daily_cost_ratio": _ratio(wait_daily_cost),
        "deviate_fee_ratio": _ratio(deviate_fee),
        "sla_daily_penalty_ratio": _ratio(sla_daily_penalty),
        "secondary_min_quality": float(r.secondary_min_quality),
    }


def compute_direct_cost(
    action: int, state: Dict[str, Any], rules: Optional[ClientBusinessRules] = None
) -> float:
    """Calculates daily operating cost or one-time rerouting fee (EUR) for the given action."""
    r = _resolve_rules(rules)
    qty_boxes = float(state.get("qty_boxes", 500.0))
    action_idx = int(action)
    if action_idx == 0:
        return round(r.wait_daily_base_cost + r.wait_daily_cost_per_box * qty_boxes, 2)
    if action_idx == 1:
        return round(r.deviate_base_fee + r.deviate_fee_per_box * qty_boxes, 2)
    return 0.0


def compute_terminal_reward(
    state: Dict[str, Any],
    action: int,
    next_state: Dict[str, Any],
    rules: Optional[ClientBusinessRules] = None,
) -> Tuple[float, float]:
    """Calculates terminal contract settlement (raw EUR, scale-invariant RL reward)."""
    r = _resolve_rules(rules)
    qty_boxes = float(next_state.get("qty_boxes", state.get("qty_boxes", 500.0)))
    econ = compute_episode_economics(qty_boxes, r)
    episode_scale = float(state.get("episode_scale", next_state.get("episode_scale", econ["episode_scale"])))
    episode_scale = max(episode_scale, MIN_EPISODE_SCALE)

    action_idx = int(action)
    if action_idx == 2:
        raw_reward = -econ["destroy_fee"]
    elif action_idx == 1:
        quality = float(next_state.get("actual_quality", 0.0))
        min_quality = float(next_state.get("min_quality_threshold", r.secondary_min_quality))
        secondary_freight = float(next_state.get("freight_value", econ["secondary_freight"]))
        if quality >= min_quality:
            raw_reward = secondary_freight * (0.70 + 0.30 * (quality / 100.0))
        else:
            raw_reward = -econ["rejection_penalty"]
    else:
        dist_remaining = float(next_state.get("distance_remaining_km", 0.0))
        quality = float(next_state.get("actual_quality", 0.0))
        min_quality = float(next_state.get("min_quality_threshold", r.primary_min_quality))
        days_in_transit = float(next_state.get("days_in_transit", 0.0))
        deadline_sla = float(next_state.get("deadline_sla_days", 0.0))
        freight_value = float(next_state.get("freight_value", econ["primary_freight"]))

        if dist_remaining <= 0.0 and quality >= min_quality:
            sla_penalty = econ["sla_daily_penalty"] * max(0.0, days_in_transit - deadline_sla)
            raw_reward = (freight_value * (quality / 100.0)) - sla_penalty
        else:
            raw_reward = -econ["rejection_penalty"]

    return round(raw_reward, 2), round(raw_reward / episode_scale, 4)


def compute_reward(
    state: Dict[str, Any],
    action: int,
    next_state: Dict[str, Any],
    done: bool = False,
    rules: Optional[ClientBusinessRules] = None,
) -> Tuple[float, float]:
    """Computes step or terminal transition reward (raw EUR, scale-invariant RL reward)."""
    r = _resolve_rules(rules)
    qty_boxes = float(next_state.get("qty_boxes", state.get("qty_boxes", 500.0)))
    econ = compute_episode_economics(qty_boxes, r)
    episode_scale = float(state.get("episode_scale", next_state.get("episode_scale", econ["episode_scale"])))
    episode_scale = max(episode_scale, MIN_EPISODE_SCALE)

    cost = compute_direct_cost(action, state, rules=r)
    action_idx = int(action)
    if done:
        raw_reward, _ = compute_terminal_reward(state, action_idx, next_state, rules=r)
        if action_idx != 2:
            raw_reward -= cost
    else:
        raw_reward = -cost
    return round(raw_reward, 2), round(raw_reward / episode_scale, 4)


def select_heuristic_action(
    state: Dict[str, Any], rules: Optional[ClientBusinessRules] = None
) -> int:
    """Deterministic domain-rule policy for primary vs. secondary buyer diversion under client rules."""
    r = _resolve_rules(rules)
    dist_remaining = float(state["distance_remaining_km"])
    temp = float(state["temperature"])
    humidity = float(state["humidity"])
    quality = float(state["actual_quality"])
    transport_v = float(state["transport_avg_velocity"])
    qty_boxes = float(state["qty_boxes"])
    days_in_transit = float(state["days_in_transit"])
    deadline_sla = float(state["deadline_sla_days"])
    primary_thresh = float(state.get("min_quality_threshold", r.primary_min_quality))
    secondary_thresh = float(state.get("secondary_min_quality", r.secondary_min_quality))

    econ = compute_episode_economics(qty_boxes, r)
    freight_value = float(state.get("freight_value", econ["primary_freight"]))

    decay = compute_decay_rate(temp, humidity)
    qual_after_1 = max(0.0, quality - decay)

    if qual_after_1 < secondary_thresh:
        return 2

    daily_cap = max(100.0, transport_v * 8.0)
    days_wait = int(np.ceil(dist_remaining / daily_cap)) if dist_remaining > 0.0 else 1

    qual_wait = max(0.0, quality - days_wait * decay)
    daily_wait_cost = econ["wait_daily_cost"]
    reroute_fee = econ["deviate_fee"]
    secondary_freight = econ["secondary_freight"]

    expected_destroy_margin = -econ["destroy_fee"]
    expected_deviate_margin = secondary_freight * (0.70 + 0.30 * (qual_after_1 / 100.0)) - reroute_fee
    if qual_wait >= primary_thresh and (days_in_transit + days_wait) < 15:
        late_days = max(0.0, (days_in_transit + days_wait) - deadline_sla)
        sla_penalty = econ["sla_daily_penalty"] * late_days
        expected_wait_margin = freight_value * (qual_wait / 100.0) - sla_penalty - daily_wait_cost * days_wait
    else:
        expected_wait_margin = -econ["rejection_penalty"] - daily_wait_cost * days_wait

    if expected_destroy_margin > max(expected_wait_margin, expected_deviate_margin):
        return 2
    if qual_wait < primary_thresh or expected_deviate_margin > expected_wait_margin:
        return 1

    return 0


def classify_episode_outcome(state_info: Dict[str, Any], history: Sequence[Dict[str, Any]]) -> str:
    """Classifies terminal episode outcome across training and evaluation."""
    last_action = history[-1].get("action_name", "") if history else ""
    quality = float(state_info.get("actual_quality", 0.0))
    min_thresh = float(state_info.get("min_quality_threshold", DEFAULT_CLIENT_RULES.primary_min_quality))

    if last_action == "DESTROY":
        return "CUT-LOSS"
    if last_action == "DEVIATE":
        return "DEVIATED" if quality >= min_thresh else "SPOILED"
    if float(state_info.get("distance_remaining_km", 0.0)) <= 0.0 and quality >= min_thresh:
        return "DELIVERED"
    if quality < min_thresh:
        return "SPOILED"
    return "TIMEOUT"


def extract_state_vector(
    data: Union[pd.Series, Dict[str, Any], np.ndarray],
    rules: Optional[ClientBusinessRules] = None,
) -> np.ndarray:
    """Extracts and normalizes the canonical 22-dimensional scale-invariant observation vector."""
    if isinstance(data, np.ndarray) and data.shape == (STATE_DIM,):
        return data.astype(np.float32)

    r = _resolve_rules(rules)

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
    min_quality_threshold = _get("min_quality_threshold", r.primary_min_quality)

    econ = compute_episode_economics(boxes, r)
    secondary_min_quality = _get("secondary_min_quality", econ["secondary_min_quality"])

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
        temp / NORM_TEMPERATURE,
        humidity / NORM_HUMIDITY,
        quality / NORM_ACTUAL_QUALITY,
        lookahead_q / NORM_ESTIMATED_ARRIVAL_QUALITY,
        min_quality_threshold / NORM_MIN_QUALITY_THRESHOLD,
        secondary_min_quality / NORM_MIN_QUALITY_THRESHOLD,
        np.clip(_get("primary_freight_ratio", econ["primary_freight_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("secondary_freight_ratio", econ["secondary_freight_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("rejection_penalty_ratio", econ["rejection_penalty_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("destroy_fee_ratio", econ["destroy_fee_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("wait_daily_cost_ratio", econ["wait_daily_cost_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("deviate_fee_ratio", econ["deviate_fee_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
        np.clip(_get("sla_daily_penalty_ratio", econ["sla_daily_penalty_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX),
    ], dtype=np.float32)


def denormalize_state_vector(vec: np.ndarray) -> Dict[str, float]:
    """Converts a normalized 22-dimensional vector back into domain values."""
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
        "temperature": round(float(vec[9] * NORM_TEMPERATURE), 1),
        "humidity": round(float(vec[10] * NORM_HUMIDITY), 1),
        "actual_quality": round(float(vec[11] * NORM_ACTUAL_QUALITY), 1),
        "estimated_arrival_quality": round(float(vec[12] * NORM_ESTIMATED_ARRIVAL_QUALITY), 1),
        "min_quality_threshold": round(float(vec[13] * NORM_MIN_QUALITY_THRESHOLD), 1),
        "secondary_min_quality": round(float(vec[14] * NORM_MIN_QUALITY_THRESHOLD), 1),
        "primary_freight_ratio": round(float(vec[15]), 4),
        "secondary_freight_ratio": round(float(vec[16]), 4),
        "rejection_penalty_ratio": round(float(vec[17]), 4),
        "destroy_fee_ratio": round(float(vec[18]), 4),
        "wait_daily_cost_ratio": round(float(vec[19]), 4),
        "deviate_fee_ratio": round(float(vec[20]), 4),
        "sla_daily_penalty_ratio": round(float(vec[21]), 4),
    }
