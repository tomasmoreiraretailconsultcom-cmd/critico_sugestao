"""
Shared Domain Module for Cold-Chain Supply Chain Decision System.
Implements the canonical Carrier Operating Gross Margin MDP with a 15-dimensional
normalized state space, realistic environmental physics, and economic settlement.
Shared across Phase 1 (offline training), Phase 2 (online simulation), and the UI dashboard.
"""

from typing import Any, Dict, Tuple, Union
import numpy as np
import pandas as pd

# Network & Action Dimensions (Shared Single Source of Truth)
STATE_DIM = 15
NUM_ACTIONS = 3
HIDDEN_DIMS = [256, 256, 256, 256, 256, 256]

# Core MDP Hyperparameters
GAMMA = 0.99
TAU = 0.005

# Checkpoint Defaults & Paths
CHECKPOINT_DIR = "checkpoints"
BEST_ACTOR_FILENAME = "best_actor.pt"
BEST_CRITIC_FILENAME = "best_critic.pt"
REPLAY_BUFFER_FILENAME = "replay_buffer.pt"

# Normalization Constants (15-D Canonical English)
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
NORM_DISRUPTION_ACTIVE = 1.0
NORM_ESTIMATED_ARRIVAL_QUALITY = 100.0

# Reward Scale Divisor
REWARD_SCALE_DIVISOR = 500.0

# Environmental Physics & Reliability Constants (Subsystem C)
NOMINAL_TEMP_SETPOINT = 1.8  # °C: Target setpoint for chilled perishables
NOMINAL_TEMP_MIN = 0.0       # °C: Lower safety boundary to prevent freezing injury
NOMINAL_TEMP_MAX = 3.5       # °C: Upper sanitary boundary before thermal drift

NOMINAL_HUMIDITY_SETPOINT = 88.5  # %: Target evaporator relative humidity
NOMINAL_HUMIDITY_MIN = 85.0       # %: Lower boundary to prevent desiccation / moisture loss
NOMINAL_HUMIDITY_MAX = 92.0       # %: Upper boundary to prevent condensation & mold

THERMAL_DRIFT_PROB = 0.04    # 4.0% daily risk of partial cooling loss / thermal drift
REEFER_BREAKDOWN_PROB = 0.01  # 1.0% daily compressor failure rate (~5.8% per 6-day delivery)

# 15-Dimensional Feature Definitions (Strict Canonical Order)
FEATURE_NAMES = [
    "month",
    "day",
    "days_in_transit",
    "deadline_sla_days",
    "timeoff_sla_days",
    "distance_remaining_km",
    "initial_distance_km",
    "transport_avg_velocity",
    "qty_boxes",
    "freight_value",
    "temperature",
    "humidity",
    "actual_quality",
    "disruption_active",
    "estimated_arrival_quality",
]

# Action Catalogs
ACTION_NAMES = {0: "WAIT", 1: "DEVIATE", 2: "DESTROY"}
ACTION_LABELS_PT = {0: "ESPERAR", 1: "DESVIAR", 2: "DESTRUIR"}
ACTION_DESCRIPTIONS = {
    0: "Proceed along planned route under standard operating protocols.",
    1: "Reroute via express alternate corridor or bypass bottleneck.",
    2: "Terminate delivery immediately and discard degraded cargo.",
}
ACTION_TO_IDX = {
    "WAIT": 0, "DEVIATE": 1, "DESTROY": 2,
    "ESPERAR": 0, "DESVIAR": 1, "DESTRUIR": 2,
    0: 0, 1: 1, 2: 2,
}


# ==============================================================================
# THERMAL & HYGROMETRIC BIOLOGICAL DECAY FUNCTION
# ==============================================================================
def compute_decay_rate(temperature: float, humidity: float) -> float:
    """
    Computes daily biological freshness decay rate (%/day)
    based on realistic thermal and hygrometric conditions:

    1. Thermal Degradation:
       - 0.0°C <= T <= 3.5°C: optimal cooling zone (1.5% / day)
       - 3.5°C < T <= 7.5°C: thermal drift / alert: 1.5 + (T - 3.5) * 1.2% / day
       - 7.5°C < T <= 18.0°C: severe thermal abuse: 6.3 + (T - 7.5) * 1.8% / day
       - T > 18.0°C: catastrophic compressor failure: 25.0% / day
       - T < 0.0°C: freezing / chilling injury: 3.0% / day

    2. Hygrometric Degradation (relative humidity H):
       - 85.0% <= H <= 92.0%: optimal humidity band (0.0% penalty)
       - H < 85.0%: desiccation / moisture loss penalty: (85.0 - H) * 0.12% / day
       - H > 92.0%: condensation / mold & fungal rot penalty: (H - 92.0) * 0.25% / day
    """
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


# ==============================================================================
# CARRIER OPERATING GROSS MARGIN ECONOMIC EQUATIONS
# ==============================================================================
def compute_freight_value(qty_boxes: Union[int, float]) -> float:
    """
    Calculates contract freight revenue tariff based strictly on cargo capacity:
    freight_value = 300.0 + (3.00 * qty_boxes)
    """
    return round(300.0 + (3.00 * float(qty_boxes)), 2)


def compute_direct_cost(action: int, state: Dict[str, Any]) -> float:
    """
    Calculates daily physical fleet operating cost spent executing the chosen action today.
    Action 0 (WAIT / Standard Drive):
      - Idle in Disruption (disruption_active == 1): cost = 30.0 EUR
      - Standard Drive: cost = 20.0 + (0.04 * qty_boxes) EUR
    Action 1 (DEVIATE / Express Bypass):
      - cost = 150.0 + 20.0 + (0.06 * qty_boxes) EUR
    Action 2 (DESTROY):
      - Terminal action settled exclusively in compute_terminal_reward (direct driving cost = 0.0 EUR).
    """
    qty_boxes = float(state.get("qty_boxes", 500.0))
    action_idx = int(action)

    if action_idx == 0:
        if int(state.get("disruption_active", 0)) == 1:
            return 30.0
        return round(20.0 + (0.04 * qty_boxes), 2)
    elif action_idx == 1:
        return round(170.0 + (0.06 * qty_boxes), 2)
    return 0.0


def compute_terminal_reward(state: Dict[str, Any], action: int, next_state: Dict[str, Any]) -> Tuple[float, float]:
    """
    Calculates contractual settlement upon trip termination (done = True):
    1. Successful Delivery Dock Arrival (distance_remaining_km <= 0 and actual_quality >= 25.0):
       sla_penalty = (30.0 + 0.15 * qty_boxes) * max(0, days_in_transit - deadline_sla_days)
       net_profit = [freight_value * (actual_quality / 100.0)] - sla_penalty
       r_terminal = net_profit / REWARD_SCALE_DIVISOR
    2. Dock Rejection / Spoiled Cargo (distance_remaining_km <= 0 and actual_quality < 25.0) or timeout:
       loss = -(500.0 + 1.50 * qty_boxes)
       r_terminal = loss / REWARD_SCALE_DIVISOR
    3. Emergency Scrapping (action == 2: DESTROY):
       - If cargo was already ruined (actual_quality < 25.0): Responsible loss cut.
         fee = -(100.0 + 0.20 * qty_boxes) => r_terminal = fee / REWARD_SCALE_DIVISOR
       - If cargo was still viable (actual_quality >= 25.0): Reckless contract breach penalty.
         penalty = -(800.0 + 2.00 * qty_boxes) => r_terminal = penalty / REWARD_SCALE_DIVISOR

    Returns: (raw_reward_euros, scaled_reward_rl)
    """
    action_idx = int(action)
    qty_boxes = float(next_state.get("qty_boxes", state.get("qty_boxes", 500.0)))

    if action_idx == 2:
        prior_quality = float(state.get("actual_quality", 100.0))
        if prior_quality < 25.0:  # Unified with dock rejection threshold
            raw_reward = -(100.0 + 0.20 * qty_boxes)
        else:
            raw_reward = -(800.0 + 2.00 * qty_boxes)
    else:
        dist_remaining = float(next_state.get("distance_remaining_km", 0.0))
        quality = float(next_state.get("actual_quality", 0.0))
        days_in_transit = float(next_state.get("days_in_transit", 0.0))
        deadline_sla = float(next_state.get("deadline_sla_days", 0.0))
        freight_value = float(next_state.get("freight_value", compute_freight_value(qty_boxes)))

        if dist_remaining <= 0.0 and quality >= 25.0:
            sla_penalty = (30.0 + 0.15 * qty_boxes) * max(0.0, days_in_transit - deadline_sla)
            net_profit = (freight_value * (quality / 100.0)) - sla_penalty
            raw_reward = net_profit
        else:
            # Reached dock spoiled (< 25.0) or timed out without delivery
            raw_reward = -(500.0 + 1.50 * qty_boxes)

    scaled_reward = raw_reward / REWARD_SCALE_DIVISOR
    return round(raw_reward, 2), round(scaled_reward, 4)


def compute_reward(state: Dict[str, Any], action: int, next_state: Dict[str, Any], done: bool = False) -> Tuple[float, float]:
    """
    Computes transition reward under the Carrier Operating Gross Margin MDP:
    - Step transition (done = False): r_step = -direct_cost / REWARD_SCALE_DIVISOR
    - Terminal transition (done = True): r_terminal = (settlement - direct_cost) / REWARD_SCALE_DIVISOR
      (Action 2: DESTROY skips direct_cost since scrapping fee covers disposal).
    Returns: (raw_reward_euros, scaled_reward_rl)
    """
    cost = compute_direct_cost(action, state)
    action_idx = int(action)

    if done:
        raw_term, _ = compute_terminal_reward(state, action_idx, next_state)
        if action_idx != 2:
            raw_term -= cost
        return round(raw_term, 2), round(raw_term / REWARD_SCALE_DIVISOR, 4)

    raw_reward = -cost
    return round(raw_reward, 2), round(raw_reward / REWARD_SCALE_DIVISOR, 4)


# ==============================================================================
# STATE EXTRACTION & NORMALIZATION (STRICT 15-D)
# ==============================================================================
def extract_state_vector(data: Union[pd.Series, Dict[str, Any], np.ndarray]) -> np.ndarray:
    """
    Extracts and normalizes the canonical 15-dimensional observation vector:
    1. month (12.0)
    2. day (31.0)
    3. days_in_transit (15.0)
    4. deadline_sla_days (15.0)
    5. timeoff_sla_days (10.0, clip [-1.5, 1.5])
    6. distance_remaining_km (2500.0)
    7. initial_distance_km (2500.0)
    8. transport_avg_velocity (100.0)
    9. qty_boxes (1200.0)
    10. freight_value (5000.0)
    11. temperature (40.0)
    12. humidity (100.0)
    13. actual_quality (100.0)
    14. disruption_active (1.0)
    15. estimated_arrival_quality (100.0)
    """
    if isinstance(data, np.ndarray) and data.shape == (STATE_DIM,):
        return data.astype(np.float32)

    def _get(key, default=0.0):
        if isinstance(data, (dict, pd.Series)):
            if key in data and data[key] is not None and not pd.isna(data[key]):
                try:
                    return float(data[key])
                except (ValueError, TypeError):
                    pass
        return default

    month = _get("month", 6.0)
    day = _get("day", 15.0)
    days_transit = _get("days_in_transit", 0.0)
    deadline_sla = _get("deadline_sla_days", 5.0)
    dist_remaining = _get("distance_remaining_km", 1000.0)
    dist_initial = _get("initial_distance_km", max(dist_remaining, 1000.0))
    transport_v = _get("transport_avg_velocity", 50.0)
    boxes = _get("qty_boxes", 500.0)
    freight_val = _get("freight_value", compute_freight_value(boxes))
    temp = _get("temperature", NOMINAL_TEMP_SETPOINT)
    humidity = _get("humidity", NOMINAL_HUMIDITY_SETPOINT)
    quality = _get("actual_quality", 95.0)
    disruption = _get("disruption_active", 0.0)

    daily_capacity = max(100.0, transport_v * 8.0)

    if "timeoff_sla_days" in data:
        timeoff = _get("timeoff_sla_days", 1.0)
    else:
        days_needed = int(np.ceil(dist_remaining / daily_capacity)) if dist_remaining > 0 else 0
        timeoff = (deadline_sla - days_transit) - days_needed

    if "estimated_arrival_quality" in data:
        lookahead_q = _get("estimated_arrival_quality", quality)
    else:
        days_needed = int(np.ceil(dist_remaining / daily_capacity)) if dist_remaining > 0 else 0
        decay_rate = compute_decay_rate(temp, humidity)
        lookahead_q = max(0.0, quality - (days_needed * decay_rate))

    return np.array([
        month / NORM_MONTH,
        day / NORM_DAY,
        days_transit / NORM_DAYS_IN_TRANSIT,
        deadline_sla / NORM_DEADLINE_SLA,
        np.clip(timeoff / NORM_TIMEOFF_SLA, CLIP_TIMEOFF_MIN, CLIP_TIMEOFF_MAX),
        dist_remaining / NORM_DISTANCE_KM,
        dist_initial / NORM_INITIAL_DISTANCE_KM,
        transport_v / NORM_TRANSPORT_AVG_VELOCITY,
        boxes / NORM_QTY_BOXES,
        freight_val / NORM_FREIGHT_VALUE,
        temp / NORM_TEMPERATURE,
        humidity / NORM_HUMIDITY,
        quality / NORM_ACTUAL_QUALITY,
        float(disruption),
        lookahead_q / NORM_ESTIMATED_ARRIVAL_QUALITY,
    ], dtype=np.float32)


def denormalize_state_vector(vec: np.ndarray) -> Dict[str, float]:
    """Converts a normalized 15-dimensional vector back into human-readable domain values."""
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
        "disruption_active": int(round(float(vec[13]))),
        "estimated_arrival_quality": round(float(vec[14] * NORM_ESTIMATED_ARRIVAL_QUALITY), 1),
    }
