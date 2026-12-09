"""
Shared Domain Module for Supply Chain Advisor AI Agent.
Implements the canonical Context-Conditioned Carrier Operating Gross Margin MDP
with a 26-dimensional scale-invariant normalized state space, environmental physics,
variable per-client business constraints, and economic settlement.
"""

from dataclasses import asdict, dataclass
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Network & Action Dimensions (Shared Single Source of Truth)
STATE_DIM = 26
NUM_ACTIONS = 3

# Core MDP & Checkpoint Constants
GAMMA = 0.97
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
CLIP_MARGIN_MIN = -1.0
CLIP_MARGIN_MAX = 1.0
CLIP_PROJECTED_RATIO_MIN = -2.0
CLIP_PROJECTED_RATIO_MAX = 1.0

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
    """Samples diverse client business constraints across 5 regimes for universal RL training."""
    regime = float(rng.random())

    # 1. Named Presets (10%: 6% Default, 4% Fruit Retail)
    if regime < 0.06:
        return DEFAULT_CLIENT_RULES
    if regime < 0.10:
        return CLIENT_PRESETS["Fruit Retail"]

    def _split_base_and_box(total_at_ref: float, ref_boxes: float = 600.0, max_base_frac: float = 0.5) -> Tuple[float, float]:
        if total_at_ref <= 0.0:
            return 0.0, 0.0
        base_frac = float(rng.uniform(0.0, max_base_frac))
        base_fee = total_at_ref * base_frac
        per_box = (total_at_ref * (1.0 - base_frac)) / ref_boxes
        return round(base_fee, 2), round(per_box, 4)

    # 2. Realistic Commercial Carrier (20%)
    if regime < 0.30:
        primary_margin = float(np.exp(rng.uniform(np.log(0.5), np.log(100.0))))
        primary_base = primary_margin * float(rng.uniform(50.0, 150.0))

        secondary_margin = primary_margin * float(rng.uniform(0.20, 0.85))
        secondary_base = primary_base * float(rng.uniform(0.15, 0.65))

        wait_cost_per_box = primary_margin * float(rng.uniform(0.005, 0.035))
        wait_base_cost = primary_base * float(rng.uniform(0.02, 0.14))

        deviate_fee_per_box = primary_margin * float(rng.uniform(0.008, 0.06))
        deviate_base_fee = primary_base * float(rng.uniform(0.20, 0.90))

        destroy_fee_per_box = primary_margin * float(rng.uniform(0.02, 0.18))
        destroy_base_fee = primary_base * float(rng.uniform(0.15, 0.70))

        rejection_pen_per_box = primary_margin * float(rng.uniform(0.20, 1.40))
        rejection_base_pen = primary_base * float(rng.uniform(0.50, 2.50))

        sla_pen_per_box = primary_margin * float(rng.uniform(0.02, 0.18))
        sla_base_pen = primary_base * float(rng.uniform(0.04, 0.35))

        primary_min_q = round(float(rng.uniform(45.0, 92.0)), 1)
        secondary_min_q = round(float(rng.uniform(5.0, min(60.0, primary_min_q - 10.0))), 1)

        return ClientBusinessRules(
            name="Randomized Client (Commercial)",
            primary_base_fee=round(primary_base, 2),
            primary_margin_per_box=round(primary_margin, 4),
            secondary_base_fee=round(secondary_base, 2),
            secondary_margin_per_box=round(secondary_margin, 4),
            wait_daily_base_cost=round(wait_base_cost, 2),
            wait_daily_cost_per_box=round(wait_cost_per_box, 4),
            deviate_base_fee=round(deviate_base_fee, 2),
            deviate_fee_per_box=round(deviate_fee_per_box, 4),
            destroy_base_fee=round(destroy_base_fee, 2),
            destroy_fee_per_box=round(destroy_fee_per_box, 4),
            rejection_base_penalty=round(rejection_base_pen, 2),
            rejection_penalty_per_box=round(rejection_pen_per_box, 4),
            sla_late_base_penalty=round(sla_base_pen, 2),
            sla_late_penalty_per_box=round(sla_pen_per_box, 4),
            primary_min_quality=primary_min_q,
            secondary_min_quality=secondary_min_q,
        )

    # 3. Inverted / Competitive Secondary Margin (20%)
    if regime < 0.50:
        sec_scale = float(np.exp(rng.uniform(np.log(1.0), np.log(100.0))))
        primary_margin = sec_scale * float(rng.uniform(0.05, 1.05))
        secondary_margin = sec_scale * float(rng.uniform(0.95, 2.0))
        primary_base = primary_margin * float(rng.uniform(10.0, 140.0))
        secondary_base = secondary_margin * float(rng.uniform(20.0, 150.0))

        ref_boxes = 600.0
        sec_freight_ref = secondary_base + secondary_margin * ref_boxes
        pri_freight_ref = primary_base + primary_margin * ref_boxes
        max_freight_ref = max(sec_freight_ref, pri_freight_ref)

        deviate_base_fee, deviate_fee_per_box = _split_base_and_box(
            sec_freight_ref * float(rng.uniform(0.0, 0.90)), ref_boxes=ref_boxes
        )
        wait_base_cost, wait_cost_per_box = _split_base_and_box(
            max_freight_ref * float(rng.uniform(0.005, 0.08)), ref_boxes=ref_boxes
        )
        destroy_base_fee, destroy_fee_per_box = _split_base_and_box(
            max_freight_ref * float(rng.uniform(0.02, 0.30)), ref_boxes=ref_boxes
        )
        rejection_base_pen, rejection_pen_per_box = _split_base_and_box(
            max_freight_ref * float(rng.uniform(0.10, 1.50)), ref_boxes=ref_boxes
        )
        sla_base_pen, sla_pen_per_box = _split_base_and_box(
            max_freight_ref * float(rng.uniform(0.01, 0.25)), ref_boxes=ref_boxes
        )
        primary_min_q = round(float(rng.uniform(30.0, 95.0)), 1)
        secondary_min_q = round(float(rng.uniform(5.0, 70.0)), 1)

        return ClientBusinessRules(
            name="Randomized Client (Competitive Secondary)",
            primary_base_fee=round(primary_base, 2),
            primary_margin_per_box=round(primary_margin, 4),
            secondary_base_fee=round(secondary_base, 2),
            secondary_margin_per_box=round(secondary_margin, 4),
            wait_daily_base_cost=wait_base_cost,
            wait_daily_cost_per_box=wait_cost_per_box,
            deviate_base_fee=deviate_base_fee,
            deviate_fee_per_box=deviate_fee_per_box,
            destroy_base_fee=destroy_base_fee,
            destroy_fee_per_box=destroy_fee_per_box,
            rejection_base_penalty=rejection_base_pen,
            rejection_penalty_per_box=rejection_pen_per_box,
            sla_late_base_penalty=sla_base_pen,
            sla_late_penalty_per_box=sla_pen_per_box,
            primary_min_quality=primary_min_q,
            secondary_min_quality=secondary_min_q,
        )

    # 4. Targeted Cost / Penalty / Threshold Stress Regimes (20%)
    if regime < 0.70:
        ref_boxes = 600.0
        pri_scale = float(np.exp(rng.uniform(np.log(300.0), np.log(25000.0))))
        pri_base, pri_box = _split_base_and_box(pri_scale, ref_boxes=ref_boxes)
        sec_base, sec_box = _split_base_and_box(pri_scale * float(rng.uniform(0.25, 1.10)), ref_boxes=ref_boxes)
        wait_base, wait_box = _split_base_and_box(pri_scale * float(rng.uniform(0.005, 0.04)), ref_boxes=ref_boxes)
        dev_base, dev_box = _split_base_and_box(pri_scale * float(rng.uniform(0.02, 0.15)), ref_boxes=ref_boxes)
        des_base, des_box = _split_base_and_box(pri_scale * float(rng.uniform(0.03, 0.25)), ref_boxes=ref_boxes)
        rej_base, rej_box = _split_base_and_box(pri_scale * float(rng.uniform(0.30, 1.40)), ref_boxes=ref_boxes)
        sla_base, sla_box = _split_base_and_box(pri_scale * float(rng.uniform(0.02, 0.15)), ref_boxes=ref_boxes)
        primary_min_q = round(float(rng.uniform(45.0, 90.0)), 1)
        secondary_min_q = round(float(rng.uniform(10.0, min(55.0, primary_min_q))), 1)

        stress = int(rng.integers(0, 5))
        if stress == 0:
            # High WAIT daily cost
            wait_base, wait_box = _split_base_and_box(pri_scale * float(rng.uniform(0.15, 1.0)), ref_boxes=ref_boxes)
        elif stress == 1:
            # High DEVIATE fee
            sec_ref = sec_base + sec_box * ref_boxes
            dev_base, dev_box = _split_base_and_box(sec_ref * float(rng.uniform(0.50, 2.50)), ref_boxes=ref_boxes)
        elif stress == 2:
            # High DESTROY fee / Low or zero rejection penalty
            if rng.random() < 0.40:
                rej_base, rej_box = 0.0, 0.0
                des_base, des_box = _split_base_and_box(pri_scale * float(rng.uniform(0.10, 1.0)), ref_boxes=ref_boxes)
            else:
                rej_ref = pri_scale * float(rng.uniform(0.05, 0.40))
                rej_base, rej_box = _split_base_and_box(rej_ref, ref_boxes=ref_boxes)
                des_base, des_box = _split_base_and_box(rej_ref * float(rng.uniform(1.10, 4.0)), ref_boxes=ref_boxes)
        elif stress == 3:
            # High SLA late penalty
            sla_base, sla_box = _split_base_and_box(pri_scale * float(rng.uniform(0.25, 1.50)), ref_boxes=ref_boxes)
        else:
            # Extreme / Inverted quality thresholds
            q_case = int(rng.integers(0, 3))
            if q_case == 0:
                primary_min_q = round(float(rng.uniform(82.0, 95.0)), 1)
                secondary_min_q = round(float(rng.uniform(5.0, 40.0)), 1)
            elif q_case == 1:
                primary_min_q = round(float(rng.uniform(30.0, 55.0)), 1)
                secondary_min_q = round(float(rng.uniform(5.0, 30.0)), 1)
            else:
                primary_min_q = round(float(rng.uniform(30.0, 65.0)), 1)
                secondary_min_q = round(float(rng.uniform(primary_min_q, 70.0)), 1)

        return ClientBusinessRules(
            name="Randomized Client (Stress)",
            primary_base_fee=pri_base,
            primary_margin_per_box=pri_box,
            secondary_base_fee=sec_base,
            secondary_margin_per_box=sec_box,
            wait_daily_base_cost=wait_base,
            wait_daily_cost_per_box=wait_box,
            deviate_base_fee=dev_base,
            deviate_fee_per_box=dev_box,
            destroy_base_fee=des_base,
            destroy_fee_per_box=des_box,
            rejection_base_penalty=rej_base,
            rejection_penalty_per_box=rej_box,
            sla_late_base_penalty=sla_base,
            sla_late_penalty_per_box=sla_box,
            primary_min_quality=primary_min_q,
            secondary_min_quality=secondary_min_q,
        )

    # 5. Fully Independent 7-D Constraint Sampling (30%)
    ref_boxes = 600.0
    scale = float(np.exp(rng.uniform(np.log(200.0), np.log(50000.0))))

    def _sample_ratio(allow_zero: bool) -> float:
        p = float(rng.random())
        if allow_zero and p < 0.15:
            return 0.0
        if p < (0.50 if not allow_zero else 0.575):
            return float(rng.uniform(0.02, 1.0))
        return float(np.exp(rng.uniform(np.log(0.002), np.log(1.0))))

    u_pri = max(0.01, _sample_ratio(allow_zero=False))
    u_sec = max(0.01, _sample_ratio(allow_zero=False))
    u_rej = _sample_ratio(allow_zero=True)
    u_des = _sample_ratio(allow_zero=True)
    u_wait = _sample_ratio(allow_zero=True)
    u_dev = _sample_ratio(allow_zero=True)
    u_sla = _sample_ratio(allow_zero=True)

    pri_base, pri_box = _split_base_and_box(scale * u_pri, ref_boxes=ref_boxes)
    sec_base, sec_box = _split_base_and_box(scale * u_sec, ref_boxes=ref_boxes)
    rej_base, rej_box = _split_base_and_box(scale * u_rej, ref_boxes=ref_boxes)
    des_base, des_box = _split_base_and_box(scale * u_des, ref_boxes=ref_boxes)
    wait_base, wait_box = _split_base_and_box(scale * u_wait, ref_boxes=ref_boxes)
    dev_base, dev_box = _split_base_and_box(scale * u_dev, ref_boxes=ref_boxes)
    sla_base, sla_box = _split_base_and_box(scale * u_sla, ref_boxes=ref_boxes)

    return ClientBusinessRules(
        name="Randomized Client (Independent)",
        primary_base_fee=pri_base,
        primary_margin_per_box=max(0.01, pri_box),
        secondary_base_fee=sec_base,
        secondary_margin_per_box=max(0.01, sec_box),
        wait_daily_base_cost=wait_base,
        wait_daily_cost_per_box=wait_box,
        deviate_base_fee=dev_base,
        deviate_fee_per_box=dev_box,
        destroy_base_fee=des_base,
        destroy_fee_per_box=des_box,
        rejection_base_penalty=rej_base,
        rejection_penalty_per_box=rej_box,
        sla_late_base_penalty=sla_base,
        sla_late_penalty_per_box=sla_box,
        primary_min_quality=round(float(rng.uniform(30.0, 95.0)), 1),
        secondary_min_quality=round(float(rng.uniform(5.0, 70.0)), 1),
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
    "primary_quality_margin", "secondary_quality_margin",
    "projected_wait_ratio", "projected_deviate_ratio",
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


def compute_action_projections(
    distance_remaining_km: float,
    transport_avg_velocity: float,
    deadline_sla_days: float,
    days_in_transit: float,
    temperature: float,
    humidity: float,
    actual_quality: float,
    min_quality_threshold: float,
    secondary_min_quality: float,
    primary_freight_ratio: float,
    secondary_freight_ratio: float,
    rejection_penalty_ratio: float,
    wait_daily_cost_ratio: float,
    deviate_fee_ratio: float,
    sla_daily_penalty_ratio: float,
) -> Dict[str, float]:
    """Computes zero-leakage deterministic quality margins and projected relative action returns."""
    daily_cap = max(100.0, float(transport_avg_velocity) * 8.0)
    days_needed = int(np.ceil(distance_remaining_km / daily_cap)) if distance_remaining_km > 0.0 else 0
    days_wait = max(1, days_needed)
    decay = compute_decay_rate(temperature, humidity)
    qual_after_1 = max(0.0, float(actual_quality) - decay)
    est_arrival_q = max(0.0, float(actual_quality) - days_needed * decay)
    qual_wait = max(0.0, float(actual_quality) - days_wait * decay)

    primary_q_margin = float(
        np.clip((est_arrival_q - min_quality_threshold) / 100.0, CLIP_MARGIN_MIN, CLIP_MARGIN_MAX)
    )
    secondary_q_margin = float(
        np.clip((qual_after_1 - secondary_min_quality) / 100.0, CLIP_MARGIN_MIN, CLIP_MARGIN_MAX)
    )

    if qual_after_1 >= secondary_min_quality:
        proj_deviate = secondary_freight_ratio * (0.70 + 0.30 * (qual_after_1 / 100.0)) - deviate_fee_ratio
    else:
        proj_deviate = -rejection_penalty_ratio - deviate_fee_ratio

    if qual_wait >= min_quality_threshold and (days_in_transit + days_wait) <= 15.0:
        late_days = max(0.0, (days_in_transit + days_wait) - deadline_sla_days)
        proj_wait = (
            primary_freight_ratio * (qual_wait / 100.0)
            - sla_daily_penalty_ratio * late_days
            - wait_daily_cost_ratio * days_wait
        )
    else:
        days_to_fail = min(days_wait, max(1, int(15 - days_in_transit)))
        proj_wait = -rejection_penalty_ratio - wait_daily_cost_ratio * days_to_fail

    return {
        "primary_quality_margin": round(primary_q_margin, 4),
        "secondary_quality_margin": round(secondary_q_margin, 4),
        "projected_wait_ratio": round(float(np.clip(proj_wait, CLIP_PROJECTED_RATIO_MIN, CLIP_PROJECTED_RATIO_MAX)), 6),
        "projected_deviate_ratio": round(float(np.clip(proj_deviate, CLIP_PROJECTED_RATIO_MIN, CLIP_PROJECTED_RATIO_MAX)), 6),
    }


def compute_decision_cost_breakdown(
    state: Dict[str, Any],
    rules: Optional[ClientBusinessRules] = None,
    expected_eur: Optional[Dict[str, float]] = None,
    probabilities: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Computes per-action Euro cost, penalty exposure, revenue, and net margin breakdown for supervisors."""
    r = _resolve_rules(rules)
    qty_boxes = float(state.get("qty_boxes", 500.0))
    dist_remaining = float(state.get("distance_remaining_km", 0.0))
    transport_v = float(state.get("transport_avg_velocity", 50.0))
    days_in_transit = float(state.get("days_in_transit", 0.0))
    deadline_sla = float(state.get("deadline_sla_days", 5.0))
    temp = float(state.get("temperature", NOMINAL_TEMP_SETPOINT))
    humidity = float(state.get("humidity", NOMINAL_HUMIDITY_SETPOINT))
    actual_quality = float(state.get("actual_quality", 100.0))
    min_quality_threshold = float(state.get("min_quality_threshold", r.primary_min_quality))
    secondary_min_quality = float(state.get("secondary_min_quality", r.secondary_min_quality))

    econ = compute_episode_economics(qty_boxes, r)
    freight_primary = float(state.get("freight_value", econ["primary_freight"]))

    daily_cap = max(100.0, transport_v * 8.0)
    days_needed = int(np.ceil(dist_remaining / daily_cap)) if dist_remaining > 0.0 else 0
    days_wait = max(1, days_needed)
    decay = compute_decay_rate(temp, humidity)
    qual_after_1 = max(0.0, actual_quality - decay)
    qual_wait = max(0.0, actual_quality - days_wait * decay)

    # 0: WAIT
    if qual_wait >= min_quality_threshold and (days_in_transit + days_wait) <= 15.0:
        wait_direct = round(econ["wait_daily_cost"] * days_wait, 2)
        late_days = max(0.0, (days_in_transit + days_wait) - deadline_sla)
        wait_penalty = round(econ["sla_daily_penalty"] * late_days, 2)
        wait_rev = round(freight_primary * (qual_wait / 100.0), 2)
        wait_viable = True
        if late_days > 0:
            wait_note = f"{days_wait}d transit ({econ['wait_daily_cost']:,.0f} €/d) + {late_days:.0f}d SLA late penalty"
        else:
            wait_note = (
                f"{days_wait}d transit ({econ['wait_daily_cost']:,.0f} €/d); "
                f"rejection risk -{econ['rejection_penalty']:,.0f} € if < {min_quality_threshold:.0f}%"
            )
    else:
        days_to_fail = min(days_wait, max(1, int(15 - days_in_transit)))
        wait_direct = round(econ["wait_daily_cost"] * days_to_fail, 2)
        wait_penalty = round(econ["rejection_penalty"], 2)
        wait_rev = 0.0
        wait_viable = False
        if (days_in_transit + days_wait) > 15.0:
            wait_note = f"{days_to_fail}d transit + dock rejection (timeout > 15d)"
        else:
            wait_note = f"{days_to_fail}d transit + dock rejection (est. {qual_wait:.1f}% < {min_quality_threshold:.0f}%)"

    # 1: DEVIATE
    dev_direct = round(econ["deviate_fee"], 2)
    if qual_after_1 >= secondary_min_quality:
        dev_penalty = 0.0
        dev_rev = round(econ["secondary_freight"] * (0.70 + 0.30 * (qual_after_1 / 100.0)), 2)
        dev_viable = True
        dev_note = f"One-time reroute fee; passes secondary floor ({qual_after_1:.1f}% >= {secondary_min_quality:.0f}%)"
    else:
        dev_penalty = round(econ["rejection_penalty"], 2)
        dev_rev = 0.0
        dev_viable = False
        dev_note = f"Reroute fee + rejection (next-day {qual_after_1:.1f}% < {secondary_min_quality:.0f}%)"

    # 2: DESTROY
    des_direct = round(econ["destroy_fee"], 2)
    des_penalty = 0.0
    des_rev = 0.0
    des_viable = True
    des_note = f"Disposal fee (cut-loss; avoids -{econ['rejection_penalty']:,.0f} € rejection)"

    raw_specs = [
        (0, ACTION_NAMES[0], wait_direct, wait_penalty, wait_rev, wait_viable, wait_note),
        (1, ACTION_NAMES[1], dev_direct, dev_penalty, dev_rev, dev_viable, dev_note),
        (2, ACTION_NAMES[2], des_direct, des_penalty, des_rev, des_viable, des_note),
    ]

    items: List[Dict[str, Any]] = []
    for idx, name, direct_c, pen_c, rev, viable, note in raw_specs:
        total_c = round(direct_c + pen_c, 2)
        proj_net = round(rev - total_c, 2)
        prob_val = probabilities.get(name) if probabilities is not None else None
        critic_val = expected_eur.get(name) if expected_eur is not None else None
        items.append({
            "action_idx": idx,
            "action_name": name,
            "prob_pct": round(float(prob_val) * 100.0, 1) if prob_val is not None else None,
            "direct_cost_eur": direct_c,
            "penalty_cost_eur": pen_c,
            "total_cost_eur": total_c,
            "expected_revenue_eur": rev,
            "projected_net_eur": proj_net,
            "critic_net_eur": round(float(critic_val), 2) if critic_val is not None else None,
            "opportunity_cost_eur": 0.0,
            "viable": viable,
            "cost_note": note,
        })

    best_net = max(item["projected_net_eur"] for item in items)
    for item in items:
        item["opportunity_cost_eur"] = round(item["projected_net_eur"] - best_net, 2)

    return items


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
        max(
            primary_freight,
            secondary_freight,
            rejection_penalty,
            destroy_fee,
            deviate_fee,
            wait_daily_cost,
            sla_daily_penalty,
            MIN_EPISODE_SCALE,
        ),
        2,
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
    """Deterministic domain-rule policy for primary vs. secondary buyer diversion under client constraints."""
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

    daily_cap = max(100.0, transport_v * 8.0)
    days_wait = int(np.ceil(dist_remaining / daily_cap)) if dist_remaining > 0.0 else 1

    qual_wait = max(0.0, quality - days_wait * decay)
    daily_wait_cost = econ["wait_daily_cost"]
    reroute_fee = econ["deviate_fee"]
    secondary_freight = econ["secondary_freight"]

    expected_destroy_margin = -econ["destroy_fee"]
    if qual_after_1 >= secondary_thresh:
        expected_deviate_margin = secondary_freight * (0.70 + 0.30 * (qual_after_1 / 100.0)) - reroute_fee
    else:
        expected_deviate_margin = -econ["rejection_penalty"] - reroute_fee

    if qual_wait >= primary_thresh and (days_in_transit + days_wait) <= 15:
        late_days = max(0.0, (days_in_transit + days_wait) - deadline_sla)
        sla_penalty = econ["sla_daily_penalty"] * late_days
        expected_wait_margin = freight_value * (qual_wait / 100.0) - sla_penalty - daily_wait_cost * days_wait
    else:
        days_to_fail = min(days_wait, max(1, int(15 - days_in_transit)))
        expected_wait_margin = -econ["rejection_penalty"] - daily_wait_cost * days_to_fail

    return int(np.argmax([expected_wait_margin, expected_deviate_margin, expected_destroy_margin]))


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
    """Extracts and normalizes the canonical 26-dimensional scale-invariant observation vector."""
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

    p_fr = float(np.clip(_get("primary_freight_ratio", econ["primary_freight_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    s_fr = float(np.clip(_get("secondary_freight_ratio", econ["secondary_freight_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    rej_r = float(np.clip(_get("rejection_penalty_ratio", econ["rejection_penalty_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    des_r = float(np.clip(_get("destroy_fee_ratio", econ["destroy_fee_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    wait_r = float(np.clip(_get("wait_daily_cost_ratio", econ["wait_daily_cost_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    dev_r = float(np.clip(_get("deviate_fee_ratio", econ["deviate_fee_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))
    sla_r = float(np.clip(_get("sla_daily_penalty_ratio", econ["sla_daily_penalty_ratio"]), 0.0, CLIP_ECONOMIC_RATIO_MAX))

    proj = compute_action_projections(
        distance_remaining_km=dist_remaining,
        transport_avg_velocity=transport_v,
        deadline_sla_days=deadline_sla,
        days_in_transit=days_transit,
        temperature=temp,
        humidity=humidity,
        actual_quality=quality,
        min_quality_threshold=min_quality_threshold,
        secondary_min_quality=secondary_min_quality,
        primary_freight_ratio=p_fr,
        secondary_freight_ratio=s_fr,
        rejection_penalty_ratio=rej_r,
        wait_daily_cost_ratio=wait_r,
        deviate_fee_ratio=dev_r,
        sla_daily_penalty_ratio=sla_r,
    )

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
        p_fr,
        s_fr,
        rej_r,
        des_r,
        wait_r,
        dev_r,
        sla_r,
        float(np.clip(_get("primary_quality_margin", proj["primary_quality_margin"]), CLIP_MARGIN_MIN, CLIP_MARGIN_MAX)),
        float(np.clip(_get("secondary_quality_margin", proj["secondary_quality_margin"]), CLIP_MARGIN_MIN, CLIP_MARGIN_MAX)),
        float(np.clip(_get("projected_wait_ratio", proj["projected_wait_ratio"]), CLIP_PROJECTED_RATIO_MIN, CLIP_PROJECTED_RATIO_MAX)),
        float(np.clip(_get("projected_deviate_ratio", proj["projected_deviate_ratio"]), CLIP_PROJECTED_RATIO_MIN, CLIP_PROJECTED_RATIO_MAX)),
    ], dtype=np.float32)


def denormalize_state_vector(vec: np.ndarray) -> Dict[str, float]:
    """Converts a normalized 26-dimensional vector back into domain values."""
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
        "primary_quality_margin": round(float(vec[22]), 4),
        "secondary_quality_margin": round(float(vec[23]), 4),
        "projected_wait_ratio": round(float(vec[24]), 4),
        "projected_deviate_ratio": round(float(vec[25]), 4),
    }
