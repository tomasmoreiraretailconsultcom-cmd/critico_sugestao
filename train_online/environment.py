"""
Cold-Chain Logistics Digital Twin MDP Environment (Phase 2).
Simulates cargo transit with thermal/humidity physics, road disruptions,
variable per-client business constraints, and scale-invariant SLA settlement.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from domain import (
    ACTION_NAMES,
    DEFAULT_CLIENT_RULES,
    NOMINAL_HUMIDITY_MAX,
    NOMINAL_HUMIDITY_MIN,
    NOMINAL_HUMIDITY_SETPOINT,
    NOMINAL_TEMP_MAX,
    NOMINAL_TEMP_MIN,
    NOMINAL_TEMP_SETPOINT,
    REEFER_BREAKDOWN_PROB,
    SECONDARY_ROUTE_DIST_MAX_KM,
    SECONDARY_ROUTE_DIST_MIN_KM,
    THERMAL_DRIFT_PROB,
    ClientBusinessRules,
    compute_action_projections,
    compute_decay_rate,
    compute_derived_features,
    compute_episode_economics,
    compute_freight_value,
    compute_reward,
    compute_secondary_freight_value,
    extract_state_vector,
    sample_random_client_rules,
)


class DeliveryEnvironment:
    """Lightweight Cold-Chain Logistics Digital Twin with variable client business constraints."""

    def __init__(
        self,
        max_transit_days: int = 15,
        reefer_breakdown_prob: float = REEFER_BREAKDOWN_PROB,
        thermal_drift_prob: float = THERMAL_DRIFT_PROB,
        seed: Optional[int] = 42,
        client_rules: Optional[ClientBusinessRules] = None,
        randomize_client: bool = False,
    ):
        self.max_transit_days = max_transit_days
        self.reefer_breakdown_prob = reefer_breakdown_prob
        self.thermal_drift_prob = thermal_drift_prob
        self.rng = np.random.default_rng(seed)
        self.default_rules: ClientBusinessRules = client_rules or DEFAULT_CLIENT_RULES
        self.active_rules: ClientBusinessRules = self.default_rules
        self.randomize_client: bool = bool(randomize_client)
        self.current_state: Dict[str, Any] = {}
        self.is_done: bool = False
        self.history: list = []

    def _sample_uniform(self, low: float, high: float, decimals: int = 1) -> float:
        return round(float(self.rng.uniform(low, high)), decimals)

    def set_client_rules(self, rules: ClientBusinessRules) -> Dict[str, Any]:
        """Updates active client business constraints live and refreshes economic state features."""
        self.default_rules = rules
        self.active_rules = rules
        if self.current_state:
            self._update_economic_features()
            self._update_derived_features()
        return dict(self.current_state)

    def reset(
        self,
        seed: Optional[int] = None,
        order_dict: Optional[Dict[str, Any]] = None,
        client_rules: Optional[ClientBusinessRules] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment and returns (observation_vector, state_dict)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if client_rules is not None:
            self.active_rules = client_rules
        elif self.randomize_client:
            self.active_rules = sample_random_client_rules(self.rng)
        else:
            self.active_rules = self.default_rules

        base = dict(order_dict) if order_dict is not None else self._generate_synthetic_order()
        dist_total = float(
            base.get(
                "initial_distance_km",
                base.get("distance_remaining_km", self._sample_uniform(800.0, 2000.0)),
            )
        )
        boxes = int(base.get("qty_boxes", self.rng.choice([200, 400, 600, 800, 1000])))

        self.current_state = {
            "order_id": base.get("order_id", f"ORD_{self.rng.integers(10000, 99999)}"),
            "client_name": self.active_rules.name,
            "step_day": int(base.get("step_day", 1)),
            "month": int(base.get("month", self.rng.integers(1, 13))),
            "day": int(base.get("day", self.rng.integers(1, 29))),
            "days_in_transit": int(base.get("days_in_transit", 0)),
            "deadline_sla_days": int(base.get("deadline_sla_days", self.rng.integers(4, 9))),
            "initial_distance_km": dist_total,
            "distance_remaining_km": float(base.get("distance_remaining_km", dist_total)),
            "transport_avg_velocity": float(
                base.get("transport_avg_velocity", self.rng.choice([40.0, 50.0, 65.0, 75.0]))
            ),
            "qty_boxes": boxes,
            "freight_value": float(base.get("freight_value", compute_freight_value(boxes, self.active_rules))),
            "temperature": float(
                base.get("temperature", self._sample_uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX))
            ),
            "humidity": float(
                base.get("humidity", self._sample_uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX))
            ),
            "actual_quality": float(base.get("actual_quality", self._sample_uniform(94.0, 99.5))),
            "min_quality_threshold": float(base.get("min_quality_threshold", self.active_rules.primary_min_quality)),
            "secondary_min_quality": float(base.get("secondary_min_quality", self.active_rules.secondary_min_quality)),
            "is_deviated": int(base.get("is_deviated", 0)),
        }

        self._update_economic_features()
        self._update_derived_features()
        self.is_done = False
        self.history = []
        return extract_state_vector(self.current_state, rules=self.active_rules), dict(self.current_state)

    def sync_state(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Applies external state overrides, recomputes economic and derived features, and returns a copy."""
        self.current_state.update(overrides)
        self._update_economic_features()
        self._update_derived_features()
        return dict(self.current_state)

    def _update_economic_features(self) -> None:
        """Refreshes episode_scale, active freight_value, thresholds, and dimensionless ratios."""
        s = self.current_state
        r = self.active_rules
        boxes = float(s.get("qty_boxes", 500.0))
        econ = compute_episode_economics(boxes, r)
        is_deviated = int(s.get("is_deviated", 0))

        s["client_name"] = r.name
        s["freight_value"] = econ["secondary_freight"] if is_deviated else econ["primary_freight"]
        s["min_quality_threshold"] = float(r.secondary_min_quality if is_deviated else r.primary_min_quality)
        s["secondary_min_quality"] = float(r.secondary_min_quality)
        s["episode_scale"] = econ["episode_scale"]
        s["primary_freight_ratio"] = econ["primary_freight_ratio"]
        s["secondary_freight_ratio"] = econ["secondary_freight_ratio"]
        s["rejection_penalty_ratio"] = econ["rejection_penalty_ratio"]
        s["destroy_fee_ratio"] = econ["destroy_fee_ratio"]
        s["wait_daily_cost_ratio"] = econ["wait_daily_cost_ratio"]
        s["deviate_fee_ratio"] = econ["deviate_fee_ratio"]
        s["sla_daily_penalty_ratio"] = econ["sla_daily_penalty_ratio"]

    def _generate_synthetic_order(self) -> Dict[str, Any]:
        """Generates diverse initial cold-chain orders across nominal and edge-case profiles."""
        transport_vel = float(self.rng.choice([30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]))
        daily_cap = max(100.0, transport_vel * 8.0)
        boxes = int(self.rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        temp = self._sample_uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)
        humidity = self._sample_uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)

        if self.rng.random() >= 0.40:
            dist = self._sample_uniform(800.0, 2200.0)
            sla = int(np.clip(round(dist / daily_cap) + self.rng.integers(1, 4), 3, 12))
            quality = self._sample_uniform(94.0, 99.5)
        else:
            pri_q = float(self.active_rules.primary_min_quality)
            sec_q = float(self.active_rules.secondary_min_quality)
            case = self.rng.choice(["near_destination", "thermal_hygro_shock", "dead_cargo", "sla_distress", "wide_sla", "borderline_quality"])
            if case == "near_destination":
                dist, sla, quality = self._sample_uniform(0.0, 150.0), int(self.rng.integers(1, 5)), self._sample_uniform(0.0, 100.0)
            elif case == "thermal_hygro_shock":
                dist, sla, quality = self._sample_uniform(600.0, 1800.0), int(self.rng.integers(3, 8)), self._sample_uniform(max(10.0, sec_q - 5.0), 92.0)
                temp = float(self.rng.choice([self.rng.uniform(-5.0, -0.5), self.rng.uniform(22.0, 40.0)]))
                humidity = float(self.rng.choice([self.rng.uniform(15.0, 50.0), self.rng.uniform(94.0, 100.0)]))
            elif case == "dead_cargo":
                dist, sla = self._sample_uniform(400.0, 1500.0), int(self.rng.integers(3, 8))
                temp, humidity, quality = self._sample_uniform(22.0, 36.0), self._sample_uniform(80.0, 98.0), self._sample_uniform(0.0, max(15.0, sec_q + 8.0))
            elif case == "sla_distress":
                dist, sla, quality = self._sample_uniform(1400.0, 2200.0), int(self.rng.integers(1, 3)), self._sample_uniform(80.0, 98.0)
            elif case == "borderline_quality":
                dist = self._sample_uniform(300.0, 1800.0)
                sla = int(np.clip(round(dist / daily_cap) + self.rng.integers(0, 3), 2, 12))
                anchor = float(self.rng.choice([pri_q, sec_q]))
                quality = float(np.clip(anchor + self.rng.uniform(-12.0, 12.0), 0.0, 99.0))
                if self.rng.random() < 0.40:
                    temp = self._sample_uniform(3.8, 14.0)
            else:
                dist, sla, quality = self._sample_uniform(400.0, 900.0), int(self.rng.integers(10, 15)), self._sample_uniform(85.0, 99.0)

        return {
            "initial_distance_km": dist,
            "distance_remaining_km": dist,
            "deadline_sla_days": sla,
            "transport_avg_velocity": transport_vel,
            "qty_boxes": boxes,
            "freight_value": compute_freight_value(boxes, self.active_rules),
            "temperature": round(temp, 1),
            "humidity": round(humidity, 1),
            "actual_quality": round(quality, 1),
            "min_quality_threshold": self.active_rules.primary_min_quality,
            "secondary_min_quality": self.active_rules.secondary_min_quality,
            "is_deviated": 0,
        }

    def _step_thermal_physics(self, prev_temp: float, prev_humidity: float) -> Tuple[float, float]:
        """Samples next container temperature and humidity across 3 operational modes with fault persistence."""
        roll = float(self.rng.random())

        if prev_temp > 18.0 and roll < 0.85:
            temp = float(np.clip(prev_temp * 0.85 + 4.5 + self.rng.normal(0.0, 1.2), 22.0, 40.0))
            if prev_humidity < 85.0:
                humidity = float(np.clip(prev_humidity + self.rng.normal(0.0, 2.0), 15.0, 50.0))
            elif prev_humidity > 92.0:
                humidity = float(np.clip(prev_humidity + self.rng.normal(0.0, 1.0), 93.0, 100.0))
            else:
                humidity = float(self.rng.choice([self.rng.uniform(20.0, 45.0), self.rng.uniform(93.0, 100.0)]))
            return round(temp, 1), round(humidity, 1)

        if roll < self.reefer_breakdown_prob:
            temp = self._sample_uniform(22.0, 38.0)
            humidity = float(self.rng.choice([self.rng.uniform(20.0, 40.0), self.rng.uniform(93.0, 100.0)]))
            return round(temp, 1), round(humidity, 1)

        if roll < self.reefer_breakdown_prob + self.thermal_drift_prob:
            temp = self._sample_uniform(3.6, 7.5)
            humidity = float(self.rng.choice([self.rng.uniform(70.0, 84.0), self.rng.uniform(93.0, 98.0)]))
            return round(temp, 1), round(humidity, 1)

        t_lo, t_hi = (NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX) if NOMINAL_TEMP_MIN <= prev_temp <= NOMINAL_TEMP_MAX else (-5.0, 40.0)
        h_lo, h_hi = (NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX) if NOMINAL_HUMIDITY_MIN <= prev_humidity <= NOMINAL_HUMIDITY_MAX else (15.0, 100.0)
        temp = float(np.clip(prev_temp * 0.7 + NOMINAL_TEMP_SETPOINT * 0.3 + self.rng.normal(0.0, 0.25), t_lo, t_hi))
        humidity = float(np.clip(prev_humidity * 0.7 + NOMINAL_HUMIDITY_SETPOINT * 0.3 + self.rng.normal(0.0, 0.7), h_lo, h_hi))
        return round(temp, 1), round(humidity, 1)

    def _generate_secondary_buyer_route(
        self, state: Dict[str, Any], days_in_transit: int, transport_v: float
    ) -> Dict[str, Any]:
        """Stops the original route and generates a new secondary-buyer contract & route."""
        new_dist = self._sample_uniform(SECONDARY_ROUTE_DIST_MIN_KM, SECONDARY_ROUTE_DIST_MAX_KM)
        daily_cap = max(100.0, transport_v * 8.0)
        days_needed = int(np.ceil(new_dist / daily_cap))
        new_sla = int(
            np.clip(
                days_in_transit + days_needed + int(self.rng.integers(1, 3)),
                days_in_transit + 1,
                self.max_transit_days,
            )
        )
        return {
            "initial_distance_km": new_dist,
            "distance_remaining_km": new_dist,
            "deadline_sla_days": new_sla,
            "freight_value": compute_secondary_freight_value(state["qty_boxes"], self.active_rules),
            "min_quality_threshold": self.active_rules.secondary_min_quality,
            "is_deviated": 1,
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Executes one daily transition for action in {0: WAIT, 1: DEVIATE, 2: DESTROY}."""
        if self.is_done:
            return extract_state_vector(self.current_state, rules=self.active_rules), 0.0, True, {
                "raw_reward": 0.0,
                "episode_scale": float(self.current_state.get("episode_scale", 100.0)),
                "state_dict": self.current_state,
                "status": "already_done",
            }

        s = self.current_state
        action_idx = int(action)
        transport_v = float(s["transport_avg_velocity"])
        days_in_transit = s["days_in_transit"] + 1

        decay = compute_decay_rate(float(s["temperature"]), float(s["humidity"]))
        quality = max(0.0, float(s["actual_quality"]) - decay) if action_idx != 2 else 0.0
        temp, humidity = self._step_thermal_physics(float(s["temperature"]), float(s["humidity"]))

        if action_idx == 1:
            route_updates = self._generate_secondary_buyer_route(s, days_in_transit, transport_v)
            self.is_done = True
        else:
            if action_idx == 2:
                dist_left = float(s["distance_remaining_km"])
            else:
                driving_hours = float(self.rng.uniform(7.0, 9.0))
                if self.rng.random() < 0.10:
                    driving_hours = max(0.0, driving_hours - float(self.rng.uniform(2.0, 5.0)))
                dist_left = max(0.0, float(s["distance_remaining_km"]) - transport_v * driving_hours)

            route_updates = {"distance_remaining_km": round(dist_left, 1)}
            self.is_done = (dist_left <= 0.0) or (action_idx == 2) or (days_in_transit >= self.max_transit_days)

        self.current_state = {
            **s,
            **route_updates,
            "action_idx": action_idx,
            "step_day": int(s.get("step_day", 1)) + 1,
            "days_in_transit": days_in_transit,
            "day": (s["day"] % 30) + 1,
            "transport_avg_velocity": transport_v,
            "temperature": temp,
            "humidity": humidity,
            "actual_quality": round(quality, 1),
        }
        self._update_derived_features()

        raw_reward, scaled_reward = compute_reward(
            s, action_idx, self.current_state, done=self.is_done, rules=self.active_rules
        )

        self.history.append({
            "step": s["days_in_transit"] + 1,
            "action_idx": action_idx,
            "action_name": ACTION_NAMES.get(action_idx, "UNKNOWN"),
            "raw_reward": raw_reward,
            "scaled_reward": scaled_reward,
            "state": dict(self.current_state),
        })

        return extract_state_vector(self.current_state, rules=self.active_rules), scaled_reward, self.is_done, {
            "raw_reward": raw_reward,
            "episode_scale": float(self.current_state.get("episode_scale", 100.0)),
            "state_dict": self.current_state,
        }

    def _update_derived_features(self) -> None:
        """Recalculates dynamic SLA slack, lookahead arrival quality, and constraint projections."""
        s = self.current_state
        timeoff, lookahead = compute_derived_features(
            distance_remaining_km=s["distance_remaining_km"],
            transport_avg_velocity=s["transport_avg_velocity"],
            deadline_sla_days=s["deadline_sla_days"],
            days_in_transit=s["days_in_transit"],
            temperature=s["temperature"],
            humidity=s["humidity"],
            actual_quality=s["actual_quality"],
        )
        s["timeoff_sla_days"] = timeoff
        s["estimated_arrival_quality"] = lookahead
        proj = compute_action_projections(
            distance_remaining_km=s["distance_remaining_km"],
            transport_avg_velocity=s["transport_avg_velocity"],
            deadline_sla_days=s["deadline_sla_days"],
            days_in_transit=s["days_in_transit"],
            temperature=s["temperature"],
            humidity=s["humidity"],
            actual_quality=s["actual_quality"],
            min_quality_threshold=s["min_quality_threshold"],
            secondary_min_quality=s["secondary_min_quality"],
            primary_freight_ratio=s["primary_freight_ratio"],
            secondary_freight_ratio=s["secondary_freight_ratio"],
            rejection_penalty_ratio=s["rejection_penalty_ratio"],
            wait_daily_cost_ratio=s["wait_daily_cost_ratio"],
            deviate_fee_ratio=s["deviate_fee_ratio"],
            sla_daily_penalty_ratio=s["sla_daily_penalty_ratio"],
        )
        s.update(proj)
