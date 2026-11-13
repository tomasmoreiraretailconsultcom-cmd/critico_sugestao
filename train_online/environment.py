"""
Cold-Chain Logistics Digital Twin MDP Environment (Phase 2).
Simulates cargo transit with thermal/humidity physics, road disruptions, and SLA settlement.
"""

from typing import Any, Dict, Optional, Tuple

import numpy as np

from domain import (
    ACTION_NAMES,
    NOMINAL_HUMIDITY_MAX,
    NOMINAL_HUMIDITY_MIN,
    NOMINAL_HUMIDITY_SETPOINT,
    NOMINAL_TEMP_MAX,
    NOMINAL_TEMP_MIN,
    NOMINAL_TEMP_SETPOINT,
    REEFER_BREAKDOWN_PROB,
    THERMAL_DRIFT_PROB,
    compute_decay_rate,
    compute_derived_features,
    compute_freight_value,
    compute_reward,
    extract_state_vector,
)


class DeliveryEnvironment:
    """Lightweight Cold-Chain Logistics Digital Twin."""

    def __init__(
        self,
        max_transit_days: int = 15,
        reefer_breakdown_prob: float = REEFER_BREAKDOWN_PROB,
        thermal_drift_prob: float = THERMAL_DRIFT_PROB,
        seed: Optional[int] = 42,
    ):
        self.max_transit_days = max_transit_days
        self.reefer_breakdown_prob = reefer_breakdown_prob
        self.thermal_drift_prob = thermal_drift_prob
        self.rng = np.random.default_rng(seed)
        self.current_state: Dict[str, Any] = {}
        self.is_done: bool = False
        self.history: list = []

    def _sample_uniform(self, low: float, high: float, decimals: int = 1) -> float:
        return round(float(self.rng.uniform(low, high)), decimals)

    def reset(
        self,
        seed: Optional[int] = None,
        order_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Resets the environment and returns (observation_vector, state_dict)."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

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
            "freight_value": float(base.get("freight_value", compute_freight_value(boxes))),
            "temperature": float(
                base.get("temperature", self._sample_uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX))
            ),
            "humidity": float(
                base.get("humidity", self._sample_uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX))
            ),
            "actual_quality": float(base.get("actual_quality", self._sample_uniform(94.0, 99.5))),
            "disruption_active": int(base.get("disruption_active", int(self.rng.random() < 0.10))),
        }

        self._update_derived_features()
        self.is_done = False
        self.history = []
        return extract_state_vector(self.current_state), dict(self.current_state)

    def sync_state(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Applies external state overrides, recomputes derived features, and returns a copy."""
        self.current_state.update(overrides)
        self._update_derived_features()
        return dict(self.current_state)

    def _generate_synthetic_order(self) -> Dict[str, Any]:
        """Generates diverse initial cold-chain orders across nominal and edge-case profiles."""
        transport_vel = float(self.rng.choice([30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]))
        daily_cap = max(100.0, transport_vel * 8.0)
        boxes = int(self.rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        temp = self._sample_uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)
        humidity = self._sample_uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)

        if self.rng.random() >= 0.35:
            dist = self._sample_uniform(800.0, 2200.0)
            sla = int(np.clip(round(dist / daily_cap) + self.rng.integers(1, 4), 3, 12))
            quality = self._sample_uniform(94.0, 99.5)
        else:
            case = self.rng.choice(["near_destination", "thermal_hygro_shock", "dead_cargo", "sla_distress", "wide_sla"])
            if case == "near_destination":
                dist, sla, quality = self._sample_uniform(0.0, 150.0), int(self.rng.integers(1, 5)), self._sample_uniform(15.0, 95.0)
            elif case == "thermal_hygro_shock":
                dist, sla, quality = self._sample_uniform(600.0, 1800.0), int(self.rng.integers(3, 8)), self._sample_uniform(40.0, 85.0)
                temp = float(self.rng.choice([self.rng.uniform(-5.0, -0.5), self.rng.uniform(22.0, 40.0)]))
                humidity = float(self.rng.choice([self.rng.uniform(15.0, 50.0), self.rng.uniform(94.0, 100.0)]))
            elif case == "dead_cargo":
                dist, sla = self._sample_uniform(400.0, 1500.0), int(self.rng.integers(3, 8))
                temp, humidity, quality = self._sample_uniform(22.0, 36.0), self._sample_uniform(80.0, 98.0), self._sample_uniform(0.0, 25.0)
            elif case == "sla_distress":
                dist, sla, quality = self._sample_uniform(1400.0, 2200.0), int(self.rng.integers(1, 3)), self._sample_uniform(85.0, 98.0)
            else:
                dist, sla, quality = self._sample_uniform(400.0, 900.0), int(self.rng.integers(10, 15)), self._sample_uniform(90.0, 99.0)

        return {
            "initial_distance_km": dist,
            "distance_remaining_km": dist,
            "deadline_sla_days": sla,
            "transport_avg_velocity": transport_vel,
            "qty_boxes": boxes,
            "freight_value": compute_freight_value(boxes),
            "temperature": round(temp, 1),
            "humidity": round(humidity, 1),
            "actual_quality": round(quality, 1),
            "disruption_active": int(self.rng.random() < 0.12),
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

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Executes one daily transition for action in {0: WAIT, 1: DEVIATE, 2: DESTROY}."""
        if self.is_done:
            return extract_state_vector(self.current_state), 0.0, True, {
                "raw_reward": 0.0, "state": self.current_state, "state_dict": self.current_state, "status": "already_done"
            }

        s = self.current_state
        action_idx = int(action)
        transport_v = float(s["transport_avg_velocity"])
        speed_ratio = transport_v / 50.0

        if action_idx == 1:
            advance_km, disruption = float(self.rng.uniform(580.0, 660.0)) * speed_ratio, 0
        elif action_idx == 2:
            advance_km, disruption = 0.0, 0
        elif s["disruption_active"] == 1:
            advance_km = float(self.rng.uniform(0.0, 50.0)) * speed_ratio
            disruption = int(self.rng.random() >= 0.35)
        else:
            advance_km = float(self.rng.uniform(380.0, 440.0)) * speed_ratio
            disruption = int(self.rng.random() < 0.10)

        dist_left = max(0.0, s["distance_remaining_km"] - advance_km) if action_idx != 2 else float(s["distance_remaining_km"])
        days_in_transit = s["days_in_transit"] + 1
        decay = compute_decay_rate(float(s["temperature"]), float(s["humidity"]))
        quality = max(0.0, float(s["actual_quality"]) - decay) if action_idx != 2 else 0.0
        temp, humidity = self._step_thermal_physics(float(s["temperature"]), float(s["humidity"]))

        self.current_state = {
            **s,
            "action_idx": action_idx,
            "step_day": int(s.get("step_day", 1)) + 1,
            "days_in_transit": days_in_transit,
            "day": (s["day"] % 30) + 1,
            "distance_remaining_km": round(dist_left, 1),
            "transport_avg_velocity": transport_v,
            "temperature": temp,
            "humidity": humidity,
            "actual_quality": round(quality, 1),
            "disruption_active": disruption,
        }
        self._update_derived_features()

        self.is_done = (dist_left <= 0.0) or (action_idx == 2) or (days_in_transit >= self.max_transit_days)
        raw_reward, scaled_reward = compute_reward(s, action_idx, self.current_state, done=self.is_done)

        self.history.append({
            "step": s["days_in_transit"] + 1,
            "action_idx": action_idx,
            "action_name": ACTION_NAMES.get(action_idx, "UNKNOWN"),
            "raw_reward": raw_reward,
            "scaled_reward": scaled_reward,
            "state": dict(self.current_state),
        })

        return extract_state_vector(self.current_state), scaled_reward, self.is_done, {
            "raw_reward": raw_reward, "state": self.current_state, "state_dict": self.current_state
        }

    def _update_derived_features(self) -> None:
        """Recalculates dynamic SLA slack and lookahead arrival quality."""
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
