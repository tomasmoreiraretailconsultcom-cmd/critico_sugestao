"""
Environment module for Cold-Chain Logistics Simulation.
Provides a lightweight digital twin MDP environment for Phase 2 online reinforcement learning
under the Carrier Operating Gross Margin model.
Operates as a pure procedural digital twin with synthetic generation and state-injection support.
"""

import os
import sys
from typing import Any, Dict, Optional, Tuple
import numpy as np

# Ensure workspace root is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
for p in [CURRENT_DIR, ROOT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from domain import (
    STATE_DIM,
    NUM_ACTIONS,
    ACTION_NAMES,
    NOMINAL_TEMP_SETPOINT,
    NOMINAL_TEMP_MIN,
    NOMINAL_TEMP_MAX,
    NOMINAL_HUMIDITY_SETPOINT,
    NOMINAL_HUMIDITY_MIN,
    NOMINAL_HUMIDITY_MAX,
    THERMAL_DRIFT_PROB,
    REEFER_BREAKDOWN_PROB,
    extract_state_vector,
    compute_reward,
    compute_freight_value,
    compute_decay_rate,
)


class DeliveryEnvironment:
    """
    Lightweight Cold-Chain Logistics Digital Twin (Phase 2).
    Simulates cargo transit step-by-step with weather, refrigeration, road disruptions, and SLA
    under the Carrier Operating Gross Margin MDP.
    """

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

    def reset(
        self,
        seed: Optional[int] = None,
        order_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Resets the delivery environment to an initial episode state.
        Returns:
            observation_vector: 15-dimensional normalized float32 numpy array.
            info: Dictionary containing unnormalized domain features.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if order_dict is not None:
            base_dict = dict(order_dict)
        else:
            base_dict = self._generate_synthetic_order()

        dist_total = float(base_dict.get("initial_distance_km", base_dict.get("distance_remaining_km", self.rng.uniform(800.0, 2000.0))))
        dist_remaining = float(base_dict.get("distance_remaining_km", dist_total))
        prazo_sla = int(base_dict.get("deadline_sla_days", self.rng.integers(4, 9)))
        caixas = int(base_dict.get("qty_boxes", self.rng.choice([200, 400, 600, 800, 1000])))
        freight_val = float(base_dict.get("freight_value", compute_freight_value(caixas)))
        transport_vel = float(base_dict.get("transport_avg_velocity", self.rng.choice([40.0, 50.0, 65.0, 75.0])))

        self.current_state = {
            "order_id": base_dict.get("order_id", f"ORD_{self.rng.integers(10000, 99999)}"),
            "month": int(base_dict.get("month", self.rng.integers(1, 13))),
            "day": int(base_dict.get("day", self.rng.integers(1, 29))),
            "days_in_transit": int(base_dict.get("days_in_transit", 0)),
            "deadline_sla_days": prazo_sla,
            "initial_distance_km": dist_total,
            "distance_remaining_km": dist_remaining,
            "transport_avg_velocity": transport_vel,
            "qty_boxes": caixas,
            "freight_value": freight_val,
            "temperature": float(base_dict.get("temperature", round(float(self.rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1))),
            "humidity": float(base_dict.get("humidity", round(float(self.rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1))),
            "actual_quality": float(base_dict.get("actual_quality", round(float(self.rng.uniform(94.0, 99.5)), 1))),
            "disruption_active": int(base_dict.get("disruption_active", 1 if self.rng.random() < 0.10 else 0)),
        }

        self._update_derived_features()
        self.is_done = False
        self.history = []
        return extract_state_vector(self.current_state), dict(self.current_state)

    def _generate_synthetic_order(self) -> Dict[str, Any]:
        """Generates diverse initial cold-chain order parameters, covering nominal and edge-case states."""
        is_edge = self.rng.random() < 0.35
        transport_vel = float(self.rng.choice([30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0]))
        daily_cap = max(100.0, transport_vel * 8.0)
        caixas = int(self.rng.choice([150, 300, 500, 600, 800, 1000, 1200]))
        freight_val = compute_freight_value(caixas)

        if not is_edge:
            dist = round(float(self.rng.uniform(800.0, 2200.0)), 1)
            sla = int(np.clip(round(dist / daily_cap) + self.rng.integers(1, 4), 3, 12))
            temp = round(float(self.rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
            humidity = round(float(self.rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
            quality = round(float(self.rng.uniform(94.0, 99.5)), 1)
        else:
            case = self.rng.choice(["near_destination", "thermal_hygro_shock", "dead_cargo", "sla_distress", "wide_sla"])
            if case == "near_destination":
                dist = round(float(self.rng.uniform(0.0, 150.0)), 1)
                sla = int(self.rng.integers(1, 5))
                temp = round(float(self.rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
                humidity = round(float(self.rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
                quality = round(float(self.rng.uniform(15.0, 95.0)), 1)
            elif case == "thermal_hygro_shock":
                dist = round(float(self.rng.uniform(600.0, 1800.0)), 1)
                sla = int(self.rng.integers(3, 8))
                temp = float(self.rng.choice([self.rng.uniform(-5.0, -0.5), self.rng.uniform(22.0, 40.0)]))
                humidity = float(self.rng.choice([self.rng.uniform(15.0, 50.0), self.rng.uniform(94.0, 100.0)]))
                quality = round(float(self.rng.uniform(40.0, 85.0)), 1)
            elif case == "dead_cargo":
                dist = round(float(self.rng.uniform(400.0, 1500.0)), 1)
                sla = int(self.rng.integers(3, 8))
                temp = round(float(self.rng.uniform(22.0, 36.0)), 1)
                humidity = round(float(self.rng.uniform(80.0, 98.0)), 1)
                quality = round(float(self.rng.uniform(0.0, 25.0)), 1)
            elif case == "sla_distress":
                dist = round(float(self.rng.uniform(1400.0, 2200.0)), 1)
                sla = int(self.rng.integers(1, 3))
                temp = round(float(self.rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
                humidity = round(float(self.rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
                quality = round(float(self.rng.uniform(85.0, 98.0)), 1)
            else:  # wide_sla
                dist = round(float(self.rng.uniform(400.0, 900.0)), 1)
                sla = int(self.rng.integers(10, 15))
                temp = round(float(self.rng.uniform(NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX)), 1)
                humidity = round(float(self.rng.uniform(NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX)), 1)
                quality = round(float(self.rng.uniform(90.0, 99.0)), 1)

        return {
            "initial_distance_km": dist,
            "distance_remaining_km": dist,
            "deadline_sla_days": sla,
            "transport_avg_velocity": transport_vel,
            "qty_boxes": caixas,
            "freight_value": freight_val,
            "temperature": round(temp, 1),
            "humidity": round(humidity, 1),
            "actual_quality": round(quality, 1),
            "disruption_active": 1 if self.rng.random() < 0.12 else 0,
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        Executes one environmental transition:
          0: PROGRESS / WAIT
          1: DEVIATE
          2: DESTROY

        Returns:
            next_state_vec: 15-dim normalized float32 array.
            reward: Scaled reward float.
            done: Whether the episode has terminated.
            info: Rich dictionary with raw reward and unnormalized state.
        """
        if self.is_done:
            return extract_state_vector(self.current_state), 0.0, True, {
                "raw_reward": 0.0,
                "state": self.current_state,
                "state_dict": self.current_state,
                "status": "already_done",
            }

        s = self.current_state
        action_idx = int(action)
        transport_v = float(s["transport_avg_velocity"])
        speed_ratio = transport_v / 50.0

        # 1. Physical movement & road dynamics
        if action_idx == 1:  # DEVIATE
            advance_km = float(self.rng.uniform(580.0, 660.0)) * speed_ratio
            disruption = 0
        elif action_idx == 2:  # DESTROY
            advance_km = 0.0
            disruption = 0
        else:  # WAIT / PROGRESS
            if s["disruption_active"] == 1:
                advance_km = float(self.rng.uniform(0.0, 50.0)) * speed_ratio
                disruption = 0 if self.rng.random() < 0.35 else 1
            else:
                advance_km = float(self.rng.uniform(380.0, 440.0)) * speed_ratio
                disruption = 1 if self.rng.random() < 0.10 else 0

        # 2. Distance, Speed & Time updates
        dist_left = max(0.0, s["distance_remaining_km"] - advance_km) if action_idx != 2 else float(s["distance_remaining_km"])
        days_in_transit = s["days_in_transit"] + 1

        # 3. Realistic Thermal & Freshness Physics (3 Operational Modes)
        roll = float(self.rng.random())
        if roll < self.reefer_breakdown_prob:
            # Mode 3: Catastrophic Breakdown (1.0% daily risk)
            temp = float(self.rng.uniform(22.0, 38.0))
            humidity = float(self.rng.choice([self.rng.uniform(20.0, 40.0), self.rng.uniform(93.0, 100.0)]))
        elif roll < (self.reefer_breakdown_prob + self.thermal_drift_prob):
            # Mode 2: Thermal Drift / Partial Loss of Efficiency (4.0% daily risk)
            temp = float(self.rng.uniform(3.6, 7.5))
            humidity = float(self.rng.choice([self.rng.uniform(70.0, 84.0), self.rng.uniform(93.0, 98.0)]))
        else:
            # Mode 1: Nominal Controlled Cooling with Thermal Inertia (95.0% daily probability)
            target_t = float(s["temperature"]) * 0.7 + NOMINAL_TEMP_SETPOINT * 0.3 + float(self.rng.normal(0.0, 0.25))
            temp = float(np.clip(target_t, NOMINAL_TEMP_MIN, NOMINAL_TEMP_MAX))
            target_h = float(s["humidity"]) * 0.7 + NOMINAL_HUMIDITY_SETPOINT * 0.3 + float(self.rng.normal(0.0, 0.7))
            humidity = float(np.clip(target_h, NOMINAL_HUMIDITY_MIN, NOMINAL_HUMIDITY_MAX))

        decay = compute_decay_rate(temp, humidity)
        quality = max(0.0, s["actual_quality"] - decay) if action_idx != 2 else 0.0

        # 4. Construct Next State
        next_s = dict(s)
        next_s.update({
            "action_idx": action_idx,
            "days_in_transit": days_in_transit,
            "day": (s["day"] % 30) + 1,
            "distance_remaining_km": round(dist_left, 1),
            "transport_avg_velocity": transport_v,
            "temperature": round(temp, 1),
            "humidity": round(humidity, 1),
            "actual_quality": round(quality, 1),
            "disruption_active": disruption,
        })
        self.current_state = next_s
        self._update_derived_features()

        # 5. Termination & Carrier Gross Margin Reward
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

        next_state_vec = extract_state_vector(self.current_state)
        return next_state_vec, scaled_reward, self.is_done, {
            "raw_reward": raw_reward,
            "state": self.current_state,
            "state_dict": self.current_state,
        }

    def _update_derived_features(self) -> None:
        """Recalculates dynamic SLA slack and lookahead arrival quality using transport average velocity."""
        s = self.current_state
        dist = s["distance_remaining_km"]
        transport_v = float(s["transport_avg_velocity"])
        daily_cap = max(100.0, transport_v * 8.0)
        days_needed = int(np.ceil(dist / daily_cap)) if dist > 0 else 0
        decay_rate = compute_decay_rate(s["temperature"], s["humidity"])

        s["timeoff_sla_days"] = round(float((s["deadline_sla_days"] - s["days_in_transit"]) - days_needed), 1)
        s["estimated_arrival_quality"] = round(float(max(0.0, s["actual_quality"] - (days_needed * decay_rate))), 1)
