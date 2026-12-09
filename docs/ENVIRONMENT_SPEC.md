# Supply Chain Advisor AI Agent — Environment & Transition Dynamics Specification

## 1. Overview & Simulation Architecture

The digital twin environment (`DeliveryEnvironment` in `train_online/environment.py`) simulates active refrigerated freight transit step-by-step from the perspective of an autonomous commercial cold-chain carrier operating under variable per-client business constraints (`ClientBusinessRules`). At each decision epoch $t$, the agent receives the canonical 26-dimensional scale-invariant state vector $s_t \in \mathbb{R}^{26}$ (combining physical/thermal telemetry, active buyer `min_quality_threshold`, `secondary_min_quality`, 7 dimensionless economic constraint ratios, and 4 deterministic quality/action projection features) and selects an action $a_t \in \{0, 1, 2\}$.

The environment's `step(action)` method executes the physical, thermal, and economic transitions, returning:

$$\left(s_{t+1},\; r_{\text{scaled}},\; \text{done},\; \text{info}\right) = \text{env.step}(a_t)$$

```
        ┌────────────────────────────────────────────────────────┐
        │          Supply Chain Advisor AI Agent Policy          │
        │     Observes: s_t (26-D Vector) ──► Decides: a_t       │
        └───────────────────────────┬────────────────────────────┘
                                    │ Action a_t ∈ {0: WAIT, 1: DEVIATE, 2: DESTROY}
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │            Environment: env.step(action)               │
        │                                                        │
        │  1. Spatial Physics (Velocity × Driving Hours)         │
        │  2. Cold-Chain Thermodynamics & Freshness Decay        │
        │  3. Derived Features (SLA Slack & Lookahead Quality)   │
        │  4. Scale-Invariant Settlement under Client Constraints │
        └───────────────────────────┬────────────────────────────┘
                                    │ Returns: (s_{t+1}, reward_scaled, done, info)
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │      Agent stores transition (s, a, r, s', done)       │
        └────────────────────────────────────────────────────────┘
```

---

## 2. Detailed Subsystem Dynamics

### Subsystem A: Spatial Physics (Distance & Transport Capability)

Each delivery shipment is assigned a vehicle transport type with a characteristic operational velocity:
$\text{transport\_avg\_velocity} \in \{30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0\}\text{ km/h}$ (constant throughout the entire episode).
The vehicle's nominal daily capacity is:
$$\text{daily\_capacity} = \max(100.0,\; \text{transport\_avg\_velocity} \times 8\text{ h/day})$$

* **Action 0: `WAIT / Standard Drive`**:
  * Daily driving hours are sampled directly around the 8-hour shift:
    $$h \sim \text{Uniform}(7.0, 9.0)\text{ h}$$
  * With $10\%$ daily probability, a partial-day traffic/border/weather delay reduces driving hours by $\delta_h \sim \text{Uniform}(2.0, 5.0)\text{ h}$:
    $$h_{\text{eff}} = \max(0.0,\; h - \delta_h)$$
  * **Distance Update**:
    $$\Delta d = \text{transport\_avg\_velocity} \times h_{\text{eff}}$$
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Action 1: `DEVIATE / Divert to Secondary Buyer`**:
  * The original route stops immediately, and a new shorter route/contract is generated for the client's secondary buyer using `secondary_min_quality` (default `20.0%` vs. `70.0%` for primary) and the client's secondary freight tariff ($\text{secondary\_base\_fee} + \text{secondary\_margin\_per\_box} \times \text{qty\_boxes}$).
  * New route distance: $d_{\text{new}} \sim \text{Uniform}(150.0, 600.0)\text{ km}$, with a fresh SLA deadline.
  * The episode settles and terminates immediately under the secondary buyer's contract.

* **Action 2: `DESTROY / Emergency Scrapping`**:
  * Transit is permanently halted; vehicle halts in-place to scrap spoiled cargo.
  * Advance: $\Delta d = 0.0\text{ km/day}$
  * $\text{distance\_remaining\_km}_{t+1} = \text{distance\_remaining\_km}_t$

---

### Subsystem B: Cold-Chain Thermodynamics & Spoilage

Temperature and cargo quality follow coupled mechanical, thermal, and hygrometric thermodynamics:

#### 1. Temperature & Humidity Evolution ($T, H$):
Subsystem B models real-world refrigerated container (*reefer*) thermodynamics with micro-controller setpoints, thermal inertia, and distinct operating modes:

* **Mode 1: Controlled Nominal Cooling ($95.0\%$ daily probability when not in breakdown)**:
  $$T_{t+1} = 0.7 \times T_t + 0.3 \times 1.8 + \epsilon_T, \quad \epsilon_T \sim \mathcal{N}(0, 0.25^2)$$
  $$H_{t+1} = 0.7 \times H_t + 0.3 \times 88.5 + \epsilon_H, \quad \epsilon_H \sim \mathcal{N}(0, 0.70^2)$$
* **Mode 2: Thermal Drift / Partial Efficiency Loss ($4.0\%$ daily stochastic risk)**:
  $$T_{t+1} \sim \text{Uniform}(3.6, 7.5)^\circ\text{C}$$
  $$H_{t+1} \sim \text{Choice}([\text{Uniform}(70.0, 84.0),\; \text{Uniform}(93.0, 98.0)])$$
* **Mode 3: Catastrophic Reefer Breakdown ($1.0\%$ daily onset risk; $85.0\%$ daily fault persistence when $T_t > 18.0^\circ\text{C}$)**:
  $$T_{t+1} \sim \text{Uniform}(22.0, 38.0)^\circ\text{C} \text{ (onset) or } \text{clip}(0.85 T_t + 4.5 + \epsilon, 22.0, 40.0)^\circ\text{C} \text{ (persisting)}$$
  $$H_{t+1} \sim \text{Choice}([\text{Uniform}(20.0, 40.0),\; \text{Uniform}(93.0, 100.0)])$$

#### 2. Cargo Biological Freshness (`actual_quality`):
$$\text{decay\_rate}(T, H) = \text{thermal\_decay}(T) + \text{hygrometric\_penalty}(H)$$

$$\text{thermal\_decay}(T) = \begin{cases} 
1.5\% / \text{day}, & \text{if } 0.0^\circ\text{C} \le T \le 3.5^\circ\text{C} \text{ (Nominal optimal cold-chain)} \\
1.5 + (T - 3.5) \times 1.2\% / \text{day}, & \text{if } 3.5^\circ\text{C} < T \le 7.5^\circ\text{C} \text{ (Thermal drift / alert)} \\
6.3 + (T - 7.5) \times 1.8\% / \text{day}, & \text{if } 7.5^\circ\text{C} < T \le 18.0^\circ\text{C} \text{ (Severe thermal abuse)} \\
25.0\% / \text{day}, & \text{if } T > 18.0^\circ\text{C} \text{ (Severe thermal breakdown)} \\
3.0\% / \text{day}, & \text{if } T < 0.0^\circ\text{C} \text{ (Freezing / chilling injury)}
\end{cases}$$

$$\text{hygrometric\_penalty}(H) = \begin{cases} 
(85.0 - H) \times 0.12\% / \text{day}, & \text{if } H < 85.0\% \text{ (Desiccation and moisture loss)} \\
0.0\% / \text{day}, & \text{if } 85.0\% \le H \le 92.0\% \text{ (Optimal humidity band)} \\
(H - 92.0) \times 0.25\% / \text{day}, & \text{if } H > 92.0\% \text{ (Condensation and mold bloom)} 
\end{cases}$$

$$\text{actual\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_t - \text{decay\_rate}(T_t, H_t)\right)$$

* If action is `DESTROY`: $\text{actual\_quality}_{t+1} = 0.0$ (cargo scrapped).

---

### Subsystem C: Derived SLA Punctuality & Lookahead Features

#### 1. Calendar Time:
$$\text{days\_in\_transit}_{t+1} = \text{days\_in\_transit}_t + 1$$
$$\text{day}_{t+1} = (\text{day}_t \pmod{30}) + 1$$

#### 2. Dynamic SLA Slack (`timeoff_sla_days`):
$$\text{days\_needed}_{t+1} = \left\lceil \frac{\text{distance\_remaining\_km}_{t+1}}{\text{daily\_capacity}} \right\rceil$$
$$\text{timeoff\_sla\_days}_{t+1} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}_{t+1}) - \text{days\_needed}_{t+1}$$

#### 3. Lookahead Freshness (`estimated_arrival_quality`):
$$\text{estimated\_arrival\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_{t+1} - (\text{days\_needed}_{t+1} \times \text{decay\_rate}(T_{t+1}, H_{t+1}))\right)$$

---

### Subsystem D: Commercial Parameters & Client Business Constraints (`ClientBusinessRules`)

The active `ClientBusinessRules` dataclass parameterizes all 16 economic and quality constraints per client. Episode monetary normalization uses:
$$S_{\text{ep}} = \max\left(\text{primary\_freight},\; \text{secondary\_freight},\; \text{rejection\_penalty},\; \text{destroy\_fee},\; \text{deviate\_fee},\; \text{wait\_daily\_cost},\; \text{sla\_daily\_penalty},\; 100.0\right)$$

* `qty_boxes`: physical cargo load volume (invariant throughout the episode).
* `freight_value`: active buyer freight tariff — Primary $= \text{primary\_base\_fee} + \text{primary\_margin\_per\_box} \times \text{qty\_boxes}$; Secondary $= \text{secondary\_base\_fee} + \text{secondary\_margin\_per\_box} \times \text{qty\_boxes}$.
* `initial_distance_km` & `deadline_sla_days`: primary dispatch baselines (updated on `DEVIATE`).
* `transport_avg_velocity`: vehicle fleet speed capability (invariant throughout the episode).

---

### Subsystem E: Episode Termination Conditions (`done`)

An episode terminates (`done = True`) strictly when any of the following boundary conditions are met:
1. **Successful / Final Arrival**: $\text{distance\_remaining\_km} \le 0.0$.
2. **Secondary Buyer Diversion**: $\text{action} == 1$ (`DEVIATE`) — original route stops and settles under the generated secondary-buyer contract.
3. **Emergency Cut-Loss**: $\text{action} == 2$ (`DESTROY`).
4. **Horizon Timeout**: $\text{days\_in\_transit} \ge 15\text{ days}$.

---

### Subsystem F: Scale-Invariant Carrier Gross Margin Reward Model ($\mathcal{R}$)

1. **Step Transition (`done = False`)**:
   $$r_{\text{step}} = -\frac{\text{direct\_cost}}{S_{\text{ep}}}$$
   * $\text{Action 0 (WAIT)}$: $\text{direct\_cost} = \text{wait\_daily\_base\_cost} + (\text{wait\_daily\_cost\_per\_box} \times \text{qty\_boxes})$
   * $\text{Action 1 (DEVIATE)}$: $\text{direct\_cost} = \text{deviate\_base\_fee} + (\text{deviate\_fee\_per\_box} \times \text{qty\_boxes})$
   * $\text{Action 2 (DESTROY)}$: $\text{direct\_cost} = 0.0\text{ €}$

2. **Terminal Transition (`done = True`): $r_{\text{terminal}}$**:
   $$r_{\text{terminal}} = \begin{cases}
   \dfrac{\text{settlement} - \text{direct\_cost}}{S_{\text{ep}}}, & \text{if } \text{action} \in \{0, 1\} \text{ (WAIT or DEVIATE)} \\[10pt]
   \dfrac{\text{settlement}}{S_{\text{ep}}}, & \text{if } \text{action} = 2 \text{ (DESTROY: scrapping fee covers disposal)}
   \end{cases}$$

   Contractual gross settlements:
   * **Primary Buyer Dock Arrival with Viable Cargo** ($\text{action} = 0$, $\text{distance\_remaining\_km} \le 0.0$, and $\text{actual\_quality} \ge \text{primary\_min\_quality}$):
     $$\text{sla\_penalty} = \text{sla\_daily\_penalty} \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
     $$\text{settlement} = \left[\text{freight\_primary} \times \left(\frac{\text{actual\_quality}}{100.0}\right)\right] - \text{sla\_penalty}$$
   * **Secondary Buyer Diversion with Viable Cargo** ($\text{action} = 1$ and $\text{actual\_quality} \ge \text{secondary\_min\_quality}$):
     $$\text{settlement} = \text{freight\_secondary} \times \left(0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0}\right)$$
   * **Dock Rejection / Spoiled Cargo** ($\text{actual\_quality} < \text{min\_quality\_threshold}$ or horizon timeout):
     $$\text{settlement} = -\text{rejection\_penalty}$$
   * **Emergency Scrapping (`DESTROY`)**:
     $$\text{settlement} = -\text{destroy\_fee}$$

---

## 3. Action Modulation Matrix

| State Feature | `0: WAIT / Standard Drive` | `1: DEVIATE / Secondary Buyer` | `2: DESTROY / Scrapping` |
|:---|:---:|:---:|:---:|
| `distance_remaining_km` | Decreases by $\text{vel} \times h_{\text{eff}}$ ($h \sim U(7,9)$, $10\%$ chance of $2\text{--}5\text{h}$ delay) | **Route stops; new route sampled ($150 \dots 600\text{ km}$)** | Vehicle halted at current km |
| `min_quality_threshold` | `primary_min_quality` (default $70.0\%$) | **`secondary_min_quality` (default $20.0\%$)** | Terminal |
| `freight_value` | Primary tariff ($\text{base} + \text{margin} \times \text{boxes}$) | **Secondary tariff ($\text{base} + \text{margin} \times \text{boxes}$)** | Terminal |
| `temperature` | Real reefer compressor ($1.0\%$ failure risk) | Real reefer compressor ($1.0\%$ failure risk) | Terminal |
| `actual_quality` | Biological decay based on $T, H$ | Biological decay based on $T, H$ | **Immediately $0.0$** |
| `is_last_step` (`done`) | `True` if arrived or timed out | **Immediately `True`** | **Immediately `True`** |

---

## 4. Python Environment Step Implementation (`train_online/environment.py`)

```python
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
    return extract_state_vector(self.current_state, rules=self.active_rules), scaled_reward, self.is_done, {
        "raw_reward": raw_reward,
        "episode_scale": float(self.current_state.get("episode_scale", 100.0)),
        "state_dict": self.current_state,
    }
```

### Canonical Transition Reward Function (`domain.py`)

```python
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
```
