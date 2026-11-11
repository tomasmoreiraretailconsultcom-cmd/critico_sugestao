# Environment & Transition Dynamics Specification (Carrier Operating Gross Margin Model)

## 1. Overview & Simulation Architecture

The digital twin environment (`DeliveryEnvironment` in `train_online/environment.py`) simulates active refrigerated freight transit step-by-step from the perspective of an autonomous commercial logistics carrier. At each decision epoch $t$, the agent receives the canonical 15-dimensional state vector $s_t \in \mathbb{R}^{15}$ and selects an action $a_t \in \{0, 1, 2\}$. 

The environment's `step(action)` method executes the physical, thermal, and roadway transitions, returning:

$$\left(s_{t+1},\; r_{\text{scaled}},\; \text{done},\; \text{info}\right) = \text{env.step}(a_t)$$

```
        ┌────────────────────────────────────────────────────────┐
        │                     RL Agent Policy                    │
        │     Observes: s_t (15-D Vector) ──► Decides: a_t       │
        └───────────────────────────┬────────────────────────────┘
                                    │ Action a_t ∈ {0: WAIT, 1: DEVIATE, 2: DESTROY}
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │            Environment: env.step(action)               │
        │                                                        │
        │  1. Spatial Physics (Distance & Transport Velocity)    │
        │  2. Road Incidents & Disruption Dynamics               │
        │  3. Cold-Chain Thermodynamics & Freshness Decay        │
        │  4. Derived Features (SLA Slack & Lookahead Quality)   │
        │  5. Termination & Carrier Gross Margin Reward Settle   │
        └───────────────────────────┬────────────────────────────┘
                                    │ Returns: (s_{t+1}, reward, done, info)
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
  * **When road is clear (`disruption_active == 0`)**:
    * Advance: $\Delta d \sim \text{Uniform}(380.0, 440.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/day}$
  * **When road is blocked (`disruption_active == 1`)**:
    * Advance: $\Delta d \sim \text{Uniform}(0.0, 50.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/day}$
  * **Distance Update**:
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Action 1: `DEVIATE / Express Bypass`**:
  * The vehicle diverts to an alternate priority highway or express bypass corridor.
  * Advance: $\Delta d \sim \text{Uniform}(580.0, 660.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/day}$
  * **Distance Update**:
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Action 2: `DESTROY / Emergency Scrapping`**:
  * Transit is permanently halted; vehicle diverts to nearest waste facility to scrap spoiled cargo.
  * Advance: $\Delta d = 0.0\text{ km/day}$
  * $\text{distance\_remaining\_km}_{t+1} = \text{distance\_remaining\_km}_t$ (truck halted in-place)

---

### Subsystem B: Roadway Incidents & Disruption Dynamics

* **Action 1: `DEVIATE`**:
  * **Bypasses the blockage immediately**. Taking the alternate corridor clears the incident for the shipment:
    $$\text{disruption\_active}_{t+1} = 0$$

* **Action 0: `WAIT`**:
  * **If currently blocked (`disruption_active == 1`)**:
    * Road clearing probability: $35\%$ chance police/crews clear the road by the next day ($\text{disruption\_active} \leftarrow 0$).
    * Stalling probability: $65\%$ chance the incident persists ($\text{disruption\_active}$ remains $1$).
  * **If currently clear (`disruption_active == 0`)**:
    * Incident probability: $10\%$ stochastic risk of encountering a new traffic bottleneck or closure ($\text{disruption\_active} \leftarrow 1$).

* **Action 2: `DESTROY`**:
  * Journey abandoned: $\text{disruption\_active}_{t+1} = 0$.

---

### Subsystem C: Cold-Chain Thermodynamics & Spoilage

Temperature and cargo quality follow coupled mechanical, thermal, and hygrometric thermodynamics:

#### 1. Temperature & Humidity Evolution ($T, H$):
Subsystem C models real-world refrigerated container (*reefer*) thermodynamics with micro-controller setpoints, thermal inertia, and distinct operating modes:

* **Mode 1: Controlled Nominal Cooling ($95.0\%$ daily probability)**:
  * Reefer controller maintains cargo in optimal preservation range ($0.0^\circ\text{C} \text{ to } 3.5^\circ\text{C}$), converging toward setpoint with thermal mass inertia:
    $$T_{t+1} = \text{clip}\left(0.7 \times T_t + 0.3 \times 1.8 + \epsilon_T,\; 0.0,\; 3.5\right)^\circ\text{C}, \quad \epsilon_T \sim \mathcal{N}(0, 0.25^2)$$
    $$H_{t+1} = \text{clip}\left(0.7 \times H_t + 0.3 \times 88.5 + \epsilon_H,\; 85.0,\; 92.0\right)\%, \quad \epsilon_H \sim \mathcal{N}(0, 0.70^2)$$
* **Mode 2: Thermal Drift / Partial Efficiency Loss ($4.0\%$ daily stochastic risk)**:
  * Evaporator coil icing (*defrost failure*), dirty condenser filters, or compromised door seal under hot ambient weather:
    $$T_{t+1} \sim \text{Uniform}(3.6, 7.5)^\circ\text{C}$$
    $$H_{t+1} \sim \text{Choice}([\text{Uniform}(70.0, 84.0),\; \text{Uniform}(93.0, 98.0)])$$
* **Mode 3: Catastrophic Reefer Breakdown ($1.0\%$ daily stochastic risk, $\approx 5.8\%$ per 6-day journey)**:
  * Mechanical diesel generator failure or total refrigerant loss. Container drifts toward extreme exterior ambient conditions:
    $$T_{t+1} \sim \text{Uniform}(22.0, 38.0)^\circ\text{C}$$
    $$H_{t+1} \sim \text{Choice}([\text{Uniform}(20.0, 40.0),\; \text{Uniform}(93.0, 100.0)])$$

#### 2. Cargo Biological Freshness (`actual_quality`):
Cargo quality decays strictly as a coupled function of thermal exposure and relative humidity:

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

$$\text{actual\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_t - \text{decay\_rate}(T_{t+1}, H_{t+1})\right)$$

* If action is `DESTROY`: $\text{actual\_quality}_{t+1} = 0.0$ (cargo scrapped).

---

### Subsystem D: Derived SLA Punctuality & Lookahead Features

#### 1. Calendar Time:
$$\text{days\_in\_transit}_{t+1} = \text{days\_in\_transit}_t + 1$$
$$\text{day}_{t+1} = (\text{day}_t \pmod{30}) + 1$$

#### 2. Dynamic SLA Slack (`timeoff_sla_days`):
Calculates remaining schedule cushion before late penalties apply:
$$\text{days\_needed}_{t+1} = \left\lceil \frac{\text{distance\_remaining\_km}_{t+1}}{\text{daily\_capacity}} \right\rceil$$
$$\text{timeoff\_sla\_days}_{t+1} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}_{t+1}) - \text{days\_needed}_{t+1}$$

#### 3. Lookahead Freshness (`estimated_arrival_quality`):
Projects expected cargo quality at destination under current thermal/humidity conditions:
$$\text{estimated\_arrival_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_{t+1} - (\text{days\_needed}_{t+1} \times \text{decay\_rate}(T_{t+1}, H_{t+1}))\right)$$

---

### Subsystem E: Commercial & Order Invariants

These terms are constant throughout an individual delivery episode:
* `qty_boxes`: physical cargo load volume.
* `freight_value`: contract freight revenue tariff $= 300.0 + (3.00 \times \text{qty\_boxes})$.
* `initial_distance_km`: dispatch origin distance baseline.
* `deadline_sla_days`: contract agreed delivery deadline.
* `transport_avg_velocity`: vehicle fleet speed capability.

---

### Subsystem F: Episode Termination Conditions (`done`)

An episode terminates (`done = True`) strictly when any of the following boundary conditions are met:
1. **Successful / Final Arrival**: $\text{distance\_remaining\_km} \le 0.0$.
2. **Emergency Cut-Loss**: $\text{action} == 2$ (`DESTROY`).
3. **Horizon Timeout**: $\text{days\_in\_transit} \ge 15\text{ days}$.

---

### Subsystem G: Carrier Operating Gross Margin Economic Reward Model ($\mathcal{R}$)

The reward function enforces the financial dynamics of a commercial cold-chain carrier:
1. **Step Transition (`done = False`)**:
   Operating cash burn for fuel, reefer power, driver wages, and express corridor tolls:
   $$r_{\text{step}} = -\frac{\text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}$$
   * $\text{Action 0 (WAIT)}$:
     * Route clear: $\text{direct\_cost} = 20.0 + (0.04 \times \text{qty\_boxes})\text{ €}$
     * Roadblock active: $\text{direct\_cost} = 30.0\text{ €}$
   * $\text{Action 1 (DEVIATE)}$:
     * $\text{direct\_cost} = 170.0 + (0.06 \times \text{qty\_boxes})\text{ €}$
   * $\text{Action 2 (DESTROY)}$:
     * Instantaneous termination; direct driving cost is $0.0\text{ €}$.

2. **Terminal Transition (`done = True`): $r_{\text{terminal}}$**:
   On termination, accounts settle under the transport contract. Crucially, on non-destruction steps ($\text{action} \ne 2$), the final day's direct operating cost ($\text{direct\_cost}$) is subtracted from the gross terminal settlement:
   $$r_{\text{terminal}} = \begin{cases}
   \dfrac{\text{settlement} - \text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} \in \{0, 1\} \text{ (WAIT or DEVIATE)} \\[10pt]
   \dfrac{\text{settlement}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} = 2 \text{ (DESTROY: scrapping fee covers disposal)}
   \end{cases}$$

   The contractual gross settlement amounts are:
   * **Dock Arrival with Viable Cargo** ($\text{distance\_remaining\_km} \le 0.0$ and $\text{actual\_quality} \ge 25.0\%$):
     $$\text{sla\_penalty} = (30.0 + 0.15 \times \text{qty\_boxes}) \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
     $$\text{settlement} = \left[\text{freight\_value} \times \left(\frac{\text{actual\_quality}}{100.0}\right)\right] - \text{sla\_penalty}$$
   * **Dock Rejection / Spoiled Cargo** ($\text{actual\_quality} < 25.0\%$ or horizon timeout):
     $$\text{settlement} = -(500.0 + 1.50 \times \text{qty\_boxes})$$
   * **Emergency Scrapping (`DESTROY`)**:
     * Ruined cargo ($\text{actual\_quality} < 25.0\%$): $\text{settlement} = -(100.0 + 0.20 \times \text{qty\_boxes})$
     * Viable cargo ($\text{actual\_quality} \ge 25.0\%$): $\text{settlement} = -(800.0 + 2.00 \times \text{qty\_boxes})$

---

## 3. Action Modulation Matrix

| State Feature | `0: WAIT / Standard Drive` | `1: DEVIATE / Express Bypass` | `2: DESTROY / Scrapping` |
|:---|:---:|:---:|:---:|
| `distance_remaining_km` | Decreases by $\approx 410\text{ km} \times (\text{vel}/50)$ (or $0 \dots 50$ if blocked) | **Decreases by $\approx 620\text{ km} \times (\text{vel}/50)$** | Vehicle halted at current km |
| `transport_avg_velocity` | Constant per order | Constant per order | Constant per order |
| `disruption_active` | Persists ($65\%$) or clears naturally ($35\%$) | **Immediately Cleared ($0$)** | Cleared ($0$) |
| `temperature` | Real reefer compressor ($1.0\%$ failure risk) | Real reefer compressor ($1.0\%$ failure risk) | Terminal |
| `actual_quality` | Biological decay based on $T, H$ | Biological decay based on $T, H$ | **Immediately $0.0$** |
| `timeoff_sla_days` | Drops if blocked; advances if clear | **Preserved / Recovered** | Terminal |
| `is_last_step` (`done`) | `True` if arrived or timed out | `True` if arrived or timed out | **Immediately `True`** |

---

## 4. Python Environment Step Implementation

```python
def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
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

    # 1. Action-dependent spatial and road updates
    if action_idx == 1:  # DEVIATE
        advance_km = float(self.rng.uniform(580.0, 660.0)) * speed_ratio
        disruption = 0
    elif action_idx == 2:  # DESTROY
        advance_km = 0.0
        disruption = 0
    else:  # WAIT
        if s["disruption_active"] == 1:
            advance_km = float(self.rng.uniform(0.0, 50.0)) * speed_ratio
            disruption = 0 if self.rng.random() < 0.35 else 1
        else:
            advance_km = float(self.rng.uniform(380.0, 440.0)) * speed_ratio
            disruption = 1 if self.rng.random() < 0.10 else 0

    # 2. Distance and time updates
    dist_left = max(0.0, s["distance_remaining_km"] - advance_km) if action_idx != 2 else float(s["distance_remaining_km"])
    days_in_transit = s["days_in_transit"] + 1

    # 3. Realistic thermal and quality physics (3 Operational Modes with Inertia)
    roll = float(self.rng.random())
    if roll < self.reefer_breakdown_prob:
        temp = float(self.rng.uniform(22.0, 38.0))
        humidity = float(self.rng.choice([self.rng.uniform(20.0, 40.0), self.rng.uniform(93.0, 100.0)]))
    elif roll < (self.reefer_breakdown_prob + self.thermal_drift_prob):
        temp = float(self.rng.uniform(3.6, 7.5))
        humidity = float(self.rng.choice([self.rng.uniform(70.0, 84.0), self.rng.uniform(93.0, 98.0)]))
    else:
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

    next_state_vec = extract_state_vector(self.current_state)
    return next_state_vec, scaled_reward, self.is_done, {
        "raw_reward": raw_reward,
        "state": self.current_state,
        "state_dict": self.current_state,
    }
```

### Canonical Transition Reward Function (`domain.py`)

```python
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
```
