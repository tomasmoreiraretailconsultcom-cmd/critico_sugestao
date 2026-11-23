# Environment & Transition Dynamics Specification (Carrier Operating Gross Margin Model)

## 1. Overview & Simulation Architecture

The digital twin environment (`DeliveryEnvironment` in `train_online/environment.py`) simulates active refrigerated freight transit step-by-step from the perspective of an autonomous commercial logistics carrier. At each decision epoch $t$, the agent receives the canonical 15-dimensional state vector $s_t \in \mathbb{R}^{15}$ (including the active buyer's `min_quality_threshold`) and selects an action $a_t \in \{0, 1, 2\}$. 

The environment's `step(action)` method executes the physical, thermal, and economic transitions, returning:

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
        │  1. Spatial Physics (Velocity × Driving Hours)         │
        │  2. Cold-Chain Thermodynamics & Freshness Decay        │
        │  3. Derived Features (SLA Slack & Lookahead Quality)   │
        │  4. Termination & Buyer-Tier Margin Settlement         │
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
  * Daily driving hours are sampled directly around the 8-hour shift:
    $$h \sim \text{Uniform}(7.0, 9.0)\text{ h}$$
  * With $10\%$ daily probability, a partial-day traffic/border/weather delay reduces driving hours by $\delta_h \sim \text{Uniform}(2.0, 5.0)\text{ h}$:
    $$h_{\text{eff}} = \max(0.0,\; h - \delta_h)$$
  * **Distance Update**:
    $$\Delta d = \text{transport\_avg\_velocity} \times h_{\text{eff}}$$
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Action 1: `DEVIATE / Divert to Secondary Buyer`**:
  * The original route stops immediately, and a new shorter route/contract is generated for a secondary buyer with a much lower quality threshold (`20.0%` vs. `70.0%` for the primary buyer) and a distinct lower-margin freight tariff ($100.0 + 1.50 \times \text{qty\_boxes}$).
  * New route distance: $d_{\text{new}} \sim \text{Uniform}(150.0, 600.0)\text{ km}$, with a fresh SLA deadline.
  * The episode settles and terminates immediately under the secondary buyer's contract (allowing `DEVIATE` at most once per episode).

* **Action 2: `DESTROY / Emergency Scrapping`**:
  * Transit is permanently halted; vehicle diverts to nearest waste facility to scrap spoiled cargo.
  * Advance: $\Delta d = 0.0\text{ km/day}$
  * $\text{distance\_remaining\_km}_{t+1} = \text{distance\_remaining\_km}_t$ (truck halted in-place)

---

### Subsystem B: Cold-Chain Thermodynamics & Spoilage

Temperature and cargo quality follow coupled mechanical, thermal, and hygrometric thermodynamics:

#### 1. Temperature & Humidity Evolution ($T, H$):
Subsystem B models real-world refrigerated container (*reefer*) thermodynamics with micro-controller setpoints, thermal inertia, and distinct operating modes:

* **Mode 1: Controlled Nominal Cooling ($95.0\%$ daily probability when not in breakdown)**:
  * Reefer controller maintains cargo in optimal preservation range ($0.0^\circ\text{C} \text{ to } 3.5^\circ\text{C}$) if already nominal, or cools down via thermal inertia without instantaneous clipping to $3.5^\circ\text{C}$:
    $$T_{t+1} = 0.7 \times T_t + 0.3 \times 1.8 + \epsilon_T, \quad \epsilon_T \sim \mathcal{N}(0, 0.25^2)$$
    $$H_{t+1} = 0.7 \times H_t + 0.3 \times 88.5 + \epsilon_H, \quad \epsilon_H \sim \mathcal{N}(0, 0.70^2)$$
* **Mode 2: Thermal Drift / Partial Efficiency Loss ($4.0\%$ daily stochastic risk)**:
  * Evaporator coil icing (*defrost failure*), dirty condenser filters, or compromised door seal under hot ambient weather:
    $$T_{t+1} \sim \text{Uniform}(3.6, 7.5)^\circ\text{C}$$
    $$H_{t+1} \sim \text{Choice}([\text{Uniform}(70.0, 84.0),\; \text{Uniform}(93.0, 98.0)])$$
* **Mode 3: Catastrophic Reefer Breakdown ($1.0\%$ daily onset risk; $85.0\%$ daily fault persistence when $T_t > 18.0^\circ\text{C}$)**:
  * Mechanical diesel generator failure or total refrigerant loss. Once broken ($T_t > 18.0^\circ\text{C}$), the fault persists with $85\%$ daily probability ($15\%$ chance of roadside repair):
    $$T_{t+1} \sim \text{Uniform}(22.0, 38.0)^\circ\text{C} \text{ (onset) or } \text{clip}(0.85 T_t + 0.15 \times 30.0 + \epsilon, 22.0, 40.0)^\circ\text{C} \text{ (persisting)}$$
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

$$\text{actual\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_t - \text{decay\_rate}(T_t, H_t)\right)$$

* If action is `DESTROY`: $\text{actual\_quality}_{t+1} = 0.0$ (cargo scrapped).

---

### Subsystem C: Derived SLA Punctuality & Lookahead Features

#### 1. Calendar Time:
$$\text{days\_in\_transit}_{t+1} = \text{days\_in\_transit}_t + 1$$
$$\text{day}_{t+1} = (\text{day}_t \pmod{30}) + 1$$

#### 2. Dynamic SLA Slack (`timeoff_sla_days`):
Calculates remaining schedule cushion before late penalties apply:
$$\text{days\_needed}_{t+1} = \left\lceil \frac{\text{distance\_remaining\_km}_{t+1}}{\text{daily\_capacity}} \right\rceil$$
$$\text{timeoff\_sla\_days}_{t+1} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}_{t+1}) - \text{days\_needed}_{t+1}$$

#### 3. Lookahead Freshness (`estimated_arrival_quality`):
Projects expected cargo quality at destination under current thermal/humidity conditions:
$$\text{estimated\_arrival\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_{t+1} - (\text{days\_needed}_{t+1} \times \text{decay\_rate}(T_{t+1}, H_{t+1}))\right)$$

---

### Subsystem D: Commercial & Order Parameters

These terms remain constant throughout the primary route (and on `DEVIATE`, the contract fields `freight_value`, `initial_distance_km`, and `deadline_sla_days` switch to the secondary buyer's contract upon immediate settlement):
* `qty_boxes`: physical cargo load volume (invariant throughout the episode).
* `freight_value`: contract freight revenue tariff — Primary $= 300.0 + (3.00 \times \text{qty\_boxes})$; Secondary $= 100.0 + (1.50 \times \text{qty\_boxes})$.
* `initial_distance_km`: dispatch origin distance baseline (updated on `DEVIATE`).
* `deadline_sla_days`: contract agreed delivery deadline (updated on `DEVIATE`).
* `transport_avg_velocity`: vehicle fleet speed capability (invariant throughout the episode).

---

### Subsystem E: Episode Termination Conditions (`done`)

An episode terminates (`done = True`) strictly when any of the following boundary conditions are met:
1. **Successful / Final Arrival**: $\text{distance\_remaining\_km} \le 0.0$.
2. **Secondary Buyer Diversion**: $\text{action} == 1$ (`DEVIATE`) — original route stops and settles under the generated secondary-buyer contract.
3. **Emergency Cut-Loss**: $\text{action} == 2$ (`DESTROY`).
4. **Horizon Timeout**: $\text{days\_in\_transit} \ge 15\text{ days}$.

---

### Subsystem F: Carrier Operating Gross Margin Economic Reward Model ($\mathcal{R}$)

The reward function enforces the financial dynamics of a commercial cold-chain carrier with distinct buyer-tier tariffs:
1. **Step Transition (`done = False`)**:
   Operating cash burn for fuel, reefer power, and driver wages:
   $$r_{\text{step}} = -\frac{\text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}$$
   * $\text{Action 0 (WAIT)}$:
     * $\text{direct\_cost} = 20.0 + (0.04 \times \text{qty\_boxes})\text{ €}$
   * $\text{Action 1 (DEVIATE)}$:
     * One-time rerouting/brokerage fee: $\text{direct\_cost} = 170.0 + (0.06 \times \text{qty\_boxes})\text{ €}$
   * $\text{Action 2 (DESTROY)}$:
     * Instantaneous termination; direct driving cost is $0.0\text{ €}$.

2. **Terminal Transition (`done = True`): $r_{\text{terminal}}$**:
   On termination, accounts settle under the active buyer's contract. Crucially, on non-destruction steps ($\text{action} \ne 2$), the final day's direct cost / rerouting fee ($\text{direct\_cost}$) is subtracted from the gross terminal settlement:
   $$r_{\text{terminal}} = \begin{cases}
   \dfrac{\text{settlement} - \text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} \in \{0, 1\} \text{ (WAIT or DEVIATE)} \\[10pt]
   \dfrac{\text{settlement}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} = 2 \text{ (DESTROY: scrapping fee covers disposal)}
   \end{cases}$$

   The contractual gross settlement amounts are:
   * **Primary Buyer Dock Arrival with Viable Cargo** ($\text{action} = 0$, $\text{distance\_remaining\_km} \le 0.0$, and $\text{actual\_quality} \ge 70.0\%$):
     $$\text{freight\_primary} = 300.0 + 3.00 \times \text{qty\_boxes}$$
     $$\text{sla\_penalty} = (30.0 + 0.15 \times \text{qty\_boxes}) \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
     $$\text{settlement} = \left[\text{freight\_primary} \times \left(\frac{\text{actual\_quality}}{100.0}\right)\right] - \text{sla\_penalty}$$
   * **Secondary Buyer Diversion with Viable Cargo** ($\text{action} = 1$ and $\text{actual\_quality} \ge 20.0\%$):
     $$\text{freight\_secondary} = 100.0 + 1.50 \times \text{qty\_boxes}$$
     $$\text{settlement} = \text{freight\_secondary} \times \left(0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0}\right)$$
   * **Dock Rejection / Spoiled Cargo** ($\text{actual\_quality} < \text{min\_quality\_threshold}$ or horizon timeout):
     $$\text{settlement} = -(500.0 + 1.50 \times \text{qty\_boxes})$$
   * **Emergency Scrapping (`DESTROY`)**:
     * Static per-box disposal fee regardless of current cargo quality: $\text{settlement} = -(100.0 + 0.20 \times \text{qty\_boxes})$

---

## 3. Action Modulation Matrix

| State Feature | `0: WAIT / Standard Drive` | `1: DEVIATE / Secondary Buyer` | `2: DESTROY / Scrapping` |
|:---|:---:|:---:|:---:|
| `distance_remaining_km` | Decreases by $\text{vel} \times h_{\text{eff}}$ ($h \sim U(7,9)$, $10\%$ chance of $2\text{--}5\text{h}$ delay) | **Route stops; new route sampled ($150 \dots 600\text{ km}$)** | Vehicle halted at current km |
| `min_quality_threshold` | Primary buyer ($70.0\%$) | **Secondary buyer ($20.0\%$)** | Terminal |
| `freight_value` | Primary tariff ($300 + 3.00 \times \text{boxes}$) | **Secondary tariff ($100 + 1.50 \times \text{boxes}$)** | Terminal |
| `temperature` | Real reefer compressor ($1.0\%$ failure risk) | Real reefer compressor ($1.0\%$ failure risk) | Terminal |
| `actual_quality` | Biological decay based on $T, H$ | Biological decay based on $T, H$ | **Immediately $0.0$** |
| `is_last_step` (`done`) | `True` if arrived or timed out | **Immediately `True`** | **Immediately `True`** |

---

## 4. Python Environment Step Implementation

```python
def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
    if self.is_done:
        return extract_state_vector(self.current_state), 0.0, True, {
            "raw_reward": 0.0, "state_dict": self.current_state, "status": "already_done"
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
    raw_reward, scaled_reward = compute_reward(s, action_idx, self.current_state, done=self.is_done)
    return extract_state_vector(self.current_state), scaled_reward, self.is_done, {
        "raw_reward": raw_reward, "state_dict": self.current_state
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
