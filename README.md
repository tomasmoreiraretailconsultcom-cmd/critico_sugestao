# Cold-Chain Logistics MDP & Reinforcement Learning System (Carrier Operating Gross Margin Model)

## 1. Domain & Economic Overview

This project implements an autonomous cold-chain decision system using **Discrete Soft Actor-Critic (SAC) + Conservative Q-Learning (CQL)**.

### The Carrier Economic Perspective
Unlike cargo-ownership formulations where agents buy, hold, and sell wholesale merchandise, this project models the decision process from the authentic perspective of a **Commercial Cold-Chain Carrier**:
1. **The carrier does not own the cargo**: The carrier charges a contract freight tariff strictly based on transport capacity (`qty_boxes`):
   $$\text{freight\_value} = 300.0 + (3.00 \times \text{qty\_boxes})$$
2. **Every day on the road burns cash ($r_{\text{step}} < 0$)**: Trucks incur continuous physical operating expenses for diesel fuel, active refrigeration compressor load, and driver wages.
3. **Contract settlement occurs at termination ($r_{\text{terminal}}$)**:
   - On successful delivery at the customer dock, the carrier collects the freight revenue (modulated by cargo freshness) minus late delivery SLA penalties, deducting the final day's operating costs.
   - If cargo arrives spoiled or dock rejection occurs, the carrier forfeits 100% of the freight and incurs disposal/damage liabilities, deducting the final day's operating costs.
   - If the delivery is aborted in-transit via emergency scrapping (`DESTROY`), the carrier pays a static per-box disposal fee: $-(100.0 + 0.20 \times \text{qty\_boxes})\text{ €}$.

### The 3 Discrete Operational Actions
* **`0: WAIT / Standard Drive`**: Proceed along the planned route under standard operating protocols.
* **`1: DEVIATE / Secondary Buyer Diversion`**: Stop the original route and divert cargo to a secondary buyer with a lower quality threshold ($\ge 20\%$) at a discounted freight tariff and one-time rerouting/brokerage fee.
* **`2: DESTROY / Emergency Scrapping`**: Terminate transit immediately and scrap degraded cargo at a certified bio-waste facility.

### Dual-Phase RL Architecture
1. **Phase 1: Offline / Batch RL (`train_offline.py`)**: Pre-trains policy $\pi_\theta(a|s)$ and Twin Q-critics $Q_\phi(s, a)$ on a historical batch dataset of 1,500 deliveries using **Discrete SAC + CQL** to prevent out-of-distribution overestimation.
2. **Phase 2: Online Digital Twin Simulation (`train_online/start_train_online.py`)**: Continuously fine-tunes the policy inside a digital twin environment (`DeliveryEnvironment`) using SAC's natural maximum-entropy exploration.

---

## 2. Mathematical MDP Formulation: $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$

### 2.1 State Space ($\mathcal{S}$) — Strict 15-Dimensional Vector
The observation vector $s_t \in \mathbb{R}^{15}$ provides a standardized continuous state representation:

| Index | Feature Name | Type | Normalizer | Normal Range / Units | Description & Economic Role |
|:---:|:---|:---:|:---:|:---:|:---|
| **0** | `month` | Discrete | $12.0$ | $1 \dots 12$ | Captures ambient seasonality (summer heatwaves vs. winter conditions). |
| **1** | `day` | Discrete | $31.0$ | $1 \dots 31$ | Calendar day of month; tracks delivery schedule progression. |
| **2** | `days_in_transit` | Continuous | $15.0$ | $0 \dots 15\text{ days}$ | Cumulative elapsed transit days since dispatch ($t = 0, 1, 2, \dots$). |
| **3** | `deadline_sla_days` | Discrete | $15.0$ | $1 \dots 15\text{ days}$ | Contractual delivery window specified in the service agreement. |
| **4** | `timeoff_sla_days` | Continuous | $10.0$ (`[-1.5, 1.5]`) | $-10.0 \dots +10.0\text{ days}$ | **Dynamic SLA Slack**: Days ahead (+) or behind (-) schedule based on vehicle velocity. |
| **5** | `distance_remaining_km` | Continuous | $2500.0$ | $0.0 \dots 2500.0\text{ km}$ | Remaining highway distance to customer destination dock. |
| **6** | `initial_distance_km` | Continuous | $2500.0$ | $500.0 \dots 2500.0\text{ km}$ | Baseline total route distance established at trip origin dispatch. |
| **7** | `transport_avg_velocity` | Continuous | $100.0$ | $30.0 \dots 90.0\text{ km/h}$ | Assigned transport speed capability (e.g., 40 km/h tractor, 50 km/h reefer, 75 km/h express van). |
| **8** | `qty_boxes` | Continuous | $1200.0$ | $100 \dots 1200\text{ boxes}$ | Physical cargo volume; directly scales fuel consumption, reefer workload, and freight tariff. |
| **9** | `freight_value` | Continuous | $5000.0$ | $250.0 \dots 3900.0\text{ €}$ | **Contract Freight Revenue**: Primary $300.0 + 3.00 \times \text{qty\_boxes}$; Secondary $100.0 + 1.50 \times \text{qty\_boxes}$. |
| **10** | `temperature` | Continuous | $40.0$ | $-5.0 \dots 40.0^\circ\text{C}$ | Container internal temperature (optimal: $0.0\text{--}3.5^\circ\text{C}$; drift: $3.5\text{--}7.5^\circ\text{C}$; failure: $>18^\circ\text{C}$). |
| **11** | `humidity` | Continuous | $100.0$ | $15.0 \dots 100.0\%$ | Relative humidity inside reefer (optimal: $85.0\text{--}92.0\%$). |
| **12** | `actual_quality` | Continuous | $100.0$ | $0.0 \dots 100.0\%$ | Real-time biological freshness index. |
| **13** | `estimated_arrival_quality` | Continuous | $100.0$ | $0.0 \dots 100.0\%$ | Lookahead projected freshness upon arrival given speed and current decay rates. |
| **14** | `min_quality_threshold` | Continuous | $100.0$ | $20.0\% \text{ or } 70.0\%$ | Active buyer's minimum acceptable quality ($70\%$ primary buyer; $20\%$ secondary buyer on `DEVIATE`). |

---

### 2.2 Detailed Calculations of Engineered State Features

#### Dynamic SLA Slack (`timeoff_sla_days`)
Calculates the operational schedule buffer against the assigned vehicle's daily transit range (assuming 8 driving hours per day):
$$\text{daily\_capacity} = \max(100.0,\; \text{transport\_avg\_velocity} \times 8\text{ h/day})$$
$$\text{days\_needed} = \left\lceil \frac{\text{distance\_remaining\_km}}{\text{daily\_capacity}} \right\rceil$$
$$\text{timeoff\_sla\_days} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}) - \text{days\_needed}$$
Normalized value: $\text{clip}(\text{timeoff\_sla\_days} / 10.0, -1.5, 1.5)$.

#### Coupled Biological Decay & Lookahead Freshness (`estimated_arrival_quality`)
Freshness degradation couples thermal conditions and hygrometric moisture loss:
$$\text{thermal\_decay}(T) = \begin{cases} 
1.5\% / \text{day}, & \text{if } 0.0^\circ\text{C} \le T \le 3.5^\circ\text{C} \text{ (Nominal optimal cooling)} \\
1.5 + (T - 3.5) \times 1.2\% / \text{day}, & \text{if } 3.5^\circ\text{C} < T \le 7.5^\circ\text{C} \text{ (Thermal drift / alert)} \\
6.3 + (T - 7.5) \times 1.8\% / \text{day}, & \text{if } 7.5^\circ\text{C} < T \le 18.0^\circ\text{C} \text{ (Severe thermal abuse)} \\
25.0\% / \text{day}, & \text{if } T > 18.0^\circ\text{C} \text{ (Catastrophic reefer breakdown)} \\
3.0\% / \text{day}, & \text{if } T < 0.0^\circ\text{C} \text{ (Freezing / chilling injury)}
\end{cases}$$

$$\text{hygrometric\_penalty}(H) = \begin{cases} 
(85.0 - H) \times 0.12\% / \text{day}, & \text{if } H < 85.0\% \text{ (Desiccation and moisture shrinkage)} \\
0.0\% / \text{day}, & \text{if } 85.0\% \le H \le 92.0\% \text{ (Optimal humidity band)} \\
(H - 92.0) \times 0.25\% / \text{day}, & \text{if } H > 92.0\% \text{ (Condensation and mold growth)} 
\end{cases}$$

$$\text{decay\_rate}(T, H) = \text{thermal\_decay}(T) + \text{hygrometric\_penalty}(H)$$
$$\text{estimated\_arrival\_quality} = \max\left(0.0,\; \text{actual\_quality} - (\text{days\_needed} \times \text{decay\_rate}(T, H))\right)$$

---

## 3. Carrier Operating Gross Margin Economic Reward Model ($\mathcal{R}$)

### Why Intermediate Rewards are Negative and Terminal Rewards are Positive
In commercial haulage, trucks do not generate cash while rolling; they consume resources. Every operating day incurs unavoidable cash outlays:
* Diesel fuel consumption scales with gross vehicle weight (`qty_boxes`).
* Reefer compressor mechanical work increases under thermal stress and heavy payloads.
* Secondary-buyer diversion incurs a one-time rerouting and brokerage fee.

Consequently, **non-terminal rewards are strictly negative** ($r_{\text{step}} < 0$). The financial reward is realized **only upon contract settlement at the destination dock** ($r_{\text{terminal}}$). The agent learns to minimize in-transit operating cash burn while ensuring on-time, high-freshness dock arrivals to capture the positive freight margin.

All rewards are scaled by $\text{REWARD\_SCALE\_DIVISOR} = 500.0$ without artificial clipping.

### 3.1 Step Operating Costs (`done = False`): $r_{\text{step}} < 0$
* **Action 0 (`WAIT` / Standard Drive)**:
  * $\text{cost} = 20.0 + (0.04 \times \text{qty\_boxes})\text{ €}$
* **Action 1 (`DEVIATE` / Secondary Buyer Diversion)**:
  * One-time rerouting/brokerage fee: $\text{cost} = 170.0 + (0.06 \times \text{qty\_boxes})\text{ €}$
* **Step Reward**:
  $$r_{\text{step}} = -\frac{\text{cost}}{\text{REWARD\_SCALE\_DIVISOR}}$$

### 3.2 Terminal Settlement & Transition Reward (`done = True`): $r_{\text{terminal}}$
When the episode terminates, the active buyer's contract settles. Crucially, on non-destruction steps ($\text{action} \ne 2$), the final day's direct operating cost / rerouting fee ($\text{cost}$) is subtracted from the gross terminal settlement:

$$r_{\text{terminal}} = \begin{cases}
\dfrac{\text{settlement} - \text{cost}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} \in \{0, 1\} \text{ (WAIT or DEVIATE)} \\[10pt]
\dfrac{\text{settlement}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{if } \text{action} = 2 \text{ (DESTROY: disposal fee covers termination)}
\end{cases}$$

The contractual settlement amounts are:

1. **Primary Buyer Delivery (`action == 0`, `distance_remaining_km <= 0`, and `actual_quality >= 70.0`)**:
   $$\text{freight\_primary} = 300.0 + 3.00 \times \text{qty\_boxes}$$
   $$\text{sla\_penalty} = \left( 30.0 + 0.15 \times \text{qty\_boxes} \right) \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
   $$\text{settlement} = \left[ \text{freight\_primary} \times \left( \frac{\text{actual\_quality}}{100.0} \right) \right] - \text{sla\_penalty}$$

2. **Secondary Buyer Diversion (`action == 1` and `actual_quality >= 20.0`)**:
   Original route stops and a lower-margin secondary-buyer contract settles immediately:
   $$\text{freight\_secondary} = 100.0 + 1.50 \times \text{qty\_boxes}$$
   $$\text{settlement} = \text{freight\_secondary} \times \left( 0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0} \right)$$

3. **Dock Rejection / Spoiled Cargo (`actual_quality < min_quality_threshold` or timeout)**:
   Zero freight collected ($0\text{ €}$) plus disposal liability and shipper damage claim:
   $$\text{settlement} = -(500.0 + 1.50 \times \text{qty\_boxes})$$

4. **Emergency Scrapping (`action == 2: DESTROY`)**:
   Static per-box disposal fee regardless of current cargo quality:
   $$\text{settlement} = -(100.0 + 0.20 \times \text{qty\_boxes})$$

### 3.3 Reference Implementation (`domain.py`)
```python
def compute_reward(state: Dict[str, Any], action: int, next_state: Dict[str, Any], done: bool = False) -> Tuple[float, float]:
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

---

## 4. Execution & Training Pipeline Guide

### Step 1: Generate Offline Dataset
Regenerate the 1,500 delivery trajectories under the 15-D state space and Carrier Gross Margin economic formulas:
```powershell
py generate_new_dataset.py
```
* Output: `data/dataset_1500_deliveries_batch.csv` (~4,300 transitions).

### Step 2: Phase 1 Offline Pre-Training (Discrete SAC + CQL)
Train policy and Twin-Critic networks purely on batch transitions:
```powershell
py train_offline.py
```
* **Hyperparameters**: Epochs: 45 (10 Critic Warmup) | Batch Size: 64 | Actor LR: $1.5\times 10^{-4}$ | Critic LR: $3\times 10^{-4}$ | CQL $\alpha = 0.15$.
* Checkpoints: `checkpoints/best_actor.pt`, `checkpoints/best_critic.pt`, `checkpoints/replay_buffer.pt`.
* Metrics curve plot: `plots/offline_training_curves.png`.

### Step 3: Phase 2 Online Simulation Fine-Tuning
Fine-tune the policy inside the continuous digital twin environment:
```powershell
py train_online/start_train_online.py
```
* **Exploration**: Pure Maximum-Entropy policy sampling $a \sim \pi_\theta(\cdot|s)$ governed by auto-tuned temperature $\alpha$. No random ε-greedy perturbations or heuristic crisis overrides.
* Checkpoints: `checkpoints/online_best_actor.pt`, `checkpoints/online_best_critic.pt`, `checkpoints/online_replay_buffer.pt`.

### Step 4: Paired Baseline & RL Evaluation
Benchmark Fixed (Always `WAIT`), Heuristic (Rule-Based), Offline SAC+CQL, and Online SAC+CQL across 500 paired out-of-sample episodes:
```powershell
py evaluate_baselines.py
```
* Outputs: `data/baseline_comparison.csv` and `plots/baseline_comparison.png`.

### Step 5: Launch Interactive Streamlit Dashboard
Launch the Human-in-the-Loop decision support interface:
```powershell
streamlit run app.py
```
Features:
* Real-time 15-D state inspector with direct Contract Freight Tariff calculation ($300 + 3 \times \text{qty\_boxes}$).
* Autonomous approval badge (when $\max_a \pi(a|s) \ge \tau$) vs. Human Supervisor escalation with candidate filtering.
* Day-by-step journey flight log tracking physical advance and economic margin in Euros (€).
