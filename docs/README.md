# Supply Chain Advisor AI Agent — Cold-Chain Logistics MDP & Reinforcement Learning System

## 1. Domain & Economic Overview

The **Supply Chain Advisor AI Agent** is an autonomous cold-chain logistics decision system powered by **Context-Conditioned Discrete Soft Actor-Critic (SAC) + Conservative Q-Learning (CQL)**.

### The Carrier Economic Perspective
Unlike cargo-ownership formulations where agents buy, hold, and sell wholesale merchandise, this project models the decision process from the authentic perspective of a **Commercial Cold-Chain Carrier** operating under **variable per-client business constraints** (`ClientBusinessRules`):
1. **The carrier does not own the cargo**: The carrier charges a contract freight tariff based on transport capacity (`qty_boxes`) and the active client constraints:
   $$\text{freight\_primary} = \text{primary\_base\_fee} + (\text{primary\_margin\_per\_box} \times \text{qty\_boxes})$$
   *(Default client preset: $300.0 + 3.00 \times \text{qty\_boxes}\text{ €}$; additional presets such as `Fruit Retail` and arbitrary `Custom` constraint profiles—including inverted secondary-higher-than-primary margins—are supported without retraining.)*
2. **Every day on the road burns cash ($r_{\text{step}} < 0$)**: Trucks incur continuous physical operating expenses for diesel fuel, active refrigeration compressor load, and driver wages.
3. **Contract settlement occurs at termination ($r_{\text{terminal}}$)**:
   - On successful delivery at the primary buyer dock (`actual_quality >= primary_min_quality`), the carrier collects the primary freight revenue (modulated by cargo freshness) minus late delivery SLA penalties, deducting the final day's operating cost.
   - On secondary-buyer diversion (`DEVIATE`, `actual_quality >= secondary_min_quality`), the original route stops and settles immediately at the secondary buyer tariff minus the one-time rerouting/brokerage fee.
   - If cargo arrives spoiled, is rejected at the dock, or exceeds the 15-day horizon, the carrier forfeits 100% of the freight and incurs the client's rejection/disposal penalty, deducting the final day's operating/rerouting cost.
   - If the delivery is aborted in-transit via emergency scrapping (`DESTROY`), the carrier pays the client's disposal fee: $-(\text{destroy\_base\_fee} + \text{destroy\_fee\_per\_box} \times \text{qty\_boxes})\text{ €}$.

### The 3 Discrete Operational Actions
* **`0: WAIT` (Standard Drive)**: Proceed along the planned route under standard operating protocols.
* **`1: DEVIATE` (Secondary Buyer Diversion)**: Stop the original route and divert cargo to a secondary buyer with its configured quality threshold (default $\ge 20\%$), freight tariff, and one-time rerouting/brokerage fee.
* **`2: DESTROY` (Emergency Scrapping)**: Terminate transit immediately and scrap degraded cargo at a certified bio-waste facility.

### Dual-Phase RL Architecture & Neural Conditioning
* **Networks (`sac_cql/actor.py`, `sac_cql/critic.py`)**: 3-layer MLPs (192 hidden units per layer) with `LayerNorm` and `SiLU` activations for numerical stability and overfitting prevention across diverse economic constraint regimes.
* **5-Regime Universal Constraint Randomization (`domain.py`)**: During dataset generation and online simulation, `sample_random_client_rules` samples across (1) named presets (`Default`, `Fruit Retail`), (2) standard commercial carrier tariffs, (3) inverted/competitive secondary margins (where secondary margin exceeds primary margin), (4) targeted stress regimes (high `WAIT` cost, high `DEVIATE` fee, `DESTROY` fee exceeding rejection penalty, zero rejection penalty, high SLA penalty, strict/lenient/inverted quality floors), and (5) fully independent 7-D economic ratio sampling.
1. **Phase 1: Offline / Batch RL (`train_offline.py`)**: Pre-trains policy $\pi_\theta(a|s)$ and Twin Q-critics $Q_\phi(s, a)$ for up to 40 epochs (8 critic warmup, batch size 256, `AdamW` with `weight_decay = 1e-4`, `CosineAnnealingLR`, `CQL_ALPHA = 0.015`, `TARGET_ENTROPY_RATIO = 0.22`, $\gamma = 0.97$, `val_loss` early stopping with patience 8, and unbiased expected-return Bellman target for variable-horizon fairness) on a 12,000-order domain-randomized batch dataset (`data/dataset_deliveries_batch.csv`).
2. **Phase 2: Online Digital Twin Simulation (`train_online/start_train_online.py`)**: Fine-tunes the policy for 10,000 episodes inside `DeliveryEnvironment` across randomized client business constraints (`CQL_ALPHA = 0.0`, `TARGET_ENTROPY_RATIO = 0.15`) using SAC maximum-entropy sampling with a decaying $\varepsilon$-exploration floor ($0.15 \to 0.02$).

---

## 2. Mathematical MDP Formulation: $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$

### 2.1 State Space ($\mathcal{S}$) — 26-Dimensional Scale-Invariant Vector
The observation vector $s_t \in \mathbb{R}^{26}$ combines operational/thermal state, **7 dimensionless client economic ratios** normalized by the episode monetary scale $S_{\text{ep}}$, and **4 deterministic zero-leakage action/quality margin projections**:

$$S_{\text{ep}} = \max\left(\text{primary\_freight},\; \text{secondary\_freight},\; \text{rejection\_penalty},\; \text{destroy\_fee},\; \text{deviate\_fee},\; \text{wait\_daily\_cost},\; \text{sla\_daily\_penalty},\; 100.0\right)$$

Because $S_{\text{ep}}$ bounds every single cost, tariff, and penalty magnitude, all 7 economic ratios are guaranteed to stay cleanly inside $[0.0, 1.0]$ without clipping for any arbitrary non-negative client business constraints.

| Index | Feature Name | Type | Normalizer / Clip | Typical Range / Units | Description & Economic Role |
|:---:|:---|:---:|:---:|:---:|:---|
| **0** | `month` | Discrete | $/ 12.0$ | $1 \dots 12$ | Captures ambient seasonality (summer heatwaves vs. winter conditions). |
| **1** | `day` | Discrete | $/ 31.0$ | $1 \dots 31$ | Calendar day of month; tracks delivery schedule progression. |
| **2** | `days_in_transit` | Continuous | $/ 15.0$ | $0 \dots 15\text{ days}$ | Cumulative elapsed transit days since dispatch ($t = 0, 1, 2, \dots$). |
| **3** | `deadline_sla_days` | Discrete | $/ 15.0$ | $1 \dots 15\text{ days}$ | Contractual delivery window specified in the service agreement. |
| **4** | `timeoff_sla_days` | Continuous | $/ 10.0$, `[-1.5, 1.5]` | $-10.0 \dots +10.0\text{ days}$ | **Dynamic SLA Slack**: Days ahead (+) or behind (-) schedule based on vehicle velocity. |
| **5** | `distance_remaining_km` | Continuous | $/ 2500.0$ | $0.0 \dots 2500.0\text{ km}$ | Remaining highway distance to primary buyer destination dock. |
| **6** | `initial_distance_km` | Continuous | $/ 2500.0$ | $500.0 \dots 2500.0\text{ km}$ | Baseline total route distance established at trip origin dispatch. |
| **7** | `transport_avg_velocity` | Continuous | $/ 100.0$ | $30.0 \dots 90.0\text{ km/h}$ | Assigned transport speed capability (e.g., 40 km/h heavy truck, 50 km/h reefer, 65 km/h express van). |
| **8** | `qty_boxes` | Continuous | $/ 1200.0$ | $100 \dots 1200\text{ boxes}$ | Physical cargo volume; scales operating costs, penalties, and freight tariffs. |
| **9** | `temperature` | Continuous | $/ 40.0$ | $-5.0 \dots 40.0^\circ\text{C}$ | Container internal temperature (optimal: $0.0\text{--}3.5^\circ\text{C}$; drift: $3.5\text{--}7.5^\circ\text{C}$; failure: $>18^\circ\text{C}$). |
| **10** | `humidity` | Continuous | $/ 100.0$ | $15.0 \dots 100.0\%$ | Relative humidity inside reefer (optimal: $85.0\text{--}92.0\%$). |
| **11** | `actual_quality` | Continuous | $/ 100.0$ | $0.0 \dots 100.0\%$ | Real-time biological freshness index. |
| **12** | `estimated_arrival_quality` | Continuous | $/ 100.0$ | $0.0 \dots 100.0\%$ | Lookahead projected freshness upon arrival given speed and current decay rate. |
| **13** | `min_quality_threshold` | Continuous | $/ 100.0$ | $30.0 \dots 95.0\%$ | Active buyer's minimum acceptable quality (default primary: $70\%$). |
| **14** | `secondary_min_quality` | Continuous | $/ 100.0$ | $5.0 \dots 70.0\%$ | Secondary buyer's minimum acceptable quality on `DEVIATE` (default: $20\%$). |
| **15** | `primary_freight_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of primary buyer freight revenue. |
| **16** | `secondary_freight_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of secondary buyer freight revenue. |
| **17** | `rejection_penalty_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of dock rejection / spoilage liability. |
| **18** | `destroy_fee_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of emergency scrapping disposal fee. |
| **19** | `wait_daily_cost_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of daily transit operating cost. |
| **20** | `deviate_fee_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of one-time diversion/brokerage fee. |
| **21** | `sla_daily_penalty_ratio` | Continuous | $/ S_{\text{ep}}$, `[0, 2]` | Dimensionless | Relative scale of daily late-delivery SLA penalty. |
| **22** | `primary_quality_margin` | Continuous | `/ 100.0`, `[-1, 1]` | Dimensionless | Lookahead freshness headroom vs. `min_quality_threshold`. |
| **23** | `secondary_quality_margin` | Continuous | `/ 100.0`, `[-1, 1]` | Dimensionless | Next-step quality headroom vs. `secondary_min_quality`. |
| **24** | `projected_wait_ratio` | Continuous | $/ S_{\text{ep}}$, `[-2, 1]` | Dimensionless | Deterministic projected `WAIT` margin under active constraints. |
| **25** | `projected_deviate_ratio` | Continuous | $/ S_{\text{ep}}$, `[-2, 1]` | Dimensionless | Deterministic projected `DEVIATE` margin under active constraints. |

---

### 2.2 Detailed Calculations of Engineered State Features

#### Dynamic SLA Slack (`timeoff_sla_days`)
Calculates the operational schedule buffer against the assigned vehicle's daily transit range (assuming 8 driving hours per day):
$$\text{daily\_capacity} = \max(100.0,\; \text{transport\_avg\_velocity} \times 8\text{ h/day})$$
$$\text{days\_needed} = \left\lceil \frac{\text{distance\_remaining\_km}}{\text{daily\_capacity}} \right\rceil$$
$$\text{timeoff\_sla\_days} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}) - \text{days\_needed}$$
Normalized value: $\text{clip}(\text{timeoff\_sla\_days} / 10.0,\; -1.5,\; 1.5)$.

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

## 3. Scale-Invariant Carrier Gross Margin Reward Model ($\mathcal{R}$)

### Why Intermediate Rewards are Negative and Terminal Rewards are Positive
In commercial haulage, trucks consume resources every day on the road and only realize revenue upon contract settlement. Consequently, **non-terminal rewards are strictly negative** ($r_{\text{step}} < 0$), and financial settlement occurs at episode termination ($r_{\text{terminal}}$).

To make a single policy generalize across clients with vastly different cargo values and contract constraints, all rewards are normalized by the episode monetary scale $S_{\text{ep}}$ (so critic Q-values convert back to Euros via $\hat{V}_{\text{EUR}} = Q(s, a) \times S_{\text{ep}}$).

### 3.1 Step Operating Costs (`done = False`): $r_{\text{step}} < 0$
* **Action 0 (`WAIT`)**: $\text{cost} = \text{wait\_daily\_base\_cost} + (\text{wait\_daily\_cost\_per\_box} \times \text{qty\_boxes})$ *(Default: $20.0 + 0.04 \times \text{qty\_boxes}\text{ €}$)*
* **Action 1 (`DEVIATE`)**: $\text{cost} = \text{deviate\_base\_fee} + (\text{deviate\_fee\_per\_box} \times \text{qty\_boxes})$ *(Default: $170.0 + 0.06 \times \text{qty\_boxes}\text{ €}$)*
* **Step Reward**:
  $$r_{\text{step}} = -\frac{\text{cost}}{S_{\text{ep}}}$$

### 3.2 Terminal Settlement & Transition Reward (`done = True`): $r_{\text{terminal}}$
On non-destruction steps ($\text{action} \ne 2$), the final day's operating cost / rerouting fee ($\text{cost}$) is deducted from gross settlement:

$$r_{\text{terminal}} = \begin{cases}
\dfrac{\text{settlement} - \text{cost}}{S_{\text{ep}}}, & \text{if } \text{action} \in \{0, 1\} \text{ (WAIT or DEVIATE)} \\[10pt]
\dfrac{\text{settlement}}{S_{\text{ep}}}, & \text{if } \text{action} = 2 \text{ (DESTROY: disposal fee covers termination)}
\end{cases}$$

The contractual gross settlements under the active `ClientBusinessRules` are:

1. **Primary Buyer Delivery (`action == 0`, `distance_remaining_km <= 0`, and `actual_quality >= primary_min_quality`)**:
   $$\text{sla\_penalty} = \text{sla\_daily\_penalty} \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
   $$\text{settlement} = \left[ \text{freight\_primary} \times \left( \frac{\text{actual\_quality}}{100.0} \right) \right] - \text{sla\_penalty}$$

2. **Secondary Buyer Diversion (`action == 1` and `actual_quality >= secondary_min_quality`)**:
   $$\text{settlement} = \text{freight\_secondary} \times \left( 0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0} \right)$$

3. **Dock Rejection / Spoiled Cargo (`actual_quality < min_quality_threshold` or horizon timeout)**:
   $$\text{settlement} = -\text{rejection\_penalty}$$
   *(Default: $-(500.0 + 1.50 \times \text{qty\_boxes})\text{ €}$)*

4. **Emergency Scrapping (`action == 2: DESTROY`)**:
   $$\text{settlement} = -\text{destroy\_fee}$$
   *(Default: $-(100.0 + 0.20 \times \text{qty\_boxes})\text{ €}$)*

### 3.3 Reference Implementation (`domain.py`)
```python
def compute_reward(
    state: Dict[str, Any],
    action: int,
    next_state: Dict[str, Any],
    done: bool = False,
    rules: Optional[ClientBusinessRules] = None,
) -> Tuple[float, float]:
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

---

## 4. Execution & Training Pipeline Guide

### Step 1: Generate Offline Dataset
Generate the 12,000 domain-randomized delivery trajectories under the 26-D scale-invariant state space:
```powershell
py generate_new_dataset.py
```
* Output: `data/dataset_deliveries_batch.csv`.

### Step 2: Phase 1 Offline Pre-Training (Discrete SAC + CQL)
Train policy and Twin-Critic networks purely on batch transitions:
```powershell
py train_offline.py
```
* Checkpoints: `checkpoints/best_actor.pt`, `checkpoints/best_critic.pt`, `checkpoints/replay_buffer.pt`.
* Metrics curve plot: `plots/offline_training_curves.png`.

### Step 3: Phase 2 Online Simulation Fine-Tuning
Fine-tune the policy inside the continuous digital twin environment:
```powershell
py train_online/start_train_online.py
```
* **Exploration**: Maximum-entropy policy sampling $a \sim \pi_\theta(\cdot|s)$ with auto-tuned temperature $\alpha$ and decaying $\varepsilon$-exploration floor.
* Checkpoints: `checkpoints/online_best_actor.pt`, `checkpoints/online_best_critic.pt`, `checkpoints/online_replay_buffer.pt`.
* Metrics curve plot: `plots/online_training_curves.png`.

### Step 4: Paired Baseline & RL Evaluation
Benchmark Fixed (Always `WAIT`), Heuristic (Rule-Based), Offline SAC+CQL, and Online SAC+CQL across 500 paired out-of-sample episodes:
```powershell
py evaluate_baselines.py
```
* Outputs: `data/baseline_comparison.csv` and `plots/baseline_comparison.png`.

### Step 5: Launch Interactive Streamlit Demos

#### A. Decision Dashboard (`app.py`) — Human-in-the-Loop Simulator
```powershell
streamlit run app.py
```
Features:
* Real-time 26-D scale-invariant state simulator with live sliders for distance, speed, cargo quality, temperature, humidity, SLA, and box count.
* Autonomous approval badge ($\max_a \pi(a|s) \ge \tau$) vs. Human Supervisor escalation with disqualified-action filtering ($\pi(a|s) < \varepsilon$).
* **Client Business Constraints** tab with presets (`Default`, `Fruit Retail`) and `Custom` live tuning. Selecting a preset loads its template defaults; editing any constraint automatically switches the profile to `Custom`, while re-selecting a preset restores its defaults.
* Step-by-step Journey Flight Log tracking physical progress and economic impact in Euros (€).

#### B. Fleet Map Demo (`map_demo.py`) — Geospatial Route Monitor
```powershell
streamlit run map_demo.py
```
Features:
* Hover-first interactive PyDeck map with Carto basemap and real OSRM road geometry across 4 scripted European cold-chain scenarios (`TRK-01` Lisbon → Paris `WAIT`, `TRK-02` Almería → Rotterdam `DEVIATE`, `TRK-03` Porto → Milan `DESTROY`, `TRK-04` Braga → Warsaw `HITL`).
* Playback controls (`Play` / `Pause`, `Step`, `Reset`), direct action overrides (`WAIT`, `DEVIATE`, `DESTROY`), and sidebar sliders for playback speed and autonomy threshold ($\tau$).
* Automatic alert pausing, live diversion route preview to the corridor's secondary industry site, rich hover cards displaying AI action probabilities and Critic Euro profit estimates, and a live per-route **Journey Log** table below the map.
