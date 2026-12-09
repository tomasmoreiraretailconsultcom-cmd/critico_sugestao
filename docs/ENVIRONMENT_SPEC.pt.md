# Supply Chain Advisor AI Agent — Especificação do Ambiente e Dinâmica de Transição

## 1. Visão Geral e Arquitetura de Simulação

O ambiente de gémeo digital (`DeliveryEnvironment` em `train_online/environment.py`) simula o trânsito frigorífico passo a passo sob a perspetiva de uma transportadora comercial que opera com restrições de negócio variáveis por cliente (`ClientBusinessRules`). Em cada época de decisão $t$, o agente recebe o vetor de estado canónico de 26 dimensões invariante à escala $s_t \in \mathbb{R}^{26}$ (combinando telemetria física/térmica, os limiares `min_quality_threshold` e `secondary_min_quality`, 7 rácios económicos adimensionais e 4 projeções determinísticas de margem de qualidade e ação) e seleciona uma ação $a_t \in \{0, 1, 2\}$.

O método `step(action)` do ambiente executa as transições físicas, térmicas e económicas, retornando:

$$\left(s_{t+1},\; r_{\text{scaled}},\; \text{done},\; \text{info}\right) = \text{env.step}(a_t)$$

```
        ┌────────────────────────────────────────────────────────┐
        │       Política do Supply Chain Advisor AI Agent        │
        │     Observa: s_t (Vetor 26-D) ──► Decide: a_t          │
        └───────────────────────────┬────────────────────────────┘
                                    │ Ação a_t ∈ {0: WAIT, 1: DEVIATE, 2: DESTROY}
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │            Ambiente: env.step(action)                  │
        │                                                        │
        │  1. Física Espacial (Velocidade × Horas de Condução)   │
        │  2. Termodinâmica e Degradação de Frescura             │
        │  3. Features Derivadas (Folga SLA e Lookahead)         │
        │  4. Liquidação Invariante à Escala por Cliente         │
        └───────────────────────────┬────────────────────────────┘
                                    │ Retorna: (s_{t+1}, reward_scaled, done, info)
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │       Agente guarda transição (s, a, r, s', done)      │
        └────────────────────────────────────────────────────────┘
```

---

## 2. Dinâmica Detalhada dos Subsistemas

### Subsistema A: Física Espacial (Distância e Capacidade do Transporte)

Cada envio tem atribuído um tipo de veículo com velocidade operacional constante:
$\text{transport\_avg\_velocity} \in \{30.0, 40.0, 50.0, 65.0, 75.0, 85.0, 90.0\}\text{ km/h}$.
A capacidade diária nominal de trânsito é:
$$\text{daily\_capacity} = \max(100.0,\; \text{transport\_avg\_velocity} \times 8\text{ h/dia})$$

* **Ação 0: `WAIT / Condução Padrão`**:
  * As horas diárias de condução são amostradas em torno do turno de 8 horas:
    $$h \sim \text{Uniform}(7.0, 9.0)\text{ h}$$
  * Com $10\%$ de probabilidade diária, um atraso parcial (tráfego/fronteira/meteorologia) reduz a condução em $\delta_h \sim \text{Uniform}(2.0, 5.0)\text{ h}$:
    $$h_{\text{eff}} = \max(0.0,\; h - \delta_h)$$
  * **Atualização da Distância**:
    $$\Delta d = \text{transport\_avg\_velocity} \times h_{\text{eff}}$$
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Ação 1: `DEVIATE / Comprador Secundário`**:
  * A rota original é interrompida de imediato e é gerada uma nova rota/contrato para o comprador secundário do cliente com o limiar `secondary_min_quality` (por defeito `20.0%` vs. `70.0%` do primário) e tarifa secundária ($\text{secondary\_base\_fee} + \text{secondary\_margin\_per\_box} \times \text{qty\_boxes}$).
  * Nova distância da rota: $d_{\text{new}} \sim \text{Uniform}(150.0, 600.0)\text{ km}$, com novo prazo SLA.
  * O episódio termina e liquida de imediato sob o contrato do comprador secundário.

* **Ação 2: `DESTROY / Abate de Emergência`**:
  * Viagem abortada; o camião estaciona no local para descarte certificado da carga.
  * Avanço: $\Delta d = 0.0\text{ km/dia}$
  * $\text{distance\_remaining\_km}_{t+1} = \text{distance\_remaining\_km}_t$

---

### Subsistema B: Termodinâmica Frigorífica e Degradação Biológica

#### 1. Evolução da Temperatura e Humidade ($T, H$):
* **Modo 1: Refrigeração Nominal Controlada ($95.0\%$ de probabilidade diária quando sem avaria)**:
  $$T_{t+1} = 0.7 \times T_t + 0.3 \times 1.8 + \epsilon_T, \quad \epsilon_T \sim \mathcal{N}(0, 0.25^2)$$
  $$H_{t+1} = 0.7 \times H_t + 0.3 \times 88.5 + \epsilon_H, \quad \epsilon_H \sim \mathcal{N}(0, 0.70^2)$$
* **Modo 2: Deriva Térmica / Perda Parcial de Eficiência ($4.0\%$ de risco estocástico diário)**:
  $$T_{t+1} \sim \text{Uniform}(3.6, 7.5)^\circ\text{C}$$
  $$H_{t+1} \sim \text{Choice}([\text{Uniform}(70.0, 84.0),\; \text{Uniform}(93.0, 98.0)])$$
* **Modo 3: Avaria Catastrófica do Compressor ($1.0\%$ de início diário; $85.0\%$ de persistência diária quando $T_t > 18.0^\circ\text{C}$)**:
  $$T_{t+1} \sim \text{Uniform}(22.0, 38.0)^\circ\text{C} \text{ (início) ou } \text{clip}(0.85 T_t + 4.5 + \epsilon, 22.0, 40.0)^\circ\text{C} \text{ (persistência)}$$
  $$H_{t+1} \sim \text{Choice}([\text{Uniform}(20.0, 40.0),\; \text{Uniform}(93.0, 100.0)])$$

#### 2. Qualidade Biológica da Mercadoria (`actual_quality`):
$$\text{decay\_rate}(T, H) = \text{thermal\_decay}(T) + \text{hygrometric\_penalty}(H)$$

$$\text{thermal\_decay}(T) = \begin{cases} 
1.5\% / \text{dia}, & \text{se } 0.0^\circ\text{C} \le T \le 3.5^\circ\text{C} \text{ (Frio nominal ótimo)} \\
1.5 + (T - 3.5) \times 1.2\% / \text{dia}, & \text{se } 3.5^\circ\text{C} < T \le 7.5^\circ\text{C} \text{ (Deriva térmica / alerta)} \\
6.3 + (T - 7.5) \times 1.8\% / \text{dia}, & \text{se } 7.5^\circ\text{C} < T \le 18.0^\circ\text{C} \text{ (Abuso térmico severo)} \\
25.0\% / \text{dia}, & \text{se } T > 18.0^\circ\text{C} \text{ (Choque térmico grave / avaria reefer)} \\
3.0\% / \text{dia}, & \text{se } T < 0.0^\circ\text{C} \text{ (Danos de congelamento / chilling injury)}
\end{cases}$$

$$\text{hygrometric\_penalty}(H) = \begin{cases} 
(85.0 - H) \times 0.12\% / \text{dia}, & \text{se } H < 85.0\% \text{ (Desidratação)} \\
0.0\% / \text{dia}, & \text{se } 85.0\% \le H \le 92.0\% \text{ (Faixa ótima)} \\
(H - 92.0) \times 0.25\% / \text{dia}, & \text{se } H > 92.0\% \text{ (Condensação e mofo)} 
\end{cases}$$

$$\text{actual\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_t - \text{decay\_rate}(T_t, H_t)\right)$$

* Se ação for `DESTROY`: $\text{actual\_quality}_{t+1} = 0.0$.

---

### Subsistema C: Features Analíticas Derivadas

* **Folga SLA (`timeoff_sla_days`)**:
  $$\text{days\_needed}_{t+1} = \left\lceil \frac{\text{distance\_remaining\_km}_{t+1}}{\text{daily\_capacity}} \right\rceil$$
  $$\text{timeoff\_sla\_days}_{t+1} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}_{t+1}) - \text{days\_needed}_{t+1}$$

* **Frescura Projetada à Chegada (`estimated_arrival_quality`)**:
  $$\text{estimated\_arrival\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_{t+1} - (\text{days\_needed}_{t+1} \times \text{decay\_rate}(T_{t+1}, H_{t+1}))\right)$$

---

### Subsistema D: Parâmetros Comerciais e Restrições do Cliente (`ClientBusinessRules`)

A dataclass `ClientBusinessRules` parametriza as 16 restrições económicas e de qualidade do cliente ativo. A normalização monetária do episódio usa:
$$S_{\text{ep}} = \max\left(\text{primary\_freight},\; \text{secondary\_freight},\; \text{rejection\_penalty},\; \text{destroy\_fee},\; \text{deviate\_fee},\; \text{wait\_daily\_cost},\; \text{sla\_daily\_penalty},\; 100.0\right)$$

* `qty_boxes`: volume físico da carga (invariante durante todo o episódio).
* `freight_value`: receita de frete contratual — Primário $= \text{primary\_base\_fee} + \text{primary\_margin\_per\_box} \times \text{qty\_boxes}$; Secundário $= \text{secondary\_base\_fee} + \text{secondary\_margin\_per\_box} \times \text{qty\_boxes}$.
* `initial_distance_km` e `deadline_sla_days`: valores contratuais iniciais (atualizados em `DEVIATE`).
* `transport_avg_velocity`: capacidade de velocidade média da frota (invariante durante todo o episódio).

---

### Subsistema E: Condições de Término do Episódio (`done`)

O episódio termina (`done = True`) se:
1. $\text{distance\_remaining\_km} \le 0.0$ (Chegada ao cais do comprador primário).
2. $\text{action} == 1$ (`DEVIATE`) (Desvio para comprador secundário com liquidação imediata).
3. $\text{action} == 2$ (`DESTROY`) (Abate de emergência).
4. $\text{days\_in\_transit} \ge 15\text{ dias}$ (Limite máximo de dias em viagem).

---

### Subsistema F: Modelo de Recompensa Invariante à Escala ($\mathcal{R}$)

1. **Transição Intermédia (`done = False`)**:
   $$r_{\text{step}} = -\frac{\text{direct\_cost}}{S_{\text{ep}}}$$
   * $\text{Ação 0 (WAIT)}$: $\text{direct\_cost} = \text{wait\_daily\_base\_cost} + (\text{wait\_daily\_cost\_per\_box} \times \text{qty\_boxes})$
   * $\text{Ação 1 (DEVIATE)}$: $\text{direct\_cost} = \text{deviate\_base\_fee} + (\text{deviate\_fee\_per\_box} \times \text{qty\_boxes})$
   * $\text{Ação 2 (DESTROY)}$: $\text{direct\_cost} = 0.0\text{ €}$

2. **Transição Terminal (`done = True`): $r_{\text{terminal}}$**:
   $$r_{\text{terminal}} = \begin{cases}
   \dfrac{\text{settlement} - \text{direct\_cost}}{S_{\text{ep}}}, & \text{se } \text{action} \in \{0, 1\} \text{ (WAIT ou DEVIATE)} \\[10pt]
   \dfrac{\text{settlement}}{S_{\text{ep}}}, & \text{se } \text{action} = 2 \text{ (DESTROY: taxa de abate cobre o encerramento)}
   \end{cases}$$

   Os valores contratuais de liquidação bruta ($\text{settlement}$) são:
   * **Chegada ao Cais do Comprador Primário com Carga Viável** ($\text{action} = 0$, $\text{distance\_remaining\_km} \le 0.0$ e $\text{actual\_quality} \ge \text{primary\_min\_quality}$):
     $$\text{sla\_penalty} = \text{sla\_daily\_penalty} \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
     $$\text{settlement} = \left[\text{freight\_primary} \times \left(\frac{\text{actual\_quality}}{100.0}\right)\right] - \text{sla\_penalty}$$
   * **Desvio para Comprador Secundário com Carga Viável** ($\text{action} = 1$ e $\text{actual\_quality} \ge \text{secondary\_min\_quality}$):
     $$\text{settlement} = \text{freight\_secondary} \times \left(0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0}\right)$$
   * **Rejeição no Cais / Carga Estragada** ($\text{actual\_quality} < \text{min\_quality\_threshold}$ ou tempo esgotado):
     $$\text{settlement} = -\text{rejection\_penalty}$$
   * **Abate de Emergência (`DESTROY`)**:
     $$\text{settlement} = -\text{destroy\_fee}$$

---

## 3. Implementação em Python do Passo (`train_online/environment.py`)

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

### Função de Recompensa de Transição Canónica (`domain.py`)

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
