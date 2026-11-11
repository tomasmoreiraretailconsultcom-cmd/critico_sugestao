# Especificação do Ambiente e Dinâmica de Transição (Modelo de Margem Operacional da Transportadora)

## 1. Visão Geral e Arquitetura de Simulação

O ambiente de gémeo digital (`DeliveryEnvironment` em `train_online/environment.py`) simula o trânsito frigorífico passo a passo sob a perspetiva de uma transportadora comercial. Em cada época de decisão $t$, o agente recebe o vetor de estado canónico de 15 dimensões $s_t \in \mathbb{R}^{15}$ e seleciona uma ação $a_t \in \{0, 1, 2\}$.

O método `step(action)` do ambiente executa as transições físicas, térmicas e rodoviárias, retornando:

$$\left(s_{t+1},\; r_{\text{scaled}},\; \text{done},\; \text{info}\right) = \text{env.step}(a_t)$$

```
        ┌────────────────────────────────────────────────────────┐
        │                 Política do Agente de RL               │
        │     Observa: s_t (Vetor 15-D) ──► Decide: a_t          │
        └───────────────────────────┬────────────────────────────┘
                                    │ Ação a_t ∈ {0: ESPERAR, 1: DESVIAR, 2: DESTRUIR}
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │            Ambiente: env.step(action)                  │
        │                                                        │
        │  1. Física Espacial (Distância e Velocidade)           │
        │  2. Dinâmica de Incidentes e Bloqueios                 │
        │  3. Termodinâmica e Degradação de Frescura             │
        │  4. Features Derivadas (Folga SLA e Lookahead)         │
        │  5. Terminação e Liquidação de Margem Operacional      │
        └───────────────────────────┬────────────────────────────┘
                                    │ Retorna: (s_{t+1}, reward, done, info)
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

* **Ação 0: `ESPERAR / Condução Padrão`**:
  * **Com estrada desimpedida (`disruption_active == 0`)**:
    * Avanço: $\Delta d \sim \text{Uniform}(380.0, 440.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/dia}$
  * **Com bloqueio rodoviário (`disruption_active == 1`)**:
    * Avanço: $\Delta d \sim \text{Uniform}(0.0, 50.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/dia}$
  * **Atualização da Distância**:
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Ação 1: `DESVIAR / Corredor Expresso`**:
  * O veículo desvia por via rápida ou itinerário expresso.
  * Avanço: $\Delta d \sim \text{Uniform}(580.0, 660.0) \times (\text{transport\_avg\_velocity} / 50.0)\text{ km/dia}$
  * **Atualização da Distância**:
    $$\text{distance\_remaining\_km}_{t+1} = \max(0.0,\; \text{distance\_remaining\_km}_t - \Delta d)$$

* **Ação 2: `DESTRUIR / Abate de Emergência`**:
  * Viagem abortada; o camião estaciona para entrega dos resíduos orgânicos em centro autorizado.
  * Avanço: $\Delta d = 0.0\text{ km/dia}$
  * $\text{distance\_remaining\_km}_{t+1} = \text{distance\_remaining\_km}_t$

---

### Subsistema B: Incidentes Rodoviários e Desvios

* **Ação 1: `DESVIAR`**:
  * **Contorna o bloqueio de imediato**:
    $$\text{disruption\_active}_{t+1} = 0$$

* **Ação 0: `ESPERAR`**:
  * **Se bloqueado (`disruption_active == 1`)**:
    * $35\%$ de probabilidade de desobstrução policial/rodoviária ($\text{disruption\_active} \leftarrow 0$).
    * $65\%$ de persistência do bloqueio ($\text{disruption\_active}$ mantém-se $1$).
  * **Se desimpedido (`disruption_active == 0`)**:
    * $10\%$ de risco estocástico de novo bloqueio ($\text{disruption\_active} \leftarrow 1$).

* **Ação 2: `DESTRUIR`**:
  * Transporte cancelado: $\text{disruption\_active}_{t+1} = 0$.

---

### Subsistema C: Termodinâmica Frigorífica e Degradação Biológica

#### 1. Evolução da Temperatura e Humidade ($T, H$):
O subsistema C reproduz a termodinâmica autêntica de um semirreboque frigorífico (*reefer*) com controlo microprocessado e inércia térmica da carga:

* **Modo 1: Refrigeração Nominal Controlada ($95.0\%$ de probabilidade diária)**:
  O grupo frigorífico mantém a carga na janela ótima de conservação ($0.0^\circ\text{C} \text{ a } 3.5^\circ\text{C}$), convergindo para o setpoint através de um processo autorregressivo de inércia térmica:
  $$T_{t+1} = \text{clip}\left(0.7 \times T_t + 0.3 \times 1.8 + \epsilon_T,\; 0.0,\; 3.5\right)^\circ\text{C}, \quad \epsilon_T \sim \mathcal{N}(0, 0.25^2)$$
  $$H_{t+1} = \text{clip}\left(0.7 \times H_t + 0.3 \times 88.5 + \epsilon_H,\; 85.0,\; 92.0\right)\%, \quad \epsilon_H \sim \mathcal{N}(0, 0.70^2)$$

* **Modo 2: Deriva Térmica / Perda Parcial de Eficiência ($4.0\%$ de risco estocástico diário)**:
  Simula bloqueio de gelo no evaporador (*defrost failure*), filtros colmatados ou perda de vedação térmica sob forte calor exterior:
  $$T_{t+1} \sim \text{Uniform}(3.6, 7.5)^\circ\text{C}$$
  $$H_{t+1} \sim \text{Choice}([\text{Uniform}(70.0, 84.0),\; \text{Uniform}(93.0, 98.0)])$$

* **Modo 3: Avaria Catastrófica do Compressor ($1.0\%$ de risco estocástico diário, $\approx 5.8\%$ em 6 dias)**:
  Simula gripagem mecânica do motor diesel do grupo frigorífico:
  $$T_{t+1} \sim \text{Uniform}(22.0, 38.0)^\circ\text{C}$$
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

$$\text{actual\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_t - \text{decay\_rate}(T_{t+1}, H_{t+1})\right)$$

* Se ação for `DESTRUIR`: $\text{actual\_quality}_{t+1} = 0.0$.

---

### Subsistema D: Features Analíticas Derivadas

* **Folga SLA (`timeoff_sla_days`)**:
  $$\text{days\_needed}_{t+1} = \left\lceil \frac{\text{distance\_remaining\_km}_{t+1}}{\text{daily\_capacity}} \right\rceil$$
  $$\text{timeoff\_sla\_days}_{t+1} = (\text{deadline\_sla\_days} - \text{days\_in\_transit}_{t+1}) - \text{days\_needed}_{t+1}$$

* **Frescura Projetada à Chegada (`estimated_arrival_quality`)**:
  $$\text{estimated\_arrival\_quality}_{t+1} = \max\left(0.0,\; \text{actual\_quality}_{t+1} - (\text{days\_needed}_{t+1} \times \text{decay\_rate}(T_{t+1}, H_{t+1}))\right)$$

---

### Subsistema E: Constantes Comerciais

* `qty_boxes`: volume físico da carga.
* `freight_value`: receita de frete contratual $= 300.0 + (3.00 \times \text{qty\_boxes})$.
* `initial_distance_km`: distância inicial de referência da expedição.
* `deadline_sla_days`: prazo contratual acordado com o cliente.
* `transport_avg_velocity`: capacidade de velocidade média da frota.

---

### Subsistema F: Condições de Término do Episódio (`done`)

O episódio termina (`done = True`) se:
1. $\text{distance\_remaining\_km} \le 0.0$ (Chegada ao cais).
2. $\text{action} == 2$ (`DESTROY`) (Abate de emergência).
3. $\text{days\_in\_transit} \ge 15\text{ dias}$ (Limite máximo de dias em viagem).

---

### Subsistema G: Modelo de Recompensa da Margem Operacional da Transportadora ($\mathcal{R}$)

A função de recompensa reproduz a dinâmica financeira autêntica de uma transportadora:
1. **Transição Intermédia (`done = False`)**:
   Queima de capital diário em gasóleo, energia reefer, salários de motoristas e portagens:
   $$r_{\text{step}} = -\frac{\text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}$$
   * $\text{Ação 0 (ESPERAR)}$:
     * Rota livre: $\text{direct\_cost} = 20.0 + (0.04 \times \text{qty\_boxes})\text{ €}$
     * Bloqueio ativo: $\text{direct\_cost} = 30.0\text{ €}$
   * $\text{Ação 1 (DESVIAR)}$:
     * $\text{direct\_cost} = 170.0 + (0.06 \times \text{qty\_boxes})\text{ €}$
   * $\text{Ação 2 (DESTRUIR)}$:
     * Terminação imediata; custo operacional de condução é $0.0\text{ €}$.

2. **Transição Terminal (`done = True`): $r_{\text{terminal}}$**:
   Na terminação, liquida-se o contrato. Crucialmente, em ações sem destruição ($\text{action} \ne 2$), o custo operacional direto do último dia ($\text{direct\_cost}$) é deduzido da liquidação bruta terminal:
   $$r_{\text{terminal}} = \begin{cases}
   \dfrac{\text{settlement} - \text{direct\_cost}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{se } \text{action} \in \{0, 1\} \text{ (ESPERAR ou DESVIAR)} \\[10pt]
   \dfrac{\text{settlement}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{se } \text{action} = 2 \text{ (DESTRUIR: taxa de abate cobre o encerramento)}
   \end{cases}$$

   Os valores contratuais de liquidação bruta ($\text{settlement}$) são:
   * **Chegada ao Cais com Carga Viável** ($\text{distance\_remaining\_km} \le 0.0$ e $\text{actual\_quality} \ge 25.0\%$):
     $$\text{sla\_penalty} = (30.0 + 0.15 \times \text{qty\_boxes}) \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
     $$\text{settlement} = \left[\text{freight\_value} \times \left(\frac{\text{actual\_quality}}{100.0}\right)\right] - \text{sla\_penalty}$$
   * **Rejeição no Cais / Carga Estragada** ($\text{actual\_quality} < 25.0\%$ ou tempo esgotado):
     $$\text{settlement} = -(500.0 + 1.50 \times \text{qty\_boxes})$$
   * **Abate de Emergência (`DESTRUIR`)**:
     * Carga arruinada ($\text{actual\_quality} < 25.0\%$): $\text{settlement} = -(100.0 + 0.20 \times \text{qty\_boxes})$
     * Carga viável ($\text{actual\_quality} \ge 25.0\%$): $\text{settlement} = -(800.0 + 2.00 \times \text{qty\_boxes})$

---

## 3. Implementação em Python do Passo (`step`)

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

    if action_idx == 1:  # DESVIAR
        advance_km = float(self.rng.uniform(580.0, 660.0)) * speed_ratio
        disruption = 0
    elif action_idx == 2:  # DESTRUIR
        advance_km = 0.0
        disruption = 0
    else:  # ESPERAR
        if s["disruption_active"] == 1:
            advance_km = float(self.rng.uniform(0.0, 50.0)) * speed_ratio
            disruption = 0 if self.rng.random() < 0.35 else 1
        else:
            advance_km = float(self.rng.uniform(380.0, 440.0)) * speed_ratio
            disruption = 1 if self.rng.random() < 0.10 else 0

    dist_left = max(0.0, s["distance_remaining_km"] - advance_km) if action_idx != 2 else float(s["distance_remaining_km"])
    days_in_transit = s["days_in_transit"] + 1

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

    self.is_done = (dist_left <= 0.0) or (action_idx == 2) or (days_in_transit >= self.max_transit_days)
    raw_reward, scaled_reward = compute_reward(s, action_idx, self.current_state, done=self.is_done)

    next_state_vec = extract_state_vector(self.current_state)
    return next_state_vec, scaled_reward, self.is_done, {
        "raw_reward": raw_reward,
        "state": self.current_state,
        "state_dict": self.current_state,
    }
```

### Função de Recompensa de Transição Canónica (`domain.py`)

```python
def compute_reward(state: Dict[str, Any], action: int, next_state: Dict[str, Any], done: bool = False) -> Tuple[float, float]:
    """
    Calcula a recompensa de transição sob o MDP da Margem Operacional da Transportadora:
    - Transição de passo (done = False): r_step = -direct_cost / REWARD_SCALE_DIVISOR
    - Transição terminal (done = True): r_terminal = (settlement - direct_cost) / REWARD_SCALE_DIVISOR
      (Ação 2: DESTRUIR ignora direct_cost pois a taxa de abate cobre o descarte).
    Retorna: (raw_reward_euros, scaled_reward_rl)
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
