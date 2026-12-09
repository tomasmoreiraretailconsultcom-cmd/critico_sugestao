# Supply Chain Advisor AI Agent — Sistema de Decisão em Logística de Cadeia de Frio

## 1. Visão Geral do Domínio & Económica

O **Supply Chain Advisor AI Agent** é um sistema autónomo de apoio à decisão para logística de cadeia de frio baseado em **Context-Conditioned Discrete Soft Actor-Critic (SAC) + Conservative Q-Learning (CQL)**.

### A Perspetiva Económica da Transportadora (Carrier)
Ao contrário de formulações baseadas na posse da carga (onde o agente compra e vende mercadoria no atacado), este modelo adota a perspetiva autêntica de uma **Empresa Transportadora Comercial** que opera sob **restrições de negócio variáveis por cliente** (`ClientBusinessRules`):
1. **A transportadora não é dona da carga**: A transportadora cobra uma tarifa de frete contratual proporcional à capacidade utilizada (`qty_boxes`) e ao contrato do cliente ativo:
   $$\text{freight\_primary} = \text{primary\_base\_fee} + (\text{primary\_margin\_per\_box} \times \text{qty\_boxes})$$
   *(Perfil `Default`: $300.0 + 3.00 \times \text{qty\_boxes}\text{ €}$; suporta ainda presets como `Fruit Retail` e perfis `Custom` arbitrários — incluindo margens secundárias superiores às primárias — sem necessidade de retreino.)*
2. **Cada dia na estrada consome capital ($r_{\text{step}} < 0$)**: Camiões geram despesas operacionais contínuas de gasóleo, esforço do compressor de refrigeração e custos de motorista.
3. **Liquidação contratual na terminação ($r_{\text{terminal}}$)**:
   - Na entrega bem-sucedida ao comprador primário (`actual_quality >= primary_min_quality`), a transportadora recebe a receita de frete primário (ponderada pela frescura) deduzida de penalizações por atraso (SLA), subtraindo o custo operacional do último dia.
   - No desvio para comprador secundário (`DEVIATE`, `actual_quality >= secondary_min_quality`), a rota original para e liquida de imediato à tarifa do comprador secundário, deduzindo a taxa única de redirecionamento/intermediação.
   - Em caso de rejeição no cais por carga estragada ou excesso do horizonte de 15 dias, perde 100% do frete e suporta a penalização contratual de rejeição/descarte do cliente, subtraindo o custo operacional/redirecionamento do último dia.
   - No abate de emergência (`DESTROY`), a transportadora paga a taxa de descarte do cliente: $-(\text{destroy\_base\_fee} + \text{destroy\_fee\_per\_box} \times \text{qty\_boxes})\text{ €}$.

### As 3 Ações Operacionais Discretas
* **`0: WAIT` (ESPERAR / Condução Padrão)**: Avançar pela rota planeada sob protocolos operacionais normais.
* **`1: DEVIATE` (DESVIAR / Comprador Secundário)**: Parar a rota original e redirecionar a carga para um comprador secundário com o respetivo limiar de qualidade (por defeito $\ge 20\%$), tarifa de frete configurada e taxa única de redirecionamento/intermediação.
* **`2: DESTROY` (DESTRUIR / Abate de Emergência)**: Terminar o trânsito de imediato e enviar a carga degradada para descarte certificado.

### Arquitetura de Aprendizagem por Reforço em Duas Fases
* **Redes Neuronais (`sac_cql/actor.py`, `sac_cql/critic.py`)**: MLPs de 3 camadas (192 neurónios por camada) com `LayerNorm` e `SiLU` para estabilidade numérica e prevenção de sobreajuste sob regimes económicos extremos.
* **Aleatorização Universal em 5 Regimes (`domain.py`)**: Na geração de dados e simulação online, `sample_random_client_rules` cobre: (1) presets (`Default`, `Fruit Retail`), (2) tarifas comerciais padrão, (3) margens secundárias competitivas/invertidas (superiores à primária), (4) regimes de stress (custo `WAIT` elevado, taxa `DEVIATE` elevada, taxa `DESTROY` superior à rejeição, penalização de rejeição nula, penalização SLA elevada, limiares de qualidade extremos ou invertidos), e (5) amostragem independente nos 7 rácios económicos.
1. **Fase 1: RL Offline / Batch (`train_offline.py`)**: Pré-treina a política $\pi_\theta(a|s)$ e os Twin Critics $Q_\phi(s, a)$ até 40 épocas (8 de warmup do crítico, batch 256, `AdamW` com `weight_decay = 1e-4`, `CosineAnnealingLR`, `CQL_ALPHA = 0.015`, `TARGET_ENTROPY_RATIO = 0.22`, $\gamma = 0.97$, *early stopping* por `val_loss` com paciência 8, e alvo de Bellman sem viés de entropia de sobrevivência) em 12.000 entregas aleatorizadas (`data/dataset_deliveries_batch.csv`).
2. **Fase 2: Simulação Online em Gémeo Digital (`train_online/start_train_online.py`)**: Ajuste fino contínuo durante 10.000 episódios em `DeliveryEnvironment` com restrições de negócio aleatorizadas (`CQL_ALPHA = 0.0`, `TARGET_ENTROPY_RATIO = 0.15`) e exploração por máxima entropia do SAC combinada com piso $\varepsilon$-greedy decrescente ($0.15 \to 0.02$).

---

## 2. Formulação Matemática do MDP: $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$

### 2.1 Espaço de Estados ($\mathcal{S}$) — Vetor de 26 Dimensões Invariante à Escala
O vetor de observação $s_t \in \mathbb{R}^{26}$ combina o estado operacional/térmico com **7 rácios económicos adimensionais do cliente**, normalizados pela escala monetária do episódio $S_{\text{ep}}$, e **4 projeções determinísticas sem fuga de informação de margem de qualidade e retorno**:

$$S_{\text{ep}} = \max\left(\text{primary\_freight},\; \text{secondary\_freight},\; \text{rejection\_penalty},\; \text{destroy\_fee},\; \text{deviate\_fee},\; \text{wait\_daily\_cost},\; \text{sla\_daily\_penalty},\; 100.0\right)$$

Ao incluir todas as 7 magnitudes económicas em $S_{\text{ep}}$, todos os 7 rácios ficam garantidamente contidos em $[0.0, 1.0]$ sem saturação (*clipping*), para quaisquer restrições não negativas definidas pelo utilizador.

| Índice | Nome da Feature | Tipo | Normalização / Clip | Intervalo Típico / Unidades | Descrição & Função no MDP |
|:---:|:---|:---:|:---:|:---:|:---|
| **0** | `month` | Discreto | $/ 12.0$ | $1 \dots 12$ | Sazonalidade climática (ondas de calor no verão vs. frio no inverno). |
| **1** | `day` | Discreto | $/ 31.0$ | $1 \dots 31$ | Dia do mês civil; progressão temporal da entrega. |
| **2** | `days_in_transit` | Contínuo | $/ 15.0$ | $0 \dots 15\text{ dias}$ | Dias de viagem acumulados desde a expedição inicial. |
| **3** | `deadline_sla_days` | Discreto | $/ 15.0$ | $1 \dots 15\text{ dias}$ | Janela contratual de entrega estipulada com o cliente. |
| **4** | `timeoff_sla_days` | Contínuo | $/ 10.0$, `[-1.5, 1.5]` | $-10.0 \dots +10.0\text{ dias}$ | **Folga Dinâmica de SLA**: Dias de avanço (+) ou atraso (-) face à velocidade do veículo. |
| **5** | `distance_remaining_km` | Contínuo | $/ 2500.0$ | $0.0 \dots 2500.0\text{ km}$ | Distância física restante até ao cais do comprador primário. |
| **6** | `initial_distance_km` | Contínuo | $/ 2500.0$ | $500.0 \dots 2500.0\text{ km}$ | Distância total inicial da rota fixada na partida. |
| **7** | `transport_avg_velocity` | Contínuo | $/ 100.0$ | $30.0 \dots 90.0\text{ km/h}$ | Capacidade de velocidade do veículo atribuído (camião pesado, reefer padrão, van expressa). |
| **8** | `qty_boxes` | Contínuo | $/ 1200.0$ | $100 \dots 1200\text{ caixas}$ | Volume da carga; escala custos operacionais, penalizações e tarifas de frete. |
| **9** | `temperature` | Contínuo | $/ 40.0$ | $-5.0 \dots 40.0^\circ\text{C}$ | Temperatura interior do contentor (ótima: $0.0\text{--}3.5^\circ\text{C}$; deriva: $3.5\text{--}7.5^\circ\text{C}$; avaria: $>18^\circ\text{C}$). |
| **10** | `humidity` | Contínuo | $/ 100.0$ | $15.0 \dots 100.0\%$ | Humidade relativa interior do contentor (ótima: $85.0\text{--}92.0\%$). |
| **11** | `actual_quality` | Contínuo | $/ 100.0$ | $0.0 \dots 100.0\%$ | Índice em tempo real de qualidade/frescura da carga. |
| **12** | `estimated_arrival_quality` | Contínuo | $/ 100.0$ | $0.0 \dots 100.0\%$ | Projeção lookahead de qualidade à chegada ao destino. |
| **13** | `min_quality_threshold` | Contínuo | $/ 100.0$ | $30.0 \dots 95.0\%$ | Limiar mínimo de qualidade do comprador ativo (primário por defeito: $70\%$). |
| **14** | `secondary_min_quality` | Contínuo | $/ 100.0$ | $5.0 \dots 70.0\%$ | Limiar mínimo de qualidade do comprador secundário em `DEVIATE` (por defeito: $20\%$). |
| **15** | `primary_freight_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da receita de frete do comprador primário. |
| **16** | `secondary_freight_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da receita de frete do comprador secundário. |
| **17** | `rejection_penalty_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da penalização por rejeição no cais / carga estragada. |
| **18** | `destroy_fee_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da taxa de abate de emergência. |
| **19** | `wait_daily_cost_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa do custo operacional diário de condução. |
| **20** | `deviate_fee_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da taxa única de desvio/intermediação. |
| **21** | `sla_daily_penalty_ratio` | Contínuo | $/ S_{\text{ep}}$, `[0, 2]` | Adimensional | Escala relativa da penalização diária por atraso no SLA. |
| **22** | `primary_quality_margin` | Contínuo | `/ 100.0`, `[-1, 1]` | Adimensional | Margem projetada de frescura à chegada face a `min_quality_threshold`. |
| **23** | `secondary_quality_margin` | Contínuo | `/ 100.0`, `[-1, 1]` | Adimensional | Margem de qualidade no passo seguinte face a `secondary_min_quality`. |
| **24** | `projected_wait_ratio` | Contínuo | $/ S_{\text{ep}}$, `[-2, 1]` | Adimensional | Retorno determinístico projetado para `WAIT` sob as restrições ativas. |
| **25** | `projected_deviate_ratio` | Contínuo | $/ S_{\text{ep}}$, `[-2, 1]` | Adimensional | Retorno determinístico projetado para `DEVIATE` sob as restrições ativas. |

---

## 3. Modelo Económico Invariante à Escala ($\mathcal{R}$)

### Custos Intermédios Negativos e Recompensas Finais Positivas
Na logística rodoviária, o camião consome recursos todos os dias na estrada e só realiza receita na liquidação contratual. Assim, **as recompensas de passos intermédios são estritamente negativas** ($r_{\text{step}} < 0$), e a liquidação financeira ocorre na terminação do episódio ($r_{\text{terminal}}$).

Para que uma única política generalize para clientes com tarifas e valores de carga muito diferentes, todas as recompensas são normalizadas por $S_{\text{ep}}$ (convertendo os Q-values do crítico de volta para Euros via $\hat{V}_{\text{EUR}} = Q(s, a) \times S_{\text{ep}}$).

### 3.1 Custo Operacional Diário (`done = False`): $r_{\text{step}} < 0$
* **Ação 0 (`WAIT`)**: $\text{custo} = \text{wait\_daily\_base\_cost} + (\text{wait\_daily\_cost\_per\_box} \times \text{qty\_boxes})$ *(Default: $20.0 + 0.04 \times \text{qty\_boxes}\text{ €}$)*
* **Ação 1 (`DEVIATE`)**: $\text{custo} = \text{deviate\_base\_fee} + (\text{deviate\_fee\_per\_box} \times \text{qty\_boxes})$ *(Default: $170.0 + 0.06 \times \text{qty\_boxes}\text{ €}$)*
* **Recompensa do Passo**:
  $$r_{\text{step}} = -\frac{\text{custo}}{S_{\text{ep}}}$$

### 3.2 Liquidação Terminal & Recompensa de Transição (`done = True`): $r_{\text{terminal}}$
Em passos sem destruição de carga ($\text{action} \ne 2$), o custo operacional direto / taxa de redirecionamento ($\text{custo}$) é deduzido da liquidação bruta terminal:

$$r_{\text{terminal}} = \begin{cases}
\dfrac{\text{settlement} - \text{custo}}{S_{\text{ep}}}, & \text{se } \text{action} \in \{0, 1\} \text{ (WAIT ou DEVIATE)} \\[10pt]
\dfrac{\text{settlement}}{S_{\text{ep}}}, & \text{se } \text{action} = 2 \text{ (DESTROY: taxa de abate cobre o encerramento)}
\end{cases}$$

Os valores contratuais de liquidação bruta ($\text{settlement}$) sob as regras ativas `ClientBusinessRules` são:

1. **Entrega ao Comprador Primário (`action == 0`, `distance_remaining_km <= 0` e `actual_quality >= primary_min_quality`)**:
   $$\text{sla\_penalty} = \text{sla\_daily\_penalty} \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
   $$\text{settlement} = \left[ \text{freight\_primary} \times \left( \frac{\text{actual\_quality}}{100.0} \right) \right] - \text{sla\_penalty}$$

2. **Desvio para Comprador Secundário (`action == 1` e `actual_quality >= secondary_min_quality`)**:
   $$\text{settlement} = \text{freight\_secondary} \times \left( 0.70 + 0.30 \times \frac{\text{actual\_quality}}{100.0} \right)$$

3. **Rejeição no Cais / Carga Estragada (`actual_quality < min_quality_threshold` ou limite de dias)**:
   $$\text{settlement} = -\text{rejection\_penalty}$$
   *(Default: $-(500.0 + 1.50 \times \text{qty\_boxes})\text{ €}$)*

4. **Abate de Emergência (`action == 2: DESTROY`)**:
   $$\text{settlement} = -\text{destroy\_fee}$$
   *(Default: $-(100.0 + 0.20 \times \text{qty\_boxes})\text{ €}$)*

### 3.3 Implementação de Referência (`domain.py`)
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

## 4. Guia de Execução

### Passo 1: Regenerar Dataset Offline
Gerar as 12.000 trajetórias com aleatorização universal de restrições de negócio no espaço de estados 26-D:
```powershell
py generate_new_dataset.py
```
* Ficheiro gerado: `data/dataset_deliveries_batch.csv`.

### Passo 2: Treino Offline Fase 1 (Discrete SAC + CQL)
```powershell
py train_offline.py
```
* Checkpoints: `checkpoints/best_actor.pt`, `checkpoints/best_critic.pt`, `checkpoints/replay_buffer.pt`.
* Gráfico de treino: `plots/offline_training_curves.png`.

### Passo 3: Treino Online em Gémeo Digital Fase 2
```powershell
py train_online/start_train_online.py
```
* Exploração por entropia máxima da política SAC ($a \sim \pi_\theta(\cdot|s)$) com piso $\varepsilon$-greedy decrescente.
* Checkpoints: `checkpoints/online_best_actor.pt`, `checkpoints/online_best_critic.pt`, `checkpoints/online_replay_buffer.pt`.
* Gráfico de treino: `plots/online_training_curves.png`.

### Passo 4: Avaliação Emparelhada de Baselines & RL
```powershell
py evaluate_baselines.py
```
* Resultados: `data/baseline_comparison.csv` e `plots/baseline_comparison.png`.

### Passo 5: Demos Interativas em Streamlit

#### A. Painel de Decisão (`app.py`) — Simulador Human-in-the-Loop
```powershell
streamlit run app.py
```
Funcionalidades:
* Simulador em tempo real do estado 26-D invariante à escala (distância, velocidade, qualidade, temperatura, humidade, SLA e caixas).
* Aprovação autónoma ($\max_a \pi(a|s) \ge \tau$) vs. escalonamento para Supervisor Humano com filtragem de ações desqualificadas ($\pi(a|s) < \varepsilon$).
* Separador **Client Business Constraints** com templates (`Default`, `Fruit Retail`) e perfil `Custom`. Todos os campos são editáveis: ao alterar qualquer restrição de um preset, o perfil muda automaticamente para `Custom`, e ao voltar a selecionar um preset, os valores padrão desse template são repostos.
* Histórico passo-a-passo da viagem com impacto económico em Euros (€).

#### B. Demo de Mapa de Frota (`map_demo.py`) — Monitor Geoespacial de Rotas
```powershell
streamlit run map_demo.py
```
Funcionalidades:
* Mapa interativo PyDeck com mapa base Carto e geometria rodoviária real via OSRM para 4 episódios estáticos europeus (`TRK-01` Lisboa → Paris `WAIT`, `TRK-02` Almería → Roterdão `DEVIATE`, `TRK-03` Porto → Milão `DESTROY`, `TRK-04` Braga → Varsóvia `HITL`).
* Controlos de reprodução (`Play` / `Pause`, `Step`, `Reset`), botões de decisão (`WAIT`, `DEVIATE`, `DESTROY`) e barra lateral para velocidade e limiar de autonomia ($\tau$).
* Pausa automática em alertas, pré-visualização da rota de desvio para a unidade industrial secundária, cartões hover com probabilidades da IA e previsões de margem do Crítico em Euros (€), e tabela **Journey Log** ao vivo por rota abaixo do mapa.
