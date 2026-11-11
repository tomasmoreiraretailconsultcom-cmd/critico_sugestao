# Sistema de Decisão em Logística de Cadeia de Frio (Modelo de Margem Operacional da Transportadora)

## 1. Visão Geral do Domínio & Económica

Este projeto implementa um sistema de decisão autónomo para logística de cadeia de frio utilizando **Discrete Soft Actor-Critic (SAC) + Conservative Q-Learning (CQL)**.

### A Perspetiva Económica da Transportadora (Carrier)
Ao contrário de formulações baseadas em posse da carga (onde o agente compra e vende mercadoria no atacado), este modelo adota a perspetiva autêntica de uma **Empresa Transportadora Comercial**:
1. **A transportadora não é dona da carga**: A transportadora cobra uma tarifa de frete contratual estritamente proporcional à capacidade utilizada (`qty_boxes`):
   $$\text{freight\_value} = 300.0 + (3.00 \times \text{qty\_boxes})$$
2. **Cada dia na estrada queima capital de giro ($r_{\text{step}} < 0$)**: Camiões geram despesas operacionais contínuas de gasóleo, carga no compressor de refrigeração, motorista e portagens em corredores expressos.
3. **Liquidação contratual na terminação ($r_{\text{terminal}}$)**:
   - Na entrega bem-sucedida no cais do cliente, a transportadora recebe a receita de frete (ponderada pela frescura) deduzida de penalizações por atraso (SLA), subtraindo os custos operacionais de condução do último dia.
   - Em caso de rejeição no cais por carga estragada, perde 100% do frete e responde por danos e taxas de descarte, subtraindo os custos operacionais de condução do último dia.
   - Na paragem de emergência com descarte de carga (`DESTROY`), paga taxa de descarte responsável (se estragada, `actual_quality < 25.0`) ou penalização por quebra contratual (se a carga ainda estava viável, `actual_quality >= 25.0`).

### As 3 Ações Operacionais Discretas
* **`0: ESPERAR / Condução Padrão`**: Avançar pela rota planeada sob protocolos operacionais normais.
* **`1: DESVIAR / Corredor Expresso`**: Desviar por itinerário expresso ou contornar bloqueio viário a maior velocidade e custo.
* **`2: DESTRUIR / Abate de Emergência`**: Terminar o trânsito de imediato e enviar a carga para incineração biológica/reciclagem.

### Arquitetura de Aprendizagem por Reforço em Duas Fases
1. **Fase 1: RL Offline / Batch (`train_offline.py`)**: Treina a política $\pi_\theta(a|s)$ e os Twin Critics $Q_\phi(s, a)$ num conjunto histórico de 1.500 entregas com **Discrete SAC + CQL** para prevenir sobrestimações fora de distribuição.
2. **Fase 2: Simulação Online em Gémeo Digital (`train_online/start_train_online.py`)**: Ajuste fino contínuo no ambiente digital (`DeliveryEnvironment`) através de exploração natural por máxima entropia.

---

## 2. Formulação Matemática do MDP: $\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$

### 2.1 Espaço de Estados ($\mathcal{S}$) — Vetor Estrito de 15 Dimensões
O vetor de observação $s_t \in \mathbb{R}^{15}$ padroniza as variáveis de decisão:

| Índice | Nome da Feature | Tipo | Fator de Normalização | Intervalo Típico / Unidades | Descrição & Função no MDP |
|:---:|:---|:---:|:---:|:---:|:---|
| **0** | `month` | Discreto | $12.0$ | $1 \dots 12$ | Sazonalidade climática (ondas de calor no verão vs. geada no inverno). |
| **1** | `day` | Discreto | $31.0$ | $1 \dots 31$ | Dia do mês civil; progressão temporal da entrega. |
| **2** | `days_in_transit` | Contínuo | $15.0$ | $0 \dots 15\text{ dias}$ | Dias de viagem acumulados desde a expedição inicial. |
| **3** | `deadline_sla_days` | Discreto | $15.0$ | $1 \dots 15\text{ dias}$ | Janela contratual de entrega estipulada com o cliente. |
| **4** | `timeoff_sla_days` | Contínuo | $10.0$ (`[-1.5, 1.5]`) | $-10.0 \dots +10.0\text{ dias}$ | **Folga Dinâmica de SLA**: Dias de avanço (+) ou atraso (-) face à velocidade do veículo. |
| **5** | `distance_remaining_km` | Contínuo | $2500.0$ | $0.0 \dots 2500.0\text{ km}$ | Distância física restante até ao cais de destino. |
| **6** | `initial_distance_km` | Contínuo | $2500.0$ | $500.0 \dots 2500.0\text{ km}$ | Distância total inicial da rota fixada na partida. |
| **7** | `transport_avg_velocity` | Contínuo | $100.0$ | $30.0 \dots 90.0\text{ km/h}$ | Capacidade de velocidade do veículo atribuído (trator pesado, reefer padrão, van expressa). |
| **8** | `qty_boxes` | Contínuo | $1200.0$ | $100 \dots 1200\text{ caixas}$ | Volume da carga; escala o consumo de combustível, esforço de refrigeração e valor de frete. |
| **9** | `freight_value` | Contínuo | $5000.0$ | $600.0 \dots 4500.0\text{ €}$ | **Receita de Frete Contratual**: $300.0 + (3.00 \times \text{qty\_boxes})$. |
| **10** | `temperature` | Contínuo | $40.0$ | $-5.0 \dots 40.0^\circ\text{C}$ | Temperatura interior do contentor refrigerado (ótima: $0.0\text{--}3.5^\circ\text{C}$; deriva: $3.5\text{--}7.5^\circ\text{C}$; avaria: $>18^\circ\text{C}$). |
| **11** | `humidity` | Contínuo | $100.0$ | $15.0 \dots 100.0\%$ | Humidade relativa interior do contentor (ótima: $85.0\text{--}92.0\%$). |
| **12** | `actual_quality` | Contínuo | $100.0$ | $0.0 \dots 100.0\%$ | Índice em tempo real de qualidade/frescura da carga (rejeição se $<25\%$). |
| **13** | `disruption_active` | Binário | $1.0$ | $0\text{ ou }1$ | Indicador de corte de estrada ou bloqueio viário ativo. |
| **14** | `estimated_arrival_quality` | Contínuo | $100.0$ | $0.0 \dots 100.0\%$ | Projeção lookahead de qualidade à chegada ao destino. |

---

## 3. Modelo Económico da Margem Operacional da Transportadora ($\mathcal{R}$)

### Custos Intermédios Negativos e Recompensas Finais Positivas
Na logística rodoviária, o camião em movimento apenas consome recursos:
* Consumo de combustível escala com o peso bruto (`qty_boxes`).
* O compressor reefer gasta energia para manter a temperatura e humidade.
* Desvios em corredores prioritários incorrem em taxas de portagem e custos adicionais de condutor.

Logo, **as recompensas de passos intermédios são estritamente negativas** ($r_{\text{step}} < 0$). O retorno financeiro positivo ocorre exclusivamente na **liquidação contratual de entrega** ($r_{\text{terminal}}$). O agente aprende a minimizar o custo operacional da viagem garantindo chegada pontual e mercadoria fresca para capturar a margem de frete.

Todas as recompensas são divididas por $\text{REWARD\_SCALE\_DIVISOR} = 500.0$ (sem recorte artificial).

### 3.1 Custo Operacional Diário (`done = False`): $r_{\text{step}} < 0$
* **Ação 0 (`WAIT` / Condução Padrão)**:
  * Rota desimpedida: $\text{custo} = 20.0 + (0.04 \times \text{qty\_boxes})\text{ €}$
  * Bloqueio ativo (`disruption_active == 1`): $\text{custo} = 30.0\text{ €}$ (motor/reefer a trabalhar ao ralenti, 0 km percorridos)
* **Ação 1 (`DEVIATE` / Corredor Expresso)**:
  * $\text{custo} = 150.0 + 20.0 + (0.06 \times \text{qty\_boxes})\text{ €} = 170.0 + (0.06 \times \text{qty\_boxes})\text{ €}$
* **Recompensa do Passo**:
  $$r_{\text{step}} = -\frac{\text{custo}}{\text{REWARD\_SCALE\_DIVISOR}}$$

### 3.2 Liquidação Terminal & Recompensa de Transição (`done = True`): $r_{\text{terminal}}$
Ao terminar a viagem, liquida-se o contrato. Crucialmente, em passos sem destruição de carga ($\text{action} \ne 2$), o custo operacional direto do último dia ($\text{custo}$) é deduzido da liquidação bruta terminal:

$$r_{\text{terminal}} = \begin{cases}
\dfrac{\text{settlement} - \text{custo}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{se } \text{action} \in \{0, 1\} \text{ (ESPERAR ou DESVIAR)} \\[10pt]
\dfrac{\text{settlement}}{\text{REWARD\_SCALE\_DIVISOR}}, & \text{se } \text{action} = 2 \text{ (DESTRUIR: taxa de abate cobre o encerramento)}
\end{cases}$$

Os valores contratuais de liquidação bruta ($\text{settlement}$) são:

1. **Chegada Bem-Sucedida ao Cais (`distance_remaining_km <= 0` e `actual_quality >= 25.0`)**:
   $$\text{sla\_penalty} = \left( 30.0 + 0.15 \times \text{qty\_boxes} \right) \times \max(0,\; \text{days\_in\_transit} - \text{deadline\_sla\_days})$$
   $$\text{settlement} = \left[ \text{freight\_value} \times \left( \frac{\text{actual\_quality}}{100.0} \right) \right] - \text{sla\_penalty}$$

2. **Rejeição no Cais / Carga Estragada (`distance_remaining_km <= 0` e `actual_quality < 25.0` ou limite de dias)**:
   Perda total de receita ($0\text{ €}$) mais responsabilidade por recolha/descarte:
   $$\text{settlement} = -(500.0 + 1.50 \times \text{qty\_boxes})$$

3. **Abate de Emergência (`action == 2: DESTROY`)**:
   * **Corte responsável de perdas** (carga já arruinada, `actual_quality < 25.0`):
     $$\text{settlement} = -(100.0 + 0.20 \times \text{qty\_boxes})$$
   * **Quebra contratual precipitada** (carga ainda comercialmente viável, `actual_quality >= 25.0`):
     $$\text{settlement} = -(800.0 + 2.00 \times \text{qty\_boxes})$$

### 3.3 Implementação de Referência (`domain.py`)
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

## 4. Guia de Execução

### Passo 1: Regenerar Dataset Offline
```powershell
py generate_new_dataset.py
```
* Ficheiro gerado: `data/dataset_1500_deliveries_batch.csv` (~4.300 transições).

### Passo 2: Treino Offline Fase 1 (Discrete SAC + CQL)
```powershell
py train_offline.py
```
* Checkpoints: `checkpoints/best_actor.pt`, `checkpoints/best_critic.pt`, `checkpoints/replay_buffer.pt`.

### Passo 3: Treino Online em Gémeo Digital Fase 2
```powershell
py train_online/start_train_online.py
```
* Exploração estocástica pura orientada pela entropia da política SAC ($a \sim \pi_\theta(\cdot|s)$).

### Passo 4: Painel Streamlit Interativo
```powershell
streamlit run app.py
```
