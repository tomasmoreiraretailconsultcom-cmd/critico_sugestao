"""
Supply Chain Advisor AI Agent: Cold-Chain Logistics Decision Dashboard.
Interactive Human-in-the-Loop Simulator with Context-Conditioned Discrete SAC + CQL.
Supports variable per-client business constraints with scale-invariant economic ratios.
"""

import html
import os
from typing import Any, Callable, Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from domain import (
    ACTION_DESCRIPTIONS,
    ACTION_NAMES,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    CLIENT_PRESETS,
    DEFAULT_CLIENT_RULES,
    NUM_ACTIONS,
    REPLAY_BUFFER_FILENAME,
    STATE_DIM,
    ClientBusinessRules,
    compute_action_projections,
    compute_decision_cost_breakdown,
    compute_derived_features,
    compute_episode_economics,
    extract_state_vector,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent

st.set_page_config(
    page_title="Supply Chain Advisor AI Agent — Decision Dashboard",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"], .main, .stApp {
    background-color: #ffffff !important;
    color: #0f172a !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #f8fafc !important;
    border-right: 1px solid #e2e8f0 !important;
}

h1, h2, h3, h4, h5, h6, .outfit-font {
    color: #0f172a !important;
    font-family: 'Outfit', sans-serif;
    letter-spacing: -0.02em;
    font-weight: 700 !important;
}

p, span, label, .stMarkdown { color: #1e293b !important; }

.main-header {
    background: linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%);
    border: 1px solid #fed7aa;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 24px;
    box-shadow: 0 4px 14px -2px rgba(234, 88, 12, 0.08);
}
.main-header h1 { color: #9a3412 !important; font-size: 1.8rem !important; margin: 0 !important; }
.main-header p { color: #475569 !important; font-size: 0.95rem !important; margin: 6px 0 0 0 !important; }

.status-badge-auto {
    background: #f0fdf4;
    border: 1.5px solid #86efac;
    color: #166534;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 0.95rem;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(16, 185, 129, 0.08);
}

.status-badge-alert {
    background: #fff7ed;
    border: 1.5px solid #fdba74;
    color: #c2410c;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 0.95rem;
    margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(234, 88, 12, 0.08);
}

.disqualified-card {
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 8px;
    padding: 8px 12px;
    margin-bottom: 6px;
    font-size: 0.85rem;
    color: #64748b;
}

[data-testid="stMetric"] {
    background-color: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px;
    padding: 12px 14px;
}

button[kind="primary"] {
    background-color: #ea580c !important;
    border-color: #ea580c !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(234, 88, 12, 0.22) !important;
}
button[kind="primary"]:hover {
    background-color: #c2410c !important;
    border-color: #c2410c !important;
}
.cost-card-stack {
    display: flex;
    flex-direction: column;
    gap: 9px;
    margin: 6px 0 10px 0;
}
.cost-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #cbd5e1;
    border-radius: 10px;
    padding: 10px 13px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
}
.cost-card-selected {
    background: #fffaf5;
    border-color: #fed7aa;
    border-left: 4px solid #ea580c;
    box-shadow: 0 3px 10px rgba(234, 88, 12, 0.10);
}
.cost-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}
.cost-badge-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.cost-act-pill {
    font-family: 'Outfit', sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 2px 9px;
    border-radius: 999px;
}
.pill-wait { background: #dcfce7; color: #166534 !important; }
.pill-deviate { background: #dbeafe; color: #1d4ed8 !important; }
.pill-destroy { background: #fee2e2; color: #b91c1c !important; }
.cost-tag {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 2px 7px;
    border-radius: 999px;
    text-transform: uppercase;
}
.tag-best { background: #ecfdf5; border: 1px solid #a7f3d0; color: #047857 !important; }
.cost-net {
    font-family: 'Outfit', sans-serif;
    font-size: 1.08rem;
    font-weight: 800;
    white-space: nowrap;
}
.cost-net-pos { color: #15803d !important; }
.cost-net-neg { color: #dc2626 !important; }
.cost-metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 7px 10px;
    margin-bottom: 0;
}
.cost-card-selected .cost-metrics-grid { background: #ffffff; }
.cost-metric-label {
    font-size: 0.66rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b !important;
}
.cost-metric-val {
    font-size: 0.88rem;
    font-weight: 700;
    margin-top: 2px;
}
.val-direct { color: #334155 !important; }
.val-penalty { color: #dc2626 !important; }
.val-rev { color: #15803d !important; }
.val-muted { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading Supply Chain Advisor AI Agent (SAC+CQL Engine)...")
def load_agent() -> OnlineRLAgent:
    online_actor = f"online_{BEST_ACTOR_FILENAME}"
    online_critic = f"online_{BEST_CRITIC_FILENAME}"
    online_buffer = f"online_{REPLAY_BUFFER_FILENAME}"
    actor_file = online_actor if os.path.exists(os.path.join(CHECKPOINT_DIR, online_actor)) else BEST_ACTOR_FILENAME
    critic_file = online_critic if os.path.exists(os.path.join(CHECKPOINT_DIR, online_critic)) else BEST_CRITIC_FILENAME
    buffer_file = online_buffer if os.path.exists(os.path.join(CHECKPOINT_DIR, online_buffer)) else REPLAY_BUFFER_FILENAME
    return OnlineRLAgent(
        actor_filename=actor_file,
        critic_filename=critic_file,
        buffer_filename=buffer_file,
        cql_alpha=0.0,
        learning_rate_actor=1e-4,
        learning_rate_critic=3e-4,
        learning_rate_alpha=1e-4,
        target_entropy_ratio=0.15,
    )


agent = load_agent()

RULE_FIELDS = (
    "primary_base_fee",
    "primary_margin_per_box",
    "secondary_base_fee",
    "secondary_margin_per_box",
    "wait_daily_base_cost",
    "wait_daily_cost_per_box",
    "deviate_base_fee",
    "deviate_fee_per_box",
    "destroy_base_fee",
    "destroy_fee_per_box",
    "rejection_base_penalty",
    "rejection_penalty_per_box",
    "sla_late_base_penalty",
    "sla_late_penalty_per_box",
    "primary_min_quality",
    "secondary_min_quality",
)


def _apply_preset_to_session(preset_name: str) -> None:
    preset = CLIENT_PRESETS.get(preset_name, DEFAULT_CLIENT_RULES)
    for field in RULE_FIELDS:
        st.session_state[f"rule_{field}"] = float(getattr(preset, field))


def _get_active_rules() -> ClientBusinessRules:
    preset_name = st.session_state.get("client_preset", "Default")
    return ClientBusinessRules(
        name=preset_name,
        primary_base_fee=float(st.session_state["rule_primary_base_fee"]),
        primary_margin_per_box=float(st.session_state["rule_primary_margin_per_box"]),
        secondary_base_fee=float(st.session_state["rule_secondary_base_fee"]),
        secondary_margin_per_box=float(st.session_state["rule_secondary_margin_per_box"]),
        wait_daily_base_cost=float(st.session_state["rule_wait_daily_base_cost"]),
        wait_daily_cost_per_box=float(st.session_state["rule_wait_daily_cost_per_box"]),
        deviate_base_fee=float(st.session_state["rule_deviate_base_fee"]),
        deviate_fee_per_box=float(st.session_state["rule_deviate_fee_per_box"]),
        destroy_base_fee=float(st.session_state["rule_destroy_base_fee"]),
        destroy_fee_per_box=float(st.session_state["rule_destroy_fee_per_box"]),
        rejection_base_penalty=float(st.session_state["rule_rejection_base_penalty"]),
        rejection_penalty_per_box=float(st.session_state["rule_rejection_penalty_per_box"]),
        sla_late_base_penalty=float(st.session_state["rule_sla_late_base_penalty"]),
        sla_late_penalty_per_box=float(st.session_state["rule_sla_late_penalty_per_box"]),
        primary_min_quality=float(st.session_state["rule_primary_min_quality"]),
        secondary_min_quality=float(st.session_state["rule_secondary_min_quality"]),
    )


def _on_preset_change() -> None:
    selected = st.session_state.get("client_preset", "Default")
    if selected in CLIENT_PRESETS:
        _apply_preset_to_session(selected)


def _on_rule_edit() -> None:
    selected = st.session_state.get("client_preset", "Default")
    preset = CLIENT_PRESETS.get(selected)
    if preset is None:
        return
    if any(
        not np.isclose(
            float(st.session_state[f"rule_{field}"]),
            float(getattr(preset, field)),
            rtol=0.0,
            atol=1e-6,
        )
        for field in RULE_FIELDS
    ):
        st.session_state["client_preset"] = "Custom"


def _fmt_penalty_eur(val: float) -> str:
    return "0 €" if val <= 0 else f"-{val:,.0f} €"


def _render_decision_cost_summary(
    cost_breakdown: List[Dict[str, Any]],
    staged_action_idx: int,
) -> None:
    """Renders color-coded per-action Euro cost, penalty exposure, and net impact cards."""
    st.markdown("#### Supervisor Decision Cost Summary")

    card_html_parts: List[str] = ['<div class="cost-card-stack">']
    for row in cost_breakdown:
        is_selected = row["action_idx"] == staged_action_idx

        act_key = row["action_name"].lower()
        card_cls = "cost-card cost-card-selected" if is_selected else "cost-card"
        pill_cls = f"cost-act-pill pill-{act_key}"
        net_cls = "cost-net cost-net-pos" if row["projected_net_eur"] >= 0 else "cost-net cost-net-neg"

        tags: List[str] = [f'<div class="{pill_cls}">{html.escape(row["action_name"])}</div>']
        if row["opportunity_cost_eur"] == 0:
            tags.append('<div class="cost-tag tag-best">Best Margin</div>')

        pen_val = _fmt_penalty_eur(row["penalty_cost_eur"])
        pen_cls = "cost-metric-val val-penalty" if row["penalty_cost_eur"] > 0 else "cost-metric-val val-muted"
        rev_val = f"+{row['expected_revenue_eur']:,.0f} €" if row["expected_revenue_eur"] > 0 else "0 €"
        rev_cls = "cost-metric-val val-rev" if row["expected_revenue_eur"] > 0 else "cost-metric-val val-muted"

        card_html_parts.append(
            f'<div class="{card_cls}">'
            f'<div class="cost-card-header">'
            f'<div class="cost-badge-row">{"".join(tags)}</div>'
            f'<div class="{net_cls}">{row["projected_net_eur"]:+,.0f} €</div>'
            f'</div>'
            f'<div class="cost-metrics-grid">'
            f'<div><div class="cost-metric-label">Direct Cost</div><div class="cost-metric-val val-direct">-{row["direct_cost_eur"]:,.0f} €</div></div>'
            f'<div><div class="cost-metric-label">Penalty / Risk</div><div class="{pen_cls}">{pen_val}</div></div>'
            f'<div><div class="cost-metric-label">Est. Revenue</div><div class="{rev_cls}">{rev_val}</div></div>'
            f'</div>'
            f'</div>'
        )

    card_html_parts.append("</div>")
    st.markdown("".join(card_html_parts), unsafe_allow_html=True)


if "client_preset" not in st.session_state:
    st.session_state["client_preset"] = "Default"
    _apply_preset_to_session("Default")

DEFAULT_STATE: Dict[str, Any] = {
    "step_day": 1,
    "distance_remaining_km": 1500.0,
    "initial_distance_km": 1500.0,
    "transport_avg_velocity": 50.0,
    "days_in_transit": 0,
    "deadline_sla_days": 8,
    "qty_boxes": 600,
    "freight_value": 2100.0,
    "temperature": 1.8,
    "humidity": 88.5,
    "actual_quality": 96.0,
    "min_quality_threshold": DEFAULT_CLIENT_RULES.primary_min_quality,
    "secondary_min_quality": DEFAULT_CLIENT_RULES.secondary_min_quality,
    "is_deviated": 0,
    "month": 6,
    "day": 15,
    "is_done": False,
    "history": [],
    "staged_action_idx": 0,
    "staged_action_label": "WAIT",
    "staged_is_auto": True,
}

STATE_TYPES: Dict[str, Callable[[Any], Any]] = {
    "distance_remaining_km": float,
    "initial_distance_km": float,
    "transport_avg_velocity": float,
    "days_in_transit": int,
    "deadline_sla_days": int,
    "qty_boxes": int,
    "freight_value": float,
    "temperature": float,
    "humidity": float,
    "actual_quality": float,
    "min_quality_threshold": float,
    "secondary_min_quality": float,
    "is_deviated": int,
    "month": int,
    "day": int,
}


def _sync_env_to_session(state_dict: Dict[str, Any]) -> None:
    for key, cast in STATE_TYPES.items():
        if key in state_dict:
            st.session_state[key] = cast(state_dict[key])


def _sync_session_to_env(env: DeliveryEnvironment, rules: ClientBusinessRules) -> None:
    env.set_client_rules(rules)
    overrides = {
        key: cast(st.session_state[key])
        for key, cast in STATE_TYPES.items()
        if key in st.session_state
    }
    env.sync_state(overrides)


def _detect_events(state_before: Dict[str, Any], state_after: Dict[str, Any], action_idx: int) -> str:
    events: List[str] = []
    t_before, t_after = float(state_before["temperature"]), float(state_after["temperature"])
    if (t_after != t_before and t_after >= 20.0) or (t_after > 18.0 >= t_before):
        events.append("Reefer Breakdown (Temp Spike)")
    elif t_after > 3.5 >= t_before:
        events.append("Thermal Drift / Cooling Alert")

    if action_idx == 1:
        new_thresh = float(state_after.get("min_quality_threshold", DEFAULT_CLIENT_RULES.secondary_min_quality))
        events.append(f"Diverted & Settled with Secondary Buyer (Min Qual ≥ {new_thresh:.0f}%)")
    elif float(state_after["distance_remaining_km"]) <= 0.0 and action_idx != 2:
        events.append("Dock Arrival")
    elif action_idx == 2:
        events.append("Scrapped")

    return ", ".join(events) if events else "Normal Transit"


def reset_simulation() -> None:
    """Resets session state from a fresh DeliveryEnvironment episode using active client rules."""
    rules = _get_active_rules()
    if "env" not in st.session_state:
        st.session_state["env"] = DeliveryEnvironment(client_rules=rules)
    _, current_state = st.session_state["env"].reset(client_rules=rules)

    _sync_env_to_session(current_state)
    st.session_state.update({
        "step_day": 1,
        "is_done": False,
        "history": [],
        "staged_action_idx": 0,
        "staged_action_label": "WAIT",
        "staged_is_auto": True,
    })


if "env" not in st.session_state:
    st.session_state["env"] = DeliveryEnvironment(client_rules=_get_active_rules())
    reset_simulation()

for key, val in DEFAULT_STATE.items():
    st.session_state.setdefault(key, val)


def advance_one_step() -> None:
    """Steps DeliveryEnvironment by one day, logs the transition, and performs online learning."""
    if st.session_state["is_done"]:
        return

    env: DeliveryEnvironment = st.session_state["env"]
    active_rules = _get_active_rules()
    _sync_session_to_env(env, active_rules)

    state_before = dict(env.current_state)
    action_idx = int(st.session_state.get("staged_action_idx", 0))

    _, scaled_reward, done, info = env.step(action_idx)
    state_after = info["state_dict"]
    raw_reward = info["raw_reward"]

    agent.record_transition(
        state=state_before,
        action=action_idx,
        reward=scaled_reward,
        next_state=state_after,
        done=bool(done),
    )

    step_day = int(st.session_state["step_day"])
    try:
        agent.train_step(batch_size=64, num_steps=1)
        if step_day % 5 == 0 or done:
            agent.save_checkpoints(prefix="online_")
    except Exception:
        pass

    dist_before = float(state_before["distance_remaining_km"])
    dist_after = float(state_after["distance_remaining_km"])
    km_covered = 0.0 if action_idx in (1, 2) else max(0.0, dist_before - dist_after)

    st.session_state["history"].append({
        "Day": step_day,
        "Client": active_rules.name,
        "Action Taken": ACTION_NAMES.get(action_idx, "UNKNOWN"),
        "Km Advanced": "Diverted (Settled)" if action_idx == 1 else f"+{km_covered:.0f} km",
        "Distance Left": "0 km (Settled)" if action_idx == 1 else f"{dist_after:.0f} km",
        "Quality": f"{float(state_after['actual_quality']):.1f}%",
        "Buyer Min Qual": f"{float(state_after.get('min_quality_threshold', active_rules.primary_min_quality)):.0f}%",
        "Economic Impact": f"{raw_reward:+.2f} EUR",
        "Events": _detect_events(state_before, state_after, action_idx),
    })

    _sync_env_to_session(state_after)
    st.session_state["step_day"] = step_day + 1
    st.session_state["is_done"] = bool(done)


# ==============================================================================
# SIDEBAR
# ==============================================================================
active_rules = _get_active_rules()
st.session_state["env"].set_client_rules(active_rules)

with st.sidebar:
    st.markdown("### Active Client Profile")
    st.caption(f"**Profile:** {active_rules.name}")
    st.caption(f"**Primary Margin:** {active_rules.primary_base_fee:,.0f} € + {active_rules.primary_margin_per_box:.2f} €/box")
    st.caption(f"**Secondary Margin:** {active_rules.secondary_base_fee:,.0f} € + {active_rules.secondary_margin_per_box:.2f} €/box")
    st.caption(f"**Quality Floors:** Primary ≥ {active_rules.primary_min_quality:.0f}% | Secondary ≥ {active_rules.secondary_min_quality:.0f}%")
    st.caption("Edit client constraints in the **Client Business Constraints** tab.")

    st.markdown("---")
    st.markdown("### Decision Boundaries")
    autonomy_threshold_pct = st.slider(
        "Autonomy Threshold (τ)",
        min_value=50,
        max_value=95,
        value=75,
        step=5,
        help="If max action probability π(a|s) ≥ τ, the agent decides autonomously. Otherwise, it escalates to the Human Supervisor.",
    )
    certainty_threshold = autonomy_threshold_pct / 100.0

    disqualification_pct = st.slider(
        "Disqualification Threshold (ε)",
        min_value=1,
        max_value=30,
        value=10,
        step=1,
        help="Actions with probability < ε are pruned from supervisor suggestions.",
    )
    disqualification_prob = disqualification_pct / 100.0

    st.markdown("---")
    st.markdown("### SAC + CQL Engine")
    st.caption(f"**State Dimension:** {STATE_DIM} (Scale-Invariant Ratios)")
    st.caption(f"**Action Dimension:** {NUM_ACTIONS} (WAIT, DEVIATE, DESTROY)")
    st.caption(f"**Replay Buffer Capacity:** {len(agent.buffer):,} transitions")
    st.caption(f"**Experiences Added:** {agent.buffer.online_size:,}")


# ==============================================================================
# HEADER & MAIN TABS
# ==============================================================================
st.markdown(
    f"""
    <div class="main-header">
        <h1>Supply Chain Advisor AI Agent — Decision Dashboard</h1>
        <p>Client: <strong>{active_rules.name}</strong> |
           Journey Step: <strong>Day {st.session_state.step_day}</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_dashboard, tab_config = st.tabs(["Decision Dashboard", "Client Business Constraints"])

with tab_dashboard:
    col_state, col_reaction = st.columns([1.08, 0.92], gap="large")

    with col_state:
        st.markdown(f"### Shipment State (Day {st.session_state.step_day})")

        st.markdown("#### Route & Distance")
        dist_remaining_val = st.slider(
            "Remaining Distance to Destination (km)",
            min_value=0.0,
            max_value=2500.0,
            step=25.0,
            key="distance_remaining_km",
            help="Remaining distance to destination. Automatically decreases when advancing a day.",
        )
        initial_distance = max(float(st.session_state.get("initial_distance_km", 1500.0)), float(dist_remaining_val))
        st.session_state["initial_distance_km"] = initial_distance

        st.markdown("#### Cargo & Reefer Conditions")
        q_c1, q_c2, q_c3 = st.columns(3)
        with q_c1:
            quality_val = st.slider(
                "Cargo Quality (%)",
                min_value=0.0, max_value=100.0, step=0.5, key="actual_quality",
                help=f"Primary buyer requires ≥ {active_rules.primary_min_quality:.0f}%; secondary buyer (DEVIATE) accepts ≥ {active_rules.secondary_min_quality:.0f}%.",
            )
        with q_c2:
            temp_val = st.slider(
                "Container Temp (°C)",
                min_value=-5.0, max_value=40.0, step=0.5, key="temperature",
                help="Optimal: 0.0-3.5°C. 3.5-7.5°C indicates thermal drift; >18°C indicates reefer failure.",
            )
        with q_c3:
            humidity_val = st.slider(
                "Relative Humidity (%)",
                min_value=15.0, max_value=100.0, step=1.0, key="humidity",
                help="Optimal: 85.0-92.0%. <85% causes desiccation; >92% induces condensation & mold.",
            )

        st.markdown("#### Contract SLA & Load")
        c_c1, c_c2, c_c3 = st.columns(3)
        with c_c1:
            deadline_sla_val = st.number_input(
                "SLA Deadline (days)", min_value=1, max_value=15, step=1, key="deadline_sla_days",
                help="Normalized by 15.0 days. Training covers 1-15 days.",
            )
        with c_c2:
            days_in_transit_val = st.number_input(
                "Days in Transit", min_value=0, max_value=15, step=1, key="days_in_transit",
                help="Normalized by 15.0 days.",
            )
        with c_c3:
            qty_boxes_val = st.number_input(
                "Quantity of Boxes", min_value=100, max_value=1200, step=50, key="qty_boxes",
                help="Normalized by 1200.0 boxes. Training covers 100-1200 boxes.",
            )

        is_deviated_val = int(st.session_state.get("is_deviated", 0))
        econ = compute_episode_economics(qty_boxes_val, active_rules)
        freight_value_val = econ["secondary_freight"] if is_deviated_val else econ["primary_freight"]
        min_quality_thresh_val = float(
            active_rules.secondary_min_quality if is_deviated_val else active_rules.primary_min_quality
        )
        st.session_state["freight_value"] = freight_value_val
        st.session_state["min_quality_threshold"] = min_quality_thresh_val
        st.session_state["secondary_min_quality"] = float(active_rules.secondary_min_quality)

        st.markdown("#### Transport Capability")
        transport_v_val = st.slider(
            "Transport Avg Velocity (km/h)",
            min_value=30.0, max_value=90.0, step=5.0, key="transport_avg_velocity",
            help="Assigned vehicle speed capability (e.g. 40 Heavy Truck, 50 Standard Reefer, 65 Express Van).",
        )

        daily_range_km = max(100.0, float(transport_v_val) * 8.0)
        sla_slack_days, lookahead_quality = compute_derived_features(
            dist_remaining_val, transport_v_val, deadline_sla_val, days_in_transit_val, temp_val, humidity_val, quality_val
        )

        s_m1, s_m2 = st.columns(2)
        with s_m1:
            st.metric(
                "Dynamic SLA Slack",
                f"{sla_slack_days:+.1f} days",
                help=f"Calculated: (Deadline - Days in Transit) - Ceiling(Distance / {daily_range_km:.0f} km/day at {transport_v_val:.0f} km/h)",
            )
        with s_m2:
            st.metric(
                "Contract Freight Value",
                f"{freight_value_val:,.2f} €",
                help=(
                    f"Primary: {active_rules.primary_base_fee:,.0f} € + {active_rules.primary_margin_per_box:.2f} €/box | "
                    f"Secondary: {active_rules.secondary_base_fee:,.0f} € + {active_rules.secondary_margin_per_box:.2f} €/box"
                ),
            )

        st.markdown("---")
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if not st.session_state["is_done"]:
                st.button("Advance 1 Day", on_click=advance_one_step, type="primary", width='stretch')
            else:
                st.warning("Delivery completed or terminated.")
        with btn_col2:
            st.button("Reset Journey", on_click=reset_simulation, width='stretch')
        st.checkbox("Mark Delivery as Concluded (Done)", key="is_done")

    projections = compute_action_projections(
        distance_remaining_km=dist_remaining_val,
        transport_avg_velocity=transport_v_val,
        deadline_sla_days=deadline_sla_val,
        days_in_transit=days_in_transit_val,
        temperature=temp_val,
        humidity=humidity_val,
        actual_quality=quality_val,
        min_quality_threshold=min_quality_thresh_val,
        secondary_min_quality=active_rules.secondary_min_quality,
        primary_freight_ratio=econ["primary_freight_ratio"],
        secondary_freight_ratio=econ["secondary_freight_ratio"],
        rejection_penalty_ratio=econ["rejection_penalty_ratio"],
        wait_daily_cost_ratio=econ["wait_daily_cost_ratio"],
        deviate_fee_ratio=econ["deviate_fee_ratio"],
        sla_daily_penalty_ratio=econ["sla_daily_penalty_ratio"],
    )

    current_state_dict = {
        "month": int(st.session_state.get("month", 6)),
        "day": int(st.session_state.get("day", 15)),
        "days_in_transit": float(days_in_transit_val),
        "deadline_sla_days": float(deadline_sla_val),
        "timeoff_sla_days": float(sla_slack_days),
        "distance_remaining_km": float(dist_remaining_val),
        "initial_distance_km": float(initial_distance),
        "transport_avg_velocity": float(transport_v_val),
        "qty_boxes": float(qty_boxes_val),
        "freight_value": float(freight_value_val),
        "episode_scale": float(econ["episode_scale"]),
        "temperature": float(temp_val),
        "humidity": float(humidity_val),
        "actual_quality": float(quality_val),
        "estimated_arrival_quality": float(lookahead_quality),
        "min_quality_threshold": float(min_quality_thresh_val),
        "secondary_min_quality": float(active_rules.secondary_min_quality),
        "primary_freight_ratio": float(econ["primary_freight_ratio"]),
        "secondary_freight_ratio": float(econ["secondary_freight_ratio"]),
        "rejection_penalty_ratio": float(econ["rejection_penalty_ratio"]),
        "destroy_fee_ratio": float(econ["destroy_fee_ratio"]),
        "wait_daily_cost_ratio": float(econ["wait_daily_cost_ratio"]),
        "deviate_fee_ratio": float(econ["deviate_fee_ratio"]),
        "sla_daily_penalty_ratio": float(econ["sla_daily_penalty_ratio"]),
        "primary_quality_margin": float(projections["primary_quality_margin"]),
        "secondary_quality_margin": float(projections["secondary_quality_margin"]),
        "projected_wait_ratio": float(projections["projected_wait_ratio"]),
        "projected_deviate_ratio": float(projections["projected_deviate_ratio"]),
    }

    pred = agent.predict(
        current_state_dict,
        certainty_threshold=certainty_threshold,
        disqualification_prob=disqualification_prob,
    )
    confidence = pred["confidence"]
    is_autonomous = pred["is_autonomous"]

    with col_reaction:
        st.markdown("### Agent Policy & Decision Analysis")

        if is_autonomous:
            staged_action_idx = pred["best_action_idx"]
            staged_action_label = pred["best_action_name"]
        else:
            st.markdown(
                f"""
                <div class="status-badge-alert">
                    <strong>SUPERVISOR ESCALATION REQUIRED ({confidence * 100:.1f}% &lt; {autonomy_threshold_pct}%)</strong><br>
                    Confidence below autonomy threshold. Select an action below:
                </div>
                """,
                unsafe_allow_html=True,
            )
            staged_action_idx = st.radio(
                "Select action validated by Human Supervisor:",
                options=[c["idx"] for c in pred["candidates"]],
                format_func=lambda idx: f"{ACTION_NAMES[idx]} ({ACTION_DESCRIPTIONS[idx]}) — Prob: {pred['probabilities'][ACTION_NAMES[idx]] * 100:.1f}%",
                key=f"sup_radio_{st.session_state.step_day}",
            )
            staged_action_label = ACTION_NAMES[staged_action_idx]
            cost_breakdown = compute_decision_cost_breakdown(
                current_state_dict,
                rules=active_rules,
                expected_eur=pred.get("expected_eur"),
                probabilities=pred.get("probabilities"),
            )
            _render_decision_cost_summary(cost_breakdown, staged_action_idx)

        st.session_state["staged_action_idx"] = staged_action_idx
        st.session_state["staged_action_label"] = staged_action_label
        st.session_state["staged_is_auto"] = is_autonomous

        st.markdown("#### Action Distribution")
        chart_actions = [ACTION_NAMES[i] for i in range(NUM_ACTIONS)]
        prob_chart_data = pd.DataFrame({
            "Action": chart_actions,
            "Probability": [float(pred["probabilities"][ACTION_NAMES[i]]) for i in range(NUM_ACTIONS)],
            "Percentage": [f"{pred['probabilities'][ACTION_NAMES[i]] * 100:.1f}%" for i in range(NUM_ACTIONS)],
        })

        base = alt.Chart(prob_chart_data).encode(
            x=alt.X(
                "Action:N",
                sort=chart_actions,
                title=None,
                axis=alt.Axis(labelAngle=0, labelColor="#0f172a", labelFont="Inter", labelFontSize=12, labelFontWeight="bold", ticks=False, domain=False),
            ),
        )
        bars = base.mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48).encode(
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1.15]), axis=None),
            color=alt.Color(
                "Action:N",
                scale=alt.Scale(domain=chart_actions, range=["#10b981", "#2563eb", "#ef4444"]),
                legend=None,
            ),
            tooltip=["Action", "Percentage"],
        )
        labels = base.mark_text(dy=-8, fontSize=12, fontWeight="bold", color="#0f172a").encode(
            y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1.15])),
            text="Percentage:N",
        )
        bar_chart = (
            (bars + labels)
            .properties(height=180, background="#ffffff")
            .configure_view(strokeWidth=0, fill="#ffffff")
        )
        st.altair_chart(bar_chart, theme=None, width='stretch')

        if pred.get("expected_eur"):
            st.caption("Critic Estimated Margin")
            q_cols = st.columns(3)
            for col, act_name in zip(q_cols, ("WAIT", "DEVIATE", "DESTROY")):
                with col:
                    col.metric(
                        act_name,
                        f"{pred['expected_eur'][act_name]:+,.0f} €",
                        help=f"RL risk-adjusted Q-value: {pred['q_values'][act_name]:+.3f}",
                    )

        if is_autonomous:
            st.markdown(
                f"""
                <div class="status-badge-auto" style="margin-top: 12px; margin-bottom: 0;">
                    <strong>AUTONOMOUS DECISION APPROVED ({confidence * 100:.1f}% ≥ {autonomy_threshold_pct}%)</strong><br>
                    Recommended Action: <strong>{pred['best_action_name']}</strong> — {ACTION_DESCRIPTIONS[pred['best_action_idx']]}
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state["history"]:
        st.markdown("---")
        st.markdown("### Journey Flight Log")
        st.dataframe(pd.DataFrame(st.session_state["history"]), width='stretch', hide_index=True)

    with st.expander(f"Inspect {STATE_DIM}-Dimensional Scale-Invariant State Vector"):
        s_vec = extract_state_vector(current_state_dict, rules=active_rules)
        feature_specs = [
            ("Month / 12", f"{current_state_dict['month']}"),
            ("Day / 31", f"{current_state_dict['day']}"),
            ("Days in Transit / 15", f"{current_state_dict['days_in_transit']:.0f} days"),
            ("Deadline SLA / 15", f"{current_state_dict['deadline_sla_days']:.0f} days"),
            ("SLA Slack / 10", f"{sla_slack_days:+.1f} days"),
            ("Distance Remaining / 2500", f"{dist_remaining_val:.0f} km"),
            ("Initial Distance / 2500", f"{initial_distance:.0f} km"),
            ("Transport Avg Velocity / 100", f"{transport_v_val:.0f} km/h"),
            ("Quantity Boxes / 1200", f"{qty_boxes_val}"),
            ("Temperature / 40", f"{temp_val:.1f} °C"),
            ("Humidity / 100", f"{humidity_val:.0f} %"),
            ("Actual Quality / 100", f"{quality_val:.1f} %"),
            ("Lookahead Quality / 100", f"{lookahead_quality:.1f} %"),
            ("Primary Min Quality / 100", f"{min_quality_thresh_val:.1f} %"),
            ("Secondary Min Quality / 100", f"{active_rules.secondary_min_quality:.1f} %"),
            ("Primary Freight / S_ep", f"{econ['primary_freight']:,.2f} €"),
            ("Secondary Freight / S_ep", f"{econ['secondary_freight']:,.2f} €"),
            ("Rejection Penalty / S_ep", f"{econ['rejection_penalty']:,.2f} €"),
            ("Destroy Fee / S_ep", f"{econ['destroy_fee']:,.2f} €"),
            ("WAIT Daily Cost / S_ep", f"{econ['wait_daily_cost']:,.2f} €/day"),
            ("DEVIATE Reroute Fee / S_ep", f"{econ['deviate_fee']:,.2f} €"),
            ("SLA Daily Penalty / S_ep", f"{econ['sla_daily_penalty']:,.2f} €/day"),
            ("Primary Quality Margin / 100", f"{lookahead_quality - min_quality_thresh_val:+.1f} %"),
            ("Secondary Quality Margin / 100", f"{projections['secondary_quality_margin'] * 100.0:+.1f} %"),
            ("Projected WAIT Margin / S_ep", f"{projections['projected_wait_ratio'] * econ['episode_scale']:+,.2f} €"),
            ("Projected DEVIATE Margin / S_ep", f"{projections['projected_deviate_ratio'] * econ['episode_scale']:+,.2f} €"),
        ]
        feature_table = [
            {
                "Index": idx,
                "Feature": label,
                "Domain Value": domain_val,
                "Normalized Float": f"{val:.4f}",
            }
            for idx, ((label, domain_val), val) in enumerate(zip(feature_specs, s_vec))
        ]
        st.dataframe(pd.DataFrame(feature_table), width='stretch', hide_index=True)

with tab_config:
    st.markdown("### Client Business Constraints Configuration")
    st.caption(
        "Select a preset template or customize the client's margins, operating costs, penalties, and quality thresholds. "
        "All fields remain editable: modifying any constraint automatically switches the profile to **Custom**, "
        "while re-selecting a preset restores its template defaults. Changes apply immediately via scale-invariant economic ratios."
    )

    preset_col, _ = st.columns([1, 2])
    with preset_col:
        preset_options = list(CLIENT_PRESETS.keys()) + ["Custom"]
        st.selectbox(
            "Client Profile Preset",
            options=preset_options,
            key="client_preset",
            on_change=_on_preset_change,
            help="Load a pre-configured client template (Default, Fruit Retail). Editing any constraint below automatically switches the profile to Custom.",
        )

    st.markdown("---")
    cfg_left, cfg_right = st.columns(2, gap="large")

    with cfg_left:
        st.markdown("#### Freight Revenue (Primary vs. Secondary)")
        r1, r2 = st.columns(2)
        with r1:
            st.number_input("Primary Margin (€/box)", min_value=0.10, max_value=500.0, step=0.50, key="rule_primary_margin_per_box", on_change=_on_rule_edit)
            st.number_input("Secondary Margin (€/box)", min_value=0.05, max_value=500.0, step=0.25, key="rule_secondary_margin_per_box", on_change=_on_rule_edit)
        with r2:
            st.number_input("Primary Base Fee (€)", min_value=0.0, max_value=10000.0, step=50.0, key="rule_primary_base_fee", on_change=_on_rule_edit)
            st.number_input("Secondary Base Fee (€)", min_value=0.0, max_value=10000.0, step=25.0, key="rule_secondary_base_fee", on_change=_on_rule_edit)

        st.markdown("#### Buyer Quality Thresholds (%)")
        q1, q2 = st.columns(2)
        with q1:
            st.number_input("Primary Min Quality (%)", min_value=30.0, max_value=95.0, step=1.0, key="rule_primary_min_quality", on_change=_on_rule_edit)
        with q2:
            st.number_input("Secondary Min Quality (%)", min_value=5.0, max_value=70.0, step=1.0, key="rule_secondary_min_quality", on_change=_on_rule_edit)

    with cfg_right:
        st.markdown("#### Penalties (€/box & Base €)")
        p1, p2 = st.columns(2)
        with p1:
            st.number_input("Rejection Penalty (€/box)", min_value=0.0, max_value=500.0, step=0.25, key="rule_rejection_penalty_per_box", on_change=_on_rule_edit)
            st.number_input("SLA Late Penalty (€/box/day)", min_value=0.0, max_value=100.0, step=0.05, key="rule_sla_late_penalty_per_box", on_change=_on_rule_edit)
        with p2:
            st.number_input("Rejection Base Penalty (€)", min_value=0.0, max_value=20000.0, step=50.0, key="rule_rejection_base_penalty", on_change=_on_rule_edit)
            st.number_input("SLA Late Base Penalty (€/day)", min_value=0.0, max_value=5000.0, step=10.0, key="rule_sla_late_base_penalty", on_change=_on_rule_edit)

        st.markdown("#### Action Operating Costs (€/box & Base €)")
        c1, c2 = st.columns(2)
        with c1:
            st.number_input("WAIT Daily Cost (€/box/day)", min_value=0.0, max_value=50.0, step=0.01, key="rule_wait_daily_cost_per_box", on_change=_on_rule_edit)
            st.number_input("DEVIATE Reroute Fee (€/box)", min_value=0.0, max_value=50.0, step=0.01, key="rule_deviate_fee_per_box", on_change=_on_rule_edit)
            st.number_input("DESTROY Scrap Fee (€/box)", min_value=0.0, max_value=50.0, step=0.05, key="rule_destroy_fee_per_box", on_change=_on_rule_edit)
        with c2:
            st.number_input("WAIT Base Cost (€/day)", min_value=0.0, max_value=2000.0, step=5.0, key="rule_wait_daily_base_cost", on_change=_on_rule_edit)
            st.number_input("DEVIATE Base Fee (€)", min_value=0.0, max_value=5000.0, step=20.0, key="rule_deviate_base_fee", on_change=_on_rule_edit)
            st.number_input("DESTROY Base Fee (€)", min_value=0.0, max_value=5000.0, step=20.0, key="rule_destroy_base_fee", on_change=_on_rule_edit)
