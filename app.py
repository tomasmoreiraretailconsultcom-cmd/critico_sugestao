"""
Critical Agent: Cold-Chain Logistics Decision Dashboard.
Interactive Human-in-the-Loop Simulator with Discrete SAC + CQL Online RL.
"""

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
    NUM_ACTIONS,
    PRIMARY_BUYER_QUALITY_THRESHOLD,
    REPLAY_BUFFER_FILENAME,
    SECONDARY_BUYER_QUALITY_THRESHOLD,
    STATE_DIM,
    compute_derived_features,
    compute_freight_value,
    compute_secondary_freight_value,
    extract_state_vector,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent

st.set_page_config(
    page_title="Critical Agent — Decision Dashboard",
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
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading Critical Agent SAC+CQL Engine...")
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
        cql_alpha=0.10,
        learning_rate_actor=3e-5,
        learning_rate_critic=1e-4,
        learning_rate_alpha=1e-4,
        target_entropy_ratio=0.25,
    )


agent = load_agent()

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
    "min_quality_threshold": PRIMARY_BUYER_QUALITY_THRESHOLD,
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
    "is_deviated": int,
    "month": int,
    "day": int,
}


def _sync_env_to_session(state_dict: Dict[str, Any]) -> None:
    for key, cast in STATE_TYPES.items():
        if key in state_dict:
            st.session_state[key] = cast(state_dict[key])


def _sync_session_to_env(env: DeliveryEnvironment) -> None:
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
        events.append("🚨 Reefer Breakdown (Temp Spike)")
    elif t_after > 3.5 >= t_before:
        events.append("⚠️ Thermal Drift / Cooling Alert")

    if action_idx == 1:
        new_thresh = float(state_after.get("min_quality_threshold", SECONDARY_BUYER_QUALITY_THRESHOLD))
        events.append(f"🔀 Diverted & Settled with Secondary Buyer (Min Qual ≥ {new_thresh:.0f}%)")
    elif float(state_after["distance_remaining_km"]) <= 0.0 and action_idx != 2:
        events.append("🏁 Dock Arrival")
    elif action_idx == 2:
        events.append("🛑 Scrapped")

    return ", ".join(events) if events else "Normal Transit"


def reset_simulation() -> None:
    """Resets session state from a fresh DeliveryEnvironment episode."""
    if "env" not in st.session_state:
        st.session_state["env"] = DeliveryEnvironment()
    _, current_state = st.session_state["env"].reset()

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
    st.session_state["env"] = DeliveryEnvironment()
    reset_simulation()

for key, val in DEFAULT_STATE.items():
    st.session_state.setdefault(key, val)


def advance_one_step() -> None:
    """Steps DeliveryEnvironment by one day, logs the transition, and performs online learning."""
    if st.session_state["is_done"]:
        return

    env: DeliveryEnvironment = st.session_state["env"]
    _sync_session_to_env(env)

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
        "Action Taken": ACTION_NAMES.get(action_idx, "UNKNOWN"),
        "Km Advanced": "Diverted (Settled)" if action_idx == 1 else f"+{km_covered:.0f} km",
        "Distance Left": "0 km (Settled)" if action_idx == 1 else f"{dist_after:.0f} km",
        "Quality": f"{float(state_after['actual_quality']):.1f}%",
        "Buyer Min Qual": f"{float(state_after.get('min_quality_threshold', PRIMARY_BUYER_QUALITY_THRESHOLD)):.0f}%",
        "Economic Impact": f"{raw_reward:+.2f} EUR",
        "Events": _detect_events(state_before, state_after, action_idx),
    })

    _sync_env_to_session(state_after)
    st.session_state["step_day"] = step_day + 1
    st.session_state["is_done"] = bool(done)


# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎯 Decision Boundaries")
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
    st.markdown("### 🏷️ Buyer Quality Thresholds")
    st.caption(f"**Primary Buyer (WAIT):** ≥ {PRIMARY_BUYER_QUALITY_THRESHOLD:.0f}%")
    st.caption(f"**Secondary Buyer (DEVIATE):** ≥ {SECONDARY_BUYER_QUALITY_THRESHOLD:.0f}%")

    st.markdown("---")
    st.markdown("### 🧠 SAC + CQL Neural Engine")
    st.caption(f"**State Dimension:** {STATE_DIM} (Continuous Normalized)")
    st.caption(f"**Action Dimension:** {NUM_ACTIONS} (Discrete: WAIT, DEVIATE, DESTROY)")
    st.caption(f"**Replay Buffer Capacity:** {len(agent.buffer):,} transitions")
    st.caption(f"**Experiences Added:** {agent.buffer.online_size:,}")


# ==============================================================================
# HEADER & MAIN WORKSPACE
# ==============================================================================
st.markdown(
    f"""
    <div class="main-header">
        <h1>Critical Agent — Decision Dashboard</h1>
        <p>Carrier Operating Gross Margin MDP | Discrete Soft Actor-Critic + CQL |
           Journey Step: <strong>Day {st.session_state.step_day}</strong> |
           Autonomy Boundary: <strong>Confidence ≥ {autonomy_threshold_pct}%</strong></p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_state, col_reaction = st.columns([1.08, 0.92], gap="large")

with col_state:
    st.markdown(f"### 1️⃣ Shipment State Variables (Day {st.session_state.step_day})")

    st.markdown("#### 🛣️ Remaining Distance & Origin Baseline")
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

    st.markdown("#### 🍎 Cargo Freshness & Reefer Physics")
    q_c1, q_c2, q_c3 = st.columns(3)
    with q_c1:
        quality_val = st.slider(
            "Cargo Quality (%)",
            min_value=0.0, max_value=100.0, step=0.5, key="actual_quality",
            help=f"Primary buyer requires ≥ {PRIMARY_BUYER_QUALITY_THRESHOLD:.0f}%; secondary buyer (DEVIATE) accepts ≥ {SECONDARY_BUYER_QUALITY_THRESHOLD:.0f}%.",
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

    st.markdown("#### 📋 Contract SLA & Carrier Freight Capacity")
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
    freight_value_val = (
        compute_secondary_freight_value(qty_boxes_val)
        if is_deviated_val
        else compute_freight_value(qty_boxes_val)
    )
    st.session_state["freight_value"] = freight_value_val
    min_quality_thresh_val = float(st.session_state.get("min_quality_threshold", PRIMARY_BUYER_QUALITY_THRESHOLD))

    st.markdown("#### 🚛 Transport Capability")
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
            help="Primary: 300 € + 3.00 €/box | Secondary (DEVIATE): 100 € + 1.50 €/box.",
        )

    st.markdown("---")
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if not st.session_state["is_done"]:
            st.button("⏩ Advance 1 Day (Step MDP)", on_click=advance_one_step, type="primary", use_container_width=True)
        else:
            st.warning("🏁 Delivery completed or terminated.")
    with btn_col2:
        st.button("🔄 Reset Journey to Start", on_click=reset_simulation, use_container_width=True)
    st.checkbox("Mark Delivery as Concluded (Done)", key="is_done")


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
    "temperature": float(temp_val),
    "humidity": float(humidity_val),
    "actual_quality": float(quality_val),
    "estimated_arrival_quality": float(lookahead_quality),
    "min_quality_threshold": float(min_quality_thresh_val),
}

pred = agent.predict(
    current_state_dict,
    certainty_threshold=certainty_threshold,
    disqualification_prob=disqualification_prob,
)
confidence = pred["confidence"]
is_autonomous = pred["is_autonomous"]

with col_reaction:
    st.markdown("### 2️⃣ Agent Policy & Decision Analysis")

    if is_autonomous:
        st.markdown(
            f"""
            <div class="status-badge-auto">
                🟢 <strong>AUTONOMOUS DECISION APPROVED ({confidence * 100:.1f}% ≥ {autonomy_threshold_pct}%)</strong><br>
                The policy exhibits high certainty. Recommended Action:
                <strong>{pred['best_action_name']} ({ACTION_DESCRIPTIONS[pred['best_action_idx']]})</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        staged_action_idx = pred["best_action_idx"]
        staged_action_label = pred["best_action_name"]
    else:
        st.markdown(
            f"""
            <div class="status-badge-alert">
                ⚠️ <strong>SUPERVISOR ESCALATION REQUIRED ({confidence * 100:.1f}% &lt; {autonomy_threshold_pct}%)</strong><br>
                Confidence below autonomy threshold. The Human Supervisor must review candidates:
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

        if pred["disqualified"]:
            st.markdown(f"**❌ Disqualified Options (&lt; {disqualification_pct}%):**")
            for dq in pred["disqualified"]:
                st.markdown(
                    f"""
                    <div class="disqualified-card">
                        🚫 <strong>{dq['name']}</strong> — Prob: {dq['prob'] * 100:.2f}% |
                        <em>Ruled out by policy ({ACTION_DESCRIPTIONS[dq['idx']]}).</em>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.session_state["staged_action_idx"] = staged_action_idx
    st.session_state["staged_action_label"] = staged_action_label
    st.session_state["staged_is_auto"] = is_autonomous

    st.markdown(r"#### 📊 Action Distribution $\pi(a|s)$")
    chart_actions = [f"{ACTION_NAMES[0]} (Wait)", f"{ACTION_NAMES[1]} (Deviate)", f"{ACTION_NAMES[2]} (Destroy)"]
    prob_chart_data = pd.DataFrame({
        "Action": chart_actions,
        "Probability": [float(pred["probabilities"][ACTION_NAMES[i]]) for i in range(NUM_ACTIONS)],
        "Percentage": [f"{pred['probabilities'][ACTION_NAMES[i]] * 100:.1f}%" for i in range(NUM_ACTIONS)],
    })

    donut_chart = (
        alt.Chart(prob_chart_data)
        .mark_arc(innerRadius=54, stroke="#ffffff", strokeWidth=3)
        .encode(
            theta=alt.Theta(field="Probability", type="quantitative"),
            color=alt.Color(
                field="Action",
                type="nominal",
                scale=alt.Scale(domain=chart_actions, range=["#10b981", "#2563eb", "#ef4444"]),
                legend=alt.Legend(orient="bottom", title=None, labelColor="#0f172a", labelFont="Inter", labelFontSize=12),
            ),
            tooltip=["Action", "Percentage"],
        )
        .properties(height=240, background="#ffffff")
        .configure_view(strokeWidth=0, fill="#ffffff")
    )
    st.altair_chart(donut_chart, theme=None, use_container_width=True)


# ==============================================================================
# LOWER WORKSPACE: FLIGHT LOG & 15-D VECTOR INSPECTOR
# ==============================================================================
if st.session_state["history"]:
    st.markdown("---")
    st.markdown("### 📜 Journey Flight Log (Step-by-Step History)")
    st.dataframe(pd.DataFrame(st.session_state["history"]), use_container_width=True, hide_index=True)

with st.expander(f"🔍 Inspect Exact {STATE_DIM}-Dimensional Normalized Tensor Fed into Neural Network"):
    s_vec = extract_state_vector(current_state_dict)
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
        ("Freight Value / 5000", f"{freight_value_val:,.2f} €"),
        ("Temperature / 40", f"{temp_val:.1f} °C"),
        ("Humidity / 100", f"{humidity_val:.0f} %"),
        ("Actual Quality / 100", f"{quality_val:.1f} %"),
        ("Lookahead Quality / 100", f"{lookahead_quality:.1f} %"),
        ("Buyer Min Quality / 100", f"{min_quality_thresh_val:.1f} %"),
    ]
    feature_table = [
        {
            "Index": idx,
            "Feature": label,
            "Domain Value": domain_val,
            "Normalized Float": f"{val:.3f}",
        }
        for idx, ((label, domain_val), val) in enumerate(zip(feature_specs, s_vec))
    ]
    st.dataframe(pd.DataFrame(feature_table), use_container_width=True, hide_index=True)
