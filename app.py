"""
Critical Agent: Cold-Chain Logistics Decision Dashboard.
Interactive Human-in-the-Loop Simulator with Discrete SAC + CQL Online Reinforcement Learning.
Implements the canonical Carrier Operating Gross Margin MDP.

Layout Schema:
  - Column 1 (Left): User selects and configures the 15 state variables of the MDP.
  - Column 2 (Right): Policy probability distribution π(a|s), Q-values, and Autonomy vs Supervisor Alert.
  - Lower Section: Step-by-step Journey Flight Log and 15-D Normalized State Vector Inspector.
"""

import os
import sys
from typing import Any, Dict, List, Optional

# Ensure workspace root and site-packages are in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
site_packages = os.path.join(ROOT_DIR, ".venv", "Lib", "site-packages")
if os.path.exists(site_packages) and site_packages not in sys.path:
    sys.path.insert(0, site_packages)

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from domain import (
    STATE_DIM,
    NUM_ACTIONS,
    CHECKPOINT_DIR,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    ACTION_NAMES,
    ACTION_DESCRIPTIONS,
    ACTION_TO_IDX,
    extract_state_vector,
    compute_direct_cost,
    compute_terminal_reward,
    compute_reward,
    compute_freight_value,
    compute_decay_rate,
)
from train_online import OnlineRLAgent, DeliveryEnvironment


# ==============================================================================
# STREAMLIT CONFIGURATION & CUSTOM THEME
# ==============================================================================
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

p, span, label, .stMarkdown {
    color: #1e293b !important;
}

/* Header Banner */
.main-header {
    background: linear-gradient(135deg, #fff7ed 0%, #ffedd5 100%);
    border: 1px solid #fed7aa;
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 24px;
    box-shadow: 0 4px 14px -2px rgba(234, 88, 12, 0.08);
}

.main-header h1 {
    color: #9a3412 !important;
    font-size: 1.8rem !important;
    margin: 0 !important;
}

.main-header p {
    color: #475569 !important;
    font-size: 0.95rem !important;
    margin: 6px 0 0 0 !important;
}

/* Autonomy Badges */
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

/* Action Cards */
.action-card {
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 10px;
    border: 1px solid #e2e8f0;
    background: #ffffff;
    transition: all 0.2s ease-in-out;
}

.action-card:hover {
    border-color: #cbd5e1;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
}

.action-pill-wait {
    background: #ecfdf5;
    color: #065f46;
    border: 1px solid #a7f3d0;
    padding: 3px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.8rem;
}

.action-pill-deviate {
    background: #eff6ff;
    color: #1e40af;
    border: 1px solid #bfdbfe;
    padding: 3px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.8rem;
}

.action-pill-destroy {
    background: #fef2f2;
    color: #991b1b;
    border: 1px solid #fecaca;
    padding: 3px 8px;
    border-radius: 6px;
    font-weight: 600;
    font-size: 0.8rem;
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

.section-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# CACHED AGENT INITIALIZATION
# ==============================================================================
@st.cache_resource(show_spinner="Loading Critical Agent SAC+CQL Engine...")
def load_agent() -> OnlineRLAgent:
    online_actor = f"online_{BEST_ACTOR_FILENAME}"
    online_critic = f"online_{BEST_CRITIC_FILENAME}"
    actor_file = online_actor if os.path.exists(os.path.join(CHECKPOINT_DIR, online_actor)) else BEST_ACTOR_FILENAME
    critic_file = online_critic if os.path.exists(os.path.join(CHECKPOINT_DIR, online_critic)) else BEST_CRITIC_FILENAME
    return OnlineRLAgent(actor_filename=actor_file, critic_filename=critic_file)

agent = load_agent()


# ==============================================================================
# SESSION STATE MANAGEMENT & INITIALIZATION
# ==============================================================================
DEFAULT_STATE = {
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
    "disruption_active": 0,
    "month": 6,
    "day": 15,
    "is_done": False,
    "history": [],
    "staged_action_idx": 0,
    "staged_action_label": "WAIT",
    "staged_is_auto": True,
}


# ==============================================================================
# STATE MUTATION CALLBACKS
# ==============================================================================
def reset_simulation() -> None:
    """
    Resets entire session state back to an initial state from DeliveryEnvironment.
    Populates session state keys directly from env.current_state.
    """
    if "env" not in st.session_state:
        st.session_state["env"] = DeliveryEnvironment()
    env: DeliveryEnvironment = st.session_state["env"]
    _, current_state = env.reset()

    st.session_state["step_day"] = 1
    st.session_state["distance_remaining_km"] = float(current_state["distance_remaining_km"])
    st.session_state["initial_distance_km"] = float(current_state["initial_distance_km"])
    st.session_state["temperature"] = float(current_state["temperature"])
    st.session_state["humidity"] = float(current_state["humidity"])
    st.session_state["actual_quality"] = float(current_state["actual_quality"])
    st.session_state["disruption_active"] = int(current_state["disruption_active"])
    st.session_state["days_in_transit"] = int(current_state["days_in_transit"])
    st.session_state["deadline_sla_days"] = int(current_state["deadline_sla_days"])
    st.session_state["qty_boxes"] = int(current_state["qty_boxes"])
    st.session_state["transport_avg_velocity"] = float(current_state["transport_avg_velocity"])
    st.session_state["freight_value"] = float(current_state.get("freight_value", compute_freight_value(current_state["qty_boxes"])))
    st.session_state["month"] = int(current_state.get("month", 6))
    st.session_state["day"] = int(current_state.get("day", 15))
    st.session_state["is_done"] = False
    st.session_state["history"] = []
    st.session_state["staged_action_idx"] = 0
    st.session_state["staged_action_label"] = "WAIT"
    st.session_state["staged_is_auto"] = True


# Initialize DeliveryEnvironment and session state on first run
if "env" not in st.session_state:
    st.session_state["env"] = DeliveryEnvironment()
    reset_simulation()

for key, val in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = val


def advance_one_step() -> None:
    """
    Executes one physical day transition via DeliveryEnvironment,
    records the transition into the ReplayBuffer, and performs online learning.
    """
    if st.session_state["is_done"]:
        return

    env: DeliveryEnvironment = st.session_state["env"]

    # 1. Sync manual slider adjustments made by user in session_state back into env.current_state
    env.current_state.update({
        "distance_remaining_km": float(st.session_state["distance_remaining_km"]),
        "actual_quality": float(st.session_state["actual_quality"]),
        "temperature": float(st.session_state["temperature"]),
        "humidity": float(st.session_state["humidity"]),
        "disruption_active": int(st.session_state["disruption_active"]),
        "days_in_transit": int(st.session_state["days_in_transit"]),
        "deadline_sla_days": int(st.session_state["deadline_sla_days"]),
        "qty_boxes": int(st.session_state["qty_boxes"]),
        "transport_avg_velocity": float(st.session_state["transport_avg_velocity"]),
    })
    if "initial_distance_km" in st.session_state:
        env.current_state["initial_distance_km"] = float(st.session_state["initial_distance_km"])
    if "freight_value" in st.session_state:
        env.current_state["freight_value"] = float(st.session_state["freight_value"])
    if "month" in st.session_state:
        env.current_state["month"] = int(st.session_state["month"])
    if "day" in st.session_state:
        env.current_state["day"] = int(st.session_state["day"])

    env._update_derived_features()

    # Pre-transition observation snapshot s_t
    state_before = dict(env.current_state)
    action_idx = int(st.session_state.get("staged_action_idx", 0))

    # 2. Execute transition via DeliveryEnvironment
    next_state_vec, scaled_reward, done, info = env.step(action_idx)
    state_after = info["state_dict"]
    raw_reward = info["raw_reward"]

    # 3. Ingest transition into Experience Replay Buffer and perform background training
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

    # 4. Critical Event Flags & Flight History Log
    dist_before = float(state_before["distance_remaining_km"])
    dist_after = float(state_after["distance_remaining_km"])
    km_covered = max(0.0, dist_before - dist_after)

    events = []
    if int(state_before["disruption_active"]) == 0 and int(state_after["disruption_active"]) == 1:
        events.append("🚨 Bottleneck Encountered")
    elif int(state_before["disruption_active"]) == 1 and int(state_after["disruption_active"]) == 0:
        events.append("✅ Road Cleared")

    temp_before = float(state_before["temperature"])
    temp_after = float(state_after["temperature"])
    if (temp_after != temp_before and temp_after >= 20.0) or (temp_after > 18.0 and temp_before <= 18.0):
        events.append("🚨 Reefer Breakdown (Temp Spike)")
    elif temp_after > 3.5 and temp_before <= 3.5:
        events.append("⚠️ Thermal Drift / Cooling Alert")

    if dist_after <= 0.0 and action_idx != 2:
        events.append("🏁 Dock Arrival")
    elif action_idx == 2:
        events.append("🛑 Scrapped")

    event_summary = ", ".join(events) if events else "Normal Transit"

    st.session_state["history"].append({
        "Day": step_day,
        "Action Taken": ACTION_NAMES.get(action_idx, "UNKNOWN"),
        "Km Advanced": f"+{km_covered:.0f} km",
        "Distance Left": f"{dist_after:.0f} km",
        "Quality": f"{float(state_after['actual_quality']):.1f}%",
        "Economic Impact": f"{raw_reward:+.2f} EUR",
        "Events": event_summary,
    })

    # 5. Update Session State for Next Step
    st.session_state["step_day"] = step_day + 1
    st.session_state["distance_remaining_km"] = float(state_after["distance_remaining_km"])
    st.session_state["temperature"] = float(state_after["temperature"])
    st.session_state["humidity"] = float(state_after["humidity"])
    st.session_state["actual_quality"] = float(state_after["actual_quality"])
    st.session_state["disruption_active"] = int(state_after["disruption_active"])
    st.session_state["days_in_transit"] = int(state_after["days_in_transit"])
    st.session_state["is_done"] = bool(done)
    st.session_state["transport_avg_velocity"] = float(state_after["transport_avg_velocity"])
    st.session_state["day"] = int(state_after.get("day", st.session_state.get("day", 15)))
    st.session_state["month"] = int(state_after.get("month", st.session_state.get("month", 6)))


# ==============================================================================
# SIDEBAR: HYPERPARAMETERS & SYSTEM STATUS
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
    st.markdown("### 🧠 SAC + CQL Neural Engine")
    st.caption(f"**State Dimension:** {STATE_DIM} (Continuous Normalized)")
    st.caption(f"**Action Dimension:** 3 (Discrete: WAIT, DEVIATE, DESTROY)")
    st.caption(f"**Replay Buffer Capacity:** {len(agent.buffer):,} transitions")
    st.caption(f"**Online Experiences Added:** {agent.buffer.online_size:,}")

    st.markdown("---")
    st.button("🔄 Reset Journey to Start", on_click=reset_simulation, use_container_width=True)


# ==============================================================================
# MAIN PAGE HEADER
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


# ==============================================================================
# MAIN TWO-COLUMN WORKSPACE
# ==============================================================================
col_state, col_reaction = st.columns([1.08, 0.92], gap="large")


# ==============================================================================
# 1. LEFT COLUMN: USER CHOOSES STATE VARIABLES
# ==============================================================================
with col_state:
    st.markdown(f"### 1️⃣ Shipment State Variables (Day {st.session_state.step_day})")

    # Remaining Distance Slider
    st.markdown("#### 🛣️ Remaining Distance & Origin Baseline")
    dist_remaining_val = st.slider(
        "Remaining Distance to Destination (km)",
        min_value=0.0,
        max_value=2500.0,
        step=25.0,
        key="distance_remaining_km",
        help="Remaining distance to destination. Automatically decreases when advancing a day.",
    )
    initial_distance = max(
        float(st.session_state.get("initial_distance_km", 1500.0)),
        float(dist_remaining_val),
    )
    st.session_state["initial_distance_km"] = initial_distance

    # Group B: Cargo Quality & Thermal Physics
    st.markdown("#### 🍎 Cargo Freshness & Reefer Physics")
    q_c1, q_c2, q_c3 = st.columns(3)
    with q_c1:
        quality_val = st.slider(
            "Cargo Quality (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            key="actual_quality",
            help="Quality < 25% triggers total dock rejection penalty if delivered.",
        )
    with q_c2:
        temp_val = st.slider(
            "Container Temp (°C)",
            min_value=-5.0,
            max_value=40.0,
            step=0.5,
            key="temperature",
            help="Optimal: 0.0-3.5°C. 3.5-7.5°C indicates thermal drift/alert; >18°C indicates catastrophic reefer failure.",
        )
    with q_c3:
        humidity_val = st.slider(
            "Relative Humidity (%)",
            min_value=15.0,
            max_value=100.0,
            step=1.0,
            key="humidity",
            help="Optimal: 85.0-92.0%. <85% causes desiccation; >92% induces condensation & mold.",
        )

    # Group C: Contract SLA & Freight Capacity
    st.markdown("#### 📋 Contract SLA & Carrier Freight Capacity")
    c_c1, c_c2, c_c3 = st.columns(3)
    with c_c1:
        deadline_sla_val = st.number_input(
            "SLA Deadline (days)",
            min_value=1,
            max_value=15,
            step=1,
            key="deadline_sla_days",
            help="Normalized by 15.0 days. Training covers 1-15 days.",
        )
    with c_c2:
        days_in_transit_val = st.number_input(
            "Days in Transit",
            min_value=0,
            max_value=15,
            step=1,
            key="days_in_transit",
            help="Normalized by 15.0 days.",
        )
    with c_c3:
        qty_boxes_val = st.number_input(
            "Quantity of Boxes",
            min_value=100,
            max_value=1200,
            step=50,
            key="qty_boxes",
            help="Normalized by 1200.0 boxes. Training covers 100-1200 boxes.",
        )

    # Calculate contract freight revenue tariff
    freight_value_val = compute_freight_value(qty_boxes_val)
    st.session_state["freight_value"] = freight_value_val

    # Group D: Road Logistics, Transport Capability & Disruptions
    st.markdown("#### 🚨 Road Logistics, Transport Capability & Bottlenecks")
    d_c1, d_c2 = st.columns(2)
    with d_c1:
        transport_v_val = st.slider(
            "Transport Avg Velocity (km/h)",
            min_value=30.0,
            max_value=90.0,
            step=5.0,
            key="transport_avg_velocity",
            help="Assigned transport operational capability (e.g. 40 km/h Heavy Truck, 50 km/h Standard Reefer, 65 km/h Express Van, 75 km/h Intermodal).",
        )
    with d_c2:
        disruption_active = st.selectbox(
            "Road Corridor Disruption?",
            options=[0, 1],
            key="disruption_active",
            format_func=lambda x: "🚨 Road Disrupted / Blocked" if x == 1 else "🟢 Road Clear (Normal Flow)",
        )

    # Dynamic SLA Slack based on Transport Capability (8 driving hours per day)
    daily_range_km = max(100.0, float(transport_v_val) * 8.0)
    days_needed = int(np.ceil(dist_remaining_val / daily_range_km)) if dist_remaining_val > 0 else 0
    sla_slack_days = float((deadline_sla_val - days_in_transit_val) - days_needed)
    decay_rate = compute_decay_rate(temp_val, humidity_val)
    lookahead_quality = round(float(max(0.0, quality_val - (days_needed * decay_rate))), 1)

    s_m1, s_m2 = st.columns(2)
    with s_m1:
        st.metric(
            "Dynamic SLA Slack",
            f"{sla_slack_days:+.1f} days",
            help=f"Calculated: (Deadline - Days in Transit) - Ceiling(Distance / {daily_range_km:.0f} km/day at {transport_v_val:.0f} km/h base)",
        )
    with s_m2:
        st.metric(
            "Contract Freight Value",
            f"{freight_value_val:,.2f} €",
            help="Contract Tariff: 300.00 € + (3.00 € × Quantity of Boxes)",
        )

    # Step Execution Controls
    st.markdown("---")
    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if not st.session_state["is_done"]:
            st.button("⏩ Advance 1 Day (Step MDP)", on_click=advance_one_step, type="primary", use_container_width=True)
        else:
            st.warning("🏁 Delivery completed or terminated.")
    with btn_col2:
        st.checkbox("Mark Delivery as Concluded (Done)", key="is_done")


# ==============================================================================
# STATE EXTRACTION & MODEL FORWARD PASS
# ==============================================================================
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
    "disruption_active": float(disruption_active),
    "estimated_arrival_quality": float(lookahead_quality),
}

pred = agent.predict(
    current_state_dict,
    certainty_threshold=certainty_threshold,
    disqualification_prob=disqualification_prob,
)
confidence = pred["confidence"]
is_autonomous = pred["is_autonomous"]


# ==============================================================================
# 2. RIGHT COLUMN: AGENT DECISION & PROBABILITY DISTRIBUTION
# ==============================================================================
with col_reaction:
    st.markdown(f"### 2️⃣ Agent Policy & Decision Analysis")

    # Autonomy Classification Status Banner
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
        supervisor_selection = st.radio(
            "Select action validated by Human Supervisor:",
            options=[c["idx"] for c in pred["candidates"]],
            format_func=lambda idx: f"{ACTION_NAMES[idx]} ({ACTION_DESCRIPTIONS[idx]}) — Prob: {pred['probabilities'][ACTION_NAMES[idx]]*100:.1f}%",
            key=f"sup_radio_{st.session_state.step_day}",
        )
        staged_action_idx = supervisor_selection
        staged_action_label = ACTION_NAMES[staged_action_idx]

        if pred["disqualified"]:
            st.markdown(f"**❌ Disqualified Options (&lt; {disqualification_pct}%):**")
            for dq in pred["disqualified"]:
                st.markdown(
                    f"""
                    <div class="disqualified-card">
                        🚫 <strong>{dq['name']}</strong> — Prob: {dq['prob']*100:.2f}% | 
                        <em>Ruled out by policy ({ACTION_DESCRIPTIONS[dq['idx']]}).</em>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Save staged action into session state for the next step advance callback
    st.session_state["staged_action_idx"] = staged_action_idx
    st.session_state["staged_action_label"] = staged_action_label
    st.session_state["staged_is_auto"] = is_autonomous

    # Altair Donut Chart: Probability Distribution π(a|s)
    st.markdown(r"#### 📊 Action Distribution $\pi(a|s)$")

    chart_actions = [
        f"{ACTION_NAMES[0]} (Wait)",
        f"{ACTION_NAMES[1]} (Deviate)",
        f"{ACTION_NAMES[2]} (Destroy)",
    ]
    prob_chart_data = pd.DataFrame({
        "Action": chart_actions,
        "Probability": [float(pred["probabilities"][ACTION_NAMES[i]]) for i in range(NUM_ACTIONS)],
        "Percentage": [f"{pred['probabilities'][ACTION_NAMES[i]] * 100:.1f}%" for i in range(NUM_ACTIONS)],
    })

    action_colors = ["#10b981", "#2563eb", "#ef4444"]

    donut_chart = (
        alt.Chart(prob_chart_data)
        .mark_arc(innerRadius=54, stroke="#ffffff", strokeWidth=3)
        .encode(
            theta=alt.Theta(field="Probability", type="quantitative"),
            color=alt.Color(
                field="Action",
                type="nominal",
                scale=alt.Scale(domain=chart_actions, range=action_colors),
                legend=alt.Legend(
                    orient="bottom",
                    title=None,
                    labelColor="#0f172a",
                    labelFont="Inter",
                    labelFontSize=12,
                ),
            ),
            tooltip=["Action", "Percentage"],
        )
        .properties(height=240, background="#ffffff")
        .configure_view(strokeWidth=0, fill="#ffffff")
    )
    st.altair_chart(donut_chart, theme=None, use_container_width=True)


# ==============================================================================
# 3. LOWER WORKSPACE: FLIGHT LOG & 15-D VECTOR INSPECTOR
# ==============================================================================
if st.session_state["history"]:
    st.markdown("---")
    st.markdown("### 📜 Journey Flight Log (Step-by-Step History)")
    df_history = pd.DataFrame(st.session_state["history"])
    st.dataframe(df_history, use_container_width=True, hide_index=True)

# Technical Expander: 15-D State Vector
with st.expander("🔍 Inspect Exact 15-Dimensional Normalized Tensor Fed into Neural Network"):
    s_vec = extract_state_vector(current_state_dict)
    feature_table = [
        {"Index": 0, "Feature": "Month / 12", "Domain Value": f"{current_state_dict['month']}", "Normalized Float": f"{s_vec[0]:.3f}"},
        {"Index": 1, "Feature": "Day / 31", "Domain Value": f"{current_state_dict['day']}", "Normalized Float": f"{s_vec[1]:.3f}"},
        {"Index": 2, "Feature": "Days in Transit / 15", "Domain Value": f"{current_state_dict['days_in_transit']:.0f} days", "Normalized Float": f"{s_vec[2]:.3f}"},
        {"Index": 3, "Feature": "Deadline SLA / 15", "Domain Value": f"{current_state_dict['deadline_sla_days']:.0f} days", "Normalized Float": f"{s_vec[3]:.3f}"},
        {"Index": 4, "Feature": "SLA Slack / 10", "Domain Value": f"{sla_slack_days:+.1f} days", "Normalized Float": f"{s_vec[4]:.3f}"},
        {"Index": 5, "Feature": "Distance Remaining / 2500", "Domain Value": f"{dist_remaining_val:.0f} km", "Normalized Float": f"{s_vec[5]:.3f}"},
        {"Index": 6, "Feature": "Initial Distance / 2500", "Domain Value": f"{initial_distance:.0f} km", "Normalized Float": f"{s_vec[6]:.3f}"},
        {"Index": 7, "Feature": "Transport Avg Velocity / 100", "Domain Value": f"{transport_v_val:.0f} km/h", "Normalized Float": f"{s_vec[7]:.3f}"},
        {"Index": 8, "Feature": "Quantity Boxes / 1200", "Domain Value": f"{qty_boxes_val}", "Normalized Float": f"{s_vec[8]:.3f}"},
        {"Index": 9, "Feature": "Freight Value / 5000", "Domain Value": f"{freight_value_val:,.2f} €", "Normalized Float": f"{s_vec[9]:.3f}"},
        {"Index": 10, "Feature": "Temperature / 40", "Domain Value": f"{temp_val:.1f} °C", "Normalized Float": f"{s_vec[10]:.3f}"},
        {"Index": 11, "Feature": "Humidity / 100", "Domain Value": f"{humidity_val:.0f} %", "Normalized Float": f"{s_vec[11]:.3f}"},
        {"Index": 12, "Feature": "Actual Quality / 100", "Domain Value": f"{quality_val:.1f} %", "Normalized Float": f"{s_vec[12]:.3f}"},
        {"Index": 13, "Feature": "Disruption Active", "Domain Value": f"{disruption_active}", "Normalized Float": f"{s_vec[13]:.1f}"},
        {"Index": 14, "Feature": "Lookahead Quality / 100", "Domain Value": f"{lookahead_quality:.1f} %", "Normalized Float": f"{s_vec[14]:.3f}"},
    ]
    st.dataframe(pd.DataFrame(feature_table), use_container_width=True, hide_index=True)
