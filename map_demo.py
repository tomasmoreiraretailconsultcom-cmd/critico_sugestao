"""
Supply Chain Advisor AI Agent: Static 4-Scenario Fleet Map Demo.
Hover-first full-viewport map dashboard demonstrating WAIT, DEVIATE, DESTROY, and HITL
with SAC+CQL actor probabilities and custom Truck / Store / Industry Site markers.
"""

import base64
import html
import json
import math
import os
import time
import unicodedata
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pydeck as pdk
import streamlit as st
import torch

from domain import (
    ACTION_NAMES,
    BEST_ACTOR_FILENAME,
    BEST_CRITIC_FILENAME,
    CHECKPOINT_DIR,
    DEFAULT_CLIENT_RULES,
    NOMINAL_HUMIDITY_SETPOINT,
    NOMINAL_TEMP_SETPOINT,
    REPLAY_BUFFER_FILENAME,
    ClientBusinessRules,
    classify_episode_outcome,
    compute_decay_rate,
    compute_decision_cost_breakdown,
    compute_episode_economics,
    compute_reward,
    compute_secondary_freight_value,
)
from train_online.environment import DeliveryEnvironment
from train_online.train_online_class import OnlineRLAgent

# ==============================================================================
# PAGE CONFIG & MINIMAL STYLING
# ==============================================================================
st.set_page_config(
    page_title="Supply Chain Advisor AI Agent — Fleet Map",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [data-testid="stAppViewContainer"], .main, .stApp {
    background-color: #ffffff !important;
    color: #0f172a !important;
    font-family: 'Inter', sans-serif;
}
.block-container { padding-top: 2.2rem !important; padding-bottom: 0.5rem !important; max-width: 100% !important; }
h1, h2, h3, h4 { font-family: 'Outfit', sans-serif; color: #0f172a !important; margin-bottom: 0.2rem !important; }
.stRadio label, .stWidgetLabel p, .stTabs [data-baseweb="tab"] { color: #1e293b; }

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.80rem;
    font-weight: 600;
}
.pill-ok   { background:#f0fdf4; border:1px solid #86efac; color:#166534; }
.pill-hitl { background:#eef2ff; border:1px solid #a5b4fc; color:#3730a3; }
.pill-warn { background:#fffbeb; border:1px solid #fcd34d; color:#92400e; }
.pill-crit { background:#fef2f2; border:1px solid #fca5a5; color:#991b1b; }
.pill-done { background:#eff6ff; border:1px solid #93c5fd; color:#1e40af; }

button[kind="primary"] {
    background-color: #ea580c !important;
    border-color: #ea580c !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
}
button[kind="primary"]:hover { background-color: #c2410c !important; border-color: #c2410c !important; }
.cost-grid-3 {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 8px 0 4px 0;
}
.cost-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #cbd5e1;
    border-radius: 10px;
    padding: 10px 13px;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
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
    font-size: 1.05rem;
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
.cost-metric-label {
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748b !important;
}
.cost-metric-val {
    font-size: 0.85rem;
    font-weight: 700;
    margin-top: 2px;
}
.val-direct { color: #334155 !important; }
.val-penalty { color: #dc2626 !important; }
.val-rev { color: #15803d !important; }
.val-muted { color: #94a3b8 !important; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# STATIC 4-EPISODE DEMO SCENARIOS (WAIT, DEVIATE, DESTROY, HITL)
# ==============================================================================
FLEET_ROUTES: List[Dict[str, Any]] = [
    {
        "id": "TRK-01",
        "demo_tag": "WAIT",
        "episode_label": "EP 1 · Lisbon → Paris",
        "label": "Lisbon → Paris",
        "origin": "Lisbon",
        "destination": "Paris",
        "secondary": "Bordeaux",
        "secondary_coord": [-0.5792, 44.8378],
        "distance_km": 1740.0,
        "sla_days": 6,
        "velocity_kmh": 50.0,
        "qty_boxes": 600,
        "waypoints": [
            [-9.1393, 38.7223],
            [-5.6635, 40.9701],
            [-3.6969, 42.3439],
            [-1.9812, 43.3183],
            [-0.5792, 44.8378],
            [0.6848, 47.3941],
            [2.3522, 48.8566],
        ],
        "script": [
            {"day": 0, "distance_remaining_km": 1740.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 97.5, "event_status": None, "event_detail": None},
            {"day": 1, "distance_remaining_km": 1340.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 96.0, "event_status": None, "event_detail": None},
            {"day": 2, "distance_remaining_km": 940.0, "temperature": 1.9, "humidity": 88.2, "actual_quality": 94.5, "event_status": None, "event_detail": None},
            {"day": 3, "distance_remaining_km": 540.0, "temperature": 1.8, "humidity": 88.6, "actual_quality": 93.0, "event_status": None, "event_detail": None},
            {"day": 4, "distance_remaining_km": 140.0, "temperature": 1.7, "humidity": 88.4, "actual_quality": 91.5, "event_status": None, "event_detail": None},
            {"day": 5, "distance_remaining_km": 0.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 90.0, "event_status": None, "event_detail": None},
        ],
    },
    {
        "id": "TRK-02",
        "demo_tag": "DEVIATE",
        "episode_label": "EP 2 · Almería → Rotterdam",
        "label": "Almería → Rotterdam",
        "origin": "Almería",
        "destination": "Rotterdam",
        "secondary": "Lyon",
        "secondary_coord": [4.8357, 45.7640],
        "distance_km": 2120.0,
        "sla_days": 7,
        "velocity_kmh": 55.0,
        "qty_boxes": 800,
        "waypoints": [
            [-2.4637, 36.8340],
            [-0.3763, 39.4699],
            [2.1734, 41.3851],
            [3.8767, 43.6108],
            [4.8357, 45.7640],
            [5.0415, 47.3220],
            [6.1296, 49.6116],
            [4.4777, 51.9244],
        ],
        "script": [
            {"day": 0, "distance_remaining_km": 2120.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 97.5, "event_status": None, "event_detail": None},
            {"day": 1, "distance_remaining_km": 1680.0, "temperature": 1.9, "humidity": 88.0, "actual_quality": 96.0, "event_status": None, "event_detail": None},
            {"day": 2, "distance_remaining_km": 1240.0, "temperature": 16.0, "humidity": 72.0, "actual_quality": 74.0, "event_status": "⚠️ Cooling Fault", "event_detail": "Thermal surge 16.0°C, 72% RH — AI recommends DEVIATE to Lyon"},
            {"day": 3, "distance_remaining_km": 800.0, "temperature": 16.5, "humidity": 70.0, "actual_quality": 58.0, "event_status": "⚠️ Cooling Fault", "event_detail": "Continued thermal loss 16.5°C, Q 58% — DEVIATE to Lyon"},
        ],
    },
    {
        "id": "TRK-03",
        "demo_tag": "DESTROY",
        "episode_label": "EP 3 · Porto → Milan",
        "label": "Porto → Milan",
        "origin": "Porto",
        "destination": "Milan",
        "secondary": "Toulouse",
        "secondary_coord": [1.4442, 43.6047],
        "distance_km": 1820.0,
        "sla_days": 6,
        "velocity_kmh": 50.0,
        "qty_boxes": 550,
        "waypoints": [
            [-8.6291, 41.1579],
            [-4.7245, 41.6523],
            [-0.8891, 41.6488],
            [1.4442, 43.6047],
            [3.8767, 43.6108],
            [7.2620, 43.7102],
            [9.1900, 45.4642],
        ],
        "script": [
            {"day": 0, "distance_remaining_km": 1820.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 97.5, "event_status": None, "event_detail": None},
            {"day": 1, "distance_remaining_km": 1420.0, "temperature": 1.9, "humidity": 88.0, "actual_quality": 96.0, "event_status": None, "event_detail": None},
            {"day": 2, "distance_remaining_km": 1020.0, "temperature": 33.5, "humidity": 28.0, "actual_quality": 34.0, "event_status": "🚨 Reefer Failure", "event_detail": "Catastrophic breakdown 33.5°C, Q 34% — AI recommends DESTROY"},
            {"day": 3, "distance_remaining_km": 620.0, "temperature": 34.5, "humidity": 25.0, "actual_quality": 10.0, "event_status": "🚨 Reefer Failure", "event_detail": "Cargo collapsed 34.5°C, Q 10% — DESTROY"},
        ],
    },
    {
        "id": "TRK-04",
        "demo_tag": "HITL",
        "episode_label": "EP 4 · Braga → Warsaw",
        "label": "Braga → Warsaw",
        "origin": "Braga",
        "destination": "Warsaw",
        "secondary": "Frankfurt",
        "secondary_coord": [8.6821, 50.1109],
        "distance_km": 2400.0,
        "sla_days": 6,
        "velocity_kmh": 50.0,
        "qty_boxes": 700,
        "waypoints": [
            [-8.4265, 41.5454],
            [-3.6969, 42.3439],
            [-0.5792, 44.8378],
            [2.3522, 48.8566],
            [8.6821, 50.1109],
            [13.4050, 52.5200],
            [21.0122, 52.2297],
        ],
        "script": [
            {"day": 0, "distance_remaining_km": 2400.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 97.5, "event_status": None, "event_detail": None},
            {"day": 1, "distance_remaining_km": 2000.0, "temperature": 1.8, "humidity": 88.5, "actual_quality": 96.0, "event_status": None, "event_detail": None},
            {"day": 2, "distance_remaining_km": 1950.0, "temperature": 5.4, "humidity": 82.0, "actual_quality": 91.0, "event_status": "🧑‍✈️ HITL Escalation", "event_detail": "Border delay & drift 5.4°C (WAIT ~71% vs DEVIATE ~29%) — Supervisor decision required"},
            {"day": 3, "distance_remaining_km": 1750.0, "temperature": 4.8, "humidity": 82.0, "actual_quality": 88.0, "event_status": "🧑‍✈️ HITL Escalation", "event_detail": "Thermal drift persists 4.8°C (WAIT ~61% vs DEVIATE ~39%) — Supervisor decision required"},
        ],
    },
]

ROUTE_BY_ID = {r["id"]: r for r in FLEET_ROUTES}
MAP_STYLE_LIGHT = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"


# ==============================================================================
# CUSTOM SVG MAP MARKER ICONS (TRUCK, STORE, INDUSTRY SITE, ORIGIN DEPOT)
# ==============================================================================
def _svg_icon_data(svg_markup: str) -> Dict[str, Any]:
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return {
        "url": f"data:image/svg+xml;base64,{encoded}",
        "width": 128,
        "height": 128,
        "anchorX": 64,
        "anchorY": 64,
    }


def _make_truck_icon(bg_hex: str) -> Dict[str, Any]:
    return _svg_icon_data(f"""<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <circle cx="64" cy="64" r="58" fill="{bg_hex}" stroke="#ffffff" stroke-width="7"/>
  <rect x="26" y="42" width="48" height="34" rx="5" fill="#ffffff"/>
  <path d="M74 50 H92 L102 62 V76 H74 Z" fill="#ffffff"/>
  <path d="M79 54 H90 L97 62 H79 Z" fill="{bg_hex}"/>
  <rect x="33" y="51" width="14" height="14" rx="2" fill="{bg_hex}" opacity="0.22"/>
  <path d="M40 53 V63 M35 58 H45" stroke="{bg_hex}" stroke-width="2.5" stroke-linecap="round"/>
  <circle cx="44" cy="81" r="9" fill="#0f172a" stroke="#ffffff" stroke-width="3.5"/>
  <circle cx="86" cy="81" r="9" fill="#0f172a" stroke="#ffffff" stroke-width="3.5"/>
</svg>""")


def _make_store_icon(bg_hex: str = "#059669") -> Dict[str, Any]:
    return _svg_icon_data(f"""<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <circle cx="64" cy="64" r="56" fill="{bg_hex}" stroke="#ffffff" stroke-width="7"/>
  <path d="M30 46 L36 33 H92 L98 46 Z" fill="#ffffff"/>
  <path d="M30 46 C30 54 41 54 41 46 C41 54 53 54 53 46 C53 54 64 54 64 46 C64 54 75 54 75 46 C75 54 87 54 87 46 C87 54 98 54 98 46 V52 H30 Z" fill="#e2e8f0"/>
  <rect x="34" y="52" width="60" height="40" rx="4" fill="#ffffff"/>
  <rect x="43" y="64" width="16" height="28" rx="2" fill="{bg_hex}"/>
  <rect x="66" y="61" width="20" height="16" rx="2" fill="{bg_hex}" opacity="0.85"/>
  <line x1="28" y1="93" x2="100" y2="93" stroke="#ffffff" stroke-width="4" stroke-linecap="round"/>
</svg>""")


def _make_industry_icon(bg_hex: str = "#2563eb") -> Dict[str, Any]:
    return _svg_icon_data(f"""<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <circle cx="64" cy="64" r="56" fill="{bg_hex}" stroke="#ffffff" stroke-width="7"/>
  <rect x="82" y="30" width="13" height="30" rx="2" fill="#ffffff"/>
  <circle cx="88" cy="23" r="4" fill="#ffffff" opacity="0.85"/>
  <path d="M30 92 V56 L50 67 V56 L70 67 V56 L98 67 V92 Z" fill="#ffffff"/>
  <rect x="39" y="74" width="10" height="10" rx="1.5" fill="{bg_hex}"/>
  <rect x="57" y="74" width="10" height="10" rx="1.5" fill="{bg_hex}"/>
  <rect x="75" y="74" width="10" height="10" rx="1.5" fill="{bg_hex}"/>
  <line x1="27" y1="93" x2="101" y2="93" stroke="#ffffff" stroke-width="4" stroke-linecap="round"/>
</svg>""")


def _make_origin_icon(bg_hex: str = "#1e293b") -> Dict[str, Any]:
    return _svg_icon_data(f"""<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">
  <circle cx="64" cy="64" r="54" fill="{bg_hex}" stroke="#ffffff" stroke-width="7"/>
  <path d="M30 56 L64 34 L98 56 V92 H30 Z" fill="#ffffff"/>
  <rect x="44" y="64" width="40" height="28" rx="3" fill="{bg_hex}" opacity="0.22"/>
  <line x1="44" y1="73" x2="84" y2="73" stroke="{bg_hex}" stroke-width="3"/>
  <line x1="44" y1="82" x2="84" y2="82" stroke="{bg_hex}" stroke-width="3"/>
</svg>""")


# ==============================================================================
# GEOMETRY, OSRM REAL ROAD ROUTING & MODEL
# ==============================================================================
OSRM_BASE_URL = "https://router.project-osrm.org/route/v1/driving"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_osrm_route(
    start: Tuple[float, float],
    end: Tuple[float, float],
    fallback: Tuple[Tuple[float, float], ...],
) -> List[List[float]]:
    """Fetches real driving road geometry from OSRM (OpenStreetMap). Falls back gracefully if offline."""
    url = f"{OSRM_BASE_URL}/{start[0]:.5f},{start[1]:.5f};{end[0]:.5f},{end[1]:.5f}?overview=simplified&geometries=geojson"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SupplyChainAdvisorAIAgentDemo/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        routes = payload.get("routes")
        if routes and routes[0].get("geometry", {}).get("coordinates"):
            return [[float(c[0]), float(c[1])] for c in routes[0]["geometry"]["coordinates"]]
    except Exception:
        pass
    return [[float(p[0]), float(p[1])] for p in fallback]


def get_corridor_geometry(route: Dict[str, Any]) -> List[List[float]]:
    """Returns real OSRM driving geometry for a corridor (Origin -> Destination)."""
    wps = route["waypoints"]
    return fetch_osrm_route(
        (wps[0][0], wps[0][1]),
        (wps[-1][0], wps[-1][1]),
        tuple((p[0], p[1]) for p in wps),
    )


def compute_view_state(points: List[List[float]]) -> pdk.ViewState:
    """Computes a bounding-box centered ViewState so the entire route fits cleanly inside the map."""
    lons = [p[0] for p in points]
    lats = [p[1] for p in points]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)

    mid_lon = (min_lon + max_lon) / 2.0
    mid_lat = (min_lat + max_lat) / 2.0

    lon_span = max(0.5, (max_lon - min_lon) * 1.35)
    lat_span = max(0.5, (max_lat - min_lat) * 1.35 / max(0.3, math.cos(math.radians(mid_lat))))
    max_span = max(lon_span, lat_span)
    zoom = max(3.5, min(7.5, math.log2(360.0 / max_span) + 0.35))
    return pdk.ViewState(latitude=mid_lat, longitude=mid_lon, zoom=round(zoom, 2), pitch=0)


def _haversine_km(p1: List[float], p2: List[float]) -> float:
    lon1, lat1 = math.radians(p1[0]), math.radians(p1[1])
    lon2, lat2 = math.radians(p2[0]), math.radians(p2[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(a)))


def interpolate_route(
    waypoints: List[List[float]], progress: float
) -> Tuple[List[float], List[List[float]]]:
    p = max(0.0, min(1.0, float(progress)))
    seg_lengths = [_haversine_km(waypoints[i], waypoints[i + 1]) for i in range(len(waypoints) - 1)]
    total = sum(seg_lengths)
    if total <= 0.0:
        return waypoints[0], [waypoints[0]]

    target = p * total
    acc = 0.0
    for i, seg in enumerate(seg_lengths):
        if acc + seg >= target or i == len(seg_lengths) - 1:
            t = 0.0 if seg <= 0.0 else max(0.0, min(1.0, (target - acc) / seg))
            pos = [
                waypoints[i][0] + t * (waypoints[i + 1][0] - waypoints[i][0]),
                waypoints[i][1] + t * (waypoints[i + 1][1] - waypoints[i][1]),
            ]
            return pos, waypoints[: i + 1] + [pos]
        acc += seg
    return waypoints[-1], waypoints


@st.cache_resource(show_spinner="Loading Supply Chain Advisor AI Agent...")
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


# ==============================================================================
# ALERT EVALUATION
# ==============================================================================
def evaluate_truck_alert(
    state: Dict[str, Any],
    rules: ClientBusinessRules,
    pred: Dict[str, Any],
) -> Tuple[str, List[str]]:
    tags: List[str] = []
    sev = "ok"
    rank = {"ok": 0, "hitl": 1, "warning": 2, "critical": 3}

    def bump(level: str) -> None:
        nonlocal sev
        if rank[level] > rank[sev]:
            sev = level

    temp = float(state["temperature"])
    hum = float(state["humidity"])
    est_q = float(state["estimated_arrival_quality"])
    sla_slack = float(state["timeoff_sla_days"])

    if temp > 18.0:
        bump("critical")
        tags.append(f"Reefer Failure ({temp:.1f}°C)")
    elif temp > 3.5 or temp < 0.0:
        bump("warning")
        tags.append(f"Thermal Drift ({temp:.1f}°C)")

    if hum < 85.0 or hum > 92.0:
        bump("warning")
        tags.append(f"Humidity {hum:.0f}%")

    if est_q < float(rules.primary_min_quality):
        bump("critical")
        tags.append(f"Est. Quality {est_q:.0f}% < {rules.primary_min_quality:.0f}%")

    if sla_slack < 0.0:
        bump("warning")
        tags.append(f"SLA {sla_slack:+.1f}d")

    if not pred["is_autonomous"]:
        bump("hitl")
        tags.append(f"HITL Required ({pred['confidence'] * 100:.0f}% < {pred['certainty_threshold'] * 100:.0f}%)")
    elif pred["best_action_idx"] != 0:
        bump("warning")
        tags.append(f"AI → {pred['best_action_name']}")

    return sev, tags


# ==============================================================================
# STATIC FLEET STATE MANAGEMENT (FIXED DEFAULT CLIENT PROFILE)
# ==============================================================================
def _init_route_entry(route: Dict[str, Any], rules: ClientBusinessRules) -> Dict[str, Any]:
    """Creates a clean, deterministic initial state entry for a static route scenario."""
    day0 = route["script"][0]
    env = DeliveryEnvironment(client_rules=rules, seed=42)
    order = {
        "order_id": route["id"],
        "initial_distance_km": route["distance_km"],
        "distance_remaining_km": day0["distance_remaining_km"],
        "deadline_sla_days": route["sla_days"],
        "transport_avg_velocity": route["velocity_kmh"],
        "qty_boxes": route["qty_boxes"],
        "temperature": day0["temperature"],
        "humidity": day0["humidity"],
        "actual_quality": day0["actual_quality"],
        "month": 6,
        "day": 15,
        "days_in_transit": 0,
        "is_deviated": 0,
    }
    _, state = env.reset(order_dict=order, client_rules=rules)
    return {
        "env": env,
        "state": dict(state),
        "done": False,
        "outcome": None,
        "last_action": None,
        "diverting": False,
        "diversion_step": 0,
        "diversion_total_steps": 3,
        "diversion_geom": None,
        "diversion_initial_dist_km": 0.0,
        "diversion_from": None,
        "diversion_driven_path": None,
        "cum_eur": 0.0,
        "journey_log": [{
            "Day": 0,
            "Truck": route["id"],
            "Source": "Dispatch",
            "Action": "START",
            "Distance Left": f"{day0['distance_remaining_km']:,.0f} km",
            "Temp": f"{day0['temperature']:.1f} °C",
            "Quality": f"{day0['actual_quality']:.1f}%",
            "Step Impact": "+0.00 €",
            "Cum. Profit": "+0.00 €",
            "Event": f"Departed {route['origin']} → {route['destination']}",
        }],
    }


def reset_fleet() -> None:
    st.session_state["fleet"] = {
        route["id"]: _init_route_entry(route, DEFAULT_CLIENT_RULES) for route in FLEET_ROUTES
    }
    st.session_state["fleet_playing"] = False
    st.session_state["selected_truck"] = FLEET_ROUTES[0]["id"]
    st.session_state["fleet_events"] = []


def _log_event(day: int, truck_id: str, status: str, action: str, detail: str) -> None:
    st.session_state["fleet_events"].insert(
        0,
        {"Day": day, "Truck": truck_id, "Status": status, "Action": action, "Detail": detail},
    )
    st.session_state["fleet_events"] = st.session_state["fleet_events"][:25]


def advance_diversion_step(truck_id: str) -> None:
    """Advances the truck visually along the diversion road route toward the industry site."""
    t = st.session_state["fleet"][truck_id]
    if not t.get("diverting") or t.get("done"):
        return

    route = ROUTE_BY_ID[truck_id]
    total_steps = max(1, int(t.get("diversion_total_steps", 3)))
    next_step = min(total_steps, int(t.get("diversion_step", 0)) + 1)
    t["diversion_step"] = next_step

    frac = next_step / total_steps
    init_sec_dist = float(t.get("diversion_initial_dist_km", 0.0))
    new_dist = 0.0 if next_step >= total_steps else round(max(0.0, init_sec_dist * (1.0 - frac)), 1)
    t["state"] = t["env"].sync_state({"distance_remaining_km": new_dist})

    if next_step >= total_steps:
        t["diverting"] = False
        t["done"] = True
        st.session_state["fleet_playing"] = False
        day_num = int(t["state"]["days_in_transit"])
        _log_event(
            day_num,
            truck_id,
            "🏭 Arrived",
            "DEVIATE",
            f"Arrived at {route['secondary']} industry site ({t['cum_eur']:+,.0f} €)",
        )
        t["journey_log"].append({
            "Day": day_num,
            "Truck": truck_id,
            "Source": "Diversion",
            "Action": "ARRIVED",
            "Distance Left": "0 km (Settled)",
            "Temp": f"{float(t['state']['temperature']):.1f} °C",
            "Quality": f"{float(t['state']['actual_quality']):.1f}%",
            "Step Impact": "+0.00 €",
            "Cum. Profit": f"{t['cum_eur']:+,.2f} €",
            "Event": f"Arrived at {route['secondary']} industry site",
        })
    else:
        t["journey_log"].append({
            "Day": int(t["state"]["days_in_transit"]),
            "Truck": truck_id,
            "Source": "Diversion",
            "Action": f"DIVERTING ({next_step}/{total_steps})",
            "Distance Left": f"{new_dist:,.0f} km",
            "Temp": f"{float(t['state']['temperature']):.1f} °C",
            "Quality": f"{float(t['state']['actual_quality']):.1f}%",
            "Step Impact": "+0.00 €",
            "Cum. Profit": f"{t['cum_eur']:+,.2f} €",
            "Event": f"En route to {route['secondary']} industry site",
        })


def step_single_truck(truck_id: str, action_idx: int, source: str = "Supervisor") -> None:
    """Executes a purely static/deterministic transition using the route's scripted timeline."""
    t = st.session_state["fleet"][truck_id]
    if t["done"]:
        return
    if t.get("diverting"):
        advance_diversion_step(truck_id)
        return

    route = ROUTE_BY_ID[truck_id]
    env: DeliveryEnvironment = t["env"]
    active_rules = env.active_rules
    state_before = dict(env.current_state)
    next_day = int(state_before["days_in_transit"]) + 1
    script_entry: Optional[Dict[str, Any]] = None

    if action_idx == 1:
        prog = 1.0 - float(state_before["distance_remaining_km"]) / max(1.0, float(state_before["initial_distance_km"]))
        road_geom = get_corridor_geometry(route)
        pos, driven_to_div = interpolate_route(road_geom, prog)
        div_geom = fetch_osrm_route(
            (pos[0], pos[1]),
            (route["secondary_coord"][0], route["secondary_coord"][1]),
            ((pos[0], pos[1]), (route["secondary_coord"][0], route["secondary_coord"][1])),
        )
        t["diversion_from"] = pos
        t["diversion_driven_path"] = driven_to_div
        t["diversion_geom"] = [pos] + div_geom

        decay = compute_decay_rate(float(state_before["temperature"]), float(state_before["humidity"]))
        next_q = round(max(0.0, float(state_before["actual_quality"]) - decay), 1)
        sec_dist = round(max(150.0, min(600.0, _haversine_km(pos, route["secondary_coord"]))), 1)
        daily_cap = max(100.0, float(state_before["transport_avg_velocity"]) * 8.0)
        days_needed = int(math.ceil(sec_dist / daily_cap))
        new_sla = min(env.max_transit_days, next_day + days_needed + 1)

        route_updates = {
            "initial_distance_km": sec_dist,
            "distance_remaining_km": sec_dist,
            "deadline_sla_days": new_sla,
            "freight_value": compute_secondary_freight_value(state_before["qty_boxes"], active_rules),
            "min_quality_threshold": float(active_rules.secondary_min_quality),
            "is_deviated": 1,
            "temperature": float(state_before["temperature"]),
            "humidity": float(state_before["humidity"]),
            "actual_quality": next_q,
        }
        mdp_done = True
    elif action_idx == 2:
        route_updates = {
            "distance_remaining_km": float(state_before["distance_remaining_km"]),
            "temperature": float(state_before["temperature"]),
            "humidity": float(state_before["humidity"]),
            "actual_quality": 0.0,
        }
        mdp_done = True
    else:
        script = route["script"]
        if next_day < len(script):
            script_entry = script[next_day]
            dist_left = float(script_entry["distance_remaining_km"])
            temp_next = float(script_entry["temperature"])
            hum_next = float(script_entry["humidity"])
            next_q = float(script_entry["actual_quality"])
        else:
            daily_dist = float(state_before["transport_avg_velocity"]) * 8.0
            dist_left = round(max(0.0, float(state_before["distance_remaining_km"]) - daily_dist), 1)
            temp_next = float(state_before["temperature"])
            hum_next = float(state_before["humidity"])
            decay = compute_decay_rate(temp_next, hum_next)
            next_q = round(max(0.0, float(state_before["actual_quality"]) - decay), 1)

        route_updates = {
            "distance_remaining_km": dist_left,
            "temperature": temp_next,
            "humidity": hum_next,
            "actual_quality": next_q,
        }
        mdp_done = (dist_left <= 0.0) or (next_day >= env.max_transit_days)

    env.current_state = {
        **state_before,
        **route_updates,
        "action_idx": int(action_idx),
        "step_day": int(state_before.get("step_day", 1)) + 1,
        "days_in_transit": next_day,
        "day": (int(state_before["day"]) % 30) + 1,
    }
    env._update_derived_features()
    env.is_done = bool(mdp_done)

    raw_reward, scaled_reward = compute_reward(
        state_before, int(action_idx), env.current_state, done=mdp_done, rules=active_rules
    )
    act_name = ACTION_NAMES[int(action_idx)]
    env.history.append({
        "step": next_day,
        "action_idx": int(action_idx),
        "action_name": act_name,
        "raw_reward": raw_reward,
        "scaled_reward": scaled_reward,
        "state": dict(env.current_state),
    })

    state_after = dict(env.current_state)
    t["state"] = state_after
    t["last_action"] = int(action_idx)
    t["cum_eur"] += float(raw_reward)

    if action_idx == 1:
        t["outcome"] = classify_episode_outcome(state_after, env.history)
        t["diverting"] = True
        t["diversion_step"] = 0
        t["diversion_total_steps"] = 3
        t["diversion_initial_dist_km"] = float(state_after["distance_remaining_km"])
        t["done"] = False
        st.session_state["fleet_playing"] = True
        step_event = f"Rerouting to {route['secondary']} industry site"
        _log_event(next_day, truck_id, "🏭 Diverting", act_name, f"{step_event} ({raw_reward:+,.0f} €)")
    elif action_idx == 2:
        t["done"] = True
        t["outcome"] = classify_episode_outcome(state_after, env.history)
        step_event = "Cargo scrapped at waste facility"
        _log_event(next_day, truck_id, "🛑 Scrapped", act_name, f"Cargo discarded ({raw_reward:+,.0f} €)")
    elif mdp_done:
        t["done"] = True
        t["outcome"] = classify_episode_outcome(state_after, env.history)
        icon = "🏪 Delivered" if t["outcome"] == "DELIVERED" else "🚨 Spoiled"
        step_event = f"Arrived {route['destination']} store ({t['outcome']})"
        _log_event(next_day, truck_id, icon, act_name, f"Arrived {route['destination']} store ({raw_reward:+,.0f} €)")
    elif script_entry and script_entry.get("event_status"):
        step_event = str(script_entry["event_detail"])
        _log_event(next_day, truck_id, str(script_entry["event_status"]), act_name, step_event)
    else:
        step_event = "Normal Transit"

    t["journey_log"].append({
        "Day": next_day,
        "Truck": truck_id,
        "Source": source,
        "Action": act_name,
        "Distance Left": f"{float(state_after['distance_remaining_km']):,.0f} km",
        "Temp": f"{float(state_after['temperature']):.1f} °C",
        "Quality": f"{float(state_after['actual_quality']):.1f}%",
        "Step Impact": f"{raw_reward:+,.2f} €",
        "Cum. Profit": f"{t['cum_eur']:+,.2f} €",
        "Event": step_event,
    })


def reset_selected_route() -> None:
    tid = st.session_state.get("selected_truck", FLEET_ROUTES[0]["id"])
    route = ROUTE_BY_ID[tid]
    st.session_state["fleet"][tid] = _init_route_entry(route, DEFAULT_CLIENT_RULES)
    st.session_state["fleet_playing"] = False
    st.session_state["fleet_events"] = [e for e in st.session_state["fleet_events"] if e["Truck"] != tid]


def _on_route_change() -> None:
    st.session_state["fleet_playing"] = False


# Initialize session state
if "fleet" not in st.session_state:
    reset_fleet()


# ==============================================================================
# HOVER TOOLTIP TEMPLATE & RECORD BUILDERS (ALL TEXT ESCAPED SAFELY BY DECK.GL)
# ==============================================================================
TOOLTIP_HTML = (
    "<div style='min-width:215px;max-width:275px;font-family:Inter,sans-serif;line-height:1.3;color:#0f172a;background:#ffffff;'>"
    "<div style='height:3px;background:{accent};'></div>"
    "<div style='padding:10px 12px;'>"
    "<div style='display:flex;justify-content:space-between;align-items:center;gap:8px;'>"
    "<div style='font-weight:700;font-size:13px;color:#0f172a;'>{title}</div>"
    "<div style='font-size:9.5px;font-weight:700;letter-spacing:0.03em;padding:2px 7px;border-radius:999px;background:{badge_bg};color:{badge_fg};white-space:nowrap;'>{badge}</div>"
    "</div>"
    "<div style='display:{sub_display};font-size:11px;color:#64748b;margin-top:2px;'>{subtitle}</div>"
    "<div style='display:{grid3_display};grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px;padding-top:7px;border-top:1px solid #f1f5f9;'>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{m1_k}</div><div style='font-size:12px;font-weight:700;color:#0f172a;'>{m1_v}</div></div>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{m2_k}</div><div style='font-size:12px;font-weight:700;color:#0f172a;'>{m2_v}</div></div>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{m3_k}</div><div style='font-size:12px;font-weight:700;color:#0f172a;'>{m3_v}</div></div>"
    "</div>"
    "<div style='display:{grid4_display};grid-template-columns:1fr 1fr;gap:6px 12px;margin-top:8px;padding-top:7px;border-top:1px solid #f1f5f9;'>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{k1}</div><div style='font-size:11.5px;font-weight:700;color:#0f172a;'>{v1}</div></div>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{k2}</div><div style='font-size:11.5px;font-weight:700;color:#0f172a;'>{v2}</div></div>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{k3}</div><div style='font-size:11.5px;font-weight:700;color:#0f172a;'>{v3}</div></div>"
    "<div><div style='font-size:9.5px;color:#64748b;'>{k4}</div><div style='font-size:11.5px;font-weight:700;color:#0f172a;'>{v4}</div></div>"
    "</div>"
    "<div style='display:{ai_display};margin-top:8px;padding-top:7px;border-top:1px solid #f1f5f9;'>"
    "<div style='font-size:9.5px;font-weight:700;letter-spacing:0.04em;color:#64748b;margin-bottom:5px;'>AI Policy</div>"
    "<div style='display:grid;grid-template-columns:52px 1fr auto;align-items:center;gap:7px;font-size:10.5px;margin-bottom:4px;'>"
    "<div style='font-weight:600;color:#334155;'>WAIT</div>"
    "<div style='height:5px;background:#f1f5f9;border-radius:999px;overflow:hidden;'><div style='height:100%;width:{wait_w}%;background:#10b981;border-radius:999px;'></div></div>"
    "<div style='font-weight:600;color:#0f172a;text-align:right;white-space:nowrap;'>{wait_pct} · {wait_eur}</div>"
    "</div>"
    "<div style='display:grid;grid-template-columns:52px 1fr auto;align-items:center;gap:7px;font-size:10.5px;margin-bottom:4px;'>"
    "<div style='font-weight:600;color:#334155;'>DEVIATE</div>"
    "<div style='height:5px;background:#f1f5f9;border-radius:999px;overflow:hidden;'><div style='height:100%;width:{dev_w}%;background:#3b82f6;border-radius:999px;'></div></div>"
    "<div style='font-weight:600;color:#0f172a;text-align:right;white-space:nowrap;'>{dev_pct} · {dev_eur}</div>"
    "</div>"
    "<div style='display:grid;grid-template-columns:52px 1fr auto;align-items:center;gap:7px;font-size:10.5px;'>"
    "<div style='font-weight:600;color:#334155;'>DESTROY</div>"
    "<div style='height:5px;background:#f1f5f9;border-radius:999px;overflow:hidden;'><div style='height:100%;width:{des_w}%;background:#ef4444;border-radius:999px;'></div></div>"
    "<div style='font-weight:600;color:#0f172a;text-align:right;white-space:nowrap;'>{des_pct} · {des_eur}</div>"
    "</div>"
    "</div>"
    "</div>"
    "</div>"
)


def _ascii_label(text: str) -> str:
    """Strips diacritics so deck.gl TextLayer's default ASCII atlas renders every character."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _fmt_pct(pct: float) -> str:
    if pct <= 0.05 or pct >= 99.95:
        return f"{pct:.0f}%"
    return f"{pct:.1f}%"


def _facility_tooltip(
    title: str,
    badge: str,
    accent: str,
    badge_bg: str,
    badge_fg: str,
    stats: List[Tuple[str, str]],
) -> Dict[str, Any]:
    return {
        "accent": accent,
        "title": title,
        "badge": badge,
        "badge_bg": badge_bg,
        "badge_fg": badge_fg,
        "sub_display": "none",
        "subtitle": "",
        "grid3_display": "grid",
        "m1_k": stats[0][0],
        "m1_v": stats[0][1],
        "m2_k": stats[1][0],
        "m2_v": stats[1][1],
        "m3_k": stats[2][0],
        "m3_v": stats[2][1],
        "grid4_display": "none",
        "k1": "",
        "v1": "",
        "k2": "",
        "v2": "",
        "k3": "",
        "v3": "",
        "k4": "",
        "v4": "",
        "ai_display": "none",
        "wait_pct": "0%",
        "wait_eur": "0 €",
        "wait_w": 0,
        "dev_pct": "0%",
        "dev_eur": "0 €",
        "dev_w": 0,
        "des_pct": "0%",
        "des_eur": "0 €",
        "des_w": 0,
    }


def _route_tooltip_fields(
    route: Dict[str, Any],
    t_entry: Dict[str, Any],
    pred: Dict[str, Any],
    sev: str,
    q_mean_eur: List[float],
    rules: ClientBusinessRules,
) -> Dict[str, Any]:
    s = t_entry["state"]
    done = bool(t_entry["done"])
    diverting = bool(t_entry.get("diverting", False))
    temp_v = float(s["temperature"])
    qual_v = float(s["actual_quality"])
    est_q = float(s["estimated_arrival_quality"])
    decay_v = compute_decay_rate(temp_v, float(s["humidity"]))
    dist_v = float(s["distance_remaining_km"])
    sla_v = float(s["timeoff_sla_days"])

    if done:
        accent = "#2563eb"
        badge = str(t_entry["outcome"] or "DONE")
        badge_bg, badge_fg = "#dbeafe", "#1e40af"
    elif diverting:
        accent = "#2563eb"
        badge = f"DIVERTING {t_entry['diversion_step']}/{t_entry['diversion_total_steps']}"
        badge_bg, badge_fg = "#dbeafe", "#1e40af"
    elif sev == "critical":
        accent = "#dc2626"
        badge = str(pred["best_action_name"])
        badge_bg, badge_fg = "#fee2e2", "#991b1b"
    elif sev == "hitl":
        accent = "#4f46e5"
        badge = "HITL"
        badge_bg, badge_fg = "#e0e7ff", "#3730a3"
    elif sev == "warning":
        accent = "#d97706"
        badge = str(pred["best_action_name"])
        badge_bg, badge_fg = "#fef3c7", "#92400e"
    else:
        accent = "#059669"
        badge = "WAIT"
        badge_bg, badge_fg = "#d1fae5", "#065f46"

    probs = pred["probabilities"]
    w_p = probs["WAIT"] * 100.0
    d_p = probs["DEVIATE"] * 100.0
    x_p = probs["DESTROY"] * 100.0

    if done and t_entry["last_action"] == 1:
        dist_txt = f"At {route['secondary']}"
    elif diverting:
        dist_txt = f"{dist_v:,.0f} km left"
    else:
        dist_txt = f"{dist_v:,.0f} km"

    return {
        "accent": accent,
        "title": route["label"],
        "badge": badge,
        "badge_bg": badge_bg,
        "badge_fg": badge_fg,
        "sub_display": "block",
        "subtitle": f"{int(s['qty_boxes'])} boxes",
        "grid3_display": "none",
        "m1_k": "",
        "m1_v": "",
        "m2_k": "",
        "m2_v": "",
        "m3_k": "",
        "m3_v": "",
        "grid4_display": "grid",
        "k1": "Temp",
        "v1": f"{temp_v:.1f}°C (-{decay_v:.1f}%/d)",
        "k2": "Quality",
        "v2": f"{qual_v:.0f}% (Arr {est_q:.0f}%)",
        "k3": "Left",
        "v3": dist_txt,
        "k4": "SLA",
        "v4": f"{sla_v:+.1f} d",
        "ai_display": "block",
        "wait_pct": _fmt_pct(w_p),
        "wait_eur": f"{q_mean_eur[0]:+,.0f} €",
        "wait_w": round(w_p, 1),
        "dev_pct": _fmt_pct(d_p),
        "dev_eur": f"{q_mean_eur[1]:+,.0f} €",
        "dev_w": round(d_p, 1),
        "des_pct": _fmt_pct(x_p),
        "des_eur": f"{q_mean_eur[2]:+,.0f} €",
        "des_w": round(x_p, 1),
    }


# ==============================================================================
# SIDEBAR (COMPACT PLAYBACK SETTINGS ONLY)
# ==============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    tick_sec = st.slider("Speed (sec / day)", 0.5, 2.5, 1.1, 0.1)
    autonomy_pct = st.slider("Autonomy Threshold (τ)", 55, 95, 75, 5)


# ==============================================================================
# ROUTE MONITOR (SINGLE FIXED CLIENT PROFILE)
# ==============================================================================
active_rules = DEFAULT_CLIENT_RULES
fleet = st.session_state["fleet"]

selected_id = st.radio(
    "Select Episode",
    options=[r["id"] for r in FLEET_ROUTES],
    format_func=lambda tid: ROUTE_BY_ID[tid]["episode_label"],
    horizontal=True,
    label_visibility="collapsed",
    key="selected_truck",
    on_change=_on_route_change,
)

sel_t = fleet[selected_id]
sel_route = ROUTE_BY_ID[selected_id]
sel_t["state"] = sel_t["env"].set_client_rules(active_rules)
sel_s = sel_t["state"]
sel_done = bool(sel_t["done"])
is_diverting = bool(sel_t.get("diverting", False))

sel_pred = agent.predict(sel_s, certainty_threshold=autonomy_pct / 100.0, disqualification_prob=0.10)
if sel_done:
    sel_sev, sel_tags = "done", []
elif is_diverting:
    sel_sev = "diverting"
    sel_tags = [f"Diverting to {sel_route['secondary']} ({sel_t['diversion_step']}/{sel_t['diversion_total_steps']})"]
else:
    sel_sev, sel_tags = evaluate_truck_alert(sel_s, active_rules, sel_pred)

is_hitl = (not sel_done) and (not is_diverting) and (not sel_pred["is_autonomous"])
has_alert = (not sel_done) and (not is_diverting) and (sel_sev != "ok" or is_hitl)

if has_alert and st.session_state.get("fleet_playing", False):
    st.session_state["fleet_playing"] = False

episode_scale = float(sel_s.get("episode_scale", 100.0))
with torch.no_grad():
    s_tensor = torch.tensor(sel_pred["state_vector"], dtype=torch.float32, device=agent.device).unsqueeze(0)
    q1_vals, q2_vals = agent.critic(s_tensor)
    q_mean_eur = [float(v) for v in (0.5 * (q1_vals + q2_vals).squeeze(0).cpu().numpy() * episode_scale)]

# COMPACT TOP CONTROL BAR
top_l, top_c1, top_c2, top_c3 = st.columns([3.8, 0.85, 0.85, 0.75], vertical_alignment="center")
with top_l:
    st.markdown(
        f"<div style='display:flex;align-items:center;flex-wrap:wrap;gap:10px;'>"
        f"<span style='font-family:Outfit,sans-serif;font-weight:700;font-size:1.15rem;color:#0f172a;'>"
        f"{selected_id} · {sel_route['label']}</span>"
        f"<span style='color:#64748b;font-size:0.85rem;font-weight:600;'>"
        f"Day {int(sel_s['days_in_transit'])}/{int(sel_s['deadline_sla_days'])}</span>"
        f"<span style='color:#94a3b8;font-size:0.78rem;'>Hover truck, route, store, or industry site for full details</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

with top_c1:
    if sel_done:
        st.button("🏁 Done", disabled=True, width="stretch")
    elif st.session_state["fleet_playing"]:
        if st.button("⏸️ Pause", width="stretch"):
            st.session_state["fleet_playing"] = False
            st.rerun()
    else:
        if st.button("▶️ Play", type="primary", width="stretch"):
            st.session_state["fleet_playing"] = True
            st.rerun()

with top_c2:
    st.button("⏩ Step", on_click=step_single_truck, args=(selected_id, 0, "Manual"), disabled=sel_done, width="stretch")

with top_c3:
    st.button("🔄 Reset", on_click=reset_selected_route, width="stretch")

# ==========================================================================
# FULL-VIEWPORT PYDECK MAP WITH CUSTOM ICONS & RICH HOVER CARDS
# ==========================================================================
road_geom = get_corridor_geometry(sel_route)
route_tip = _route_tooltip_fields(sel_route, sel_t, sel_pred, sel_sev, q_mean_eur, active_rules)
econ = compute_episode_economics(sel_s["qty_boxes"], active_rules)

planned_paths = [{
    "path": road_geom,
    "color": [100, 116, 139, 175],
    "width": 5,
    **route_tip,
}]
driven_paths = []
diversion_paths = []

if is_diverting:
    div_geom = sel_t.get("diversion_geom") or fetch_osrm_route(
        (road_geom[len(road_geom) // 2][0], road_geom[len(road_geom) // 2][1]),
        (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1]),
        ((road_geom[len(road_geom) // 2][0], road_geom[len(road_geom) // 2][1]), (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1])),
    )
    frac = min(1.0, sel_t["diversion_step"] / max(1, sel_t["diversion_total_steps"]))
    pos, div_driven = interpolate_route(div_geom, frac)
    d_path = sel_t.get("diversion_driven_path") or []
    div_dist = round(float(sel_t.get("diversion_initial_dist_km", 0.0)), 0)
    div_tip = _facility_tooltip(
        title=f"→ {sel_route['secondary']}",
        badge=f"EN ROUTE {sel_t['diversion_step']}/{sel_t['diversion_total_steps']}",
        accent="#2563eb",
        badge_bg="#dbeafe",
        badge_fg="#1e40af",
        stats=[
            ("Left", f"{float(sel_s['distance_remaining_km']):,.0f} km"),
            ("Min Q", f"{active_rules.secondary_min_quality:.0f}%"),
            ("Rev", f"{econ['secondary_freight']:,.0f} €"),
        ],
    )
    diversion_paths.append({"path": div_geom, "color": [96, 165, 250, 175], **div_tip})
    if len(div_driven) >= 2:
        diversion_paths.append({"path": div_driven, "color": [37, 99, 235, 245], **div_tip})
elif sel_done and sel_t["last_action"] == 1:
    pos = sel_route["secondary_coord"]
    div_from = sel_t["diversion_from"] or road_geom[len(road_geom) // 2]
    d_path = sel_t.get("diversion_driven_path") or interpolate_route(road_geom, 0.5)[1]
    div_geom = sel_t.get("diversion_geom") or fetch_osrm_route(
        (div_from[0], div_from[1]),
        (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1]),
        ((div_from[0], div_from[1]), (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1])),
    )
    div_dist = round(max(150.0, min(600.0, _haversine_km(div_from, sel_route["secondary_coord"]))), 0)
    diversion_paths.append({
        "path": div_geom,
        "color": [37, 99, 235, 240],
        **_facility_tooltip(
            title=f"→ {sel_route['secondary']}",
            badge="CONFIRMED",
            accent="#2563eb",
            badge_bg="#dbeafe",
            badge_fg="#1e40af",
            stats=[
                ("Dist", f"~{div_dist:,.0f} km"),
                ("Min Q", f"{active_rules.secondary_min_quality:.0f}%"),
                ("Rev", f"{econ['secondary_freight']:,.0f} €"),
            ],
        ),
    })
else:
    init_d = max(1.0, float(sel_s["initial_distance_km"]))
    prog = 1.0 - float(sel_s["distance_remaining_km"]) / init_d
    pos, d_path = interpolate_route(road_geom, prog)
    show_diversion_preview = (not sel_done) and (
        sel_pred["best_action_name"] == "DEVIATE" or is_hitl
    )
    if show_diversion_preview:
        div_geom = fetch_osrm_route(
            (pos[0], pos[1]),
            (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1]),
            ((pos[0], pos[1]), (sel_route["secondary_coord"][0], sel_route["secondary_coord"][1])),
        )
        div_dist = round(max(150.0, min(600.0, _haversine_km(pos, sel_route["secondary_coord"]))), 0)
        diversion_paths.append({
            "path": div_geom,
            "color": [234, 88, 12, 215],
            **_facility_tooltip(
                title=f"→ {sel_route['secondary']}",
                badge="HITL OPTION" if is_hitl else "SUGGESTED",
                accent="#4f46e5" if is_hitl else "#ea580c",
                badge_bg="#e0e7ff" if is_hitl else "#ffedd5",
                badge_fg="#3730a3" if is_hitl else "#9a3412",
                stats=[
                    ("Dist", f"~{div_dist:,.0f} km"),
                    ("Min Q", f"{active_rules.secondary_min_quality:.0f}%"),
                    ("Fee", f"-{econ['deviate_fee']:,.0f} €"),
                ],
            ),
        })

if is_diverting or (sel_done and sel_t["last_action"] == 1):
    truck_hex = "#2563eb"
    c_halo, c_trail = [37, 99, 235, 75], [37, 99, 235, 165] if is_diverting else [37, 99, 235, 220]
elif sel_done and sel_t["last_action"] == 2:
    truck_hex = "#64748b"
    c_halo, c_trail = [239, 68, 68, 75], [239, 68, 68, 180]
elif sel_sev == "critical":
    truck_hex = "#dc2626"
    c_halo, c_trail = [239, 68, 68, 105], [220, 38, 38, 230]
elif sel_sev in ("warning", "hitl"):
    truck_hex = "#d97706"
    c_halo, c_trail = [245, 158, 11, 95], [217, 119, 6, 220]
else:
    truck_hex = "#10b981"
    c_halo, c_trail = [16, 185, 129, 65], [16, 185, 129, 210]

if len(d_path) >= 2:
    driven_paths.append({
        "path": d_path,
        "color": c_trail,
        "width": 7,
        **route_tip,
    })

highlight_industry = (not sel_done and (sel_pred["best_action_name"] == "DEVIATE" or is_hitl)) or is_diverting or (sel_done and sel_t["last_action"] == 1)
industry_hex = "#ea580c" if (not sel_done and not is_diverting and highlight_industry) else "#2563eb"

hub_icons = [
    {
        "label": _ascii_label(f"{sel_route['origin']}"),
        "lon": road_geom[0][0],
        "lat": road_geom[0][1],
        "size": 26,
        "icon_data": _make_origin_icon("#1e293b"),
        **_facility_tooltip(
            title=sel_route["origin"],
            badge="ORIGIN",
            accent="#334155",
            badge_bg="#f1f5f9",
            badge_fg="#334155",
            stats=[
                ("Cargo", f"{int(sel_s['qty_boxes'])}"),
                ("Route", f"{sel_route['distance_km']:,.0f} km"),
                ("SLA", f"{sel_route['sla_days']}d"),
            ],
        ),
    },
    {
        "label": _ascii_label(f"{sel_route['destination']} (Store)"),
        "lon": road_geom[-1][0],
        "lat": road_geom[-1][1],
        "size": 34,
        "icon_data": _make_store_icon("#059669"),
        **_facility_tooltip(
            title=sel_route["destination"],
            badge="STORE",
            accent="#059669",
            badge_bg="#d1fae5",
            badge_fg="#065f46",
            stats=[
                ("Min Q", f"{active_rules.primary_min_quality:.0f}%"),
                ("Rev", f"{econ['primary_freight']:,.0f} €"),
                ("Reject", f"-{econ['rejection_penalty']:,.0f} €"),
            ],
        ),
    },
    {
        "label": _ascii_label(f"{sel_route['secondary']} (Industry)"),
        "lon": sel_route["secondary_coord"][0],
        "lat": sel_route["secondary_coord"][1],
        "size": 34,
        "icon_data": _make_industry_icon(industry_hex),
        **_facility_tooltip(
            title=sel_route["secondary"],
            badge="INDUSTRY",
            accent=industry_hex,
            badge_bg="#ffedd5" if industry_hex == "#ea580c" else "#dbeafe",
            badge_fg="#9a3412" if industry_hex == "#ea580c" else "#1e40af",
            stats=[
                ("Min Q", f"{active_rules.secondary_min_quality:.0f}%"),
                ("Rev", f"{econ['secondary_freight']:,.0f} €"),
                ("Fee", f"-{econ['deviate_fee']:,.0f} €"),
            ],
        ),
    },
]

truck_halos = [{
    "lon": pos[0],
    "lat": pos[1],
    "color": c_halo,
    "radius": 95000 if sel_sev in ("warning", "critical", "hitl") else 60000,
}]

truck_icons = [{
    "lon": pos[0],
    "lat": pos[1],
    "icon_data": _make_truck_icon(truck_hex),
    **route_tip,
}]

layers: List[pdk.Layer] = [
    pdk.Layer("PathLayer", data=planned_paths, get_path="path", get_color="color", width_scale=18, get_width="width", width_min_pixels=4, pickable=True),
    pdk.Layer("PathLayer", data=driven_paths, get_path="path", get_color="color", width_scale=18, get_width="width", width_min_pixels=6, pickable=True),
]
if diversion_paths:
    layers.append(pdk.Layer("PathLayer", data=diversion_paths, get_path="path", get_color="color", width_scale=18, width_min_pixels=5, pickable=True))

layers.extend([
    pdk.Layer("ScatterplotLayer", data=truck_halos, get_position="[lon, lat]", get_fill_color="color", get_radius="radius", radius_min_pixels=18, radius_max_pixels=30, pickable=False),
    pdk.Layer("IconLayer", data=hub_icons, get_icon="icon_data", get_position="[lon, lat]", get_size="size", size_scale=1, size_min_pixels=22, size_max_pixels=36, pickable=True),
    pdk.Layer("TextLayer", data=hub_icons, get_position="[lon, lat]", get_text="label", get_size=12, size_min_pixels=11, size_max_pixels=14, get_color=[15, 23, 42, 230], get_pixel_offset=[0, 22], font_weight=700, pickable=False),
    pdk.Layer("IconLayer", data=truck_icons, get_icon="icon_data", get_position="[lon, lat]", get_size=38, size_scale=1, size_min_pixels=30, size_max_pixels=42, pickable=True),
])

all_pts = road_geom + [sel_route["secondary_coord"]]
deck = pdk.Deck(
    map_style=MAP_STYLE_LIGHT,
    initial_view_state=compute_view_state(all_pts),
    layers=layers,
    tooltip={
        "html": TOOLTIP_HTML,
        "style": {
            "backgroundColor": "rgba(255, 255, 255, 0.97)",
            "color": "#0f172a",
            "fontSize": "12px",
            "borderRadius": "12px",
            "padding": "0px",
            "overflow": "hidden",
            "boxShadow": "0 12px 30px -6px rgba(15, 23, 42, 0.18), 0 4px 10px -2px rgba(15, 23, 42, 0.08)",
            "border": "1px solid #e2e8f0",
        },
    },
)
st.pydeck_chart(deck, width="stretch", height=530, key=f"fleet_map_{selected_id}", alt=f"Interactive fleet map for {sel_route['episode_label']}")

# SLIM BOTTOM LEGEND & DECISION ACTION BAR
leg_col, act1, act2, act3 = st.columns([2.2, 1.0, 1.0, 1.0], vertical_alignment="center")
with leg_col:
    if sel_done:
        st.markdown(
            f"<span class='status-pill pill-done'>Finished. Profit: {sel_t['cum_eur']:,.2f} €</span>",
            unsafe_allow_html=True,
        )
    elif is_diverting:
        st.markdown(
            f"<span class='status-pill pill-done'>🏭 Diverting to {sel_route['secondary']} Industry Site ({sel_t['diversion_step']}/{sel_t['diversion_total_steps']})</span>",
            unsafe_allow_html=True,
        )
    elif is_hitl:
        st.markdown(
            "<span class='status-pill pill-hitl'>🧑‍✈️ HITL Supervisor Decision Required — Choose WAIT, DEVIATE, or DESTROY</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<span style='font-size:0.82rem;color:#475569;font-weight:500;'>"
            "🚚 <b>Truck</b> (current) &nbsp;·&nbsp; 🏪 <b>Store</b> (destination) &nbsp;·&nbsp; 🏭 <b>Industry Site</b> (deviation)"
            "</span>",
            unsafe_allow_html=True,
        )

best_act = sel_pred["best_action_name"]
p_wait = sel_pred["probabilities"]["WAIT"] * 100.0
p_dev = sel_pred["probabilities"]["DEVIATE"] * 100.0
p_des = sel_pred["probabilities"]["DESTROY"] * 100.0
actions_disabled = sel_done or is_diverting

def _fmt_penalty(val: float) -> str:
    return "0 €" if val <= 0 else f"-{val:,.0f} €"


with act1:
    st.button(
        f"✅ WAIT ({p_wait:.0f}%)",
        on_click=step_single_truck,
        args=(selected_id, 0),
        type="primary" if (not actions_disabled and not is_hitl and best_act == "WAIT") else "secondary",
        disabled=actions_disabled,
        width="stretch",
    )
with act2:
    st.button(
        f"🏭 DEVIATE ({p_dev:.0f}%)",
        on_click=step_single_truck,
        args=(selected_id, 1),
        type="primary" if (not actions_disabled and not is_hitl and best_act == "DEVIATE") else "secondary",
        disabled=actions_disabled,
        width="stretch",
        help=f"Divert to {sel_route['secondary']} industry site",
    )
with act3:
    st.button(
        f"🛑 DESTROY ({p_des:.0f}%)",
        on_click=step_single_truck,
        args=(selected_id, 2),
        type="primary" if (not actions_disabled and not is_hitl and best_act == "DESTROY") else "secondary",
        disabled=actions_disabled,
        width="stretch",
    )

if is_hitl:
    sel_costs = compute_decision_cost_breakdown(
        sel_s,
        rules=active_rules,
        expected_eur=sel_pred.get("expected_eur"),
        probabilities=sel_pred.get("probabilities"),
    )
    st.markdown("#### Supervisor Decision Cost Summary")
    hitl_cards: List[str] = ['<div class="cost-grid-3">']
    for row in sel_costs:
        act_key = row["action_name"].lower()
        is_best = row["opportunity_cost_eur"] == 0
        card_cls = "cost-card"
        pill_cls = f"cost-act-pill pill-{act_key}"
        net_cls = "cost-net cost-net-pos" if row["projected_net_eur"] >= 0 else "cost-net cost-net-neg"
        delta_tag = '<div class="cost-tag tag-best">Best Margin</div>' if is_best else ""
        pen_val = _fmt_penalty(row["penalty_cost_eur"])
        pen_cls = "cost-metric-val val-penalty" if row["penalty_cost_eur"] > 0 else "cost-metric-val val-muted"
        rev_val = f"+{row['expected_revenue_eur']:,.0f} €" if row["expected_revenue_eur"] > 0 else "0 €"
        rev_cls = "cost-metric-val val-rev" if row["expected_revenue_eur"] > 0 else "cost-metric-val val-muted"

        hitl_cards.append(
            f'<div class="{card_cls}">'
            f'<div class="cost-card-header">'
            f'<div class="cost-badge-row"><div class="{pill_cls}">{html.escape(row["action_name"])}</div>{delta_tag}</div>'
            f'<div class="{net_cls}">{row["projected_net_eur"]:+,.0f} €</div>'
            f'</div>'
            f'<div class="cost-metrics-grid">'
            f'<div><div class="cost-metric-label">Direct Cost</div><div class="cost-metric-val val-direct">-{row["direct_cost_eur"]:,.0f} €</div></div>'
            f'<div><div class="cost-metric-label">Penalty / Risk</div><div class="{pen_cls}">{pen_val}</div></div>'
            f'<div><div class="cost-metric-label">Est. Revenue</div><div class="{rev_cls}">{rev_val}</div></div>'
            f'</div>'
            f'</div>'
        )
    hitl_cards.append("</div>")
    st.markdown("".join(hitl_cards), unsafe_allow_html=True)

st.markdown("---")
st.markdown(f"#### 📋 Journey Log — {selected_id} ({sel_route['label']})")
st.dataframe(pd.DataFrame(sel_t["journey_log"]), width="stretch", hide_index=True)


# ==============================================================================
# AUTO-PLAY LOOP (SELECTED ROUTE ONLY)
# ==============================================================================
if st.session_state.get("fleet_playing", False) and not sel_done and not has_alert:
    if is_diverting:
        time.sleep(min(0.65, float(tick_sec)))
        advance_diversion_step(selected_id)
    else:
        time.sleep(float(tick_sec))
        step_single_truck(selected_id, 0, source="Auto-Play")
    st.rerun()
