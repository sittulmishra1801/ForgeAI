"""
ForgeAI — OceanAI GenAI Agent Factory
Premium Streamlit Frontend
Dark-themed, premium AI-agency aesthetic inspired by the OceanAI design brief.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import streamlit as st
# Streamlit may launch the script with only its containing directory on sys.path.
# Add the repository root so the frontend package import works from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from frontend.api_client import BackendAPIError, BackendClient

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be the very first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ForgeAI — OceanAI Agent Factory",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS  — premium dark theme, OceanAI colour palette
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Manrope:wght@400;500;600;700;800&display=swap');

/* ── Root variables ── */
:root {
  --bg:          #0B030D;
  --surface:     #120718;
  --surface2:    #1A0A22;
  --border:      #2A1035;
  --text:        #FEFDFE;
  --muted:       #ACA3AA;
  --accent-red:  #B11425;
  --accent-burg: #5D041C;
  --accent-purp: #1C0D56;
  --accent-sec:  #5C2A57;
  --accent-supp: #616491;
  --glow-red:    rgba(177, 20, 37, 0.25);
  --glow-purp:   rgba(28, 13, 86, 0.40);
}

/* ── App shell ── */
html, body, [data-testid="stApp"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: 'Inter', 'Manrope', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #100418 0%, #0B030D 100%) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── All text ── */
h1, h2, h3, h4, h5, h6 {
  font-family: 'Manrope', 'Inter', sans-serif !important;
  color: var(--text) !important;
  letter-spacing: -0.02em;
}
p, span, label, div { color: var(--text) !important; }
.stMarkdown { color: var(--text) !important; }

/* ── Cards / containers ── */
[data-testid="stContainer"], div[class*="block-container"] {
  background: transparent !important;
}

/* ── Metric widgets ── */
[data-testid="stMetric"] {
  background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  padding: 18px 20px !important;
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 32px var(--glow-purp);
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.08em; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-weight: 700 !important; font-size: 1.9rem !important; }
[data-testid="stMetricDelta"] { font-size: 0.82rem !important; }
[data-testid="stMetricDeltaIcon-Up"]   { color: #22c55e !important; }
[data-testid="stMetricDeltaIcon-Down"] { color: var(--accent-red) !important; }

/* ── Primary buttons ── */
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--accent-red) 0%, var(--accent-burg) 100%) !important;
  color: white !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  padding: 0.65rem 1.4rem !important;
  transition: all 0.25s ease !important;
  box-shadow: 0 4px 20px var(--glow-red) !important;
  letter-spacing: 0.03em !important;
}
.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 36px rgba(177,20,37,0.5) !important;
}

/* ── Secondary buttons ── */
.stButton > button[kind="secondary"],
.stButton > button:not([kind]) {
  background: transparent !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  font-weight: 500 !important;
  transition: all 0.2s ease !important;
}
.stButton > button:not([kind]):hover {
  border-color: var(--accent-supp) !important;
  background: rgba(97, 100, 145, 0.12) !important;
  transform: translateY(-1px);
}

/* ── Inputs ── */
.stTextInput input, .stTextArea textarea, .stSelectbox select {
  background: var(--surface) !important;
  color: var(--text) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  font-size: 0.9rem !important;
  transition: border-color 0.2s;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: var(--accent-supp) !important;
  box-shadow: 0 0 0 2px rgba(97,100,145,0.25) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
  background: var(--surface) !important;
  border-radius: 12px !important;
  padding: 4px !important;
  border: 1px solid var(--border) !important;
  gap: 2px !important;
}
.stTabs [data-baseweb="tab"] {
  background: transparent !important;
  color: var(--muted) !important;
  border-radius: 8px !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
  transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
  background: linear-gradient(135deg, var(--accent-red) 0%, var(--accent-sec) 100%) !important;
  color: white !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
  background: var(--surface) !important;
  border: 2px dashed var(--border) !important;
  border-radius: 14px !important;
  padding: 20px !important;
  transition: border-color 0.25s ease;
}
[data-testid="stFileUploader"]:hover {
  border-color: var(--accent-supp) !important;
}

/* ── Expanders ── */
details[data-testid="stExpander"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
}
details[data-testid="stExpander"] summary {
  color: var(--text) !important;
  font-weight: 500 !important;
  padding: 0.75rem 1rem;
}

/* ── Progress bars ── */
.stProgress > div > div { background: var(--accent-red) !important; border-radius: 4px; }
.stProgress > div { background: var(--surface2) !important; border-radius: 4px; }

/* ── Alerts ── */
.stAlert[data-baseweb="notification"] { border-radius: 10px !important; border-left: 4px solid !important; }
.stSuccess { border-color: #22c55e !important; background: rgba(34,197,94,0.08) !important; }
.stError   { border-color: var(--accent-red) !important; background: rgba(177,20,37,0.08) !important; }
.stWarning { border-color: #f59e0b !important; background: rgba(245,158,11,0.08) !important; }
.stInfo    { border-color: var(--accent-supp) !important; background: rgba(97,100,145,0.08) !important; }

/* ── Spinner ── */
.stSpinner > div { border-top-color: var(--accent-red) !important; }

/* ── Selectbox ── */
[data-baseweb="select"] > div {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
}

/* ── Radio ── */
.stRadio label { color: var(--text) !important; }

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  margin-bottom: 10px !important;
}
[data-testid="stChatInput"] input {
  background: var(--surface) !important;
  border-color: var(--border) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; opacity: 0.5 !important; }

/* ── DataFrames ── */
[data-testid="stDataFrame"] { border-radius: 12px !important; overflow: hidden; }

/* ── Code blocks ── */
.stCode, pre { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 8px !important; color: #c9d1d9 !important; }

/* ── Badge/pill helper ── */
.forge-badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 20px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
.forge-badge-green  { background: rgba(34,197,94,0.15); color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.forge-badge-red    { background: rgba(177,20,37,0.15); color: #f87171; border: 1px solid rgba(177,20,37,0.3); }
.forge-badge-purple { background: rgba(97,100,145,0.15); color: #a5b4fc; border: 1px solid rgba(97,100,145,0.3); }
.forge-badge-amber  { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid rgba(245,158,11,0.3); }

/* ── Sidebar nav pills ── */
.nav-pill {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 16px; border-radius: 10px; cursor: pointer;
  margin-bottom: 4px; transition: all 0.2s; color: var(--muted);
  font-size: 0.88rem; font-weight: 500;
}
.nav-pill:hover, .nav-pill.active {
  background: rgba(97,100,145,0.15);
  color: var(--text);
}
.nav-pill.active { background: rgba(177,20,37,0.15); color: #f87171; }

/* ── Hero section ── */
.forge-hero {
  text-align: center; padding: 60px 20px 40px;
  position: relative; isolation: isolate; overflow: hidden;
  border: 1px solid rgba(92,42,87,0.42); border-radius: 24px;
  background:
    radial-gradient(ellipse 34% 95% at 12% 18%, rgba(177,20,78,0.48) 0%, transparent 74%),
    radial-gradient(ellipse 40% 90% at 82% 4%, rgba(75,38,145,0.56) 0%, transparent 72%),
    radial-gradient(ellipse 35% 75% at 55% 105%, rgba(92,42,87,0.42) 0%, transparent 70%),
    linear-gradient(115deg, #17071D 0%, #0B030D 48%, #10071F 100%);
  box-shadow: inset 0 1px rgba(254,253,254,0.06), 0 22px 72px rgba(28,13,86,0.20);
}
.forge-hero::before {
  content: ""; position: absolute; z-index: -1; inset: -35%;
  background: conic-gradient(from 210deg at 50% 50%,
    transparent 0deg, rgba(177,20,37,0.18) 48deg, transparent 95deg,
    rgba(97,100,145,0.20) 158deg, transparent 210deg,
    rgba(92,42,87,0.22) 278deg, transparent 330deg);
  filter: blur(34px); opacity: 0.9; animation: heroDrift 24s linear infinite;
}
.forge-hero h1 {
  font-size: clamp(2.4rem, 5vw, 4.5rem) !important;
  font-weight: 900 !important;
  letter-spacing: -0.04em !important;
  line-height: 1.08 !important;
  background: linear-gradient(135deg, #FEFDFE 30%, #ACA3AA 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  margin-bottom: 0.4em !important;
}
.forge-hero p { font-size: 1.1rem; color: var(--muted); max-width: 600px; margin: 0 auto; }

/* ── Feature cards ── */
.feature-card {
  background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
  border: 1px solid var(--border); border-radius: 16px;
  padding: 24px; height: 100%;
  transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
}
.feature-card:hover {
  transform: translateY(-4px);
  box-shadow: 0 16px 48px var(--glow-purp);
  border-color: var(--accent-supp);
}
.feature-card-icon { font-size: 1.8rem; margin-bottom: 12px; }
.feature-card h3 { font-size: 1rem; font-weight: 700; margin-bottom: 6px; color: var(--text) !important; }
.feature-card p  { font-size: 0.84rem; color: var(--muted) !important; line-height: 1.55; }

/* ── Pipeline step ── */
.pipeline-step {
  display: flex; flex-direction: column; align-items: center; gap: 8px;
  padding: 18px 10px; border-radius: 12px; min-width: 90px;
  background: var(--surface); border: 1px solid var(--border); text-align: center;
  flex: 1;
}
.pipeline-step .step-num {
  width: 28px; height: 28px; border-radius: 50%;
  background: linear-gradient(135deg, var(--accent-red), var(--accent-burg));
  display: flex; align-items: center; justify-content: center;
  font-size: 0.75rem; font-weight: 700; color: white;
}
.pipeline-step .step-label { font-size: 0.72rem; color: var(--muted); font-weight: 500; }

/* ── Project card ── */
.project-card {
  background: linear-gradient(135deg, var(--surface) 0%, var(--surface2) 100%);
  border: 1px solid var(--border); border-radius: 14px; padding: 20px;
  transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
  cursor: pointer;
}
.project-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 32px var(--glow-red);
  border-color: rgba(177,20,37,0.4);
}

/* ── Score ring ── */
.score-ring { text-align: center; }
.score-ring .ring-val { font-size: 2.2rem; font-weight: 800; }
.score-ring .ring-lbl { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-supp); }

/* ── Animate fade-in ── */
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(16px); }
  to   { opacity: 1; transform: translateY(0); }
}
.fade-up { animation: fadeUp 0.45s ease both; }
@keyframes heroDrift { to { transform: rotate(360deg); } }

/* ── Glow dot pulse ── */
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
.pulse-dot { display:inline-block; width:8px; height:8px; border-radius:50%; background:#22c55e; animation: pulse 2s infinite; }
@media (max-width: 760px) {
  .forge-hero { padding: 42px 18px 32px; border-radius: 18px; }
  .forge-hero p { font-size: 0.98rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; animation-iteration-count: 1 !important; transition-duration: 0.01ms !important; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

STAGE_LABELS: Dict[str, str] = {
    "created": "📁 Created",
    "documents_processed": "📄 Docs Ready",
    "intake_needs_answers": "❓ Needs Answers",
    "requirements_ready": "✅ Requirements Ready",
    "grounding_checked": "🔍 Grounding Checked",
    "agent_generated": "🤖 Generated",
    "evaluated": "📊 Evaluated",
    "optimized": "⚡ Optimized",
    "completed": "🏆 Completed",
    "failed": "❌ Failed",
}
STAGE_ORDER = list(STAGE_LABELS.keys())

STAGE_COLORS: Dict[str, str] = {
    "created": "#616491",
    "documents_processed": "#616491",
    "intake_needs_answers": "#f59e0b",
    "requirements_ready": "#22c55e",
    "grounding_checked": "#22c55e",
    "agent_generated": "#a5b4fc",
    "evaluated": "#a5b4fc",
    "optimized": "#a5b4fc",
    "completed": "#22c55e",
    "failed": "#f87171",
}

# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def get_client() -> BackendClient:
    if "client" not in st.session_state:
        base = st.session_state.get("backend_url", "http://127.0.0.1:8000")
        st.session_state["client"] = BackendClient(base_url=base, timeout=300.0)
    return st.session_state["client"]


def api_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except BackendAPIError as exc:
        if exc.error_code == "unsupported_structured_output":
            st.error(
                "⚠️ OpenRouter rejected strict JSON Schema output. Select a model with "
                f"`structured_outputs` support. {exc.message}"
            )
        elif exc.error_code == "output_truncated":
            st.error(
                "⚠️ The model truncated an evaluation batch before it was complete. "
                f"ForgeAI uses smaller batches; retry the build. {exc.message}"
            )
        elif exc.error_code == "pydantic_validation_failed":
            st.error(
                "⚠️ The complete model response failed local Pydantic validation. Select a "
                f"model or endpoint with reliable structured outputs. {exc.message}"
            )
        elif exc.error_code == "invalid_structured_json":
            st.error(
                "⚠️ The model returned a complete response that was not valid JSON. Select "
                f"a model with structured_outputs support. {exc.message}"
            )
        else:
            st.error(f"⚠️ API Error: {exc}")
        return None
    except RuntimeError as exc:
        st.error(f"⚠️ API Error: {exc}")
        return None
    except Exception as exc:
        st.error(f"⚠️ Unexpected error: {exc}")
        return None


def stage_badge(stage: str) -> str:
    label = STAGE_LABELS.get(stage, stage)
    color = STAGE_COLORS.get(stage, "#616491")
    cls = "forge-badge-green" if stage == "completed" else \
          "forge-badge-red" if stage == "failed" else \
          "forge-badge-amber" if stage == "intake_needs_answers" else \
          "forge-badge-purple"
    return f'<span class="forge-badge {cls}">{label}</span>'


def stage_progress_bar(stage: str) -> None:
    idx = STAGE_ORDER.index(stage) if stage in STAGE_ORDER else 0
    pct = (idx + 1) / len(STAGE_ORDER)
    label = STAGE_LABELS.get(stage, stage)
    st.progress(pct, text=label)


def plotly_dark_fig(fig: go.Figure, height: int = 350) -> go.Figure:
    """Apply a consistent dark theme to any Plotly figure."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,7,24,0.6)",
        font=dict(family="Inter, sans-serif", color="#ACA3AA", size=12),
        margin=dict(l=16, r=16, t=36, b=16),
        xaxis=dict(gridcolor="#2A1035", linecolor="#2A1035", zerolinecolor="#2A1035"),
        yaxis=dict(gridcolor="#2A1035", linecolor="#2A1035", zerolinecolor="#2A1035"),
    )
    return fig


def render_baseline(comp: Dict[str, Any]) -> None:
    b1, b2, b3 = st.columns(3)
    b1.metric("Factory Score", f"{comp.get('factory_overall_score', 0):.1%}")
    b2.metric("Baseline Score", f"{comp.get('baseline_overall_score', 0):.1%}")
    diff = comp.get("score_difference", 0)
    b3.metric("Δ Difference", f"{diff:+.1%}", delta=f"{diff:+.1%}")
    st.caption(comp.get("summary", ""))
    bc1, bc2 = st.columns(2)
    bc1.metric("🏆 Factory Better Cases", len(comp.get("factory_better_cases", [])))
    bc2.metric("⚠️ Factory Worse Cases", len(comp.get("factory_worse_cases", [])))


def render_regression(reg: Dict[str, Any]) -> None:
    rc1, rc2, rc3 = st.columns(3)
    prev = reg.get("previous_score", 0)
    new  = reg.get("new_score", 0)
    rc1.metric("Previous Score", f"{prev:.1%}")
    rc2.metric("New Score", f"{new:.1%}", delta=f"{new - prev:+.1%}")
    rc3.metric("Cases Evaluated", reg.get("new_scorecard", {}).get("total_cases", 0))
    cf, af, rf = reg.get("changed_files", []), reg.get("added_files", []), reg.get("removed_files", [])
    if cf: st.caption(f"**Changed:** {', '.join(cf)}")
    if af: st.caption(f"**Added:** {', '.join(af)}")
    if rf: st.caption(f"**Removed:** {', '.join(rf)}")
    if reg.get("newly_failing_case_ids"):
        st.warning(f"⚠️ Newly failing: {', '.join(reg['newly_failing_case_ids'])}")
    if reg.get("newly_passing_case_ids"):
        st.success(f"✅ Newly passing: {', '.join(reg['newly_passing_case_ids'])}")


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR  — navigation
# ─────────────────────────────────────────────────────────────────────────────

PAGES = [
    ("🏠", "Home"),
    ("➕", "Create Agent"),
    ("📂", "Project Detail"),
    ("💬", "Chat"),
    ("📊", "Analytics"),
]

with st.sidebar:
    # Logo / wordmark
    st.markdown("""
    <div style="padding: 8px 0 20px; display:flex; align-items:center; gap:10px;">
      <div style="font-size:1.6rem;">⚡</div>
      <div>
        <div style="font-family:Manrope,sans-serif; font-weight:800; font-size:1.1rem; color:#FEFDFE; letter-spacing:-0.02em;">ForgeAI</div>
        <div style="font-size:0.68rem; color:#ACA3AA; letter-spacing:0.06em; text-transform:uppercase;">OceanAI Agent Factory</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "nav",
        [f"{icon} {label}" for icon, label in PAGES],
        label_visibility="collapsed",
    )
    page_name = page.split(" ", 1)[1]

    st.divider()

    # Backend connection panel
    with st.expander("⚙️ Backend"):
        backend_url = st.text_input(
            "URL",
            value=st.session_state.get("backend_url", "http://127.0.0.1:8000"),
            label_visibility="collapsed",
        )
        if st.button("Connect", use_container_width=True):
            st.session_state["backend_url"] = backend_url
            st.session_state.pop("client", None)
            h = api_call(get_client().health)
            if h:
                st.success(f"✅ {h.get('app','ForgeAI')}")
            else:
                st.error("Cannot reach backend.")

    health = api_call(get_client().health)
    if health:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
            f'<span class="pulse-dot"></span>'
            f'<span style="font-size:0.76rem;color:#ACA3AA;">Backend online · {health.get("factory_model","")}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<span style="color:#f87171;font-size:0.76rem;">🔴 Backend offline</span>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: HOME / LANDING
# ─────────────────────────────────────────────────────────────────────────────

if page_name == "Home":
    # ── Hero ──
    st.markdown("""
    <div class="forge-hero fade-up">
      <h1>Build. Test. Improve.<br>Deploy.</h1>
      <p>ForgeAI builds runnable document-grounded agents from your brief, then checks and improves them with clear evidence and evaluation reports.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── CTA ──
    col_cta = st.columns([1, 2, 1])[1]
    with col_cta:
        if st.button("⚡ Create Your First Agent", use_container_width=True, type="primary"):
            st.session_state["_nav_target"] = "Create Agent"
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Live stats ──
    client = get_client()
    stats  = api_call(client.stats) or {}
    projects = api_call(client.list_projects) or []

    total     = stats.get("total_projects", len(projects))
    completed = stats.get("completed_agents", sum(1 for p in projects if p.get("stage") == "completed"))
    avg_score = stats.get("average_final_score", 0)
    llm_calls = stats.get("total_llm_calls", 0)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Projects Created", total)
    s2.metric("Agents Completed", completed)
    s3.metric("Avg Final Score", f"{avg_score:.1%}" if avg_score else "—")
    s4.metric("Total LLM Calls", llm_calls if llm_calls else "—")

    if not projects:
        st.info("No agents yet. Create your first agent to see real project and evaluation metrics here.")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Pipeline visualisation ──
    st.markdown("#### How the Factory Works")
    steps = [
        ("1", "Brief &\nDocuments"),
        ("2", "Intake\nInterviewer"),
        ("3", "Groundability\nGuard"),
        ("4", "Agent\nGenerator"),
        ("5", "Eval\nDataset"),
        ("6", "Judge &\nOptimiser"),
        ("7", "Final\nReport"),
        ("8", "Runnable\nAgent"),
    ]
    cols = st.columns(len(steps))
    for col, (num, label) in zip(cols, steps):
        with col:
            st.markdown(
                f"""<div class="pipeline-step">
                  <div class="step-num">{num}</div>
                  <div class="step-label" style="white-space:pre-line;line-height:1.3;">{label}</div>
                </div>""",
                unsafe_allow_html=True,
            )

    # ── Feature cards ──
    st.markdown("<br>### What ForgeAI Gives You<br>", unsafe_allow_html=True)
    fc1, fc2, fc3, fc4 = st.columns(4)
    features = [
        ("🧠", "Automatic Intake", "Understands your brief, inspects documents, and asks ≤ 5 clarifying questions."),
        ("🛡️", "Groundability Guard", "Verifies documents contain sufficient evidence before generating any agent."),
        ("⚡", "Critic + Optimiser", "Up to 3 targeted improvement iterations with before/after score tracking."),
        ("📊", "Honest Reporting", "Transparent evaluation scores, failure breakdowns, and full iteration logs."),
    ]
    for col, (icon, title, desc) in zip([fc1, fc2, fc3, fc4], features):
        col.markdown(
            f"""<div class="feature-card">
              <div class="feature-card-icon">{icon}</div>
              <h3>{title}</h3>
              <p>{desc}</p>
            </div>""",
            unsafe_allow_html=True,
        )

    # ── Recent projects ──
    if projects:
        st.markdown("<br>### Recent Projects")
        for p in sorted(projects, key=lambda x: x.get("created_at", ""), reverse=True)[:4]:
            stage = p.get("stage", "created")
            fr = p.get("final_report")
            score_txt = f"{fr['final_score']:.1%}" if fr else "—"
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([4, 2, 1, 1])
                c1.markdown(f"**{p['name']}**  \n`{p['project_id']}`")
                c2.markdown(stage_badge(stage), unsafe_allow_html=True)
                c3.markdown(f"**{score_txt}**")
                if c4.button("Open →", key=f"home_open_{p['project_id']}"):
                    st.session_state["selected_project_id"] = p["project_id"]
                    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CREATE AGENT
# ─────────────────────────────────────────────────────────────────────────────

elif page_name == "Create Agent":
    st.markdown('<div class="fade-up">', unsafe_allow_html=True)
    st.markdown("## ➕ Create New Agent Project")
    st.markdown('<p style="color:#ACA3AA;">Describe your agent and upload its knowledge documents. ForgeAI handles the rest.</p>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.form("create_project_form", clear_on_submit=False):
        name = st.text_input(
            "Agent Name *",
            placeholder="e.g. HR Policy Assistant",
            max_chars=120,
            help="A short, descriptive name for the agent.",
        )
        brief = st.text_area(
            "One-Paragraph Brief *",
            placeholder=(
                "Describe what this agent should do, the domain it covers, the target audience, "
                "and what topics it should refuse. Be specific — the more context you give, "
                "the more accurately the factory can generate and evaluate the agent."
            ),
            height=160,
            max_chars=4000,
        )
        uploaded_files = st.file_uploader(
            "Upload Knowledge Documents",
            accept_multiple_files=True,
            type=["pdf", "txt", "csv", "md", "json"],
            help="Supported: PDF, TXT, CSV, MD, JSON — max 15 MB each.",
        )
        enable_tournament = st.checkbox(
            "🏆 Enable Prompt Tournament (Feature 1)",
            value=False,
            help="Generates 2–3 candidate system prompts and selects the best-scoring one.",
        )
        submitted = st.form_submit_button("🚀 Launch Factory Pipeline", use_container_width=True, type="primary")

    if submitted:
        errors = []
        if len(name.strip()) < 2:
            errors.append("Agent name must be at least 2 characters.")
        if len(brief.strip()) < 15:
            errors.append("Brief must be at least 15 characters.")
        if errors:
            for e in errors:
                st.error(e)
        else:
            with st.spinner("Creating project…"):
                result = api_call(get_client().create_project, name=name.strip(), brief=brief.strip())

            if result:
                pid = result["project_id"]
                st.success(f"✅ Project created: `{pid}`")

                # Upload files if any
                if uploaded_files:
                    with st.spinner(f"Uploading {len(uploaded_files)} file(s)…"):
                        files_payload = [(f.name, f.getvalue()) for f in uploaded_files]
                        up_result = api_call(get_client().upload_documents, pid, files_payload)
                    if up_result:
                        st.success(f"📄 {len(up_result.get('documents', []))} file(s) uploaded.")

                # Steer to project detail
                st.session_state["selected_project_id"] = pid
                st.session_state["_pending_tournament"] = enable_tournament
                st.info("👆 Navigate to **📂 Project Detail** to run intake, build, and chat.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: PROJECT DETAIL
# ─────────────────────────────────────────────────────────────────────────────

elif page_name == "Project Detail":
    client = get_client()

    # Project selector
    projects: Optional[List[Dict]] = api_call(client.list_projects)
    if not projects:
        st.info("No projects yet. Use **➕ Create Agent** to get started.")
        st.stop()

    project_map = {f"{p['name']} · {p['project_id']}": p["project_id"] for p in projects}
    default_key: Optional[str] = None
    if "selected_project_id" in st.session_state:
        for k, v in project_map.items():
            if v == st.session_state["selected_project_id"]:
                default_key = k
                break

    top_c1, top_c2 = st.columns([5, 1])
    with top_c1:
        selected_label = st.selectbox(
            "Project",
            list(project_map.keys()),
            index=list(project_map.keys()).index(default_key) if default_key else 0,
            label_visibility="collapsed",
        )
    with top_c2:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()

    project_id = project_map[selected_label]
    st.session_state["selected_project_id"] = project_id

    p: Optional[Dict] = api_call(client.get_project, project_id)
    if not p:
        st.stop()

    stage = p.get("stage", "created")

    # Header
    st.markdown(
        f'<div class="fade-up" style="margin:8px 0 4px;">'
        f'<h2 style="margin-bottom:4px;">🤖 {p["name"]}</h2>'
        f'{stage_badge(stage)}'
        f'</div>',
        unsafe_allow_html=True,
    )
    stage_progress_bar(stage)
    st.caption(p.get("current_step_message", ""))

    # ── TABS ──
    tab_names = ["📋 Overview", "📄 Documents", "🔬 Intake & Reqs", "🏗️ Build & Eval", "📊 Report", "🔁 Regression"]
    tabs = st.tabs(tab_names)

    # ════════════════════════════════════════════════════════
    # TAB 0  — OVERVIEW
    # ════════════════════════════════════════════════════════
    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            | Field | Value |
            |-------|-------|
            | **Project ID** | `{p['project_id']}` |
            | **Stage** | {STAGE_LABELS.get(stage, stage)} |
            | **Version** | {p.get('version', 1)} |
            | **Documents** | {len(p.get('documents', []))} |
            | **Created** | {p.get('created_at', '')[:19].replace('T', ' ')} UTC |
            | **Is Demo** | {'Yes' if p.get('is_demo') else 'No'} |
            """)
        with col2:
            st.markdown("**Brief**")
            st.info(p.get("brief", "—"))

        # Usage metrics
        um = p.get("usage_metrics", {})
        if um:
            st.markdown("#### 💰 Usage & Cost")
            u1, u2, u3, u4, u5 = st.columns(5)
            u1.metric("LLM Calls", um.get("total_llm_calls", 0))
            u2.metric("Tokens Used", f"{um.get('total_tokens', 0):,}")
            u3.metric("Est. Cost", f"${um.get('estimated_cost_usd', 0):.4f}")
            u4.metric("Exec Time", f"{um.get('total_execution_ms', 0)/1000:.1f}s")
            u5.metric("API Latency", f"{um.get('api_latency_ms', 0):.0f}ms")
            if um.get("budget_exceeded"):
                st.warning(f"⚠️ Budget exceeded: {um.get('budget_stop_reason', '')}")

        # Score summary (if completed)
        if stage == "completed" and p.get("final_report"):
            fr = p["final_report"]
            st.markdown("#### 🏆 Score Summary")
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Initial Score",   f"{fr['initial_score']:.1%}")
            sc2.metric("Final Score",     f"{fr['final_score']:.1%}",
                       delta=f"{fr['final_score'] - fr['initial_score']:+.1%}")
            sc3.metric("Iterations",      len(fr.get("iteration_logs", [])))
            last_sc = fr.get("per_iteration_scorecards", [{}])[-1]
            sc4.metric("Hallucination ↓", f"{last_sc.get('hallucination_rate', 0):.1%}")

        # Agent definition summary
        ad = p.get("agent_definition")
        if ad:
            with st.expander("🤖 Agent Definition"):
                st.markdown(f"**Description:** {ad.get('description', '')}")
                st.code(ad.get("system_prompt", ""), language="text")
                a1, a2, a3 = st.columns(3)
                a1.caption(f"**Model:** `{ad.get('model_config_spec', {}).get('model_name','')}`  \n**Temp:** {ad.get('model_config_spec', {}).get('temperature','')}")
                a2.caption(f"**Top-K:** {ad.get('retrieval', {}).get('top_k','')}  \n**Sim Threshold:** {ad.get('retrieval', {}).get('similarity_threshold','')}")
                active = [t["tool_name"] for t in ad.get("selected_tools", []) if t.get("selected")]
                a3.caption(f"**Tools:** {', '.join(active) if active else 'None'}")

        # Danger zone
        with st.expander("🗑️ Delete Project"):
            st.warning("Permanently deletes this project and all associated data.")
            if st.button("Delete Project", type="primary", key="delete_proj"):
                ok = api_call(client.delete_project, project_id)
                if ok is not None:
                    st.session_state.pop("selected_project_id", None)
                    st.success("Deleted.")
                    time.sleep(0.8)
                    st.rerun()

    # ════════════════════════════════════════════════════════
    # TAB 1  — DOCUMENTS
    # ════════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown("### 📤 Upload Documents")
        new_files = st.file_uploader(
            "PDF, TXT, CSV, MD, JSON — max 15 MB each",
            accept_multiple_files=True,
            type=["pdf", "txt", "csv", "md", "json"],
        )
        if new_files and st.button("Upload Files", use_container_width=True, type="primary"):
            with st.spinner("Uploading…"):
                result = api_call(client.upload_documents, project_id, [(f.name, f.getvalue()) for f in new_files])
            if result:
                st.success(f"✅ Now {len(result.get('documents', []))} file(s).")
                st.rerun()

        docs = p.get("documents", [])
        if docs:
            st.markdown(f"### 📁 Uploaded Files ({len(docs)})")
            for doc in docs:
                with st.container(border=True):
                    dc1, dc2, dc3, dc4 = st.columns([5, 2, 3, 1])
                    dc1.markdown(f"📄 **{doc['filename']}**")
                    dc2.caption(f"{doc['file_type'].upper()}")
                    dc3.caption(f"{doc['size_bytes']:,} bytes · `{doc['sha256'][:10]}…`")
                    if dc4.button("🗑", key=f"del_{doc['filename']}_{project_id}"):
                        r = api_call(client.remove_document, project_id, doc["filename"])
                        if r is not None:
                            st.success(f"Removed {doc['filename']}")
                            st.rerun()
        else:
            st.markdown("""
            <div style="text-align:center; padding: 48px; color:#ACA3AA; border: 2px dashed #2A1035; border-radius:14px; margin-top:16px;">
              <div style="font-size:2.5rem; margin-bottom:12px;">📂</div>
              <div style="font-weight:600; margin-bottom:4px;">No documents yet</div>
              <div style="font-size:0.85rem;">Upload at least one document to begin intake analysis.</div>
            </div>
            """, unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════
    # TAB 2  — INTAKE & REQUIREMENTS
    # ════════════════════════════════════════════════════════
    with tabs[2]:
        has_docs = len(p.get("documents", [])) > 0
        intake_retry_key = f"intake_retry:{project_id}"

        # Run intake
        col_btn, col_hint = st.columns([2, 5])
        with col_btn:
            if st.button(
                "🔁 Retry Intake Analysis"
                if st.session_state.get(intake_retry_key)
                else "🔬 Run Intake Analysis",
                use_container_width=True,
                disabled=not has_docs,
                type="primary",
            ):
                with st.spinner("Analysing brief and documents with Gemini…"):
                    result = api_call(client.run_intake, project_id)
                if result:
                    st.session_state.pop(intake_retry_key, None)
                    st.success("✅ Intake complete!")
                    st.rerun()
                else:
                    st.session_state[intake_retry_key] = True
        with col_hint:
            if not has_docs:
                st.info("Upload at least one document first.")

        # Clarifying questions
        intake = p.get("intake_analysis")
        if intake and intake.get("needs_clarification") and stage == "intake_needs_answers":
            st.markdown("### ❓ Clarifying Questions")
            st.info(f"_{intake.get('clarity_summary', '')}_")
            answers_dict: Dict[str, str] = {}
            with st.form("clarifications_form"):
                for q in intake.get("questions", []):
                    opts = q.get("suggested_options", [])
                    label = f"**{q['question']}**"
                    if q.get("reason"):
                        label += f"  \n_{q['reason']}_"
                    if opts:
                        answers_dict[q["question_id"]] = st.radio(label, opts, key=f"qa_{q['question_id']}")
                    else:
                        answers_dict[q["question_id"]] = st.text_input(label, key=f"qa_{q['question_id']}")
                if st.form_submit_button("Submit Answers & Build Requirements", use_container_width=True, type="primary"):
                    answers = [{"question_id": k, "answer": v} for k, v in answers_dict.items() if v]
                    with st.spinner("Building requirements document…"):
                        result = api_call(client.submit_clarifications, project_id, answers)
                    if result:
                        st.success("✅ Requirements built!")
                        st.rerun()

        # Requirements document
        reqs = p.get("requirements")
        if reqs:
            st.markdown("### 📋 Requirements Document")
            approved = reqs.get("approved_by_human", False)
            if approved:
                st.success("✅ Approved by human checkpoint")

            with st.form("reqs_edit_form"):
                scope     = st.text_area("Scope",          value=reqs.get("scope", ""),           height=80)
                audience  = st.text_input("Target Audience", value=reqs.get("target_audience", ""))
                tone      = st.text_input("Tone & Style",    value=reqs.get("tone_and_style", ""))

                rc1, rc2 = st.columns(2)
                with rc1:
                    st.markdown("**Must-Answer Topics**")
                    for t in reqs.get("must_answer_topics", []):
                        st.markdown(f"- {t}")
                with rc2:
                    st.markdown("**Must-Refuse Topics**")
                    for t in reqs.get("must_refuse_topics", []):
                        st.markdown(f"- {t}")

                approve_cb = st.checkbox("✅ Human Checkpoint — Approve these requirements", value=approved)
                if st.form_submit_button("💾 Save & Approve (Feature 3)", use_container_width=True):
                    updated = dict(reqs)
                    updated.update({"scope": scope, "target_audience": audience,
                                    "tone_and_style": tone, "approved_by_human": approve_cb})
                    with st.spinner("Saving…"):
                        result = api_call(client.update_requirements, project_id, updated)
                    if result:
                        st.success("✅ Requirements saved.")
                        st.rerun()

            # Agent responsibilities & constraints
            if reqs.get("agent_responsibilities") or reqs.get("constraints"):
                with st.expander("Agent Responsibilities & Constraints"):
                    if reqs.get("agent_responsibilities"):
                        st.markdown("**Responsibilities:**")
                        for r in reqs["agent_responsibilities"]:
                            st.markdown(f"- {r}")
                    if reqs.get("constraints"):
                        st.markdown("**Constraints:**")
                        for c in reqs["constraints"]:
                            st.markdown(f"- {c}")

        # Grounding report
        grounding = p.get("grounding_report")
        if grounding:
            st.markdown("### 🔍 Groundability Guard Report")
            level = grounding.get("readiness_level", "?")
            score_g = grounding.get("evidence_coverage_score", 0)
            icon  = {"sufficient": "🟢", "partial": "🟡", "insufficient": "🔴"}.get(level, "⚪")

            g1, g2, g3 = st.columns(3)
            g1.metric("Readiness", f"{icon} {level.capitalize()}")
            g2.metric("Evidence Coverage", f"{score_g:.0%}")
            g3.metric("Groundable?", "✅ Yes" if grounding.get("is_groundable") else "❌ No")

            with st.expander("Full Grounding Details"):
                sub1, sub2 = st.columns(2)
                with sub1:
                    if grounding.get("supported_requirements"):
                        st.markdown("**✅ Supported:**")
                        for s in grounding["supported_requirements"]:
                            st.markdown(f"- {s}")
                    if grounding.get("missing_information"):
                        st.markdown("**📭 Missing:**")
                        for m in grounding["missing_information"]:
                            st.markdown(f"- {m}")
                with sub2:
                    if grounding.get("unsupported_requirements"):
                        st.markdown("**❌ Unsupported:**")
                        for u in grounding["unsupported_requirements"]:
                            st.markdown(f"- {u}")
                    if grounding.get("recommendations"):
                        st.markdown("**💡 Recommendations:**")
                        for rec in grounding["recommendations"]:
                            st.markdown(f"- {rec}")

    # ════════════════════════════════════════════════════════
    # TAB 3  — BUILD & EVAL
    # ════════════════════════════════════════════════════════
    with tabs[3]:
        can_build = stage in ("requirements_ready", "grounding_checked", "completed")

        # Build panel
        with st.container(border=True):
            st.markdown("### 🏗️ Build, Evaluate & Optimise")
            st.caption("Runs: Agent Generation → Document Indexing → Eval Dataset (≥20 cases) → Baseline Judge → Critic Optimiser (≤3 iterations) → Final Report")

            enable_tournament_build = st.checkbox(
                "🏆 Enable Prompt Tournament (Feature 1)",
                value=st.session_state.get("_pending_tournament", False),
                key="tournament_build_cb",
            )
            if st.button("🚀 Run Build Pipeline", use_container_width=True,
                         disabled=not can_build, type="primary"):
                with st.spinner("⚙️ Factory pipeline running — this takes a few minutes…"):
                    result = api_call(client.build_agent, project_id,
                                      enable_prompt_tournament=enable_tournament_build)
                if result:
                    if result.get("stage") == "completed":
                        st.success("🎉 Build complete! Check the Report tab.")
                        st.balloons()
                    else:
                        st.warning(f"Pipeline finished with stage: {result.get('stage')}")
                    st.rerun()

        if not can_build:
            st.info("Complete Intake & Requirements first.")

        # Eval dataset summary
        ed = p.get("eval_dataset")
        if ed:
            st.markdown("### 📝 Evaluation Dataset")
            counts = {}
            for case in ed.get("cases", []):
                cat = case.get("category", "?")
                counts[cat] = counts.get(cat, 0) + 1

            ec1, ec2, ec3, ec4, ec5 = st.columns(5)
            ec1.metric("Total Cases",        len(ed.get("cases", [])))
            ec2.metric("Answerable",         counts.get("answerable", 0))
            ec3.metric("Out-of-Scope",       counts.get("out_of_scope", 0))
            ec4.metric("Edge Cases",         counts.get("edge_case", 0))
            ec5.metric("Ambiguous",          counts.get("ambiguous", 0))

            with st.expander(f"Browse all {len(ed.get('cases', []))} test cases"):
                for i, case in enumerate(ed.get("cases", []), 1):
                    eb = case.get("expected_behavior", "")
                    eb_badge = (
                        '<span class="forge-badge forge-badge-green">ANSWER</span>' if eb == "answer" else
                        '<span class="forge-badge forge-badge-red">REFUSE</span>'   if eb == "refuse" else
                        '<span class="forge-badge forge-badge-amber">CLARIFY</span>'
                    )
                    with st.expander(f"{i}. [{case.get('category','?').upper()}] {case.get('question','')[:90]}…"):
                        st.markdown(eb_badge, unsafe_allow_html=True)
                        st.markdown(f"**Expected grounding:** {case.get('expected_grounding','')}")
                        st.markdown(f"**Source doc:** `{case.get('source_document','')}`")
                        if case.get("key_facts"):
                            st.caption(f"Key facts: {', '.join(case['key_facts'])}")

        # Scorecards
        scorecards = p.get("scorecards", [])
        if scorecards:
            st.markdown("### 📊 Evaluation Scorecards by Iteration")
            for sc in scorecards:
                label = f"Iteration {sc['iteration']} — Overall: {sc['overall_score']:.1%}"
                with st.expander(label):
                    s1, s2, s3, s4, s5 = st.columns(5)
                    s1.metric("Pass Rate",       f"{sc.get('passed_cases',0)}/{sc.get('total_cases',0)}")
                    s2.metric("Groundedness ↑",  f"{sc.get('groundedness_avg',0):.1%}")
                    s3.metric("Factual Corr. ↑", f"{sc.get('factual_correctness_avg',0):.1%}")
                    s4.metric("Hallucination ↓", f"{sc.get('hallucination_rate',0):.1%}")
                    s5.metric("Refusal Rate",    f"{sc.get('appropriate_refusal_rate',0):.1%}")

                    # Failure explorer
                    failed_results = [jr for jr in sc.get("judge_results", []) if not jr.get("passed")]
                    if failed_results:
                        st.markdown(f"**❌ {len(failed_results)} failed case(s)**")
                        exec_map = {e["case_id"]: e for e in sc.get("case_results", [])}
                        for jr in failed_results[:10]:
                            cid = jr.get("case_id", "")
                            exec_r = exec_map.get(cid, {})
                            with st.expander(f"Case {cid} · {jr.get('failure_category','?')}"):
                                fe1, fe2 = st.columns(2)
                                fe1.markdown(f"**Q:** {exec_r.get('question', '')}")
                                fe1.markdown(f"**Actual answer:**  \n{exec_r.get('actual_answer', '')}")
                                fe2.markdown(f"**Scores:**  \n- Ground: {jr.get('groundedness_score',0):.1%}  \n- Factual: {jr.get('factual_correctness_score',0):.1%}  \n- Refusal: {jr.get('appropriate_refusal_score',0):.1%}")
                                if jr.get("judge_reasoning"):
                                    st.caption(f"Judge reasoning: {jr['judge_reasoning']}")

        # Prompt tournament
        tournament = p.get("prompt_tournament")
        if tournament:
            st.markdown("### 🏆 Prompt Tournament (Feature 1)")
            winner = tournament.get("winner_name", "")
            st.info(f"🥇 **Winner: {winner}** — Score: {tournament.get('winner_score', 0):.1%}  \n{tournament.get('notes', '')}")
            for v in tournament.get("variants", []):
                is_winner = v["variant_name"] == winner
                badge = "🥇 " if is_winner else ""
                with st.container(border=True):
                    tv1, tv2, tv3, tv4 = st.columns([3, 1, 1, 1])
                    tv1.markdown(f"{badge}**{v['variant_name']}**  \n_{v.get('strategy_focus', '')}_")
                    tv2.metric("Score",        f"{v['overall_score']:.1%}")
                    tv3.metric("Hallu. Rate ↓",f"{v['hallucination_rate']:.1%}")
                    tv4.metric("Refusal",      f"{v['appropriate_refusal_rate']:.1%}")
                    if is_winner:
                        with st.expander("Winning System Prompt"):
                            st.code(v.get("system_prompt", ""), language="text")

        # Iteration logs
        logs = p.get("iteration_logs", [])
        if logs:
            st.markdown("### ⚡ Optimisation Iteration Logs")
            for log in logs:
                delta = log.get("delta", 0)
                label = f"Iteration {log['iteration']} · Before: {log['score_before']:.1%} → After: {log['score_after']:.1%} ({delta:+.1%})"
                with st.expander(label):
                    if log.get("diagnosed_issues"):
                        st.markdown("**Diagnosed Issues:**")
                        for issue in log["diagnosed_issues"]:
                            st.markdown(f"- {issue}")
                    if log.get("fixes_applied"):
                        st.markdown("**Fixes Applied:**")
                        for fix in log["fixes_applied"]:
                            st.markdown(f"- **`{fix['target_component']}`**: {fix['change_summary']}")
                    if log.get("stop_reason"):
                        st.caption(f"⏹ Stop reason: {log['stop_reason']}")

        # Baseline comparison — Feature 4
        st.markdown("### 🆚 Baseline Comparison — Feature 4")
        if stage == "completed":
            with st.form("baseline_form"):
                bl_name   = st.text_input("Baseline Name", value="Manual Human Baseline", max_chars=120)
                bl_prompt = st.text_area(
                    "Baseline System Prompt",
                    placeholder="Paste your manually-written system prompt here…",
                    height=120, max_chars=6000,
                )
                if st.form_submit_button("⚔️ Run Comparison", use_container_width=True):
                    if bl_prompt.strip():
                        with st.spinner("Running baseline evaluation…"):
                            comp = api_call(client.compare_baseline, project_id, bl_name, bl_prompt.strip())
                        if comp:
                            st.success("✅ Baseline comparison complete!")
                            render_baseline(comp)
                            st.rerun()
                    else:
                        st.error("Please enter a baseline system prompt.")

            existing_comp = p.get("baseline_comparison")
            if existing_comp:
                st.markdown(f"**Last comparison vs:** `{existing_comp.get('baseline_name', '')}`")
                render_baseline(existing_comp)
        else:
            st.info("Build the agent first (stage: completed) to run a baseline comparison.")

    # ════════════════════════════════════════════════════════
    # TAB 4  — REPORT
    # ════════════════════════════════════════════════════════
    with tabs[4]:
        final_report = p.get("final_report")
        if not final_report:
            st.markdown("""
            <div style="text-align:center; padding:60px 20px; color:#ACA3AA;">
              <div style="font-size:3rem; margin-bottom:12px;">📊</div>
              <div style="font-size:1.1rem; font-weight:600; margin-bottom:8px;">No Report Yet</div>
              <div style="font-size:0.85rem;">Complete the build pipeline to generate the final evaluation report.</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Score trajectory
            scorecards_r = final_report.get("per_iteration_scorecards", [])
            if scorecards_r:
                iters  = [sc["iteration"] for sc in scorecards_r]
                scores = [sc["overall_score"] for sc in scorecards_r]
                hall   = [sc.get("hallucination_rate", 0) for sc in scorecards_r]

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=iters, y=scores,
                    mode="lines+markers+text",
                    name="Overall Score",
                    text=[f"{s:.1%}" for s in scores],
                    textposition="top center",
                    line=dict(color="#B11425", width=3),
                    marker=dict(size=10, color="#B11425"),
                ))
                fig.add_trace(go.Scatter(
                    x=iters, y=hall,
                    mode="lines+markers",
                    name="Hallucination Rate",
                    line=dict(color="#616491", width=2, dash="dot"),
                    marker=dict(size=7, color="#616491"),
                ))
                fig.update_layout(
                    yaxis=dict(tickformat=".0%", range=[0, 1.05]),
                    xaxis=dict(title="Iteration"),
                    legend=dict(orientation="h", y=1.12),
                )
                st.plotly_chart(plotly_dark_fig(fig, 360), use_container_width=True)

            # Key metrics row
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Initial Score", f"{final_report['initial_score']:.1%}")
            r2.metric("Final Score",   f"{final_report['final_score']:.1%}",
                      delta=f"{final_report['final_score'] - final_report['initial_score']:+.1%}")
            r3.metric("Iterations",    len(final_report.get("iteration_logs", [])))
            last_sc2 = scorecards_r[-1] if scorecards_r else {}
            r4.metric("Pass Rate",
                      f"{last_sc2.get('passed_cases',0)}/{last_sc2.get('total_cases',0)}")

            # Failure breakdown pie
            if last_sc2.get("failure_breakdown"):
                fb = {k: v for k, v in last_sc2["failure_breakdown"].items() if v > 0}
                if fb:
                    fig2 = go.Figure(data=[go.Pie(
                        labels=list(fb.keys()),
                        values=list(fb.values()),
                        hole=0.5,
                        marker=dict(colors=["#B11425", "#5C2A57", "#1C0D56", "#616491", "#5D041C"]),
                    )])
                    fig2.update_layout(title="Failure Category Breakdown (Final Iteration)")
                    st.plotly_chart(plotly_dark_fig(fig2, 320), use_container_width=True)

            # Remaining failures
            remaining = final_report.get("remaining_failures", [])
            if remaining:
                st.markdown(f"#### ❌ Remaining Failures ({len(remaining)})")
                for rf in remaining[:20]:
                    with st.expander(f"{rf.get('case_id','?')} · {rf.get('failure_category','?')} — {rf.get('question','')[:70]}…"):
                        rfc1, rfc2 = st.columns(2)
                        rfc1.markdown(f"**Actual answer:**  \n{rf.get('actual_answer','—')}")
                        rfc2.markdown(f"**Failure category:** `{rf.get('failure_category','?')}`  \n**Judge reasoning:** {rf.get('judge_reasoning','—')}")

            # Improvement history
            ih = final_report.get("improvement_history", [])
            if ih:
                with st.expander("📜 Improvement History"):
                    for entry in ih:
                        st.markdown(f"- {entry}")

            # Export
            st.markdown("#### 📥 Export")
            ec1, ec2 = st.columns(2)
            with ec1:
                if st.button("⬇️ Markdown Report", use_container_width=True):
                    md = api_call(client.export_markdown, project_id)
                    if md:
                        st.download_button(
                            "💾 Save .md",
                            data=md,
                            file_name=f"forgeai_{project_id}_report.md",
                            mime="text/markdown",
                        )
            with ec2:
                import json as _json
                st.download_button(
                    "💾 JSON Report",
                    data=_json.dumps(final_report, indent=2, default=str),
                    file_name=f"forgeai_{project_id}_report.json",
                    mime="application/json",
                )

            # Keep the full generated artifact set available from the Reports tab.
            artifact_labels = {
                "requirements": "Requirements",
                "agent_definition": "Agent Definition",
                "eval_dataset": "Evaluation Dataset",
                "iteration_logs": "Iteration Logs",
                "scorecards": "Scorecards",
            }
            available_artifacts = [
                (key, label, p.get(key))
                for key, label in artifact_labels.items()
                if p.get(key) is not None
            ]
            if available_artifacts:
                st.markdown("#### Generated artifacts")
                artifact_cols = st.columns(min(3, len(available_artifacts)))
                for index, (key, label, artifact) in enumerate(available_artifacts):
                    with artifact_cols[index % len(artifact_cols)]:
                        st.download_button(
                            f"⬇️ {label} JSON",
                            data=_json.dumps(artifact, indent=2, default=str),
                            file_name=f"forgeai_{project_id}_{key}.json",
                            mime="application/json",
                            key=f"download_{project_id}_{key}",
                            use_container_width=True,
                        )

    # ════════════════════════════════════════════════════════
    # TAB 5  — REGRESSION
    # ════════════════════════════════════════════════════════
    with tabs[5]:
        st.markdown("### 🔁 Regression Testing — Feature 5")
        st.caption("After updating documents, run this to detect which previously passing tests now fail.")

        can_regress = bool(p.get("agent_definition") and p.get("eval_dataset") and p.get("scorecards"))

        if st.button("🧪 Run Regression Test", use_container_width=True,
                     disabled=not can_regress, type="primary"):
            with st.spinner("Re-indexing documents and re-running eval dataset…"):
                reg = api_call(client.regression_test, project_id)
            if reg:
                st.success("✅ Regression test complete!")
                render_regression(reg)
                st.rerun()

        reg_reports = p.get("regression_reports", [])
        if reg_reports:
            st.markdown(f"### Previous Reports ({len(reg_reports)})")
            for i, reg in enumerate(reversed(reg_reports)):
                label = f"Report {len(reg_reports)-i} · {reg.get('checked_at','')[:19].replace('T',' ')} UTC"
                with st.expander(label):
                    render_regression(reg)
        elif not can_regress:
            st.info("Build an agent (and generate a scorecard) before running regression tests.")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CHAT
# ─────────────────────────────────────────────────────────────────────────────

elif page_name == "Chat":
    st.markdown('<div class="fade-up"><h2>💬 Chat with Agent</h2></div>', unsafe_allow_html=True)
    client = get_client()

    projects = api_call(client.list_projects) or []
    completed_agents = [p for p in projects if p.get("stage") == "completed" and p.get("agent_definition")]

    if not completed_agents:
        st.markdown("""
        <div style="text-align:center; padding:80px 20px; color:#ACA3AA;">
          <div style="font-size:3rem; margin-bottom:14px;">🤖</div>
          <div style="font-size:1.1rem; font-weight:600; margin-bottom:8px;">No agents ready yet</div>
          <div style="font-size:0.85rem;">Build and complete an agent first via <strong>📂 Project Detail → 🏗️ Build & Eval</strong>.</div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    agent_map = {f"{p['name']} · {p['project_id']}": p["project_id"] for p in completed_agents}
    sel = st.selectbox("Select Agent", list(agent_map.keys()), label_visibility="collapsed")
    project_id = agent_map[sel]

    p_chat: Optional[Dict] = api_call(client.get_project, project_id)
    if not p_chat:
        st.stop()

    # Agent info banner
    ad = p_chat.get("agent_definition", {})
    if ad:
        with st.expander("Agent Details", expanded=False):
            st.markdown(f"**{ad.get('description', '')}**")
            active_tools = [t["tool_name"] for t in ad.get("selected_tools", []) if t.get("selected")]
            st.caption(f"Model: `{ad.get('model_config_spec', {}).get('model_name', '')}` · Tools: {', '.join(active_tools) if active_tools else 'None'}")
            st.caption(f"Top-K: {ad.get('retrieval', {}).get('top_k', '')} · Sim threshold: {ad.get('retrieval', {}).get('similarity_threshold', '')}")

    # Chat history
    chat_history = p_chat.get("chat_history", [])
    if not chat_history:
        st.markdown("""
        <div style="text-align:center; padding:40px 20px; color:#ACA3AA;">
          <div style="font-size:2rem; margin-bottom:8px;">💬</div>
          <div>Start a conversation below. The agent answers from its uploaded knowledge documents.</div>
        </div>
        """, unsafe_allow_html=True)

    for msg in chat_history:
        role = msg.get("role", "user")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if msg.get("citations"):
                st.caption(f"📎 Sources: **{', '.join(msg['citations'])}**")
            if msg.get("refused"):
                st.markdown('<span class="forge-badge forge-badge-red">REFUSED — insufficient grounding</span>', unsafe_allow_html=True)
            if msg.get("tool_calls"):
                with st.expander("🔧 Tool Calls"):
                    for tc in msg["tool_calls"]:
                        st.code(f"{tc['tool_name']}({tc.get('arguments', {})})\n→ {tc.get('output', '')}")

    # Input
    if user_input := st.chat_input("Ask the agent a question…"):
        with st.chat_message("user"):
            st.markdown(user_input)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating…"):
                resp = api_call(client.chat, project_id, user_input)
            if resp:
                st.markdown(resp.get("answer", ""))
                if resp.get("citations"):
                    st.caption(f"📎 Sources: **{', '.join(resp['citations'])}**")
                if resp.get("refused"):
                    st.markdown('<span class="forge-badge forge-badge-red">REFUSED — insufficient grounding</span>', unsafe_allow_html=True)
                if resp.get("tool_calls"):
                    with st.expander("🔧 Tool Calls"):
                        for tc in resp["tool_calls"]:
                            st.code(f"{tc['tool_name']}\n→ {tc.get('output', '')}")
                latency = resp.get("retrieval_latency_ms", 0) + resp.get("generation_latency_ms", 0)
                st.caption(f"⏱ {latency:.0f}ms")
        st.rerun()

    # Controls
    ctrl1, ctrl2 = st.columns([1, 5])
    with ctrl1:
        if chat_history and st.button("🗑️ Clear Chat", use_container_width=True):
            result = api_call(client.clear_chat, project_id)
            if result is not None:
                st.success("Cleared.")
                st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────

elif page_name == "Analytics":
    st.markdown('<div class="fade-up"><h2>📊 Analytics</h2></div>', unsafe_allow_html=True)
    client = get_client()

    projects = api_call(client.list_projects) or []
    stats    = api_call(client.stats) or {}

    if not projects:
        st.info("No projects to analyse yet.")
        st.stop()

    total     = stats.get("total_projects", len(projects))
    completed = stats.get("completed_agents", sum(1 for p in projects if p.get("stage") == "completed"))
    avg_score = stats.get("avg_final_score", 0)
    llm_calls = stats.get("total_llm_calls", 0)
    tot_cost  = stats.get("total_cost_usd", 0)

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total Projects",    total)
    mc2.metric("Completed",         completed)
    mc3.metric("Avg Final Score",   f"{avg_score:.1%}" if avg_score else "—")
    mc4.metric("Total LLM Calls",   llm_calls if llm_calls else "—")
    mc5.metric("Est. Total Cost",   f"${tot_cost:.4f}" if tot_cost else "—")

    # Stage distribution
    stage_counts: Dict[str, int] = {}
    for p in projects:
        s = p.get("stage", "created")
        stage_counts[s] = stage_counts.get(s, 0) + 1

    fig_stage = go.Figure(data=[go.Bar(
        x=[STAGE_LABELS.get(k, k) for k in stage_counts],
        y=list(stage_counts.values()),
        marker=dict(
            color=list(stage_counts.values()),
            colorscale=[[0, "#1C0D56"], [0.5, "#5C2A57"], [1, "#B11425"]],
        ),
    )])
    fig_stage.update_layout(xaxis_title="Stage", yaxis_title="Count", title="Projects by Stage")
    st.plotly_chart(plotly_dark_fig(fig_stage, 320), use_container_width=True)

    # Score comparison for completed agents
    completed_agents = [p for p in projects if p.get("final_report")]
    if completed_agents:
        names   = [p["name"][:25] for p in completed_agents]
        init_sc = [p["final_report"]["initial_score"] for p in completed_agents]
        final_sc= [p["final_report"]["final_score"]   for p in completed_agents]

        fig_scores = go.Figure()
        fig_scores.add_trace(go.Bar(name="Initial", x=names, y=init_sc, marker_color="#5C2A57"))
        fig_scores.add_trace(go.Bar(name="Final",   x=names, y=final_sc, marker_color="#B11425"))
        fig_scores.update_layout(
            barmode="group",
            yaxis=dict(tickformat=".0%", range=[0, 1], title="Score"),
            xaxis=dict(title="Agent"),
            title="Initial vs Final Score by Agent",
        )
        st.plotly_chart(plotly_dark_fig(fig_scores, 340), use_container_width=True)

    # Data table
    st.markdown("### All Projects")
    rows = []
    for p in projects:
        fr = p.get("final_report")
        rows.append({
            "Name":        p["name"],
            "Stage":       STAGE_LABELS.get(p.get("stage", "created"), p.get("stage", "")),
            "Version":     p.get("version", 1),
            "Final Score": f"{fr['final_score']:.1%}" if fr else "—",
            "Init Score":  f"{fr['initial_score']:.1%}" if fr else "—",
            "Docs":        len(p.get("documents", [])),
            "LLM Calls":   p.get("usage_metrics", {}).get("total_llm_calls", 0),
            "Est. Cost":   f"${p.get('usage_metrics', {}).get('estimated_cost_usd', 0):.4f}",
            "Project ID":  p["project_id"],
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)
