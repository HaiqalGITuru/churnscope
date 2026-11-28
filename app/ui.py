"""Shared look-and-feel, data loading and components."""
import base64
import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CAMPAIGN_DEFAULTS, CAMPAIGN_JSON, CLEAN_CSV, EDA_JSON, IMPORTANCE_JSON, METRICS_JSON, SCORED_CSV

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"
APP_NAME = "ChurnScope"
APP_VERSION = "1.0.0"

TEAL, TEAL_D, CORAL, AMBER, GREEN = "#0E7C7B", "#0B4F5C", "#FF7A59", "#F2A93B", "#2E9E6A"
INK, MUTED, LINE, BG = "#17252A", "#5B6B7A", "#DCE7E7", "#F4F8F8"
RISK_COLORS = {"High": CORAL, "Medium": AMBER, "Low": "#8FB8B7"}
MODEL_COLORS = {"Logistic Regression": TEAL, "Random Forest": "#56A3A6", "Gradient Boosting": "#A3CFCD",
                "Baseline (contract type only)": "#B8C4C8"}

CSS = f"""
<style>
  .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
  h1, h2, h3, h4 {{ color: {TEAL_D}; letter-spacing: -0.01em; }}
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ color: #9CC9C8; }}
  [data-testid="stSidebar"] a {{ color: #FFB199; }}
  [data-testid="stSidebarLogo"] {{ height: 46px; max-width: 100%; }}
  [data-testid="stSidebarHeader"] {{ padding-bottom: 1.2rem; }}
  [data-testid="stNavSectionHeader"] {{ color: #FFB199 !important; font-weight: 700; letter-spacing: .06em; }}

  .hero {{ background: linear-gradient(120deg, {TEAL_D} 0%, {TEAL} 100%); border-radius: 18px;
          padding: 28px 32px; margin-bottom: 22px; color: #fff; display: flex; align-items: center; gap: 22px;
          position: relative; overflow: hidden; }}
  .hero::after {{ content: ""; position: absolute; right: -50px; bottom: -80px; width: 240px; height: 240px;
                 border-radius: 50%; background: radial-gradient(circle, rgba(255,122,89,.35), transparent 70%); }}
  .hero img {{ width: 68px; height: 68px; border-radius: 16px; box-shadow: 0 6px 18px rgba(0,0,0,.25); }}
  .hero h1 {{ color: #fff; margin: 0; font-size: 1.85rem; padding: 0; }}
  .hero p {{ color: #D8EEEE; margin: 6px 0 0; font-size: .98rem; max-width: 860px; }}
  .hero .tag {{ display:inline-block; background: rgba(255,122,89,.2); color: #FFD2C4; border: 1px solid rgba(255,177,153,.5);
               border-radius: 999px; padding: 1px 10px; font-size: .75rem; font-weight: 700; letter-spacing: .05em;
               margin-bottom: 6px; }}

  .kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px; height: 100%;
         box-shadow: 0 1px 2px rgba(16,24,40,.04); border-left: 5px solid var(--accent); }}
  .kpi .label {{ color: {MUTED}; font-size: .8rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .value {{ color: {TEAL_D}; font-size: 1.95rem; white-space: nowrap; font-weight: 800; line-height: 1.15; margin-top: 4px; }}
  .kpi .value .unit {{ font-size: 1rem; font-weight: 600; color: {MUTED}; margin-left: 2px; }}
  .kpi .sub {{ color: {MUTED}; font-size: .85rem; margin-top: 2px; }}

  .callout {{ background: #FFF3EE; border: 1px solid #FFD2C4; border-left: 5px solid {CORAL}; border-radius: 12px;
             padding: 14px 16px; color: {INK}; font-size: .95rem; }}
  .callout.teal {{ background: #E8F4F4; border-color: #BFE0DF; border-left-color: {TEAL}; }}
  .big {{ font-size: 1.45rem; font-weight: 800; color: {TEAL_D}; }}
  .pill {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
          color: #fff; vertical-align: middle; }}
  .bar {{ display:flex; align-items:center; gap:8px; margin: 5px 0; font-size: .88rem; }}
  .bar .name {{ width: 42%; color: {INK}; }}
  .bar .val {{ width: 18%; color: {MUTED}; font-size: .8rem; }}
  .bar .track {{ flex: 1; position: relative; height: 10px; background: #EEF4F4; border-radius: 6px; }}
  .bar .track > div {{ position: absolute; top: 0; height: 100%; border-radius: 6px; }}
  .bar .track .mid {{ position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background:#9DB; }}
  .check {{ display:flex; gap:10px; padding: 9px 0; border-bottom: 1px solid {LINE}; }}
  .check:last-child {{ border-bottom: none; }}
  .check small {{ color: {MUTED}; }}
  .footer {{ color: {MUTED}; font-size: .8rem; text-align: center; margin-top: 36px; }}
</style>
"""


@st.cache_data
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def scored() -> pd.DataFrame:
    return pd.read_csv(SCORED_CSV)


@st.cache_data
def clean() -> pd.DataFrame:
    return pd.read_csv(CLEAN_CSV)


def eda():
    return load_json(EDA_JSON)


def metrics():
    return load_json(METRICS_JSON)


def importance():
    return load_json(IMPORTANCE_JSON)


def campaign():
    return load_json(CAMPAIGN_JSON)


def risk_band(p: float) -> str:
    return "High" if p >= 0.5 else ("Medium" if p >= 0.25 else "Low")


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def assumptions_from_state() -> dict:
    """Campaign assumptions chosen on the simulator page (kept across pages), else the defaults."""
    return {**CAMPAIGN_DEFAULTS, **st.session_state.get("assumptions", {})}


@st.cache_data
def icon_uri() -> str:
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / "logo_icon.svg").read_bytes()).decode()


def hero(title: str, subtitle: str, tag: str = "") -> None:
    t = f'<div class="tag">{escape(tag)}</div>' if tag else ""
    st.markdown(f"""<div class="hero"><img src="{icon_uri()}" alt="{APP_NAME} logo"/>
      <div>{t}<h1>{escape(title)}</h1><p>{subtitle}</p></div></div>""", unsafe_allow_html=True)


def kpi(col, label, value, sub, accent=TEAL, unit: str = "") -> None:
    unit_html = f'<span class="unit">{escape(unit)}</span>' if unit else ""
    col.markdown(f"""<div class="kpi" style="--accent:{accent}"><div class="label">{escape(label)}</div>
      <div class="value">{escape(value)}{unit_html}</div><div class="sub">{escape(sub)}</div></div>""", unsafe_allow_html=True)


def pill(text: str, color: str) -> str:
    return f'<span class="pill" style="background:{color}">{escape(text)}</span>'


def check_row(ok: bool, title: str, detail: str) -> str:
    return (f'<div class="check"><div>{"✅" if ok else "⚠️"}</div><div><b>{escape(title)}</b><br>'
            f'<small>{detail}</small></div></div>')


def style_fig(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13), showlegend=legend,
                      hoverlabel=dict(bgcolor="#fff", font_color=INK),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(gridcolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    return fig


def chart(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def contribution_bars(expl: pd.DataFrame, top: int = 8) -> str:
    rows = expl.head(top)
    scale = max(rows["contribution"].abs().max(), 0.5)
    html = ""
    for _, r in rows.iterrows():
        w = abs(r["contribution"]) / scale * 50
        left = 50 if r["contribution"] >= 0 else 50 - w
        color = CORAL if r["contribution"] >= 0 else TEAL
        html += (f'<div class="bar"><div class="name">{escape(r["label"])}</div>'
                 f'<div class="val">{escape(str(r["value"]))[:18]}</div><div class="track"><div class="mid"></div>'
                 f'<div style="left:{left:.1f}%;width:{w:.1f}%;background:{color}"></div></div></div>')
    return html


def footer() -> None:
    st.markdown(f'<div class="footer">{APP_NAME} v{APP_VERSION} · Data: IBM Telco Customer Churn sample '
                '(Apache 2.0, fictional customers) · Portfolio project. Money values in USD, as in the dataset.</div>',
                unsafe_allow_html=True)
