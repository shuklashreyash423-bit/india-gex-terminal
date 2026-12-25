"""
Equity Derivatives & Dealer Positioning Terminal
------------------------------------------------
3-tab dark terminal for NIFTY, BANKNIFTY, and FINNIFTY built on
quant_engine.py, collector.py, SQLite, Plotly & Kaleido.

Run:
    streamlit run terminal.py
"""

from __future__ import annotations

import contextlib
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from collector import (
    DEFAULT_DB_PATH,
    fetch_india_vix,
    fetch_raw_option_chain,
    init_db,
    load_last_nonzero_iv_map,
    save_analysis,
)
from quant_engine import (
    DEFAULT_SYMBOLS,
    IST,
    LOT_SIZES,
    RISK_FREE_RATE,
    YF_INDEX_MAP,
    analyze_option_chain,
    calc_expected_moves,
    compute_vol_surface_df,
    extract_expiries,
    is_market_open,
    now_ist,
)

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover
    st_autorefresh = None

# ---------------------------------------------------------------------------
# Refined Slate-Dark Palette (Koyfin / Bloomberg inspired)
# ---------------------------------------------------------------------------
NSE_HOLIDAYS_2026: Dict[str, str] = {
    "2026-01-26": "REPUBLIC DAY",
    "2026-03-03": "HOLI",
    "2026-03-26": "SHRI RAM NAVAMI",
    "2026-03-31": "SHRI MAHAVIR JAYANTI",
    "2026-04-03": "GOOD FRIDAY",
    "2026-04-14": "DR. AMBEDKAR JAYANTI",
    "2026-05-01": "MAHARASHTRA DAY",
    "2026-05-28": "BAKRI ID",
    "2026-06-26": "MUHARRAM",
    "2026-09-14": "GANESH CHATURTHI",
    "2026-10-02": "GANDHI JAYANTI",
    "2026-10-20": "DUSSEHRA",
    "2026-11-10": "DIWALI BALIPRATIPADA",
    "2026-11-24": "GURUNANAK JAYANTI",
    "2026-12-25": "CHRISTMAS",
}


def get_market_status(dt: Optional[Any] = None) -> Tuple[bool, str]:
    """Return (is_open, label) with real NSE holiday, weekend, and session checks."""
    from datetime import time as dtime
    cur = dt or now_ist()
    date_key = cur.strftime("%Y-%m-%d")
    if date_key in NSE_HOLIDAYS_2026:
        return False, f"CLOSED · {NSE_HOLIDAYS_2026[date_key]}"
    if cur.weekday() >= 5:
        return False, "CLOSED · WEEKEND"
    t = cur.time()
    if t < dtime(9, 15):
        return False, "CLOSED · PRE-MARKET"
    if t > dtime(15, 30):
        return False, "CLOSED · POST-MARKET"
    return True, "LIVE · NSE OPEN"


FAVICON_SVG = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='6' fill='%2311161f' stroke='%231f2937' stroke-width='2'/%3E"
    "%3Crect x='6' y='18' width='4' height='8' rx='1' fill='%23ef4444'/%3E"
    "%3Crect x='14' y='12' width='4' height='14' rx='1' fill='%2360a5fa'/%3E"
    "%3Crect x='22' y='6' width='4' height='20' rx='1' fill='%2310b981'/%3E"
    "%3C/svg%3E"
)

BRAND_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 32 32" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" style="display:block;flex-shrink:0;">'
    '<rect width="32" height="32" rx="6" fill="#151c27" stroke="#1f2937" stroke-width="1.5"/>'
    '<rect x="6.5" y="18" width="4.2" height="8" rx="1" fill="#ef4444"/>'
    '<rect x="13.9" y="12" width="4.2" height="14" rx="1" fill="#60a5fa"/>'
    '<rect x="21.3" y="6" width="4.2" height="20" rx="1" fill="#10b981"/>'
    '</svg>'
)
BG_VOID = "#0a0e14"
CARD_BG = "#11161f"
CARD_ALT = "#151c27"
BORDER = "#1f2937"
GRID_LINE = "#18202c"
TEXT_MAIN = "#e5e7eb"
TEXT_MUTED = "#6b7280"
BULL = "#10b981"
BULL_BRIGHT = "#10b981"
BEAR = "#ef4444"
BEAR_BRIGHT = "#ef4444"
AMBER = "#d97706"
CYAN = "#60a5fa"
VIOLET = "#818cf8"
WHITE = "#f3f4f6"

SCANNER_ASSETS: List[Tuple[str, str]] = [
    ("NIFTY", "^NSEI"),
    ("BANKNIFTY", "^NSEBANK"),
    ("FINNIFTY", "NIFTY_FIN_SERVICE.NS"),
    ("INDIA VIX", "^INDIAVIX"),
    ("HDFCBANK", "HDFCBANK.NS"),
    ("ICICIBANK", "ICICIBANK.NS"),
    ("RELIANCE", "RELIANCE.NS"),
    ("INFY", "INFY.NS"),
    ("TCS", "TCS.NS"),
]

st.set_page_config(
    page_title="GEX TERMINAL",
    page_icon=FAVICON_SVG,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Clean, Consistent Terminal Grid CSS
# ---------------------------------------------------------------------------
TERMINAL_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {{
    --bg: {BG_VOID};
    --card: {CARD_BG};
    --card-alt: {CARD_ALT};
    --border: #1e2329;
    --text: {TEXT_MAIN};
    --muted: {TEXT_MUTED};
    --bull: {BULL_BRIGHT};
    --bear: {BEAR_BRIGHT};
    --amber: {AMBER};
    --accent: {CYAN};
}}

/* Typography scoped strictly to text containers */
html, body, .stApp,
.stMarkdown p, .stMarkdown span, .stMarkdown li,
h1, h2, h3, h4, table, th, td, input, textarea,
.brand-row, .brand-row span, .ticker-strip, .ticker-strip div,
.regime-bar, .regime-bar span, .phdr, .phdr span,
.itbl, .itbl th, .itbl td, .tick-val, .tick-lbl, .tick-sub, .sb-hdr {{
    font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
    font-variant-numeric: tabular-nums;
    -webkit-font-smoothing: antialiased;
}}

/* Preserve Streamlit Material Symbols icons */
span[data-testid="stIconMaterial"],
.material-symbols-rounded,
.material-symbols-outlined,
.material-icons,
button[kind="header"] span,
[data-testid="stExpanderToggleIcon"],
[data-testid="collapsedControl"] span,
[data-testid="stSidebarCollapseButton"] span {{
    font-family: "Material Symbols Rounded", "Material Icons" !important;
    font-variant-numeric: normal !important;
}}

.stApp {{
    background-color: {BG_VOID} !important;
    color: {TEXT_MAIN} !important;
}}

/* Hide Streamlit chrome cleanly while keeping sidebar expand button usable */
#MainMenu, footer, [data-testid="stFooter"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stToolbar"] {{
    visibility: hidden !important;
    display: none !important;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 2rem !important;
}}

/* Global container reset */
.block-container {{
    padding: 0.6rem 0.8rem 0.8rem 0.8rem !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}}
div[data-testid="stHorizontalBlock"] {{
    gap: 8px !important;
}}
div[data-testid="stVerticalBlock"] {{
    gap: 6px !important;
}}

/* Identical panel cards (st.container(border=True, height=520)) */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: {CARD_BG} !important;
    border: 1px solid #1e2329 !important;
    border-radius: 4px !important;
    padding: 10px 12px !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background-color: {CARD_BG} !important;
    border-right: 1px solid #1e2329 !important;
    width: 268px !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding: 0.8rem !important;
}}

/* Dark scrollbar */
::-webkit-scrollbar {{
    width: 5px;
    height: 5px;
}}
::-webkit-scrollbar-track {{
    background: {BG_VOID};
}}
::-webkit-scrollbar-thumb {{
    background: #252c36;
    border-radius: 3px;
}}

/* Inputs & buttons */
div[data-baseweb="select"] > div, input[type="number"], input[type="text"] {{
    background-color: {CARD_ALT} !important;
    border: 1px solid #1e2329 !important;
    color: {TEXT_MAIN} !important;
    font-size: 11px !important;
    border-radius: 4px !important;
}}
.stButton > button {{
    background-color: {CARD_ALT} !important;
    color: {TEXT_MAIN} !important;
    border: 1px solid #1e2329 !important;
    border-radius: 4px !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    padding: 0.3rem 0.6rem !important;
    width: 100%;
}}
.stButton > button:hover {{
    border-color: {CYAN} !important;
    color: {CYAN} !important;
}}

/* Clean underline tab bar */
div[data-testid="stTabs"] [role="tablist"] {{
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid #1e2329 !important;
    border-radius: 0 !important;
    padding: 0 !important;
    gap: 18px !important;
    margin-bottom: 8px !important;
}}
div[data-testid="stTabs"] button[role="tab"] {{
    font-size: 10.5px !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    color: {TEXT_MUTED} !important;
    padding: 5px 2px 6px 2px !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    background: transparent !important;
}}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: {CYAN} !important;
    border-bottom: 2px solid {CYAN} !important;
}}
div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
div[data-testid="stTabs"] [data-baseweb="tab-border"] {{
    display: none !important;
}}

/* Single-row Strike Matrix filter pills (no wrap, no circles) */
div[data-testid="stRadio"] > div,
div[role="radiogroup"] {{
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 4px !important;
    overflow-x: auto !important;
}}
div[data-testid="stRadio"] label,
div[role="radiogroup"] label {{
    background-color: {CARD_ALT} !important;
    border: 1px solid #1e2329 !important;
    border-radius: 3px !important;
    padding: 2px 6px !important;
    margin: 0 !important;
    font-size: 10px !important;
    line-height: 1.25 !important;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
    color: {TEXT_MUTED} !important;
    cursor: pointer !important;
    min-height: 0 !important;
}}
div[data-testid="stRadio"] label:has(input:checked),
div[role="radiogroup"] label:has(input:checked) {{
    border-color: {CYAN} !important;
    color: {CYAN} !important;
    background-color: rgba(96, 165, 250, 0.12) !important;
}}
div[data-testid="stRadio"] label p,
div[role="radiogroup"] label p {{
    font-size: 10px !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
    margin: 0 !important;
}}
div[data-testid="stRadio"] label > div:first-child,
div[data-testid="stRadio"] label input[type="radio"],
div[role="radiogroup"] label > div:first-child {{
    display: none !important;
}}

/* Top brand bar, KPI strip, regime bar */
.brand-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: {CARD_BG};
    border: 1px solid #1e2329;
    border-radius: 4px;
    padding: 8px 12px;
    margin-bottom: 6px;
    box-sizing: border-box;
}}
.brand-left {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}}
.brand-title {{
    font-weight: 600;
    color: {WHITE};
    letter-spacing: 0.06em;
    font-size: 12px;
}}
.brand-meta {{
    color: {TEXT_MUTED};
    font-size: 10px;
    padding-left: 8px;
    border-left: 1px solid #1e2329;
    white-space: nowrap;
}}
.badge {{
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 3px;
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
}}
.b-live {{ background: rgba(16,185,129,0.12); color: {BULL}; border: 1px solid rgba(16,185,129,0.35); }}
.b-closed {{ background: rgba(217,119,6,0.12); color: {AMBER}; border: 1px solid rgba(217,119,6,0.35); }}

.ticker-strip {{
    display: grid;
    grid-template-columns: repeat(8, 1fr);
    gap: 6px;
    margin-bottom: 6px;
}}
.tick-cell {{
    background: {CARD_BG};
    border: 1px solid #1e2329;
    border-radius: 4px;
    padding: 8px 10px;
    min-width: 0;
    box-sizing: border-box;
}}
.tick-lbl {{
    font-size: 8.5px;
    color: {TEXT_MUTED};
    letter-spacing: 0.07em;
    text-transform: uppercase;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.tick-val {{
    font-size: 15px;
    font-weight: 700;
    line-height: 1.25;
    color: {WHITE};
    white-space: nowrap;
}}
.tick-sub {{
    font-size: 9px;
    color: {TEXT_MUTED};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}

.regime-bar {{
    background: {CARD_BG};
    border: 1px solid #1e2329;
    border-left: 3px solid {AMBER};
    border-radius: 4px;
    padding: 6px 12px;
    margin-bottom: 6px;
    font-size: 10.5px;
    color: #cbd5e1;
    box-sizing: border-box;
}}
.regime-bar.bull-bar {{ border-left-color: {BULL}; }}
.regime-bar.bear-bar {{ border-left-color: {BEAR}; }}

/* Uniform panel header & compact tables */
.phdr {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 6px;
    margin-bottom: 4px;
    border-bottom: 1px solid #1e2329;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {TEXT_MAIN};
}}
.phdr span.tag {{
    color: {TEXT_MUTED};
    font-size: 9px;
    font-weight: 500;
}}

.itbl-wrap {{
    background: {BG_VOID};
    border: 1px solid #1e2329;
    border-radius: 3px;
    overflow-x: auto;
    overflow-y: auto;
    box-sizing: border-box;
}}
.itbl {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10px;
    color: {TEXT_MAIN};
}}
.itbl thead th {{
    position: sticky;
    top: 0;
    background: {CARD_ALT};
    color: {TEXT_MUTED};
    font-size: 8.5px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 5px 6px;
    border-bottom: 1px solid #1e2329;
    text-align: right;
    white-space: nowrap;
}}
.itbl thead th:first-child {{ text-align: left; }}
.itbl tbody td {{
    padding: 5px 6px;
    border-bottom: 1px solid #161b22;
    text-align: right;
    white-space: nowrap;
}}
.itbl tbody td:first-child {{ text-align: left; font-weight: 600; }}
.itbl tbody tr:hover td {{ background: rgba(30, 41, 59, 0.35); }}

.pos {{ color: {BULL} !important; }}
.neg {{ color: {BEAR} !important; }}
.amb {{ color: {AMBER} !important; }}
.cyn {{ color: {CYAN} !important; }}
.vio {{ color: {VIOLET} !important; }}
.mut {{ color: {TEXT_MUTED} !important; }}

.empty-card {{
    background: {BG_VOID};
    border: 1px dashed #1e2329;
    border-radius: 4px;
    padding: 16px;
    text-align: center;
    color: {TEXT_MUTED};
    font-size: 10.5px;
}}
.sb-hdr {{
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: {TEXT_MAIN};
    border-left: 2.5px solid {CYAN};
    padding-left: 8px;
    margin: 4px 0 8px 0;
}}
.subcard {{
    background: {BG_VOID};
    border: 1px solid #1e2329;
    border-radius: 3px;
    padding: 8px 10px;
    box-sizing: border-box;
}}

/* Bloomberg / CNBC-style continuously scrolling option ticker tape */
@keyframes marqueeTape {{
    0%   {{ transform: translateX(0%); }}
    100% {{ transform: translateX(-50%); }}
}}
.ticker-tape-wrap {{
    position: relative;
    width: 100%;
    height: 28px;
    line-height: 28px;
    overflow: hidden;
    background: #0b0e11;
    border-top: 1px solid #1e2329;
    border-bottom: 1px solid #1e2329;
    margin-bottom: 6px;
    box-sizing: border-box;
    white-space: nowrap;
    font-family: 'JetBrains Mono', 'Consolas', 'Courier New', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11px;
}}
.ticker-tape-track {{
    display: inline-flex;
    align-items: center;
    width: max-content;
    animation: marqueeTape 120s linear infinite;
    will-change: transform;
}}
.ticker-tape-wrap:hover .ticker-tape-track {{
    animation-play-state: paused;
}}
.tt-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 0 10px;
    color: #d1d5db;
    white-space: nowrap;
}}
.tt-lbl {{
    color: #94a3b8;
    font-weight: 600;
}}
.tt-up {{
    color: #0ecb81;
    font-weight: 600;
}}
.tt-dn {{
    color: #f6465d;
    font-weight: 600;
}}
.tt-meta {{
    color: #6b7280;
    font-size: 10px;
}}
.tt-sep {{
    color: #2b3139;
    font-weight: 400;
    user-select: none;
}}
</style>
"""
st.markdown(TERMINAL_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Formatting & Layout Helpers
# ---------------------------------------------------------------------------
def _base_layout(height: int = 240, margin: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    return dict(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=BG_VOID,
        height=height,
        margin=margin or dict(l=46, r=12, t=22, b=24),
        font=dict(family="JetBrains Mono, Consolas, monospace", size=9.5, color=TEXT_MAIN),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#334155", font=dict(family="JetBrains Mono, Consolas, monospace", size=10, color=WHITE)),
        xaxis=dict(gridcolor=GRID_LINE, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=8.5, color=TEXT_MUTED)),
        yaxis=dict(gridcolor=GRID_LINE, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=8.5, color=TEXT_MUTED)),
    )


def _fmt_oi(val: float | int) -> str:
    v = float(val)
    av = abs(v)
    if av >= 1e7:
        return f"{v / 1e7:.2f}Cr"
    if av >= 1e5:
        return f"{v / 1e5:.2f}L"
    if av >= 1e3:
        return f"{v / 1e3:.1f}K"
    return f"{int(round(v))}"


def _arrow(close_v: float, open_v: float) -> Tuple[str, str]:
    if not (math.isfinite(close_v) and math.isfinite(open_v)):
        return "—", "mut"
    if close_v > open_v:
        return "▲", "pos"
    if close_v < open_v:
        return "▼", "neg"
    return "—", "mut"


# ---------------------------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------------------------
@st.cache_data(ttl=120, show_spinner=False)
def load_vix() -> float:
    return fetch_india_vix()


@st.cache_data(ttl=120, show_spinner=False)
def load_chain(symbol: str) -> Dict[str, Any]:
    return fetch_raw_option_chain(symbol)


@st.cache_data(ttl=90, show_spinner=False)
def load_scanner(india_vix: float) -> Tuple[pd.DataFrame, str]:
    """Cross-market regime scanner with 5m/15m/1h momentum, Day %, and RV vs IV spread."""
    rows: List[Dict[str, Any]] = []
    latest_ts = ""

    for label, yf_sym in SCANNER_ASSETS:
        r: Dict[str, Any] = {
            "symbol": label,
            "ltp": np.nan,
            "day_pct": np.nan,
            "d5": "—", "c5": "mut",
            "d15": "—", "c15": "mut",
            "d60": "—", "c60": "mut",
            "rv_10d": np.nan,
            "rv_iv_spread": np.nan,
        }
        try:
            tkr = yf.Ticker(yf_sym)
            hd = tkr.history(period="1mo", interval="1d", auto_adjust=False)
            if hd is not None and not hd.empty:
                closes = hd["Close"].dropna()
                if len(closes) >= 1:
                    r["ltp"] = float(closes.iloc[-1])
                if len(closes) >= 2 and closes.iloc[-2] > 0:
                    r["day_pct"] = float((closes.iloc[-1] - closes.iloc[-2]) / closes.iloc[-2] * 100.0)
                if len(closes) >= 11:
                    log_ret = np.log(closes / closes.shift(1)).dropna()
                    rv_10d = float(log_ret.tail(10).std() * math.sqrt(252.0) * 100.0)
                    r["rv_10d"] = rv_10d
                    if label != "INDIA VIX" and math.isfinite(rv_10d) and india_vix > 0:
                        r["rv_iv_spread"] = rv_10d - india_vix

            h5 = tkr.history(period="5d", interval="5m", auto_adjust=False)
            if h5 is not None and not h5.empty:
                h5 = h5.dropna(subset=["Open", "Close"])
                if not h5.empty:
                    idx_last = h5.index[-1]
                    idx_ist = idx_last.tz_convert(IST) if idx_last.tzinfo is not None else idx_last
                    latest_ts = max(latest_ts, idx_ist.strftime("%d-%b %H:%M"))
                    lc = float(h5["Close"].iloc[-1])
                    if math.isfinite(lc) and lc > 0:
                        r["ltp"] = lc
                    r["d5"], r["c5"] = _arrow(float(h5["Close"].iloc[-1]), float(h5["Open"].iloc[-1]))

                    h15 = h5.resample("15min").agg({"Open": "first", "Close": "last"}).dropna()
                    if not h15.empty:
                        r["d15"], r["c15"] = _arrow(float(h15["Close"].iloc[-1]), float(h15["Open"].iloc[-1]))

                    h60 = h5.resample("60min").agg({"Open": "first", "Close": "last"}).dropna()
                    if not h60.empty:
                        r["d60"], r["c60"] = _arrow(float(h60["Close"].iloc[-1]), float(h60["Open"].iloc[-1]))
        except Exception:
            pass
        rows.append(r)

    return pd.DataFrame(rows), latest_ts


@st.cache_data(ttl=90, show_spinner=False)
def load_intraday_5m(symbol: str) -> pd.DataFrame:
    yf_sym = YF_INDEX_MAP.get(symbol.upper(), "^NSEI")
    try:
        df = yf.Ticker(yf_sym).history(period="5d", interval="5m", auto_adjust=False)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
        df.index = (
            df.index.tz_localize("UTC").tz_convert(IST)
            if df.index.tz is None
            else df.index.tz_convert(IST)
        )
        last_date = df.index[-1].date()
        sess = df[df.index.date == last_date].copy()
        return sess if not sess.empty else df.tail(75).copy()
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# SQLite Historical Readers (regime_metrics & option_chain_snapshots)
# ---------------------------------------------------------------------------
def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def load_db_telemetry(db_path: Path, symbol: str) -> Dict[str, Any]:
    init_db(db_path)
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as conn:
        row = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT trade_date), MAX(ts) FROM regime_metrics WHERE symbol = ?",
            (symbol.upper(),),
        ).fetchone()
        return {
            "count": int(row[0] or 0),
            "days": int(row[1] or 0),
            "last_ts": row[2] or "—",
        }


def load_gamma_heatmap_data(
    db_path: Path, symbol: str, mode: str = "INTRADAY", expiry_filter: Optional[str] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Load intraday or multi-day Net GEX matrix from option_chain_snapshots + regime_metrics.
    Falls back seamlessly to legacy strike_gex/snapshots tables if new tables are empty.
    """
    init_db(db_path)
    sym = symbol.upper()
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as conn:
        has_new = conn.execute(
            "SELECT COUNT(*) FROM option_chain_snapshots WHERE symbol = ?", (sym,)
        ).fetchone()[0] > 0

        if has_new:
            if mode == "INTRADAY":
                d_row = conn.execute(
                    "SELECT MAX(trade_date) FROM option_chain_snapshots WHERE symbol = ?", (sym,)
                ).fetchone()
                tdate = d_row[0] if d_row and d_row[0] else ""
                if not tdate:
                    return pd.DataFrame(), pd.DataFrame(), ""
                params: List[Any] = [sym, tdate]
                exp_sql = ""
                if expiry_filter:
                    exp_sql = "AND expiry = ?"
                    params.append(expiry_filter)
                strikes = pd.read_sql_query(
                    f"""
                    SELECT ts, strike, SUM(net_gex) AS net_gex
                    FROM option_chain_snapshots
                    WHERE symbol = ? AND trade_date = ? {exp_sql}
                    GROUP BY ts, strike
                    ORDER BY ts ASC, strike ASC
                    """,
                    conn,
                    params=params,
                )
                meta = pd.read_sql_query(
                    """
                    SELECT ts, spot, call_wall, put_wall, zero_gamma_flip
                    FROM regime_metrics
                    WHERE symbol = ? AND trade_date = ?
                    GROUP BY ts
                    ORDER BY ts ASC
                    """,
                    conn,
                    params=[sym, tdate],
                )
                return meta, strikes, tdate
            else:
                # Multi-Day (latest timestamp per trade_date)
                meta = pd.read_sql_query(
                    """
                    SELECT r.trade_date, r.ts, r.spot, r.call_wall, r.put_wall, r.zero_gamma_flip
                    FROM regime_metrics r
                    INNER JOIN (
                        SELECT trade_date, MAX(ts) AS max_ts
                        FROM regime_metrics
                        WHERE symbol = ?
                        GROUP BY trade_date
                    ) m ON r.trade_date = m.trade_date AND r.ts = m.max_ts
                    WHERE r.symbol = ?
                    GROUP BY r.trade_date
                    ORDER BY r.trade_date DESC
                    LIMIT 30
                    """,
                    conn,
                    params=[sym, sym],
                )
                if meta.empty:
                    return pd.DataFrame(), pd.DataFrame(), ""
                meta = meta.sort_values("trade_date").reset_index(drop=True)
                ts_list = meta["ts"].tolist()
                ph = ", ".join(["?"] * len(ts_list))
                strikes = pd.read_sql_query(
                    f"""
                    SELECT trade_date, strike, SUM(net_gex) AS net_gex
                    FROM option_chain_snapshots
                    WHERE symbol = ? AND ts IN ({ph})
                    GROUP BY trade_date, strike
                    ORDER BY trade_date ASC, strike ASC
                    """,
                    conn,
                    params=[sym, *ts_list],
                )
                return meta, strikes, f"{len(meta)}D"

        # Legacy fallback (if user upgraded DB before running new collector.py)
        if _table_exists(conn, "snapshots") and _table_exists(conn, "strike_gex"):
            if mode == "INTRADAY":
                d_row = conn.execute(
                    "SELECT MAX(trade_date) FROM snapshots WHERE symbol = ?", (sym,)
                ).fetchone()
                tdate = d_row[0] if d_row and d_row[0] else ""
                if not tdate:
                    return pd.DataFrame(), pd.DataFrame(), ""
                meta = pd.read_sql_query(
                    """
                    SELECT id, ts, spot, call_wall, put_wall, zero_gamma_flip
                    FROM snapshots WHERE symbol = ? AND trade_date = ? ORDER BY ts ASC
                    """,
                    conn,
                    params=[sym, tdate],
                )
                if meta.empty:
                    return pd.DataFrame(), pd.DataFrame(), tdate
                ids = meta["id"].tolist()
                ph = ", ".join(["?"] * len(ids))
                strikes = pd.read_sql_query(
                    f"""
                    SELECT s.ts, g.strike, g.net_gex
                    FROM strike_gex g JOIN snapshots s ON s.id = g.snapshot_id
                    WHERE g.snapshot_id IN ({ph})
                    ORDER BY s.ts ASC, g.strike ASC
                    """,
                    conn,
                    params=ids,
                )
                return meta, strikes, tdate
            else:
                meta = pd.read_sql_query(
                    """
                    SELECT s.id, s.trade_date, s.ts, s.spot, s.call_wall, s.put_wall, s.zero_gamma_flip
                    FROM snapshots s
                    INNER JOIN (SELECT trade_date, MAX(ts) AS max_ts FROM snapshots WHERE symbol = ? GROUP BY trade_date) m
                      ON s.trade_date = m.trade_date AND s.ts = m.max_ts
                    WHERE s.symbol = ? ORDER BY s.trade_date ASC LIMIT 30
                    """,
                    conn,
                    params=[sym, sym],
                )
                if meta.empty:
                    return pd.DataFrame(), pd.DataFrame(), ""
                ids = meta["id"].tolist()
                ph = ", ".join(["?"] * len(ids))
                strikes = pd.read_sql_query(
                    f"""
                    SELECT s.trade_date, g.strike, g.net_gex
                    FROM strike_gex g JOIN snapshots s ON s.id = g.snapshot_id
                    WHERE g.snapshot_id IN ({ph})
                    ORDER BY s.trade_date ASC, g.strike ASC
                    """,
                    conn,
                    params=ids,
                )
                return meta, strikes, f"{len(meta)}D"

    return pd.DataFrame(), pd.DataFrame(), ""


def load_latest_from_db(db_path: Path, symbol: str) -> Optional[Dict[str, Any]]:
    """Reconstruct analysis dict from SQLite if live NSE is unreachable."""
    init_db(db_path)
    sym = symbol.upper()
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as conn:
        rm = pd.read_sql_query(
            "SELECT * FROM regime_metrics WHERE symbol = ? ORDER BY ts DESC LIMIT 1",
            conn,
            params=[sym],
        )
        if rm.empty:
            return None
        summary = rm.iloc[0].to_dict()
        ts_val = summary["ts"]
        cdf = pd.read_sql_query(
            "SELECT * FROM option_chain_snapshots WHERE symbol = ? AND ts = ? ORDER BY expiry, strike",
            conn,
            params=[sym, ts_val],
        )
        if cdf.empty:
            return None
        sdf = (
            cdf.groupby("strike", as_index=False)
            .agg(
                call_oi=("call_oi", "sum"),
                put_oi=("put_oi", "sum"),
                call_oi_chg=("call_oi_chg", "sum"),
                put_oi_chg=("put_oi_chg", "sum"),
                call_vol=("call_vol", "sum"),
                put_vol=("put_vol", "sum"),
                call_iv=("call_iv", "mean"),
                put_iv=("put_iv", "mean"),
                call_ltp=("call_ltp", "sum"),
                put_ltp=("put_ltp", "sum"),
                call_delta=("call_delta", "mean"),
                put_delta=("put_delta", "mean"),
                call_gamma=("call_gamma", "mean"),
                put_gamma=("put_gamma", "mean"),
                call_vanna=("call_vanna", "mean"),
                put_vanna=("put_vanna", "mean"),
                call_charm=("call_charm", "mean"),
                put_charm=("put_charm", "mean"),
                call_volga=("call_volga", "mean"),
                put_volga=("put_volga", "mean"),
                call_speed=("call_speed", "mean"),
                put_speed=("put_speed", "mean"),
                call_gex=("call_gex", "sum"),
                put_gex=("put_gex", "sum"),
                net_gex=("net_gex", "sum"),
                net_vanna=("net_vanna", "sum"),
                net_charm=("net_charm", "sum"),
                net_volga=("net_volga", "sum"),
                net_speed=("net_speed", "sum"),
                iv_is_fallback=("iv_is_fallback", "max"),
            )
            .sort_values("strike")
            .reset_index(drop=True)
        )
        em = calc_expected_moves(float(summary["spot"]), float(summary["india_vix"]))
        summary.update(em)
        summary["call_wall_gex"] = float(sdf["call_gex"].max())
        summary["put_wall_gex"] = float(sdf["put_gex"].min())
        return {
            "summary": summary,
            "strikes_df": sdf,
            "contracts_df": cdf,
            "curve_df": pd.DataFrame(),
            "discrete_flows_df": pd.DataFrame(),
            "term_df": pd.DataFrame(),
            "expiries": sorted(cdf["expiry"].unique().tolist()),
            "selected_expiries": sorted(cdf["expiry"].unique().tolist()),
        }


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_gamma_heatmap(
    meta: pd.DataFrame,
    strikes: pd.DataFrame,
    x_col: str,
    title: str,
    height: int = 215,
    current_spot: Optional[float] = None,
    strike_window: int = 24,
) -> go.Figure:
    fig = go.Figure()
    if meta.empty or strikes.empty:
        fig.update_layout(**_base_layout(height=height))
        fig.add_annotation(
            text="Awaiting SQLite snapshots.<br>Run collector.py or Save Snapshot.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(color=TEXT_MUTED, size=10),
        )
        return fig

    x_vals = meta[x_col].tolist()
    x_labels = [str(v)[11:16] if x_col == "ts" and len(str(v)) >= 16 else str(v)[5:] for v in x_vals]

    pivot = strikes.pivot_table(index="strike", columns=x_col, values="net_gex", aggfunc="sum").fillna(0.0)
    pivot = pivot.reindex(columns=x_vals, fill_value=0.0).sort_index()

    ref_spot = current_spot or float(meta["spot"].iloc[-1])
    if len(pivot.index) > strike_window:
        idx = int(np.argmin(np.abs(pivot.index.to_numpy(dtype=float) - ref_spot)))
        lo = max(0, idx - strike_window // 2)
        hi = min(len(pivot.index), lo + strike_window)
        lo = max(0, hi - strike_window)
        pivot = pivot.iloc[lo:hi]

    z = pivot.to_numpy(dtype=float)
    z_abs = max(float(np.nanmax(np.abs(z))) if z.size else 1.0, 1.0)
    colorscale = [
        [0.0, BEAR_BRIGHT], [0.35, "#6b1128"], [0.5, "#0b1019"], [0.65, "#065f46"], [1.0, BULL_BRIGHT],
    ]

    fig.add_trace(
        go.Heatmap(
            x=x_labels,
            y=pivot.index.to_numpy(dtype=float),
            z=z,
            zmin=-z_abs, zmax=z_abs,
            colorscale=colorscale,
            showscale=False,
            hovertemplate="%{x} · K=%{y:,.0f}<br>Net GEX: %{z:+,.1f} Cr<extra></extra>",
        )
    )
    # Exact Spot line + Call/Put Wall markers
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=meta["spot"].to_numpy(dtype=float),
            mode="lines+markers" if len(x_labels) <= 8 else "lines",
            line=dict(color=WHITE, width=1.6),
            marker=dict(size=4, color=WHITE),
            name="Spot",
            hovertemplate="Spot: %{y:,.2f}<extra></extra>",
        )
    )
    if "call_wall" in meta.columns:
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=meta["call_wall"].to_numpy(dtype=float),
                mode="markers", marker=dict(symbol="triangle-down", size=5, color=BULL_BRIGHT),
                name="Call Wall", hovertemplate="Call Wall: %{y:,.0f}<extra></extra>",
            )
        )
    if "put_wall" in meta.columns:
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=meta["put_wall"].to_numpy(dtype=float),
                mode="markers", marker=dict(symbol="triangle-up", size=5, color=BEAR_BRIGHT),
                name="Put Wall", hovertemplate="Put Wall: %{y:,.0f}<extra></extra>",
            )
        )

    lay = _base_layout(height=height, margin=dict(l=54, r=10, t=26, b=26))
    lay["title"] = dict(text=title, x=0.015, y=0.96, font=dict(size=10.5, color="#cbd5e1"))
    lay["xaxis"]["type"] = "category"
    lay["xaxis"]["tickfont"] = dict(size=10, color="#94a3b8")
    lay["yaxis"]["tickfont"] = dict(size=10, color="#94a3b8")
    lay["showlegend"] = False
    fig.update_layout(**lay)
    return fig


def build_price_and_hedge_flow_chart(
    df_5m: pd.DataFrame,
    summary: Dict[str, Any],
    discrete_flows_df: pd.DataFrame,
    symbol: str,
    height: int = 508,
) -> go.Figure:
    """Upper: 5m candlesticks + clean ±1σ/Flip/Wall reference lines. Lower: Dealer hedge-flow bars."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.13, row_heights=[0.58, 0.42],
        subplot_titles=(
            f"{symbol} 5M PRICE · ±1σ BANDS / FLIP / WALLS",
            "DEALER HEDGE-FLOW (₹ Cr FUTURES BUY+ / SELL-)",
        ),
    )

    if not df_5m.empty:
        x_lbl = [t.strftime("%H:%M") for t in df_5m.index]
        fig.add_trace(
            go.Candlestick(
                x=x_lbl,
                open=df_5m["Open"], high=df_5m["High"], low=df_5m["Low"], close=df_5m["Close"],
                increasing=dict(line=dict(color=BULL_BRIGHT, width=1.1), fillcolor="rgba(0,230,118,0.85)"),
                decreasing=dict(line=dict(color=BEAR_BRIGHT, width=1.1), fillcolor="rgba(255,23,68,0.85)"),
                name=symbol,
                showlegend=False,
            ),
            row=1, col=1,
        )
        p_min, p_max = float(df_5m["Low"].min()), float(df_5m["High"].max())
        pad = max((p_max - p_min) * 1.4, float(summary.get("em_1s") or 100.0) * 1.25)
        lo_v, hi_v = p_min - pad, p_max + pad

        # Crisp dashed reference lines with zero overlapping right-side annotations;
        # values appear cleanly in the hover legend strip.
        for lvl, col, dash, name_lbl in [
            (summary.get("upper_1s"), CYAN, "dot", "+1σ"),
            (summary.get("lower_1s"), CYAN, "dot", "-1σ"),
            (summary.get("zero_gamma_flip"), AMBER, "dash", "FLIP"),
            (summary.get("call_wall"), BULL_BRIGHT, "dash", "CW"),
            (summary.get("put_wall"), BEAR_BRIGHT, "dash", "PW"),
        ]:
            if lvl is not None and math.isfinite(float(lvl)) and lo_v <= float(lvl) <= hi_v:
                fig.add_trace(
                    go.Scatter(
                        x=[x_lbl[0], x_lbl[-1]],
                        y=[float(lvl), float(lvl)],
                        mode="lines",
                        line=dict(color=col, dash=dash, width=1.2),
                        opacity=0.82,
                        name=f"{name_lbl} {float(lvl):,.0f}",
                        hovertemplate=f"{name_lbl}: {float(lvl):,.1f}<extra></extra>",
                    ),
                    row=1, col=1,
                )
    else:
        fig.add_annotation(
            text="5m price feed unavailable", xref="paper", yref="y1",
            x=0.5, y=0.5, showarrow=False, font=dict(color=TEXT_MUTED, size=10.5),
        )

    # Lower subplot: Exact Dealer Hedge-Flow Pressure Curve bars
    if not discrete_flows_df.empty:
        vals = discrete_flows_df["hedge_flow_cr"].to_numpy(dtype=float)
        lbls = discrete_flows_df["label"].tolist()
        colors = [
            CYAN if abs(s) in (0.5, 1.0) and v >= 0
            else (BULL_BRIGHT if v >= 0 else (AMBER if abs(s) in (0.5, 1.0) else BEAR_BRIGHT))
            for s, v in zip(discrete_flows_df["shift_pct"].tolist(), vals)
        ]
        fig.add_trace(
            go.Bar(
                x=lbls, y=vals,
                marker=dict(color=colors, line=dict(color=BG_VOID, width=0.5)),
                text=[f"{v:+,.0f}" if abs(s) in (0.5, 1.0, 2.0, 3.0) else "" for s, v in zip(discrete_flows_df["shift_pct"].tolist(), vals)],
                textposition="outside",
                textfont=dict(size=8.5, color="#cbd5e1"),
                showlegend=False,
                hovertemplate="Shift %{x}<br>Spot: %{customdata:,.0f}<br>Hedge Flow: %{y:+,.1f} Cr<extra></extra>",
                customdata=discrete_flows_df["shifted_spot"],
            ),
            row=2, col=1,
        )
    else:
        fig.add_annotation(
            text="Run in LIVE mode to compute exact ±3% spot-shift dealer flow",
            xref="x2 domain", yref="y2 domain", x=0.5, y=0.5,
            showarrow=False, font=dict(color=TEXT_MUTED, size=10),
        )

    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=BG_VOID, height=height,
        margin=dict(l=14, r=56, t=30, b=28),
        font=dict(family="JetBrains Mono, Consolas, monospace", size=10, color=TEXT_MAIN),
        hoverlabel=dict(bgcolor="#0f172a", bordercolor="#334155", font=dict(family="JetBrains Mono, Consolas, monospace", size=10, color=WHITE)),
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h", y=1.08, x=0.0, xanchor="left", yanchor="bottom",
            font=dict(size=8, color="#94a3b8"), bgcolor="rgba(0,0,0,0)",
            itemwidth=30, tracegroupgap=2,
        ),
    )
    for ann in fig.layout.annotations:
        if ann.text in (
            f"{symbol} 5M PRICE · ±1σ BANDS / FLIP / WALLS",
            "DEALER HEDGE-FLOW (₹ Cr FUTURES BUY+ / SELL-)",
        ):
            ann.font = dict(size=9.5, color="#cbd5e1")
            ann.x = 0.0
            ann.xanchor = "left"
    fig.update_xaxes(type="category", gridcolor=GRID_LINE, linecolor=BORDER, tickfont=dict(size=9.5, color="#94a3b8"), tickangle=0, row=1, col=1, nticks=7)
    fig.update_xaxes(
        type="category",
        gridcolor=GRID_LINE,
        linecolor=BORDER,
        tickfont=dict(size=9.5, color="#94a3b8"),
        tickangle=0,
        tickmode="array",
        tickvals=["-3.0%", "-2.0%", "-1.0%", "+0.0%", "+1.0%", "+2.0%", "+3.0%"],
        ticktext=["-3%", "-2%", "-1%", "0%", "+1%", "+2%", "+3%"],
        row=2,
        col=1,
    )
    fig.update_yaxes(side="right", gridcolor=GRID_LINE, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=10, color="#94a3b8"))
    return fig


def build_3d_iv_surface(surf_df: pd.DataFrame, spot: float, symbol: str) -> go.Figure:
    """Interactive 3D Implied Volatility Surface (Strike × DTE × IV)."""
    fig = go.Figure()
    if surf_df.empty or surf_df["expiry"].nunique() < 2:
        fig.update_layout(**_base_layout(height=420))
        fig.add_annotation(
            text="Need ≥2 active expiries to render 3D IV surface.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(color=TEXT_MUTED, size=11),
        )
        return fig

    # Focus around ±10% moneyness for a clean surface view
    f = surf_df[(surf_df["moneyness_pct"] >= -10.0) & (surf_df["moneyness_pct"] <= 10.0)].copy()
    if f.empty:
        f = surf_df.copy()

    pivot = f.pivot_table(index="dte", columns="strike", values="otm_iv", aggfunc="mean").sort_index()
    pivot = pivot.interpolate(axis=1, limit_direction="both").interpolate(axis=0, limit_direction="both")

    fig.add_trace(
        go.Surface(
            x=pivot.columns.to_numpy(dtype=float),
            y=pivot.index.to_numpy(dtype=float),
            z=pivot.to_numpy(dtype=float),
            colorscale=[
                [0.0, "#0b192c"],
                [0.3, CYAN],
                [0.6, BULL_BRIGHT],
                [0.85, AMBER],
                [1.0, BEAR_BRIGHT],
            ],
            colorbar=dict(title=dict(text="IV %", font=dict(size=9, color=TEXT_MUTED)), thickness=12, len=0.7),
            hovertemplate="Strike: %{x:,.0f}<br>DTE: %{y:.1f}d<br>IV: %{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        height=440,
        margin=dict(l=0, r=0, t=28, b=0),
        title=dict(text=f"{symbol} 3D IMPLIED VOLATILITY SURFACE (STRIKE × DTE × IV)", x=0.02, y=0.96, font=dict(size=10, color=TEXT_MUTED)),
        font=dict(family="JetBrains Mono, Consolas, monospace", size=9.5, color=TEXT_MAIN),
        scene=dict(
            bgcolor=BG_VOID,
            xaxis=dict(title="Strike", backgroundcolor=BG_VOID, gridcolor=GRID_LINE, linecolor=BORDER),
            yaxis=dict(title="DTE (days)", backgroundcolor=BG_VOID, gridcolor=GRID_LINE, linecolor=BORDER),
            zaxis=dict(title="IV (%)", backgroundcolor=BG_VOID, gridcolor=GRID_LINE, linecolor=BORDER),
            camera=dict(eye=dict(x=1.55, y=-1.6, z=0.85)),
        ),
    )
    return fig


def build_skew_smile_overlay(surf_df: pd.DataFrame, term_df: pd.DataFrame, spot: float) -> go.Figure:
    """IV Skew Smile overlay across active expiries."""
    fig = go.Figure()
    if surf_df.empty:
        fig.update_layout(**_base_layout(height=340))
        return fig

    palette = [CYAN, BULL_BRIGHT, AMBER, BEAR_BRIGHT, VIOLET]
    f = surf_df[(surf_df["moneyness_pct"] >= -8.0) & (surf_df["moneyness_pct"] <= 8.0)].copy()
    for idx, exp in enumerate(f["expiry"].unique()):
        sub = f[f["expiry"] == exp].sort_values("strike")
        dte = float(sub["dte"].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=sub["strike"], y=sub["otm_iv"], mode="lines+markers",
                name=f"{exp} ({dte:.0f}d)",
                line=dict(color=palette[idx % len(palette)], width=1.8),
                marker=dict(size=3.5),
                hovertemplate=f"{exp}<br>K=%{{x:,.0f}}<br>IV=%{{y:.2f}}%<extra></extra>",
            )
        )
    fig.add_vline(x=spot, line_color=WHITE, line_dash="dot", line_width=1.0, annotation_text=f"SPOT {spot:,.0f}", annotation_font=dict(size=8.5, color=WHITE))
    lay = _base_layout(height=340, margin=dict(l=46, r=14, t=28, b=34))
    lay["title"] = dict(text="IV SKEW SMILE OVERLAY ACROSS ACTIVE EXPIRIES", x=0.01, y=0.97, font=dict(size=9.5, color=TEXT_MUTED))
    lay["legend"] = dict(orientation="h", y=1.09, x=1.0, xanchor="right", font=dict(size=8.5))
    lay["xaxis"]["title"] = dict(text="Strike Price", font=dict(size=9, color=TEXT_MUTED))
    lay["yaxis"]["title"] = dict(text="OTM IV (%)", font=dict(size=9, color=TEXT_MUTED))
    fig.update_layout(**lay)
    return fig


def build_rr_term_chart(term_df: pd.DataFrame) -> go.Figure:
    """25-Delta Risk Reversal & Butterfly term structure."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if term_df.empty:
        fig.update_layout(**_base_layout(height=210))
        return fig

    fig.add_trace(
        go.Bar(
            x=term_df["expiry"], y=term_df["rr_25d"], name="25Δ RR (P-C)",
            marker_color=[BEAR_BRIGHT if (v or 0) > 0 else BULL_BRIGHT for v in term_df["rr_25d"].fillna(0)],
            opacity=0.8,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=term_df["expiry"], y=term_df["atm_iv"], name="ATM IV",
            mode="lines+markers", line=dict(color=CYAN, width=1.8),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=BG_VOID, height=220,
        margin=dict(l=42, r=42, t=26, b=28),
        font=dict(family="JetBrains Mono, Consolas, monospace", size=9, color=TEXT_MAIN),
        title=dict(text="25Δ RISK REVERSAL & ATM IV TERM STRUCTURE", x=0.01, y=0.96, font=dict(size=9.5, color=TEXT_MUTED)),
        legend=dict(orientation="h", y=1.12, x=1.0, xanchor="right", font=dict(size=8.5)),
    )
    fig.update_xaxes(gridcolor=GRID_LINE, linecolor=BORDER)
    fig.update_yaxes(gridcolor=GRID_LINE, linecolor=BORDER, title_text="25Δ RR", secondary_y=False)
    fig.update_yaxes(gridcolor=GRID_LINE, linecolor=BORDER, title_text="ATM IV%", secondary_y=True)
    return fig


def build_higher_order_greeks_profile(strikes_df: pd.DataFrame, spot: float, strike_window: int = 34) -> go.Figure:
    """Synchronized 5-panel strike-level bar charts: Net GEX, Vanna, Charm, Volga, Speed."""
    if strikes_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(height=540))
        return fig

    df = strikes_df.sort_values("strike").copy()
    if len(df) > strike_window:
        idx = int(np.argmin(np.abs(df["strike"].to_numpy(dtype=float) - spot)))
        lo = max(0, idx - strike_window // 2)
        hi = min(len(df), lo + strike_window)
        lo = max(0, hi - strike_window)
        df = df.iloc[lo:hi]

    metrics = [
        ("net_gex", "NET GEX (₹ Cr / 1% Spot)", BULL_BRIGHT, BEAR_BRIGHT),
        ("net_vanna", "NET VANNA (₹ Cr / +1% IV)", CYAN, BEAR_BRIGHT),
        ("net_charm", "NET CHARM (₹ Cr / Day)", AMBER, BEAR_BRIGHT),
        ("net_volga", "NET VOLGA (₹ Cr / 1% IV²)", VIOLET, BEAR_BRIGHT),
        ("net_speed", "SPEED (ΔGEX ₹ Cr / 1% Spot)", BULL_BRIGHT, BEAR_BRIGHT),
    ]

    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        subplot_titles=[m[1] for m in metrics],
    )
    strikes = df["strike"].to_numpy(dtype=float)

    for r_idx, (col, _, pos_c, neg_c) in enumerate(metrics, start=1):
        vals = df[col].fillna(0.0).to_numpy(dtype=float)
        colors = [pos_c if v >= 0 else neg_c for v in vals]
        fig.add_trace(
            go.Bar(
                x=strikes, y=vals, marker_color=colors, showlegend=False,
                hovertemplate=f"K=%{{x:,.0f}}<br>{col}: %{{y:+,.3f}}<extra></extra>",
            ),
            row=r_idx, col=1,
        )
        fig.add_vline(x=spot, line_color=WHITE, line_dash="dot", line_width=0.9, opacity=0.75, row=r_idx, col=1)

    fig.update_layout(
        paper_bgcolor=CARD_BG, plot_bgcolor=BG_VOID, height=700,
        margin=dict(l=54, r=18, t=22, b=36),
        font=dict(family="JetBrains Mono, Consolas, monospace", size=9, color=TEXT_MAIN),
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=9, color=TEXT_MUTED)
        ann.x = 0.005
        ann.xanchor = "left"
    fig.update_xaxes(gridcolor=GRID_LINE, linecolor=BORDER, tickfont=dict(size=8.5, color=TEXT_MUTED))
    fig.update_yaxes(gridcolor=GRID_LINE, zerolinecolor=BORDER, linecolor=BORDER, tickfont=dict(size=8.5, color=TEXT_MUTED))
    return fig


def build_linkedin_tearsheet_png(analysis: Dict[str, Any]) -> bytes:
    """Render a crisp 1600×900 dark PNG tearsheet via Kaleido for LinkedIn posts."""
    s = analysis["summary"]
    sdf = analysis["strikes_df"].sort_values("strike").copy()
    flows = analysis.get("discrete_flows_df", pd.DataFrame())
    spot = float(s["spot"])

    # Window strikes around spot
    if len(sdf) > 28:
        idx = int(np.argmin(np.abs(sdf["strike"].to_numpy(dtype=float) - spot)))
        lo = max(0, idx - 14)
        hi = min(len(sdf), lo + 28)
        sdf = sdf.iloc[lo:hi]

    fig = make_subplots(
        rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.07,
        subplot_titles=("STRIKE-LEVEL NET GEX PROFILE (₹ Cr / 1%)", "DEALER HEDGE-FLOW PRESSURE (₹ Cr)"),
    )
    fig.add_trace(
        go.Bar(
            x=sdf["strike"], y=sdf["net_gex"],
            marker_color=[BULL_BRIGHT if v >= 0 else BEAR_BRIGHT for v in sdf["net_gex"]],
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_vline(x=spot, line_color=WHITE, line_dash="dash", line_width=1.5, annotation_text=f"SPOT {spot:,.0f}", row=1, col=1)
    if s.get("zero_gamma_flip") is not None:
        fig.add_vline(x=float(s["zero_gamma_flip"]), line_color=AMBER, line_dash="dot", line_width=1.5, annotation_text=f"FLIP {float(s['zero_gamma_flip']):,.0f}", row=1, col=1)

    if not flows.empty:
        fig.add_trace(
            go.Bar(
                x=flows["label"], y=flows["hedge_flow_cr"],
                marker_color=[BULL_BRIGHT if v >= 0 else BEAR_BRIGHT for v in flows["hedge_flow_cr"]],
                text=[f"{v:+,.0f}" for v in flows["hedge_flow_cr"]],
                textposition="outside",
                textfont=dict(size=10, color=TEXT_MAIN),
                showlegend=False,
            ),
            row=1, col=2,
        )

    flip_txt = f"{float(s['zero_gamma_flip']):,.0f}" if s.get("zero_gamma_flip") is not None else "N/A"
    rr_txt = f"{float(s['rr_25d']):+.2f}%" if s.get("rr_25d") is not None else "N/A"
    fig.update_layout(
        paper_bgcolor=BG_VOID, plot_bgcolor=CARD_BG,
        width=1600, height=900,
        margin=dict(l=60, r=50, t=120, b=70),
        font=dict(family="Consolas, monospace", size=12, color=TEXT_MAIN),
        title=dict(
            text=(
                f"<b>{s['symbol']} DEALER POSITIONING & GAMMA REGIME</b> · {s['expiry']}<br>"
                f"<span style='font-size:13px;color:#94a3b8;'>"
                f"Spot: {spot:,.1f}  |  Zero-Gamma Flip: {flip_txt}  |  CW: {s['call_wall']:,.0f}  |  "
                f"PW: {s['put_wall']:,.0f}  |  Net GEX: {s['total_net_gex']:+,.1f} Cr  |  "
                f"25Δ RR: {rr_txt}  |  VIX: {s['india_vix']:.2f}%  |  ±1σ: ±{s['em_1s']:,.1f}</span>"
            ),
            x=0.04, y=0.95, font=dict(size=22, color=WHITE),
        ),
    )
    fig.update_xaxes(gridcolor=GRID_LINE, linecolor=BORDER)
    fig.update_yaxes(gridcolor=GRID_LINE, zerolinecolor=BORDER, linecolor=BORDER)
    fig.add_annotation(
        text=f"Generated {s['ts']} IST · Equity Derivatives & GEX Terminal",
        xref="paper", yref="paper", x=1.0, y=-0.09, showarrow=False,
        font=dict(size=10, color=TEXT_MUTED),
    )
    return fig.to_image(format="png", scale=1.5)


def render_scanner_html(df_scan: pd.DataFrame) -> str:
    if df_scan.empty:
        return '<div class="empty-card">Scanner feed unavailable.</div>'
    rows = []
    for r in df_scan.itertuples():
        ltp_s = f"{r.ltp:,.2f}" if (r.symbol == "INDIA VIX" and math.isfinite(r.ltp)) else (f"{r.ltp:,.1f}" if math.isfinite(r.ltp) else "—")
        d_cls = "pos" if (math.isfinite(r.day_pct) and r.day_pct > 0) else ("neg" if (math.isfinite(r.day_pct) and r.day_pct < 0) else "mut")
        d_s = f"{r.day_pct:+.2f}%" if math.isfinite(r.day_pct) else "—"
        sp_s = f"{r.rv_iv_spread:+.1f}" if math.isfinite(r.rv_iv_spread) else "—"
        sp_cls = "neg" if (math.isfinite(r.rv_iv_spread) and r.rv_iv_spread > 0) else ("pos" if math.isfinite(r.rv_iv_spread) and r.rv_iv_spread < 0 else "mut")
        rows.append(
            f"<tr>"
            f"<td>{r.symbol}</td><td>{ltp_s}</td>"
            f"<td class='{r.c5}' style='text-align:center;'>{r.d5}</td>"
            f"<td class='{r.c15}' style='text-align:center;'>{r.d15}</td>"
            f"<td class='{r.c60}' style='text-align:center;'>{r.d60}</td>"
            f"<td class='{d_cls}'>{d_s}</td>"
            f"<td class='{sp_cls}'>{sp_s}</td>"
            f"</tr>"
        )
    return (
        '<div class="itbl-wrap" style="max-height:310px;">'
        '<table class="itbl"><thead><tr>'
        '<th>SYMBOL</th><th>LAST</th><th style="text-align:center;">5M</th>'
        '<th style="text-align:center;">15M</th><th style="text-align:center;">1H</th>'
        '<th>DAY%</th><th>RV-IV</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sb-hdr">TERMINAL CONTROLS</div>', unsafe_allow_html=True)
    symbol = st.selectbox("Index", list(DEFAULT_SYMBOLS), index=0)
    data_source = st.selectbox("Data Feed", ["LIVE NSE", "SQLITE"], index=0)
    exp_mode_label = st.radio(
        "Expiry Mode",
        ["Aggregate (CW+NW+M)", "Single Expiry"],
        index=0,
    )
    expiry_mode = "AGGREGATE" if exp_mode_label.startswith("Aggregate") else "SINGLE"

    raw_payload: Optional[Dict[str, Any]] = None
    selected_single_expiry: Optional[str] = None
    india_vix = load_vix()

    if data_source == "LIVE NSE":
        try:
            raw_payload = load_chain(symbol)
            avail_exps = extract_expiries(raw_payload)
            if expiry_mode == "SINGLE" and avail_exps:
                selected_single_expiry = st.selectbox("Contract Expiry", avail_exps, index=0)
        except Exception as exc:
            st.error(f"NSE feed error: {exc}")

    refresh_choice = st.selectbox("Auto-Refresh", ["180s", "60s", "300s", "Off"], index=0)
    if refresh_choice != "Off" and st_autorefresh is not None:
        st_autorefresh(interval=int(refresh_choice[:-1]) * 1000, key="inst_gex_autorefresh")

    with st.expander("Engine Parameters", expanded=False):
        db_path = Path(st.text_input("SQLite DB Path", value=str(DEFAULT_DB_PATH)))
        lot_size = int(st.number_input(f"{symbol} Lot Size", min_value=1, max_value=500, value=LOT_SIZES[symbol], step=5))
        rfr_pct = float(st.number_input("Risk-Free Rate (%)", min_value=0.0, max_value=15.0, value=RISK_FREE_RATE * 100.0, step=0.25))
        strike_window = int(st.slider("Heatmap Strike Window", 12, 48, 24, 2))

    c_b1, c_b2 = st.columns(2)
    with c_b1:
        btn_refresh = st.button("REFRESH")
    with c_b2:
        btn_save = st.button("SNAPSHOT")

if btn_refresh:
    load_vix.clear()
    load_chain.clear()
    load_scanner.clear()
    load_intraday_5m.clear()

# ---------------------------------------------------------------------------
# Compute Active Analysis
# ---------------------------------------------------------------------------
analysis: Optional[Dict[str, Any]] = None
active_source_badge = "LIVE NSE"
error_msg: Optional[str] = None
cached_iv_map = load_last_nonzero_iv_map(db_path=db_path, symbol=symbol)

if data_source == "LIVE NSE" and raw_payload is not None:
    try:
        analysis = analyze_option_chain(
            raw_payload,
            symbol=symbol,
            india_vix=india_vix,
            expiry_mode=expiry_mode,
            target_expiry=selected_single_expiry,
            lot_size=lot_size,
            risk_free_rate=rfr_pct / 100.0,
            cached_iv_map=cached_iv_map,
        )
        if btn_save:
            rid, nrows = save_analysis(analysis, db_path=db_path, save_contracts=True)
            st.toast(f"Saved regime #{rid} ({nrows} contracts) to {db_path.name}", icon="✅")
    except Exception as exc:
        error_msg = str(exc)

if analysis is None:
    analysis = load_latest_from_db(db_path, symbol)
    if analysis is not None:
        active_source_badge = "SQLITE FALLBACK" if data_source == "LIVE NSE" else "SQLITE"

# Brand Bar & Top Ticker Strip (single clean status pill)
# ---------------------------------------------------------------------------
db_tel = load_db_telemetry(db_path, symbol)
mkt_open, mkt_status_label = get_market_status()
exp_lbl = analysis["summary"].get("expiry", "—") if analysis else "—"

st.markdown(
    f'<div class="brand-row">'
    f'<div class="brand-left">{BRAND_ICON_SVG}'
    f'<span class="brand-title">GEX & DEALER FLOW TERMINAL</span>'
    f'<span class="brand-meta">{symbol} · {exp_lbl} · {now_ist().strftime("%d %b %Y %H:%M IST")}</span></div>'
    f'<span class="badge {"b-live" if mkt_open else "b-closed"}">● {mkt_status_label}</span>'
    f'</div>',
    unsafe_allow_html=True,
)

if error_msg:
    st.warning(f"Live calculation fallback: {error_msg}")

if analysis is None:
    st.error("No option chain data loaded from NSE or SQLite. Run `collector.py --once` or verify network access.")
    st.stop()

TAPE_INDICES: List[Tuple[str, str]] = [
    ("NIFTY 50", "^NSEI"),
    ("BANKNIFTY", "^NSEBANK"),
    ("FINNIFTY", "NIFTY_FIN_SERVICE.NS"),
    ("INDIA VIX", "^INDIAVIX"),
]

NIFTY_50_SYMBOLS: List[str] = [
    "ADANIENT.NS", "ADANIPORTS.NS", "APOLLOHOSP.NS", "ASIANPAINT.NS", "AXISBANK.NS",
    "BAJAJ-AUTO.NS", "BAJFINANCE.NS", "BAJAJFINSV.NS", "BEL.NS", "BHARTIARTL.NS",
    "BPCL.NS", "BRITANNIA.NS", "CIPLA.NS", "COALINDIA.NS", "DRREDDY.NS",
    "EICHERMOT.NS", "GRASIM.NS", "HCLTECH.NS", "HDFCBANK.NS", "HDFCLIFE.NS",
    "HEROMOTOCO.NS", "HINDALCO.NS", "HINDUNILVR.NS", "ICICIBANK.NS", "INDUSINDBK.NS",
    "INFY.NS", "ITC.NS", "JIOFIN.NS", "JSWSTEEL.NS", "KOTAKBANK.NS",
    "LT.NS", "M&M.NS", "MARUTI.NS", "NESTLEIND.NS", "NTPC.NS",
    "ONGC.NS", "POWERGRID.NS", "RELIANCE.NS", "SBILIFE.NS", "SBIN.NS",
    "SHRIRAMFIN.NS", "SUNPHARMA.NS", "TATACONSUM.NS", "TMPV.NS", "TATASTEEL.NS",
    "TCS.NS", "TECHM.NS", "TITAN.NS", "TRENT.NS", "ULTRACEMCO.NS",
    "WIPRO.NS",
]
# Keep exactly 50 unique constituents (prefer modern index lineup)
NIFTY_50_SYMBOLS = [s for s in NIFTY_50_SYMBOLS if s != "BPCL.NS"][:50]


@st.cache_data(ttl=180, show_spinner=False)
def load_tape_quotes() -> List[Tuple[str, float, float]]:
    """
    Single batched yfinance download for major NSE indices + all 50 NIFTY constituents.
    Returns list of (display_label, last_price, day_pct_change).
    """
    label_map: Dict[str, str] = {sym: lbl for lbl, sym in TAPE_INDICES}
    for sym in NIFTY_50_SYMBOLS:
        label_map[sym] = sym.replace(".NS", "")

    all_tickers = [sym for _, sym in TAPE_INDICES] + NIFTY_50_SYMBOLS
    results: List[Tuple[str, float, float]] = []
    try:
        # period="5d" ensures >=2 trading closes even on weekends/holidays in one fast batch
        data = yf.download(
            all_tickers,
            period="5d",
            interval="1d",
            group_by="ticker",
            threads=True,
            progress=False,
            auto_adjust=False,
        )
        if data is None or data.empty:
            return results

        is_multi = isinstance(data.columns, pd.MultiIndex)
        for sym in all_tickers:
            try:
                if is_multi:
                    if sym not in data.columns.get_level_values(0):
                        continue
                    closes = data[sym]["Close"].dropna()
                else:
                    closes = data["Close"].dropna()
                if closes.empty:
                    continue
                last_p = float(closes.iloc[-1])
                if not math.isfinite(last_p) or last_p <= 0:
                    continue
                if len(closes) >= 2 and float(closes.iloc[-2]) > 0:
                    day_pct = (last_p - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100.0
                else:
                    day_pct = 0.0
                results.append((label_map[sym], last_p, day_pct))
            except Exception:
                continue
    except Exception:
        pass
    return results


def render_option_ticker_tape(
    symbol: str,
    summary: Dict[str, Any],
    strikes_df: pd.DataFrame,
    quotes: List[Tuple[str, float, float]],
) -> str:
    """Seamless CNBC/Bloomberg marquee: Indices + NIFTY 50 stocks + active index options."""
    items: List[str] = []

    # 1) Major NSE Indices + all 50 NIFTY constituent stocks
    for lbl, last_p, day_pct in quotes:
        dec = 2 if lbl == "INDIA VIX" else (1 if lbl in ("NIFTY 50", "BANKNIFTY", "FINNIFTY") else 2)
        cls = "tt-up" if day_pct > 0 else ("tt-dn" if day_pct < 0 else "tt-lbl")
        arrow = "▲" if day_pct > 0 else ("▼" if day_pct < 0 else "")
        items.append(
            f'<span class="tt-item">'
            f'<span class="tt-lbl">{lbl}</span>'
            f'<span style="color:#f3f4f6;font-weight:600;">{last_p:,.{dec}f}</span>'
            f'<span class="{cls}">{arrow}{day_pct:+.2f}%</span>'
            f'</span>'
        )

    # 2) Active Index Options: Call Wall, Put Wall, ATM CE/PE, and Top 6 |GEX| strikes
    spot = float(summary.get("spot", 0.0))
    cw = float(summary.get("call_wall", 0.0))
    pw = float(summary.get("put_wall", 0.0))
    cw_gex = float(summary.get("call_wall_gex", 0.0))
    pw_gex = float(summary.get("put_wall_gex", 0.0))

    items.append(
        f'<span class="tt-item"><span class="tt-up">{symbol} CW {cw:,.0f}</span>'
        f'<span class="tt-meta">(+{cw_gex:,.0f} Cr)</span></span>'
    )
    items.append(
        f'<span class="tt-item"><span class="tt-dn">{symbol} PW {pw:,.0f}</span>'
        f'<span class="tt-meta">({pw_gex:,.0f} Cr)</span></span>'
    )

    if not strikes_df.empty and spot > 0:
        atm_idx = (strikes_df["strike"] - spot).abs().idxmin()
        atm = strikes_df.loc[atm_idx]
        atm_k = float(atm["strike"])
        for side, ltp_c, oi_c, cls in [
            ("CE", "call_ltp", "call_oi", "tt-up"),
            ("PE", "put_ltp", "put_oi", "tt-dn"),
        ]:
            items.append(
                f'<span class="tt-item"><span class="{cls}">ATM {atm_k:,.0f} {side}</span>'
                f'<span>₹{float(atm.get(ltp_c, 0.0)):,.1f}</span>'
                f'<span class="tt-meta">({_fmt_oi(atm.get(oi_c, 0))})</span></span>'
            )

        top_df = strikes_df.assign(_ag=strikes_df["net_gex"].abs()).nlargest(6, "_ag")
        for r in top_df.itertuples():
            is_call = float(r.call_gex) >= abs(float(r.put_gex))
            if is_call:
                side, cls = "CE", "tt-up"
                ltp_v, oi_v = float(r.call_ltp), int(r.call_oi)
            else:
                side, cls = "PE", "tt-dn"
                ltp_v, oi_v = float(r.put_ltp), int(r.put_oi)
            items.append(
                f'<span class="tt-item"><span class="{cls}">{float(r.strike):,.0f} {side}</span>'
                f'<span>₹{ltp_v:,.1f}</span>'
                f'<span class="tt-meta">({_fmt_oi(oi_v)})</span></span>'
            )

    sep = '<span class="tt-sep">│</span>'
    single_run = sep.join(items) + sep
    # Duplicate inside track so translateX(0% -> -50%) loops seamlessly with zero gap
    return (
        f'<div class="ticker-tape-wrap">'
        f'<div class="ticker-tape-track">{single_run}{single_run}</div>'
        f'</div>'
    )


s = analysis["summary"]
strikes_df = analysis["strikes_df"]
spot = float(s["spot"])
flip = s.get("zero_gamma_flip")
cw = float(s["call_wall"])
pw = float(s["put_wall"])
net_gex = float(s["total_net_gex"])
rr25 = s.get("rr_25d")
vix_val = float(s["india_vix"])
em_1s = float(s["em_1s"])

# Continuously scrolling option + NIFTY 50 ticker tape directly beneath header bar
tape_quotes = load_tape_quotes()
st.markdown(render_option_ticker_tape(symbol, s, strikes_df, tape_quotes), unsafe_allow_html=True)

if flip is not None and math.isfinite(float(flip)):
    f_dist = spot - float(flip)
    f_cls = "pos" if f_dist >= 0 else "neg"
    f_str = f"{float(flip):,.1f}"
    f_sub = f'<span class="{f_cls}">{"LONG Γ" if f_dist >= 0 else "SHORT Γ"}</span> ({f_dist:+.0f} pts)'
else:
    f_str = "N/A"
    f_sub = "No ±3% crossing"

rr_str = f"{float(rr25):+.2f}%" if (rr25 is not None and math.isfinite(float(rr25))) else "N/A"
rr_cls = "neg" if (rr25 is not None and rr25 > 0) else ("pos" if (rr25 is not None and rr25 < 0) else "mut")

st.markdown(
    f"""
    <div class="ticker-strip">
      <div class="tick-cell">
        <div class="tick-lbl">Spot ({symbol})</div>
        <div class="tick-val">{spot:,.2f}</div>
        <div class="tick-sub">PCR {s['pcr']:.2f} · Lot {lot_size}</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">Zero-Gamma Flip</div>
        <div class="tick-val amb">{f_str}</div>
        <div class="tick-sub">{f_sub}</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">Call Wall (+GEX)</div>
        <div class="tick-val pos">{cw:,.0f}</div>
        <div class="tick-sub">{cw - spot:+.0f} pts · +{float(s.get('call_wall_gex', 0)):,.0f} Cr</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">Put Wall (-GEX)</div>
        <div class="tick-val neg">{pw:,.0f}</div>
        <div class="tick-sub">{pw - spot:+.0f} pts · {float(s.get('put_wall_gex', 0)):,.0f} Cr</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">Total Net GEX (Cr/1%)</div>
        <div class="tick-val {'pos' if net_gex >= 0 else 'neg'}">{net_gex:+,.1f}</div>
        <div class="tick-sub">Flw ±0.5%: {float(s.get('flow_dn_05',0)):+.0f}/{float(s.get('flow_up_05',0)):+.0f} Cr</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">25Δ Risk Reversal</div>
        <div class="tick-val {rr_cls}">{rr_str}</div>
        <div class="tick-sub">ATM IV: {f"{s['atm_iv']:.1f}%" if s.get('atm_iv') else '—'} · BF: {f"{s['bf_25d']:+.2f}" if s.get('bf_25d') is not None else '—'}</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">India VIX</div>
        <div class="tick-val cyn">{vix_val:.2f}%</div>
        <div class="tick-sub">2σ: ±{float(s.get('em_2s', 2*em_1s)):,.0f} pts</div>
      </div>
      <div class="tick-cell">
        <div class="tick-lbl">Expected Move (±1σ)</div>
        <div class="tick-val cyn">±{em_1s:,.1f}</div>
        <div class="tick-sub">{spot - em_1s:,.0f} – {spot + em_1s:,.0f}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1-Line Plain-English Market Regime Bar
if flip is not None and math.isfinite(float(flip)):
    is_long_g = spot >= float(flip)
    regime_cls = "bull-bar" if is_long_g else "bear-bar"
    regime_word = "LONG GAMMA" if is_long_g else "SHORT GAMMA"
    regime_color = "pos" if is_long_g else "neg"
    regime_pos = "above" if is_long_g else "below"
    regime_effect = (
        "hedging flows dampen intraday swings and tend to pin price"
        if is_long_g
        else "hedging flows may amplify directional moves"
    )
    regime_text = (
        f'<span class="{regime_color}" style="font-weight:700;">{regime_word}</span> '
        f'{regime_pos} the <b>{float(flip):,.0f}</b> zero-gamma flip — '
        f'{regime_effect} between the <b>{pw:,.0f}</b> Put Wall and <b>{cw:,.0f}</b> Call Wall.'
    )
else:
    regime_cls = ""
    regime_text = (
        f'Dealers show net <span class="{"pos" if net_gex >= 0 else "neg"}" style="font-weight:700;">'
        f'{"POSITIVE" if net_gex >= 0 else "NEGATIVE"} GAMMA</span> ({net_gex:+,.0f} Cr) with no flip inside ±3% — '
        f'key range bounded by <b>{pw:,.0f}</b> Put Wall and <b>{cw:,.0f}</b> Call Wall.'
    )

st.markdown(
    f'<div class="regime-bar {regime_cls}">'
    f'<span class="mut" style="font-weight:700;letter-spacing:0.06em;">REGIME · </span>{regime_text}'
    f'</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3-Tab Terminal Interface
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "TAB 1 · EXECUTION & POSITIONING",
    "TAB 2 · VOL SURFACE & SKEW TERM STRUCTURE",
    "TAB 3 · HIGHER-ORDER GREEKS PROFILE",
])

# ================= TAB 1: EXECUTION & POSITIONING (4-PANEL) =================
with tab1:
    col1, col2, col3, col4 = st.columns([1.0, 1.0, 1.5, 1.3], gap="small", vertical_alignment="top")

    # Panel 1: Intraday & Multi-Day Gamma Heatmaps (locked 520px card)
    with col1:
        with st.container(height=520, border=True):
            st.markdown('<div class="phdr"><span>GAMMA HEATMAP</span><span class="tag">SQLITE · ₹ Cr</span></div>', unsafe_allow_html=True)
            hm_meta_i, hm_stk_i, hm_lbl_i = load_gamma_heatmap_data(
                db_path, symbol, mode="INTRADAY",
                expiry_filter=selected_single_expiry if expiry_mode == "SINGLE" else None,
            )
            st.plotly_chart(
                build_gamma_heatmap(hm_meta_i, hm_stk_i, "ts", f"INTRADAY ({hm_lbl_i or '—'}) · W=SPOT", height=224, current_spot=spot, strike_window=strike_window),
                use_container_width=True, config={"displayModeBar": False},
            )
            hm_meta_d, hm_stk_d, hm_lbl_d = load_gamma_heatmap_data(db_path, symbol, mode="MULTIDAY")
            st.plotly_chart(
                build_gamma_heatmap(hm_meta_d, hm_stk_d, "trade_date", f"MULTI-DAY ({hm_lbl_d or '0D'}) · ▲PW ▼CW", height=224, current_spot=spot, strike_window=strike_window),
                use_container_width=True, config={"displayModeBar": False},
            )

    # Panel 2: Cross-Market Regime Scanner (locked 520px card)
    with col2:
        with st.container(height=520, border=True):
            df_scan, scan_ts = load_scanner(vix_val)
            st.markdown(f'<div class="phdr"><span>REGIME SCANNER</span><span class="tag">{scan_ts or "5M/15M/1H"}</span></div>', unsafe_allow_html=True)
            st.markdown(render_scanner_html(df_scan).replace("max-height:310px;", "height:292px;max-height:292px;"), unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="subcard">
                  <div class="tick-lbl" style="margin-bottom:4px;">Dealer Re-Hedge Flow (₹ Cr Futures)</div>
                  <table class="itbl">
                    <tbody>
                      <tr><td class="mut">-1.0% Move</td><td class="{'pos' if s['flow_dn_10']>=0 else 'neg'}">{s['flow_dn_10']:+,.1f} Cr</td></tr>
                      <tr><td class="mut">-0.5% Move</td><td class="{'pos' if s['flow_dn_05']>=0 else 'neg'}">{s['flow_dn_05']:+,.1f} Cr</td></tr>
                      <tr><td class="mut">+0.5% Move</td><td class="{'pos' if s['flow_up_05']>=0 else 'neg'}">{s['flow_up_05']:+,.1f} Cr</td></tr>
                      <tr><td class="mut">+1.0% Move</td><td class="{'pos' if s['flow_up_10']>=0 else 'neg'}">{s['flow_up_10']:+,.1f} Cr</td></tr>
                      <tr><td class="mut">Σ Vanna / Charm</td><td class="cyn">{s['total_net_vanna']:+,.1f} / {s['total_net_charm']:+,.1f}</td></tr>
                    </tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Panel 3: Price & Dealer Hedge-Flow (locked 520px card)
    with col3:
        with st.container(height=520, border=True):
            st.markdown(f'<div class="phdr"><span>{symbol} FLOW & 5M</span><span class="tag">±1σ + HEDGE FLOW</span></div>', unsafe_allow_html=True)
            df_5m = load_intraday_5m(symbol)
            st.plotly_chart(
                build_price_and_hedge_flow_chart(df_5m, s, analysis.get("discrete_flows_df", pd.DataFrame()), symbol, height=454),
                use_container_width=True, config={"displayModeBar": False},
            )

    # Panel 4: Strike Matrix (locked 520px card)
    with col4:
        with st.container(height=520, border=True):
            st.markdown('<div class="phdr"><span>STRIKE MATRIX</span><span class="tag">SORTABLE</span></div>', unsafe_allow_html=True)
            matrix_filter = st.radio(
                "Matrix Filter",
                ["Top |GEX|", "Unusual ΔOI", "Vanna Exposure", "Charm Pinning", "Volga"],
                horizontal=True,
                label_visibility="collapsed",
            )
            mdf = strikes_df.copy()
            mdf["total_doi"] = mdf["call_oi_chg"].abs() + mdf["put_oi_chg"].abs()
            mdf["avg_iv"] = (mdf["call_iv"] + mdf["put_iv"]) / 2.0

            if matrix_filter == "Top |GEX|":
                mdf = mdf.assign(_k=mdf["net_gex"].abs()).sort_values("_k", ascending=False).head(30)
                disp_cols = ["strike", "net_gex", "call_gex", "put_gex", "call_oi", "put_oi", "avg_iv"]
            elif matrix_filter == "Unusual ΔOI":
                mdf = mdf.sort_values("total_doi", ascending=False).head(30)
                disp_cols = ["strike", "call_oi_chg", "put_oi_chg", "call_oi", "put_oi", "net_gex", "avg_iv"]
            elif matrix_filter == "Vanna Exposure":
                mdf = mdf.assign(_k=mdf["net_vanna"].abs()).sort_values("_k", ascending=False).head(30)
                disp_cols = ["strike", "net_vanna", "net_gex", "call_iv", "put_iv", "call_oi", "put_oi"]
            elif matrix_filter == "Charm Pinning":
                mdf = mdf.assign(_k=mdf["net_charm"].abs()).sort_values("_k", ascending=False).head(30)
                disp_cols = ["strike", "net_charm", "net_gex", "call_oi", "put_oi", "avg_iv"]
            else:  # Volga
                mdf = mdf.assign(_k=mdf["net_volga"].abs()).sort_values("_k", ascending=False).head(30)
                disp_cols = ["strike", "net_volga", "net_vanna", "net_gex", "avg_iv", "call_oi", "put_oi"]

            rename_map = {
                "strike": "Strike",
                "net_gex": "Net GEX",
                "call_gex": "Call GEX",
                "put_gex": "Put GEX",
                "net_vanna": "Vanna",
                "net_charm": "Charm",
                "net_volga": "Volga",
                "call_oi": "Call OI",
                "put_oi": "Put OI",
                "call_oi_chg": "Call ΔOI",
                "put_oi_chg": "Put ΔOI",
                "call_iv": "Call IV",
                "put_iv": "Put IV",
                "avg_iv": "IV %",
            }
            view_df = mdf[disp_cols].rename(columns=rename_map)
            st.dataframe(
                view_df,
                use_container_width=True,
                height=422,
                hide_index=True,
                column_config={
                    "Strike": st.column_config.NumberColumn(format="%.0f", width="small"),
                    "Net GEX": st.column_config.NumberColumn(format="%+.0f", width="small"),
                    "Call GEX": st.column_config.NumberColumn(format="%+.0f", width="small"),
                    "Put GEX": st.column_config.NumberColumn(format="%+.0f", width="small"),
                    "Call OI": st.column_config.NumberColumn(format="localized", width="small"),
                    "Put OI": st.column_config.NumberColumn(format="localized", width="small"),
                    "Call ΔOI": st.column_config.NumberColumn(format="%+d", width="small"),
                    "Put ΔOI": st.column_config.NumberColumn(format="%+d", width="small"),
                    "Vanna": st.column_config.NumberColumn(format="%+.1f", width="small"),
                    "Charm": st.column_config.NumberColumn(format="%+.1f", width="small"),
                    "Volga": st.column_config.NumberColumn(format="%+.2f", width="small"),
                    "IV %": st.column_config.NumberColumn(format="%.1f", width="small"),
                    "Call IV": st.column_config.NumberColumn(format="%.1f", width="small"),
                    "Put IV": st.column_config.NumberColumn(format="%.1f", width="small"),
                },
            )

# ================= TAB 2: VOL SURFACE & SKEW TERM STRUCTURE =================
with tab2:
    iv_mode_lbl = "LIVE NSE IV"
    if raw_payload is not None:
        surf_df, term_df, iv_mode_lbl = compute_vol_surface_df(
            raw_payload, symbol=symbol, india_vix=vix_val, max_expiries=5,
            lot_size=lot_size, risk_free_rate=rfr_pct / 100.0,
            cached_iv_map=cached_iv_map,
        )
    else:
        cdf = analysis.get("contracts_df", pd.DataFrame())
        if not cdf.empty:
            surf_df = cdf.copy()
            if "otm_iv" not in surf_df.columns:
                surf_df["otm_iv"] = np.where(surf_df["strike"] < spot, surf_df["put_iv"], surf_df["call_iv"])
            if "moneyness_pct" not in surf_df.columns:
                surf_df["moneyness_pct"] = (surf_df["strike"] / spot - 1.0) * 100.0
            if "iv_is_fallback" in surf_df.columns and (surf_df["iv_is_fallback"] == 1).all():
                iv_mode_lbl = "STATIC FALLBACK"
            else:
                iv_mode_lbl = "CACHED NON-ZERO IV (SQLITE)"
        else:
            surf_df = pd.DataFrame()
            iv_mode_lbl = "STATIC FALLBACK"
        term_df = analysis.get("term_df", pd.DataFrame())

    iv_tag_cls = "amb" if iv_mode_lbl == "STATIC FALLBACK" else ("cyn" if "CACHED" in iv_mode_lbl else "pos")
    iv_sub_detail = (
        f" · FLAT ^INDIAVIX {vix_val:.2f}% (no historical non-zero IV snapshot in SQLite yet)"
        if iv_mode_lbl == "STATIC FALLBACK"
        else (" · Last non-zero IV snapshot loaded from SQLite" if "CACHED" in iv_mode_lbl else "")
    )
    st.markdown(
        f'<div style="font-size:10px;color:{TEXT_MUTED};margin-bottom:4px;">'
        f'IV SOURCE: <span class="{iv_tag_cls}" style="font-weight:700;">{iv_mode_lbl}</span>{iv_sub_detail}'
        f'</div>',
        unsafe_allow_html=True,
    )

    c_v1, c_v2 = st.columns([1.15, 1.0], gap="small")
    with c_v1:
        st.markdown(
            f'<div class="phdr"><span>3D IMPLIED VOLATILITY SURFACE</span>'
            f'<span class="tag">{iv_mode_lbl}</span></div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(build_3d_iv_surface(surf_df, spot, symbol), width="stretch", config={"displayModeBar": True})
    with c_v2:
        st.markdown('<div class="phdr"><span>IV SKEW SMILE & 25Δ TERM STRUCTURE</span><span class="tag">MULTI-EXPIRY</span></div>', unsafe_allow_html=True)
        st.plotly_chart(build_skew_smile_overlay(surf_df, term_df, spot), width="stretch", config={"displayModeBar": False})
        st.plotly_chart(build_rr_term_chart(term_df), width="stretch", config={"displayModeBar": False})

    if not term_df.empty:
        st.markdown('<div class="phdr"><span>TERM STRUCTURE METRICS</span><span class="tag">ATM IV · 25Δ RISK REVERSAL · 25Δ BUTTERFLY</span></div>', unsafe_allow_html=True)
        term_disp = term_df.copy()
        if "dte" in term_disp.columns:
            term_disp["dte"] = term_disp["dte"].round(1)
        st.dataframe(
            term_disp,
            use_container_width=True,
            hide_index=True,
            column_config={
                "dte": st.column_config.NumberColumn("dte", format="%.1f"),
            },
        )

# ================= TAB 3: HIGHER-ORDER GREEKS PROFILE =======================
with tab3:
    st.markdown(
        f'<div class="phdr"><span>SYNCHRONIZED HIGHER-ORDER GREEKS PROFILE · {symbol} ({exp_lbl})</span>'
        '<span class="tag">GEX · VANNA · CHARM · VOLGA · SPEED</span></div>',
        unsafe_allow_html=True,
    )
    st.plotly_chart(
        build_higher_order_greeks_profile(strikes_df, spot=spot, strike_window=36),
        width="stretch",
        config={"displayModeBar": True},
    )
