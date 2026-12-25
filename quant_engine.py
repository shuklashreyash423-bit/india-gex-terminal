"""
Institutional Quantitative Options Engine (Vectorized NumPy / SciPy)
--------------------------------------------------------------------
Computes 1st, 2nd, and 3rd order Black-Scholes Greeks, multi-expiry aggregate
dealer positioning, exact linearly interpolated Zero-Gamma Flip across a ±3%
spot-shift grid, Dealer Hedge-Flow Pressure Curve (₹ Cr futures/spot re-hedging),
and Volatility Skew/Surface analytics (ATM IV, 25Δ Risk Reversal, 25Δ Butterfly).
"""

from __future__ import annotations

import calendar
import math
from datetime import datetime, time as dtime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytz
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------
IST = pytz.timezone("Asia/Kolkata")
RISK_FREE_RATE = 0.065       # RBI repo / MIBOR proxy
DIVIDEND_YIELD = 0.0         # Index dividend yield proxy
MIN_T_YEARS = 1.0 / (365.0 * 24.0 * 4.0)  # 15-min floor for 0DTE numerical stability
DEFAULT_FALLBACK_VIX = 14.0
DEFAULT_SYMBOLS: Tuple[str, ...] = ("NIFTY", "BANKNIFTY", "FINNIFTY")

LOT_SIZES: Dict[str, int] = {
    "NIFTY": 75,
    "BANKNIFTY": 30,
    "FINNIFTY": 65,
}

YF_INDEX_MAP: Dict[str, str] = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
}

HEDGE_FLOW_SHIFTS_PCT: Tuple[float, ...] = (
    -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0
)


# ---------------------------------------------------------------------------
# Time & Expiry Helpers
# ---------------------------------------------------------------------------
def now_ist() -> datetime:
    return datetime.now(IST)


def is_market_open(dt: Optional[datetime] = None) -> bool:
    dt = dt or now_ist()
    if dt.weekday() >= 5:
        return False
    t = dt.time()
    return dtime(9, 15) <= t <= dtime(15, 30)


def parse_expiry_dt(expiry_str: str) -> datetime:
    """Parse NSE expiry strings ('29-Dec-2026', '29-12-2026', '2026-12-29') at 15:30 IST."""
    s = str(expiry_str).strip()
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d", "%d-%B-%Y", "%d %b %Y"):
        try:
            d = datetime.strptime(s, fmt).date()
            return IST.localize(datetime.combine(d, dtime(15, 30)))
        except ValueError:
            continue
    return IST.localize(datetime.combine(now_ist().date(), dtime(15, 30)))


def time_to_expiry_years(expiry_str: str, ref_dt: Optional[datetime] = None) -> float:
    ref_dt = ref_dt or now_ist()
    exp_dt = parse_expiry_dt(expiry_str)
    diff_sec = (exp_dt - ref_dt).total_seconds()
    return max(diff_sec / (365.0 * 24.0 * 3600.0), MIN_T_YEARS)


def get_payload_rows(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract option-chain rows from legacy NSE ('records.data') and nsepython 2.101+ ('data')."""
    if not isinstance(payload, dict):
        return []
    records = payload.get("records")
    if isinstance(records, dict) and records.get("data"):
        return list(records["data"])
    if isinstance(payload.get("data"), list) and payload["data"]:
        return list(payload["data"])
    return []


def extract_expiries(payload: Dict[str, Any]) -> List[str]:
    """Return sorted expiry date strings from NSE payload."""
    records = payload.get("records", {}) if isinstance(payload, dict) else {}
    expiries = list(records.get("expiryDates") or payload.get("expiryDates") or [])
    if not expiries:
        seen = set()
        for row in get_payload_rows(payload):
            exp = row.get("expiryDate") or row.get("expiryDates")
            if exp and exp not in seen:
                seen.add(exp)
                expiries.append(exp)
    expiries.sort(key=parse_expiry_dt)
    return expiries


def select_active_expiries(
    expiries: List[str], ref_dt: Optional[datetime] = None
) -> Dict[str, str]:
    """
    Identify Current Weekly, Next Weekly, and Monthly expiries from sorted NSE list.
    Returns an ordered mapping of label -> expiry_str (deduplicated).
    """
    if not expiries:
        return {}
    ref_dt = ref_dt or now_ist()
    future_exps = sorted(expiries, key=parse_expiry_dt)
    # Keep expiries >= today (date level)
    today = ref_dt.date()
    valid = [e for e in future_exps if parse_expiry_dt(e).date() >= today]
    if not valid:
        valid = future_exps

    result: Dict[str, str] = {}
    result["Current Weekly"] = valid[0]
    if len(valid) >= 2:
        result["Next Weekly"] = valid[1]

    # Monthly: last expiry in the current (or nearest available) month
    parsed = [(e, parse_expiry_dt(e).date()) for e in valid]
    first_ym = (parsed[0][1].year, parsed[0][1].month)
    same_month = [e for e, d in parsed if (d.year, d.month) == first_ym]
    monthly = same_month[-1]
    # If the monthly expiry is literally the same as Current Weekly and next month exists,
    # pick next month's final expiry so aggregation captures 3 distinct tenors where available.
    if monthly == valid[0]:
        next_months = [(e, d) for e, d in parsed if (d.year, d.month) > first_ym]
        if next_months:
            nm_ym = (next_months[0][1].year, next_months[0][1].month)
            monthly = [e for e, d in next_months if (d.year, d.month) == nm_ym][-1]

    if monthly not in result.values():
        result["Monthly"] = monthly
    elif len(valid) >= 3 and valid[2] not in result.values():
        result["Monthly"] = valid[2]

    return result


# ---------------------------------------------------------------------------
# Numeric Utilities
# ---------------------------------------------------------------------------
def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def extract_spot_from_payload(payload: Dict[str, Any]) -> float:
    """Robust spot extraction across legacy and nsepython 2.101 NextApi structures."""
    records = payload.get("records", {}) if isinstance(payload, dict) else {}
    spot = _safe_float(records.get("underlyingValue") or payload.get("underlyingValue"), 0.0)
    if spot > 0:
        return spot
    for row in get_payload_rows(payload):
        for side in ("CE", "PE"):
            leaf = row.get(side)
            if isinstance(leaf, dict):
                s = _safe_float(leaf.get("underlyingValue"), 0.0)
                if s > 0:
                    return s
    return 0.0


# ---------------------------------------------------------------------------
# Pure Vectorized Black-Scholes & Higher-Order Greeks (1st, 2nd, 3rd Order)
# ---------------------------------------------------------------------------
def bs_greeks_vec(
    S: np.ndarray | float,
    K: np.ndarray | float,
    T: np.ndarray | float,
    sigma: np.ndarray | float,
    r: float = RISK_FREE_RATE,
    q: float = DIVIDEND_YIELD,
) -> Dict[str, np.ndarray]:
    """
    Fully vectorized Black-Scholes Greeks for European index options.

    Returns arrays broadcast to shape of (S, K, T, sigma):
      1st Order: delta_ce, delta_pe, vega (per 1% IV), theta_ce, theta_pe (per day)
      2nd Order: gamma, vanna (dDelta/dSigma), charm_ce, charm_pe (per day),
                 volga (d2V/dSigma2, raw)
      3rd Order: speed (dGamma/dS)
    """
    S_arr = np.maximum(np.asarray(S, dtype=np.float64), 1e-6)
    K_arr = np.maximum(np.asarray(K, dtype=np.float64), 1e-6)
    T_arr = np.maximum(np.asarray(T, dtype=np.float64), MIN_T_YEARS)
    sig_arr = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)

    sqrt_t = np.sqrt(T_arr)
    denom = sig_arr * sqrt_t

    d1 = (np.log(S_arr / K_arr) + (r - q + 0.5 * sig_arr * sig_arr) * T_arr) / denom
    d2 = d1 - denom

    exp_qt = np.exp(-q * T_arr)
    exp_rt = np.exp(-r * T_arr)
    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_md1 = norm.cdf(-d1)
    cdf_d2 = norm.cdf(d2)
    cdf_md2 = norm.cdf(-d2)

    # 1st Order
    delta_ce = exp_qt * cdf_d1
    delta_pe = -exp_qt * cdf_md1
    vega_raw = S_arr * exp_qt * pdf_d1 * sqrt_t
    vega = vega_raw * 0.01  # per +1% IV move

    theta_common = -(S_arr * exp_qt * pdf_d1 * sig_arr) / (2.0 * sqrt_t)
    theta_ce = (theta_common - r * K_arr * exp_rt * cdf_d2 + q * S_arr * exp_qt * cdf_d1) / 365.0
    theta_pe = (theta_common + r * K_arr * exp_rt * cdf_md2 - q * S_arr * exp_qt * cdf_md1) / 365.0

    # 2nd Order
    gamma = exp_qt * pdf_d1 / (S_arr * denom)
    vanna = -exp_qt * pdf_d1 * d2 / sig_arr
    charm_common = exp_qt * pdf_d1 * (2.0 * (r - q) * T_arr - d2 * denom) / (2.0 * T_arr * denom)
    charm_ce = (q * exp_qt * cdf_d1 - charm_common) / 365.0
    charm_pe = (-q * exp_qt * cdf_md1 - charm_common) / 365.0
    volga = vega_raw * (d1 * d2 / sig_arr)

    # 3rd Order
    speed = -(gamma / S_arr) * (d1 / denom + 1.0)

    return {
        "delta_ce": delta_ce,
        "delta_pe": delta_pe,
        "gamma": gamma,
        "vega": vega,
        "vega_raw": vega_raw,
        "theta_ce": theta_ce,
        "theta_pe": theta_pe,
        "vanna": vanna,
        "charm_ce": charm_ce,
        "charm_pe": charm_pe,
        "volga": volga,
        "speed": speed,
    }


# ---------------------------------------------------------------------------
# Expected Moves & Volatility Skew Analytics
# ---------------------------------------------------------------------------
def calc_expected_moves(spot: float, india_vix: float) -> Dict[str, float]:
    """Live ^INDIAVIX daily ±1σ and ±2σ expected move bands."""
    if spot <= 0 or india_vix <= 0:
        return {
            "em_1s": 0.0,
            "em_2s": 0.0,
            "upper_1s": spot,
            "lower_1s": spot,
            "upper_2s": spot,
            "lower_2s": spot,
        }
    em_1s = float(spot * (india_vix / 100.0) / math.sqrt(252.0))
    em_2s = 2.0 * em_1s
    return {
        "em_1s": em_1s,
        "em_2s": em_2s,
        "upper_1s": spot + em_1s,
        "lower_1s": spot - em_1s,
        "upper_2s": spot + em_2s,
        "lower_2s": spot - em_2s,
    }


def _interp_iv_at_delta(deltas: np.ndarray, ivs: np.ndarray, target_delta: float) -> Optional[float]:
    """Linearly interpolate IV at a target Black-Scholes delta."""
    mask = np.isfinite(deltas) & np.isfinite(ivs) & (ivs > 0.0)
    if mask.sum() < 2:
        return None
    d = deltas[mask]
    v = ivs[mask]
    order = np.argsort(d)
    d = d[order]
    v = v[order]
    if target_delta < d[0] or target_delta > d[-1]:
        # Nearest value only if reasonably close (within 0.15 delta)
        idx = int(np.argmin(np.abs(d - target_delta)))
        if abs(d[idx] - target_delta) <= 0.15:
            return float(v[idx])
        return None
    return float(np.interp(target_delta, d, v))


def compute_vol_analytics(df_single: pd.DataFrame, spot: float) -> Dict[str, Optional[float]]:
    """
    Compute ATM IV, 25-Delta Risk Reversal (Put IV - Call IV), and
    25-Delta Butterfly (Kurtosis / Tail Risk = 0.5*(IV25P + IV25C) - ATM_IV).
    """
    if df_single.empty or spot <= 0:
        return {"atm_iv": None, "iv_25d_ce": None, "iv_25d_pe": None, "rr_25d": None, "bf_25d": None}

    atm_idx = (df_single["strike"] - spot).abs().idxmin()
    atm_row = df_single.loc[atm_idx]
    atm_candidates = [v for v in (float(atm_row["call_iv"]), float(atm_row["put_iv"])) if v > 0]
    atm_iv = float(np.mean(atm_candidates)) if atm_candidates else None

    iv_25d_ce = _interp_iv_at_delta(
        df_single["call_delta"].to_numpy(dtype=np.float64),
        df_single["call_iv"].to_numpy(dtype=np.float64),
        0.25,
    )
    iv_25d_pe = _interp_iv_at_delta(
        df_single["put_delta"].to_numpy(dtype=np.float64),
        df_single["put_iv"].to_numpy(dtype=np.float64),
        -0.25,
    )

    rr_25d = (iv_25d_pe - iv_25d_ce) if (iv_25d_pe is not None and iv_25d_ce is not None) else None
    bf_25d = (
        0.5 * (iv_25d_pe + iv_25d_ce) - atm_iv
        if (iv_25d_pe is not None and iv_25d_ce is not None and atm_iv is not None)
        else None
    )

    return {
        "atm_iv": atm_iv,
        "iv_25d_ce": iv_25d_ce,
        "iv_25d_pe": iv_25d_pe,
        "rr_25d": rr_25d,
        "bf_25d": bf_25d,
    }


# ---------------------------------------------------------------------------
# Vectorized Spot-Shift Grid: Exact Zero-Gamma Flip & Dealer Hedge-Flow Curve
# ---------------------------------------------------------------------------
def compute_spot_shift_analytics(
    contracts_df: pd.DataFrame,
    spot: float,
    lot_size: int,
    risk_free_rate: float = RISK_FREE_RATE,
    shift_min_pct: float = -3.0,
    shift_max_pct: float = 3.0,
    n_points: int = 121,
) -> Tuple[Optional[float], pd.DataFrame, Dict[str, float]]:
    """
    Evaluate dealer Net GEX and exact delta re-hedging flow across a ±3% spot-shift grid.

    Returns:
      zero_gamma_flip: Exact linearly interpolated spot where Net GEX crosses 0
      curve_df: columns [shift_pct, shifted_spot, net_gex_cr, dealer_delta_cr, hedge_flow_cr]
      key_flows: dict of exact ₹ Cr buying(+)/selling(-) for -1.0%, -0.5%, +0.5%, +1.0% moves
    """
    empty_flows = {
        "flow_dn_10": 0.0,
        "flow_dn_05": 0.0,
        "flow_up_05": 0.0,
        "flow_up_10": 0.0,
    }
    if contracts_df.empty or spot <= 0:
        return None, pd.DataFrame(), empty_flows

    # Broadcast grid (M, 1) against contract vectors (1, N)
    shift_pcts = np.linspace(shift_min_pct, shift_max_pct, n_points)
    S_grid = spot * (1.0 + shift_pcts / 100.0)
    S_2d = S_grid[:, None]

    K = contracts_df["strike"].to_numpy(dtype=np.float64)[None, :]
    T = np.maximum(contracts_df["t_years"].to_numpy(dtype=np.float64), MIN_T_YEARS)[None, :]
    sig_ce = np.maximum(contracts_df["call_iv"].to_numpy(dtype=np.float64) / 100.0, 1e-4)[None, :]
    sig_pe = np.maximum(contracts_df["put_iv"].to_numpy(dtype=np.float64) / 100.0, 1e-4)[None, :]
    ce_oi = contracts_df["call_oi"].to_numpy(dtype=np.float64)[None, :]
    pe_oi = contracts_df["put_oi"].to_numpy(dtype=np.float64)[None, :]

    g_ce = bs_greeks_vec(S_2d, K, T, sig_ce, r=risk_free_rate)
    g_pe = bs_greeks_vec(S_2d, K, T, sig_pe, r=risk_free_rate)

    # Aggregate Net GEX (₹ Cr per 1% move at each shifted spot)
    gex_scale = lot_size * (S_2d ** 2) * 0.01 / 1e7
    net_gex_grid = np.sum((g_ce["gamma"] * ce_oi - g_pe["gamma"] * pe_oi) * gex_scale, axis=1)

    # Exact Dealer Delta (SpotGamma convention: Long Calls, Short Puts)
    dealer_delta_shares = np.sum(
        (g_ce["delta_ce"] * ce_oi - g_pe["delta_pe"] * pe_oi) * lot_size, axis=1
    )

    # Baseline dealer delta at spot (shift = 0%)
    zero_idx = int(np.argmin(np.abs(shift_pcts)))
    base_delta_shares = float(dealer_delta_shares[zero_idx])

    # Hedge-flow pressure: exact ₹ Cr futures/spot buying (+) or selling (-) required
    # to neutralize delta shift caused by the move from S0 -> S'.
    hedge_flow_cr = -(dealer_delta_shares - base_delta_shares) * S_grid / 1e7
    dealer_delta_cr = dealer_delta_shares * S_grid / 1e7

    curve_df = pd.DataFrame(
        {
            "shift_pct": shift_pcts,
            "shifted_spot": S_grid,
            "net_gex_cr": net_gex_grid,
            "dealer_delta_cr": dealer_delta_cr,
            "hedge_flow_cr": hedge_flow_cr,
        }
    )

    # Exact linearly interpolated Zero-Gamma Flip on the ±3% spot-shift curve
    crossings: List[float] = []
    for i in range(len(net_gex_grid) - 1):
        g1, g2 = float(net_gex_grid[i]), float(net_gex_grid[i + 1])
        if g1 == 0.0:
            crossings.append(float(S_grid[i]))
        elif (g1 < 0.0 < g2) or (g1 > 0.0 > g2):
            s1, s2 = float(S_grid[i]), float(S_grid[i + 1])
            crossings.append(s1 + (-g1 / (g2 - g1)) * (s2 - s1))

    zero_gamma_flip: Optional[float] = (
        min(crossings, key=lambda x: abs(x - spot)) if crossings else None
    )

    # Fallback: if spot-shift grid never crosses 0 (deeply pinned regime), check cumulative strike Net GEX
    if zero_gamma_flip is None:
        by_strike = (
            contracts_df.groupby("strike", as_index=False)["net_gex"].sum().sort_values("strike")
        )
        ks = by_strike["strike"].to_numpy(dtype=np.float64)
        cum_g = np.cumsum(by_strike["net_gex"].to_numpy(dtype=np.float64))
        fb_cross: List[float] = []
        for i in range(len(cum_g) - 1):
            g1, g2 = float(cum_g[i]), float(cum_g[i + 1])
            if (g1 < 0.0 < g2) or (g1 > 0.0 > g2):
                fb_cross.append(float(ks[i] + (-g1 / (g2 - g1)) * (ks[i + 1] - ks[i])))
        if fb_cross:
            zero_gamma_flip = min(fb_cross, key=lambda x: abs(x - spot))

    # Extract exact hedge flow at -1.0%, -0.5%, +0.5%, +1.0%
    key_flows = {
        "flow_dn_10": float(np.interp(-1.0, shift_pcts, hedge_flow_cr)),
        "flow_dn_05": float(np.interp(-0.5, shift_pcts, hedge_flow_cr)),
        "flow_up_05": float(np.interp(0.5, shift_pcts, hedge_flow_cr)),
        "flow_up_10": float(np.interp(1.0, shift_pcts, hedge_flow_cr)),
    }

    return zero_gamma_flip, curve_df, key_flows


def build_discrete_hedge_flow_bars(curve_df: pd.DataFrame) -> pd.DataFrame:
    """Sample the hedge-flow curve at clean 0.5% increments (-3.0% .. +3.0%)."""
    if curve_df.empty:
        return pd.DataFrame()
    shifts = curve_df["shift_pct"].to_numpy(dtype=np.float64)
    flows = curve_df["hedge_flow_cr"].to_numpy(dtype=np.float64)
    spots = curve_df["shifted_spot"].to_numpy(dtype=np.float64)
    gexs = curve_df["net_gex_cr"].to_numpy(dtype=np.float64)

    target_shifts = np.array(HEDGE_FLOW_SHIFTS_PCT, dtype=np.float64)
    return pd.DataFrame(
        {
            "shift_pct": target_shifts,
            "label": [f"{s:+.1f}%" for s in target_shifts],
            "shifted_spot": np.interp(target_shifts, shifts, spots),
            "hedge_flow_cr": np.interp(target_shifts, shifts, flows),
            "net_gex_cr": np.interp(target_shifts, shifts, gexs),
        }
    )


# ---------------------------------------------------------------------------
# Option Chain Parsing & Full Exposure Computation
# ---------------------------------------------------------------------------
def parse_chain_for_expiry(
    payload: Dict[str, Any],
    symbol: str,
    expiry: str,
    india_vix: float,
    spot_override: float = 0.0,
    lot_size: Optional[int] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    ref_dt: Optional[datetime] = None,
    cached_iv_map: Optional[Dict[Tuple[str, float], Tuple[float, float]]] = None,
) -> Tuple[pd.DataFrame, int, float, float]:
    """
    Parse one expiry from raw NSE payload and compute vectorized 1st/2nd/3rd order Greeks.

    IV resolution order per option leg:
      1. Live NSE impliedVolatility (> 0)
      2. Cached last non-zero IV from SQLite (cached_iv_map[(expiry, strike)])
      3. Flat ^INDIAVIX static fallback
    Returns:
      (df_expiry, iv_fallback_count, spot, t_years)
    """
    sym = symbol.upper().strip()
    data = get_payload_rows(payload)
    spot = spot_override if spot_override > 0 else extract_spot_from_payload(payload)
    if spot <= 0:
        raise ValueError(f"Could not determine valid spot price for {sym}")

    eff_lot = int(lot_size or LOT_SIZES.get(sym, 75))
    vix = india_vix if (india_vix and india_vix > 0) else DEFAULT_FALLBACK_VIX
    target_date = parse_expiry_dt(expiry).date()
    t_years = time_to_expiry_years(expiry, ref_dt=ref_dt)
    dte = t_years * 365.0

    rows: List[Dict[str, Any]] = []
    for item in data:
        row_exp = item.get("expiryDate") or item.get("expiryDates")
        if not row_exp:
            continue
        if row_exp != expiry and parse_expiry_dt(row_exp).date() != target_date:
            continue
        strike = _safe_float(item.get("strikePrice"), 0.0)
        if strike <= 0:
            continue
        ce = item.get("CE") if isinstance(item.get("CE"), dict) else {}
        pe = item.get("PE") if isinstance(item.get("PE"), dict) else {}

        raw_ce_iv = _safe_float(ce.get("impliedVolatility"), 0.0)
        raw_pe_iv = _safe_float(pe.get("impliedVolatility"), 0.0)

        cached_ce, cached_pe = (0.0, 0.0)
        if cached_iv_map:
            hit = cached_iv_map.get((expiry, float(strike)))
            if hit:
                cached_ce, cached_pe = _safe_float(hit[0]), _safe_float(hit[1])

        if raw_ce_iv > 0.0:
            eff_ce_iv = raw_ce_iv
            ce_src = 0  # LIVE
        elif cached_ce > 0.0:
            eff_ce_iv = cached_ce
            ce_src = 1  # CACHED SQLITE
        else:
            eff_ce_iv = vix
            ce_src = 2  # STATIC VIX FALLBACK

        if raw_pe_iv > 0.0:
            eff_pe_iv = raw_pe_iv
            pe_src = 0
        elif cached_pe > 0.0:
            eff_pe_iv = cached_pe
            pe_src = 1
        else:
            eff_pe_iv = vix
            pe_src = 2

        used_fb = 1 if (ce_src == 2 or pe_src == 2) else 0
        iv_src_code = max(ce_src, pe_src)

        rows.append(
            {
                "expiry": expiry,
                "dte": dte,
                "t_years": t_years,
                "strike": strike,
                "call_oi": _safe_int(ce.get("openInterest")),
                "put_oi": _safe_int(pe.get("openInterest")),
                "call_oi_chg": _safe_int(ce.get("changeinOpenInterest")),
                "put_oi_chg": _safe_int(pe.get("changeinOpenInterest")),
                "call_vol": _safe_int(ce.get("totalTradedVolume")),
                "put_vol": _safe_int(pe.get("totalTradedVolume")),
                "call_ltp": _safe_float(ce.get("lastPrice")),
                "put_ltp": _safe_float(pe.get("lastPrice")),
                "call_iv": eff_ce_iv,
                "put_iv": eff_pe_iv,
                "iv_is_fallback": used_fb,
                "iv_source_code": iv_src_code,
            }
        )

    if not rows:
        raise ValueError(f"No rows found for {sym} expiry {expiry}")

    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    iv_fb_count = int(df["iv_is_fallback"].sum())

    # Vectorized Greeks computation
    K = df["strike"].to_numpy(dtype=np.float64)
    sig_ce = df["call_iv"].to_numpy(dtype=np.float64) / 100.0
    sig_pe = df["put_iv"].to_numpy(dtype=np.float64) / 100.0
    ce_oi = df["call_oi"].to_numpy(dtype=np.float64)
    pe_oi = df["put_oi"].to_numpy(dtype=np.float64)

    g_ce = bs_greeks_vec(spot, K, t_years, sig_ce, r=risk_free_rate)
    g_pe = bs_greeks_vec(spot, K, t_years, sig_pe, r=risk_free_rate)

    df["call_delta"] = g_ce["delta_ce"]
    df["put_delta"] = g_pe["delta_pe"]
    df["call_gamma"] = g_ce["gamma"]
    df["put_gamma"] = g_pe["gamma"]
    df["call_vega"] = g_ce["vega"]
    df["put_vega"] = g_pe["vega"]
    df["call_theta"] = g_ce["theta_ce"]
    df["put_theta"] = g_pe["theta_pe"]
    df["call_vanna"] = g_ce["vanna"]
    df["put_vanna"] = g_pe["vanna"]
    df["call_charm"] = g_ce["charm_ce"]
    df["put_charm"] = g_pe["charm_pe"]
    df["call_volga"] = g_ce["volga"]
    df["put_volga"] = g_pe["volga"]
    df["call_speed"] = g_ce["speed"]
    df["put_speed"] = g_pe["speed"]

    # Exposure scaling (Dealer Long Calls / Short Puts, all in ₹ Cr)
    gex_scale = eff_lot * spot * spot * 0.01 / 1e7          # ₹ Cr per 1% spot move
    vanna_scale = eff_lot * spot * 0.01 / 1e7               # ₹ Cr delta per +1% IV
    charm_scale = eff_lot * spot / 1e7                      # ₹ Cr delta per calendar day
    volga_scale = eff_lot * 0.0001 / 1e7                    # ₹ Cr vega per (1% IV)^2
    speed_scale = eff_lot * (spot ** 3) * 0.0001 / 1e7      # ₹ Cr GEX change per 1% spot move

    df["call_gex"] = g_ce["gamma"] * ce_oi * gex_scale
    df["put_gex"] = -g_pe["gamma"] * pe_oi * gex_scale
    df["net_gex"] = df["call_gex"] + df["put_gex"]

    df["net_vanna"] = (g_ce["vanna"] * ce_oi - g_pe["vanna"] * pe_oi) * vanna_scale
    df["net_charm"] = (g_ce["charm_ce"] * ce_oi - g_pe["charm_pe"] * pe_oi) * charm_scale
    df["net_volga"] = (g_ce["volga"] * ce_oi - g_pe["volga"] * pe_oi) * volga_scale
    df["net_speed"] = (g_ce["speed"] * ce_oi - g_pe["speed"] * pe_oi) * speed_scale
    df["net_vega"] = (g_ce["vega"] * ce_oi - g_pe["vega"] * pe_oi) * eff_lot / 1e7
    df["net_theta"] = (g_ce["theta_ce"] * ce_oi - g_pe["theta_pe"] * pe_oi) * eff_lot / 1e7

    return df, iv_fb_count, spot, t_years


def analyze_option_chain(
    payload: Dict[str, Any],
    symbol: str,
    india_vix: float,
    expiry_mode: str = "SINGLE",
    target_expiry: Optional[str] = None,
    spot_override: float = 0.0,
    lot_size: Optional[int] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    ref_dt: Optional[datetime] = None,
    cached_iv_map: Optional[Dict[Tuple[str, float], Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """
    Master analysis entry point supporting single expiry OR multi-expiry aggregation
    (Current Weekly + Next Weekly + Monthly).

    Returns a dictionary containing:
      summary: headline KPI & regime metrics dict
      strikes_df: strike-level aggregated table (ready for charts & matrix)
      contracts_df: granular expiry × strike dataframe (ready for DB & 3D IV surface)
      curve_df: ±3% spot-shift dealer Net GEX & Hedge-Flow Pressure Curve
      discrete_flows_df: discrete ±0.5% / ±1.0% .. ±3.0% hedge-flow bar data
      term_df: per-expiry volatility skew term structure (ATM IV, 25Δ RR, 25Δ BF, DTE)
      expiries: full sorted expiry list
      selected_expiries: active expiries included in this analysis
    """
    sym = symbol.upper().strip()
    ts_dt = ref_dt or now_ist()
    eff_lot = int(lot_size or LOT_SIZES.get(sym, 75))
    vix = india_vix if (india_vix and india_vix > 0) else DEFAULT_FALLBACK_VIX

    all_expiries = extract_expiries(payload)
    if not all_expiries:
        raise ValueError(f"No expiry dates found for {sym}")

    active_map = select_active_expiries(all_expiries, ref_dt=ts_dt)

    if expiry_mode.upper() == "AGGREGATE":
        selected_expiries = list(active_map.values())
        expiry_label = f"AGG ({len(selected_expiries)} EXP)"
    else:
        exp = target_expiry if (target_expiry and target_expiry in all_expiries) else all_expiries[0]
        selected_expiries = [exp]
        expiry_label = exp

    per_exp_frames: List[pd.DataFrame] = []
    term_rows: List[Dict[str, Any]] = []
    total_iv_fb = 0
    spot_val = spot_override

    label_by_exp = {v: k for k, v in active_map.items()}

    for exp in selected_expiries:
        try:
            df_e, fb_e, spot_val, t_yr = parse_chain_for_expiry(
                payload,
                symbol=sym,
                expiry=exp,
                india_vix=vix,
                spot_override=spot_val,
                lot_size=eff_lot,
                risk_free_rate=risk_free_rate,
                ref_dt=ts_dt,
                cached_iv_map=cached_iv_map,
            )
        except ValueError:
            continue
        per_exp_frames.append(df_e)
        total_iv_fb += fb_e
        vol_a = compute_vol_analytics(df_e, spot_val)
        term_rows.append(
            {
                "expiry": exp,
                "bucket": label_by_exp.get(exp, "Single"),
                "dte": t_yr * 365.0,
                "atm_iv": vol_a["atm_iv"],
                "iv_25d_ce": vol_a["iv_25d_ce"],
                "iv_25d_pe": vol_a["iv_25d_pe"],
                "rr_25d": vol_a["rr_25d"],
                "bf_25d": vol_a["bf_25d"],
                "net_gex": float(df_e["net_gex"].sum()),
                "total_oi": int(df_e["call_oi"].sum() + df_e["put_oi"].sum()),
            }
        )

    if not per_exp_frames:
        raise ValueError(f"Could not parse any active expiry rows for {sym}")

    contracts_df = pd.concat(per_exp_frames, ignore_index=True)
    term_df = pd.DataFrame(term_rows).sort_values("dte").reset_index(drop=True)

    # Aggregate strike-level view
    if len(per_exp_frames) == 1:
        strikes_df = per_exp_frames[0].sort_values("strike").reset_index(drop=True)
    else:
        strikes_df = (
            contracts_df.groupby("strike", as_index=False)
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
                net_vega=("net_vega", "sum"),
                net_theta=("net_theta", "sum"),
                iv_is_fallback=("iv_is_fallback", "max"),
            )
            .sort_values("strike")
            .reset_index(drop=True)
        )

    # Exact ±3% Spot-Shift Zero-Gamma Flip & Dealer Hedge-Flow Pressure Curve
    zero_gamma_flip, curve_df, key_flows = compute_spot_shift_analytics(
        contracts_df, spot=spot_val, lot_size=eff_lot, risk_free_rate=risk_free_rate
    )
    discrete_flows_df = build_discrete_hedge_flow_bars(curve_df)

    # Primary volatility skew metrics (from front/selected expiry)
    front_term = term_df.iloc[0].to_dict() if not term_df.empty else {}
    em = calc_expected_moves(spot_val, vix)

    total_call_oi = int(strikes_df["call_oi"].sum())
    total_put_oi = int(strikes_df["put_oi"].sum())
    pcr = float(total_put_oi / total_call_oi) if total_call_oi > 0 else 0.0

    call_wall = float(strikes_df.loc[strikes_df["call_gex"].idxmax(), "strike"])
    call_wall_gex = float(strikes_df["call_gex"].max())
    put_wall = float(strikes_df.loc[strikes_df["put_gex"].idxmin(), "strike"])
    put_wall_gex = float(strikes_df["put_gex"].min())

    if "iv_source_code" in contracts_df.columns and not contracts_df.empty:
        n_live = int((contracts_df["iv_source_code"] == 0).sum())
        n_cached = int((contracts_df["iv_source_code"] == 1).sum())
        n_static = int((contracts_df["iv_source_code"] == 2).sum())
        if n_live > 0 and n_cached == 0 and n_static == 0:
            iv_source_mode = "LIVE"
        elif n_cached > 0:
            iv_source_mode = "CACHED IV"
        elif n_static > 0:
            iv_source_mode = "STATIC FALLBACK"
        else:
            iv_source_mode = "LIVE"
    else:
        iv_source_mode = "LIVE"

    summary: Dict[str, Any] = {
        "ts": ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "trade_date": ts_dt.strftime("%Y-%m-%d"),
        "symbol": sym,
        "expiry": expiry_label,
        "expiry_mode": expiry_mode.upper(),
        "selected_expiries": selected_expiries,
        "lot_size": eff_lot,
        "spot": float(spot_val),
        "india_vix": float(vix),
        "zero_gamma_flip": zero_gamma_flip,
        "call_wall": call_wall,
        "call_wall_gex": call_wall_gex,
        "put_wall": put_wall,
        "put_wall_gex": put_wall_gex,
        "pcr": pcr,
        "total_net_gex": float(strikes_df["net_gex"].sum()),
        "total_net_vanna": float(strikes_df["net_vanna"].sum()),
        "total_net_charm": float(strikes_df["net_charm"].sum()),
        "total_net_volga": float(strikes_df["net_volga"].sum()),
        "total_net_speed": float(strikes_df["net_speed"].sum()),
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "atm_iv": front_term.get("atm_iv"),
        "rr_25d": front_term.get("rr_25d"),
        "bf_25d": front_term.get("bf_25d"),
        "iv_25d_ce": front_term.get("iv_25d_ce"),
        "iv_25d_pe": front_term.get("iv_25d_pe"),
        "em_1s": em["em_1s"],
        "em_2s": em["em_2s"],
        "upper_1s": em["upper_1s"],
        "lower_1s": em["lower_1s"],
        "upper_2s": em["upper_2s"],
        "lower_2s": em["lower_2s"],
        "flow_dn_10": key_flows["flow_dn_10"],
        "flow_dn_05": key_flows["flow_dn_05"],
        "flow_up_05": key_flows["flow_up_05"],
        "flow_up_10": key_flows["flow_up_10"],
        "iv_fallback_count": total_iv_fb,
        "iv_source_mode": iv_source_mode,
        "total_contracts": len(contracts_df),
        "dte_front": float(front_term.get("dte", 0.0)),
    }

    return {
        "summary": summary,
        "strikes_df": strikes_df,
        "contracts_df": contracts_df,
        "curve_df": curve_df,
        "discrete_flows_df": discrete_flows_df,
        "term_df": term_df,
        "expiries": all_expiries,
        "active_map": active_map,
        "selected_expiries": selected_expiries,
    }


def compute_vol_surface_df(
    payload: Dict[str, Any],
    symbol: str,
    india_vix: float,
    max_expiries: int = 5,
    lot_size: Optional[int] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    ref_dt: Optional[datetime] = None,
    cached_iv_map: Optional[Dict[Tuple[str, float], Tuple[float, float]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Build multi-expiry Volatility Surface dataframe (Strike × DTE × IV) and
    term-structure skew summary across the nearest active expiries.
    Returns (surf_df, term_df, iv_source_mode).
    """
    ts_dt = ref_dt or now_ist()
    all_expiries = extract_expiries(payload)
    today = ts_dt.date()
    valid = [e for e in all_expiries if parse_expiry_dt(e).date() >= today] or all_expiries
    target_exps = valid[:max_expiries]

    surf_frames: List[pd.DataFrame] = []
    term_rows: List[Dict[str, Any]] = []
    spot_val = extract_spot_from_payload(payload)

    for exp in target_exps:
        try:
            df_e, _, spot_val, t_yr = parse_chain_for_expiry(
                payload,
                symbol=symbol,
                expiry=exp,
                india_vix=india_vix,
                spot_override=spot_val,
                lot_size=lot_size,
                risk_free_rate=risk_free_rate,
                ref_dt=ts_dt,
                cached_iv_map=cached_iv_map,
            )
        except ValueError:
            continue

        # OTM composite IV smile (puts below spot, calls at/above spot)
        otm_iv = np.where(df_e["strike"] < spot_val, df_e["put_iv"], df_e["call_iv"])
        df_e = df_e.copy()
        df_e["otm_iv"] = otm_iv
        df_e["moneyness_pct"] = (df_e["strike"] / spot_val - 1.0) * 100.0
        surf_frames.append(df_e)

        va = compute_vol_analytics(df_e, spot_val)
        term_rows.append(
            {
                "expiry": exp,
                "dte": t_yr * 365.0,
                "atm_iv": va["atm_iv"],
                "iv_25d_ce": va["iv_25d_ce"],
                "iv_25d_pe": va["iv_25d_pe"],
                "rr_25d": va["rr_25d"],
                "bf_25d": va["bf_25d"],
            }
        )

    if not surf_frames:
        return pd.DataFrame(), pd.DataFrame(), "STATIC FALLBACK"

    full_df = pd.concat(surf_frames, ignore_index=True)
    if "iv_source_code" in full_df.columns:
        n_live = int((full_df["iv_source_code"] == 0).sum())
        n_cached = int((full_df["iv_source_code"] == 1).sum())
        n_static = int((full_df["iv_source_code"] == 2).sum())
        if n_live > 0 and n_cached == 0 and n_static == 0:
            iv_mode = "LIVE NSE IV"
        elif n_cached > 0:
            iv_mode = "CACHED NON-ZERO IV (SQLITE)"
        elif n_static > 0:
            iv_mode = "STATIC FALLBACK"
        else:
            iv_mode = "LIVE NSE IV"
    else:
        iv_mode = "LIVE NSE IV"

    return (
        full_df,
        pd.DataFrame(term_rows).sort_values("dte").reset_index(drop=True),
        iv_mode,
    )
