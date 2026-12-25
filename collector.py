"""
Institutional NSE Option-Chain Collector & Time-Series Persister
----------------------------------------------------------------
Polls live NSE option chains every 3 minutes with retry + session-header handling,
computes all 1st, 2nd, and 3rd order Greeks + regime analytics via quant_engine.py,
and stores time-series snapshots in gex_history.db (SQLite, WAL mode) with indexed
tables: option_chain_snapshots and regime_metrics.

Usage:
    python collector.py                      # Continuous 3-min loop
    python collector.py --once               # Single snapshot & exit
    python collector.py --interval 180       # Custom poll interval (sec)
    python collector.py --symbols NIFTY,BANKNIFTY,FINNIFTY
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import math
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import yfinance as yf

from quant_engine import (
    DEFAULT_FALLBACK_VIX,
    DEFAULT_SYMBOLS,
    LOT_SIZES,
    RISK_FREE_RATE,
    YF_INDEX_MAP,
    analyze_option_chain,
    get_payload_rows,
    is_market_open,
    now_ist,
)

try:
    from nsepython import nse_optionchain_scrapper
except Exception:  # pragma: no cover
    nse_optionchain_scrapper = None

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "gex_history.db"
POLL_INTERVAL_SECONDS = 180

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.nseindia.com/option-chain",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("gex_collector")


# ---------------------------------------------------------------------------
# Resilient Session-Managed Live Data Fetchers
# ---------------------------------------------------------------------------
class NSESessionClient:
    """Maintains a cookie-primed HTTP session for NSE option-chain endpoints with retries."""

    def __init__(self, timeout: int = 12, max_retries: int = 3) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        self.session.headers.update(NSE_HEADERS)
        self._primed_at: float = 0.0

    def _prime_cookies(self, force: bool = False) -> None:
        if not force and (time.time() - self._primed_at) < 240.0:
            return
        try:
            self.session.cookies.clear()
            self.session.get("https://www.nseindia.com", timeout=self.timeout)
            self.session.get("https://www.nseindia.com/option-chain", timeout=self.timeout)
            self._primed_at = time.time()
        except Exception as exc:
            log.debug("NSE cookie warm-up warning: %s", exc)

    def fetch_direct(self, symbol: str) -> Dict[str, Any]:
        sym = symbol.upper().strip()
        endpoints = [
            f"https://www.nseindia.com/api/NextApi/apiClient/GetQuoteApi?functionName=getSymbolDerivativesData&symbol={sym}",
            f"https://www.nseindia.com/api/option-chain-indices?symbol={sym}",
            f"https://www.nseindia.com/api/option-chain-v3?type=Indices&symbol={sym}",
        ]
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._prime_cookies(force=(attempt > 1))
            for url in endpoints:
                try:
                    resp = self.session.get(url, timeout=self.timeout)
                    if resp.status_code == 200:
                        payload = resp.json()
                        if get_payload_rows(payload):
                            return payload
                    elif resp.status_code in (401, 403):
                        log.debug("HTTP %d from %s (attempt %d), re-priming cookies.", resp.status_code, url, attempt)
                        break
                except Exception as exc:
                    last_err = exc
            time.sleep(min(2.0 * attempt, 5.0))
        raise RuntimeError(f"Direct NSE option chain fetch failed for {sym}: {last_err}")


_DEFAULT_NSE_CLIENT = NSESessionClient()


def fetch_india_vix(fallback: float = DEFAULT_FALLBACK_VIX, retries: int = 2) -> float:
    """Fetch live/latest ^INDIAVIX close via yfinance with retries."""
    for attempt in range(1, retries + 1):
        try:
            hist = yf.Ticker("^INDIAVIX").history(period="5d", interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty and "Close" in hist:
                val = float(hist["Close"].dropna().iloc[-1])
                if math.isfinite(val) and val > 0:
                    return val
        except Exception as exc:
            log.warning("^INDIAVIX fetch attempt %d failed: %s", attempt, exc)
            if attempt < retries:
                time.sleep(1.0)
    return fallback


def fetch_yf_spot_fallback(symbol: str) -> float:
    yf_sym = YF_INDEX_MAP.get(symbol.upper(), "")
    if not yf_sym:
        return 0.0
    try:
        hist = yf.Ticker(yf_sym).history(period="5d", interval="1d", auto_adjust=False)
        if hist is not None and not hist.empty:
            return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        pass
    return 0.0


def fetch_raw_option_chain(symbol: str, max_retries: int = 3) -> Dict[str, Any]:
    """Fetch raw NSE option chain using nsepython with retry + direct session-header fallback."""
    sym = symbol.upper().strip()
    if nse_optionchain_scrapper is not None:
        for attempt in range(1, max_retries + 1):
            try:
                payload = nse_optionchain_scrapper(sym)
                if get_payload_rows(payload):
                    return payload
            except Exception as exc:
                log.warning("nsepython attempt %d/%d failed for %s: %s", attempt, max_retries, sym, exc)
                if attempt < max_retries:
                    time.sleep(1.5 * attempt)

    return _DEFAULT_NSE_CLIENT.fetch_direct(sym)


# ---------------------------------------------------------------------------
# SQLite Schema & Persistence (WAL Mode, Indexed Institutional Tables)
# ---------------------------------------------------------------------------
def get_db_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create indexed institutional tables: option_chain_snapshots and regime_metrics."""
    with contextlib.closing(get_db_connection(db_path)) as conn:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS regime_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    expiry_mode TEXT NOT NULL DEFAULT 'SINGLE',
                    spot REAL NOT NULL,
                    india_vix REAL,
                    zero_gamma_flip REAL,
                    call_wall REAL,
                    put_wall REAL,
                    pcr REAL,
                    total_net_gex REAL,
                    total_net_vanna REAL,
                    total_net_charm REAL,
                    total_net_volga REAL,
                    total_net_speed REAL,
                    total_call_oi INTEGER,
                    total_put_oi INTEGER,
                    atm_iv REAL,
                    rr_25d REAL,
                    bf_25d REAL,
                    em_1s REAL,
                    em_2s REAL,
                    flow_dn_10 REAL,
                    flow_dn_05 REAL,
                    flow_up_05 REAL,
                    flow_up_10 REAL,
                    iv_fallback_count INTEGER DEFAULT 0,
                    UNIQUE(ts, symbol, expiry, expiry_mode)
                );

                CREATE TABLE IF NOT EXISTS option_chain_snapshots (
                    ts TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    strike REAL NOT NULL,
                    dte REAL,
                    call_oi INTEGER,
                    put_oi INTEGER,
                    call_oi_chg INTEGER,
                    put_oi_chg INTEGER,
                    call_vol INTEGER,
                    put_vol INTEGER,
                    call_ltp REAL,
                    put_ltp REAL,
                    call_iv REAL,
                    put_iv REAL,
                    call_delta REAL,
                    put_delta REAL,
                    call_gamma REAL,
                    put_gamma REAL,
                    call_vega REAL,
                    put_vega REAL,
                    call_theta REAL,
                    put_theta REAL,
                    call_vanna REAL,
                    put_vanna REAL,
                    call_charm REAL,
                    put_charm REAL,
                    call_volga REAL,
                    put_volga REAL,
                    call_speed REAL,
                    put_speed REAL,
                    call_gex REAL,
                    put_gex REAL,
                    net_gex REAL,
                    net_vanna REAL,
                    net_charm REAL,
                    net_volga REAL,
                    net_speed REAL,
                    iv_is_fallback INTEGER DEFAULT 0,
                    PRIMARY KEY (ts, symbol, expiry, strike)
                );

                CREATE INDEX IF NOT EXISTS idx_regime_sym_date
                    ON regime_metrics (symbol, expiry_mode, trade_date, ts);
                CREATE INDEX IF NOT EXISTS idx_regime_sym_exp_ts
                    ON regime_metrics (symbol, expiry, ts);
                CREATE INDEX IF NOT EXISTS idx_oc_sym_date_ts
                    ON option_chain_snapshots (symbol, trade_date, ts);
                CREATE INDEX IF NOT EXISTS idx_oc_sym_exp_ts
                    ON option_chain_snapshots (symbol, expiry, ts);
                CREATE INDEX IF NOT EXISTS idx_oc_sym_strike
                    ON option_chain_snapshots (symbol, strike, trade_date);

                CREATE TABLE IF NOT EXISTS last_nonzero_iv (
                    symbol TEXT NOT NULL,
                    expiry TEXT NOT NULL,
                    strike REAL NOT NULL,
                    call_iv REAL,
                    put_iv REAL,
                    ts TEXT NOT NULL,
                    PRIMARY KEY (symbol, expiry, strike)
                );
                """
            )


def load_last_nonzero_iv_map(
    db_path: Path | str = DEFAULT_DB_PATH,
    symbol: str = "NIFTY",
) -> Dict[Tuple[str, float], Tuple[float, float]]:
    """
    Load the most recent non-zero (call_iv, put_iv) snapshot from SQLite.
    Checks last_nonzero_iv first, then falls back to non-fallback rows in option_chain_snapshots.
    """
    init_db(db_path)
    sym = symbol.upper().strip()
    iv_map: Dict[Tuple[str, float], Tuple[float, float]] = {}
    with contextlib.closing(get_db_connection(db_path)) as conn:
        rows = conn.execute(
            "SELECT expiry, strike, call_iv, put_iv FROM last_nonzero_iv WHERE symbol = ?",
            (sym,),
        ).fetchall()
        for exp, strike, ce_iv, pe_iv in rows:
            iv_map[(str(exp), float(strike))] = (float(ce_iv or 0.0), float(pe_iv or 0.0))

        if not iv_map:
            rows = conn.execute(
                """
                SELECT o.expiry, o.strike, o.call_iv, o.put_iv
                FROM option_chain_snapshots o
                INNER JOIN (
                    SELECT expiry, strike, MAX(ts) AS max_ts
                    FROM option_chain_snapshots
                    WHERE symbol = ? AND iv_is_fallback = 0 AND (call_iv > 0 OR put_iv > 0)
                    GROUP BY expiry, strike
                ) latest
                  ON o.expiry = latest.expiry AND o.strike = latest.strike AND o.ts = latest.max_ts
                WHERE o.symbol = ?
                """,
                (sym, sym),
            ).fetchall()
            for exp, strike, ce_iv, pe_iv in rows:
                iv_map[(str(exp), float(strike))] = (float(ce_iv or 0.0), float(pe_iv or 0.0))
    return iv_map


def _upsert_nonzero_iv(
    conn: sqlite3.Connection,
    ts: str,
    symbol: str,
    contracts_df: pd.DataFrame,
) -> None:
    """Persist only genuinely live (non-fallback) non-zero IV rows for after-hours reuse."""
    if contracts_df.empty or "iv_source_code" not in contracts_df.columns:
        return
    live_rows = contracts_df[contracts_df["iv_source_code"] == 0]
    if live_rows.empty:
        return
    payload = [
        (symbol, str(r["expiry"]), float(r["strike"]), float(r["call_iv"]), float(r["put_iv"]), ts)
        for r in live_rows.to_dict("records")
        if float(r["call_iv"]) > 0 or float(r["put_iv"]) > 0
    ]
    if payload:
        conn.executemany(
            """
            INSERT OR REPLACE INTO last_nonzero_iv (symbol, expiry, strike, call_iv, put_iv, ts)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            payload,
        )


def _insert_regime_row(conn: sqlite3.Connection, s: Dict[str, Any]) -> int:
    cur = conn.execute(
        """
        INSERT OR REPLACE INTO regime_metrics (
            ts, trade_date, symbol, expiry, expiry_mode,
            spot, india_vix, zero_gamma_flip, call_wall, put_wall, pcr,
            total_net_gex, total_net_vanna, total_net_charm, total_net_volga, total_net_speed,
            total_call_oi, total_put_oi, atm_iv, rr_25d, bf_25d,
            em_1s, em_2s, flow_dn_10, flow_dn_05, flow_up_05, flow_up_10,
            iv_fallback_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            s["ts"],
            s["trade_date"],
            s["symbol"],
            s["expiry"],
            s.get("expiry_mode", "SINGLE"),
            s["spot"],
            s["india_vix"],
            s["zero_gamma_flip"],
            s["call_wall"],
            s["put_wall"],
            s["pcr"],
            s["total_net_gex"],
            s["total_net_vanna"],
            s["total_net_charm"],
            s["total_net_volga"],
            s["total_net_speed"],
            s["total_call_oi"],
            s["total_put_oi"],
            s.get("atm_iv"),
            s.get("rr_25d"),
            s.get("bf_25d"),
            s["em_1s"],
            s["em_2s"],
            s["flow_dn_10"],
            s["flow_dn_05"],
            s["flow_up_05"],
            s["flow_up_10"],
            s["iv_fallback_count"],
        ),
    )
    return int(cur.lastrowid)


def _insert_option_chain_rows(
    conn: sqlite3.Connection,
    ts: str,
    trade_date: str,
    symbol: str,
    contracts_df: pd.DataFrame,
) -> int:
    cols = [
        "expiry", "strike", "dte",
        "call_oi", "put_oi", "call_oi_chg", "put_oi_chg", "call_vol", "put_vol",
        "call_ltp", "put_ltp", "call_iv", "put_iv",
        "call_delta", "put_delta", "call_gamma", "put_gamma",
        "call_vega", "put_vega", "call_theta", "put_theta",
        "call_vanna", "put_vanna", "call_charm", "put_charm",
        "call_volga", "put_volga", "call_speed", "put_speed",
        "call_gex", "put_gex", "net_gex", "net_vanna", "net_charm",
        "net_volga", "net_speed", "iv_is_fallback",
    ]
    rows = [
        (ts, trade_date, symbol, *[r[c] for c in cols])
        for r in contracts_df.to_dict("records")
    ]
    all_cols = ["ts", "trade_date", "symbol", *cols]
    placeholders = ", ".join(["?"] * len(all_cols))
    conn.executemany(
        f"INSERT OR REPLACE INTO option_chain_snapshots ({', '.join(all_cols)}) VALUES ({placeholders})",
        rows,
    )
    return len(rows)


def save_analysis(
    analysis: Dict[str, Any],
    db_path: Path | str = DEFAULT_DB_PATH,
    save_contracts: bool = True,
) -> Tuple[int, int]:
    """Persist regime_metrics summary and granular option_chain_snapshots atomically."""
    init_db(db_path)
    s = analysis["summary"]
    contracts_df = analysis.get("contracts_df", pd.DataFrame())
    with contextlib.closing(get_db_connection(db_path)) as conn:
        with conn:
            regime_id = _insert_regime_row(conn, s)
            n_rows = 0
            if save_contracts and not contracts_df.empty:
                n_rows = _insert_option_chain_rows(
                    conn, s["ts"], s["trade_date"], s["symbol"], contracts_df
                )
                _upsert_nonzero_iv(conn, s["ts"], s["symbol"], contracts_df)
    return regime_id, n_rows


def collect_symbol(
    symbol: str,
    india_vix: float,
    db_path: Path | str = DEFAULT_DB_PATH,
    lot_size: Optional[int] = None,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, Any]:
    """
    Fetch one symbol's live NSE chain, compute full multi-expiry aggregate AND
    front-expiry regime metrics, and persist to gex_history.db.
    """
    sym = symbol.upper().strip()
    payload = fetch_raw_option_chain(sym)
    spot_fb = fetch_yf_spot_fallback(sym) if not payload else 0.0
    ref_dt = now_ist()
    cached_iv_map = load_last_nonzero_iv_map(db_path=db_path, symbol=sym)

    # 1) Multi-expiry Aggregate (Current Weekly + Next Weekly + Monthly)
    agg_analysis = analyze_option_chain(
        payload,
        symbol=sym,
        india_vix=india_vix,
        expiry_mode="AGGREGATE",
        spot_override=spot_fb,
        lot_size=lot_size,
        risk_free_rate=risk_free_rate,
        ref_dt=ref_dt,
        cached_iv_map=cached_iv_map,
    )
    rid_agg, n_contracts = save_analysis(agg_analysis, db_path=db_path, save_contracts=True)

    # 2) Front-expiry Single Snapshot regime metrics (no duplicate contract writes)
    front_exp = agg_analysis["selected_expiries"][0]
    single_analysis = analyze_option_chain(
        payload,
        symbol=sym,
        india_vix=india_vix,
        expiry_mode="SINGLE",
        target_expiry=front_exp,
        spot_override=agg_analysis["summary"]["spot"],
        lot_size=lot_size,
        risk_free_rate=risk_free_rate,
        ref_dt=ref_dt,
        cached_iv_map=cached_iv_map,
    )
    save_analysis(single_analysis, db_path=db_path, save_contracts=False)

    s = agg_analysis["summary"]
    flip_str = f"{s['zero_gamma_flip']:.2f}" if s["zero_gamma_flip"] is not None else "N/A"
    rr_str = f"{s['rr_25d']:+.2f}" if s["rr_25d"] is not None else "N/A"
    log.info(
        "[%s] Saved #%d (%d rows, %s) | Spot=%.2f | Flip=%s | CW=%.0f | PW=%.0f | "
        "NetGEX=%+.1f Cr | 25ΔRR=%s | VIX=%.2f | Flw(-0.5%%/+0.5%%)=%+.0f/%+.0f Cr | IVfb=%d",
        sym,
        rid_agg,
        n_contracts,
        s["expiry"],
        s["spot"],
        flip_str,
        s["call_wall"],
        s["put_wall"],
        s["total_net_gex"],
        rr_str,
        s["india_vix"],
        s["flow_dn_05"],
        s["flow_up_05"],
        s["iv_fallback_count"],
    )
    return agg_analysis


def run_collector(
    symbols: List[str],
    interval_sec: int = POLL_INTERVAL_SECONDS,
    db_path: Path | str = DEFAULT_DB_PATH,
    once: bool = False,
    market_hours_only: bool = False,
) -> None:
    init_db(db_path)
    log.info(
        "Starting Institutional GEX Collector | DB=%s | Symbols=%s | Interval=%ds | Once=%s",
        db_path,
        ",".join(symbols),
        interval_sec,
        once,
    )

    while True:
        cycle_start = time.time()
        dt = now_ist()
        if market_hours_only and not is_market_open(dt):
            log.info("Market closed (%s IST); skipping (--market-hours-only).", dt.strftime("%H:%M:%S"))
        else:
            vix = fetch_india_vix()
            log.info("Cycle started (%s IST) | ^INDIAVIX = %.2f", dt.strftime("%Y-%m-%d %H:%M:%S"), vix)
            for sym in symbols:
                try:
                    collect_symbol(sym, india_vix=vix, db_path=db_path)
                except Exception as exc:
                    log.error("[%s] Collection failed: %s", sym, exc)

        if once:
            break

        sleep_for = max(5.0, interval_sec - (time.time() - cycle_start))
        log.info("Sleeping %.1fs until next cycle...", sleep_for)
        try:
            time.sleep(sleep_for)
        except KeyboardInterrupt:
            log.info("Collector stopped by user.")
            break


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Institutional NSE Options Flow & Regime Collector")
    parser.add_argument(
        "--symbols",
        type=str,
        default=",".join(DEFAULT_SYMBOLS),
        help="Comma-separated index symbols (default: NIFTY,BANKNIFTY,FINNIFTY)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=POLL_INTERVAL_SECONDS,
        help="Polling interval in seconds (default: 180)",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=str(DEFAULT_DB_PATH),
        help=f"SQLite path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument("--once", action="store_true", help="Run one collection cycle and exit")
    parser.add_argument(
        "--market-hours-only",
        action="store_true",
        help="Only collect during NSE session (09:15-15:30 IST)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    sym_list = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not sym_list:
        log.error("No symbols specified.")
        sys.exit(1)
    run_collector(
        symbols=sym_list,
        interval_sec=max(30, args.interval),
        db_path=Path(args.db),
        once=args.once,
        market_hours_only=args.market_hours_only,
    )
