#!/usr/bin/env python3
"""
Intraday 30-min Opening Range Breakout (ORB) + VWAP + TimesFM Directional & Band Filter (₹50,000 Paper Capital).
Routes MIS paper orders to OpenAlgo Analyzer Mode when OPENALGO_API_KEY is configured,
and always logs trades, gross PnL & net PnL (after estimated costs) to intraday_paper.sqlite.
"""

import argparse
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
import yfinance as yf
from candles import detect_candle_patterns
from alpha_pipeline.options_regime import get_market_regime
from alpha_pipeline.mtf_scanner import prefilter_breakout_candidates, get_mtf_confirmation
from alpha_pipeline.news_shield import check_news_catalyst
from alpha_pipeline.depth_guard import check_orderbook_depth
from alpha_pipeline.playbook_atr import (
    build_daily_playbook,
    load_daily_playbook,
    compute_atr_pct,
    compute_atr_stops,
    compute_conviction_tier,
)
from alpha_pipeline.risk_engine import (
    ensure_v4_columns,
    check_daily_loss_breaker,
    evaluate_position_step,
)

IST = timezone(timedelta(hours=5, minutes=30))
STRATEGY_VERSION = "v4_unified_alpha"

BASE_DIR = Path(__file__).resolve().parent
PAPER_DB = BASE_DIR / "intraday_paper.sqlite"
TIMESFM_DB = BASE_DIR / "paper_monitor.sqlite"
CANDLES_DB = BASE_DIR / "candles_15m.sqlite"
WATCHLIST_PATH = BASE_DIR / "watchlist.txt"
ENV_PATH = BASE_DIR / ".env"

ENV_KEYS = (
    "OPENALGO_URL",
    "OPENALGO_API_KEY",
    "OPENALGO_STRATEGY",
    "TOTAL_CAPITAL",
    "CAPITAL_PER_TRADE",
    "MIS_LEVERAGE",
    "MAX_OPEN_POSITIONS",
    "STOP_LOSS_PCT",
    "TARGET_PCT",
    "MIN_BAND_ROOM_PCT",
    "ENTRY_CUTOFF_IST",
    "ESTIMATED_COST_PER_TRADE",
    "TRADINGAGENTS_URL",
    "TA_SHADOW_MODE",
    "TA_MAX_AGE_DAYS",
    "MAX_BREAKOUT_EXT_PCT",
    "MAX_OR_RANGE_PCT",
    "MIN_VOL_RATIO",
    "BREAKEVEN_TRIGGER_PCT",
    "TRAIL_PCT",
    "MIN_TFM_5D_BIAS_PCT",
    "FREELLMAPI_URL",
    "FREELLMAPI_KEY",
    "SEARXNG_URL",
    "TV_MCP_URL",
    "SCREENER_URL",
    "BRIDGE_URL",
    "MAX_DAILY_LOSS",
    "PARTIAL_BOOK_ENABLED",
    "PARTIAL_BOOK_PCT",
    "PARTIAL_BOOK_FRAC",
)


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    for k in ENV_KEYS:
        if k in os.environ and os.environ[k]:
            env[k] = os.environ[k]
    return env


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS intraday_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            action TEXT NOT NULL,
            qty INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            orh REAL NOT NULL,
            orl REAL NOT NULL,
            timesfm_q10 REAL,
            timesfm_q90 REAL,
            sl_price REAL NOT NULL,
            target_price REAL NOT NULL,
            exit_price REAL,
            pnl REAL,
            net_pnl REAL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            candle_pattern TEXT,
            strategy_version TEXT,
            openalgo_order_id TEXT,
            created_at TEXT NOT NULL,
            closed_at TEXT,
            UNIQUE(trade_date, symbol)
        )
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(intraday_trades)").fetchall()}
    if "candle_pattern" not in cols:
        conn.execute("ALTER TABLE intraday_trades ADD COLUMN candle_pattern TEXT")
    if "net_pnl" not in cols:
        conn.execute("ALTER TABLE intraday_trades ADD COLUMN net_pnl REAL")
    if "strategy_version" not in cols:
        conn.execute("ALTER TABLE intraday_trades ADD COLUMN strategy_version TEXT")
    if "ta_rating" not in cols:
        conn.execute("ALTER TABLE intraday_trades ADD COLUMN ta_rating TEXT")
    if "ta_shadow_verdict" not in cols:
        conn.execute("ALTER TABLE intraday_trades ADD COLUMN ta_shadow_verdict TEXT")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ta_signals (
            symbol TEXT PRIMARY KEY,
            rating TEXT,
            latest_date TEXT,
            fetched_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    ensure_v4_columns(conn)


def load_watchlist() -> list[str]:
    if WATCHLIST_PATH.exists():
        return [
            line.strip().upper()
            for line in WATCHLIST_PATH.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"]


def get_timesfm_signal(
    symbol: str,
    today_open: float | None = None,
) -> tuple[float | None, float | None, float | None]:
    """Return (1d_q10, 1d_q90, 5d_expected_return_pct) from TimesFM forecasts.

    On gap days (>0.4% vs base_close), re-anchors the 1d percentage band around today_open.
    """
    if not TIMESFM_DB.exists():
        return None, None, None
    tconn = sqlite3.connect(TIMESFM_DB)
    try:
        row_1d = tconn.execute(
            """
            SELECT base_close, q10_price, q90_price
            FROM forecasts
            WHERE symbol = ? AND horizon_days = 1
            ORDER BY id DESC LIMIT 1
            """,
            (symbol,),
        ).fetchone()
        row_5d = tconn.execute(
            """
            SELECT expected_return_pct
            FROM forecasts
            WHERE symbol = ? AND horizon_days = 5
            ORDER BY id DESC LIMIT 1
            """,
            (symbol,),
        ).fetchone()
        base_close = float(row_1d[0]) if (row_1d and row_1d[0] is not None) else None
        q10 = float(row_1d[1]) if row_1d else None
        q90 = float(row_1d[2]) if row_1d else None
        if (
            today_open is not None
            and today_open > 0
            and base_close is not None
            and base_close > 0
            and q10 is not None
            and q90 is not None
            and abs(today_open - base_close) / base_close * 100.0 > 0.4
        ):
            q10 = round(today_open * (q10 / base_close), 2)
            q90 = round(today_open * (q90 / base_close), 2)
        exp_ret_5d = float(row_5d[0]) if (row_5d and row_5d[0] is not None) else None
        return q10, q90, exp_ret_5d
    finally:
        tconn.close()


def get_nifty_regime(env: dict[str, str], today: str, now_ist: datetime) -> int:
    """Return +1 bullish, -1 bearish, 0 neutral based on NIFTY 50 closed 15m bars vs open & VWAP/TWAP."""
    bars: list[tuple[datetime, float, float, float, float, float]] = []
    api_key = env.get("OPENALGO_API_KEY", "")
    if api_key:
        base_url = env.get("OPENALGO_URL", "http://127.0.0.1:5000/api/v1").rstrip("/")
        start_date = (now_ist - timedelta(days=3)).strftime("%Y-%m-%d")
        try:
            resp = requests.post(
                f"{base_url}/history",
                json={
                    "apikey": api_key,
                    "symbol": "NIFTY",
                    "exchange": "NSE_INDEX",
                    "interval": "15m",
                    "start_date": start_date,
                    "end_date": today,
                },
                timeout=10,
            )
            payload = resp.json() if resp.content else {}
            if resp.status_code == 200 and payload.get("status") == "success":
                for b in payload.get("data") or []:
                    bars.append((
                        datetime.fromtimestamp(b["timestamp"], tz=IST),
                        float(b["open"]),
                        float(b["high"]),
                        float(b["low"]),
                        float(b["close"]),
                        float(b.get("volume") or 0.0),
                    ))
        except Exception:
            bars = []

    if not bars:
        try:
            df = yf.download("^NSEI", period="5d", interval="15m", progress=False, auto_adjust=False)
            if df is not None and not df.empty:
                ts_ist = [
                    ts.tz_convert(IST) if ts.tzinfo else ts.tz_localize("UTC").tz_convert(IST)
                    for ts in df.index
                ]
                def _col(name: str) -> list[float]:
                    s = df[name]
                    if hasattr(s, "columns"):
                        s = s.iloc[:, 0]
                    return [float(x) for x in s.to_numpy().reshape(-1)]
                for ts, o, h, l, c, v in zip(ts_ist, _col("Open"), _col("High"), _col("Low"), _col("Close"), _col("Volume")):
                    bars.append((ts, o, h, l, c, v))
        except Exception:
            return 0

    closed_today = sorted(
        [b for b in bars if b[0].strftime("%Y-%m-%d") == today and now_ist >= b[0] + timedelta(minutes=15)],
        key=lambda x: x[0],
    )
    if not closed_today:
        return 0

    tot_vol = sum(b[5] for b in closed_today)
    if tot_vol > 0:
        vwap_or_twap = sum(((b[2] + b[3] + b[4]) / 3.0) * b[5] for b in closed_today) / tot_vol
    else:
        vwap_or_twap = sum((b[2] + b[3] + b[4]) / 3.0 for b in closed_today) / len(closed_today)

    nifty_open = closed_today[0][1]
    nifty_ltp = closed_today[-1][4]
    if nifty_ltp > vwap_or_twap and nifty_ltp >= nifty_open:
        return 1
    if nifty_ltp < vwap_or_twap and nifty_ltp <= nifty_open:
        return -1
    return 0


def get_5d_trend(symbol: str, today: str) -> int:
    """Return +1 if last daily close > 5-day avg close, -1 if below, 0 if unavailable."""
    if not CANDLES_DB.exists():
        return 0
    cconn = sqlite3.connect(CANDLES_DB)
    try:
        rows = cconn.execute(
            """
            SELECT c.trade_date, c.close
            FROM candles_15m c
            JOIN (
                SELECT trade_date, MAX(ts_ist) AS max_ts
                FROM candles_15m
                WHERE symbol = ? AND trade_date < ?
                GROUP BY trade_date
                ORDER BY trade_date DESC
                LIMIT 5
            ) d ON c.trade_date = d.trade_date AND c.ts_ist = d.max_ts
            WHERE c.symbol = ?
            ORDER BY c.trade_date ASC
            """,
            (symbol, today, symbol),
        ).fetchall()
        if len(rows) < 5:
            return 0
        closes = [float(r[1]) for r in rows]
        avg_5d = sum(closes) / len(closes)
        return 1 if closes[-1] > avg_5d else (-1 if closes[-1] < avg_5d else 0)
    finally:
        cconn.close()


TA_BULLISH = {"BUY", "OVERWEIGHT"}
TA_BEARISH = {"SELL", "UNDERWEIGHT"}
TA_NEUTRAL = {"HOLD"}


def fetch_ta_companies(conn: sqlite3.Connection, env: dict[str, str]) -> dict[str, tuple[str, str]]:
    """Fetch latest TradingAgents ratings (fast local GET) with SQLite cache fallback."""
    base_url = env.get("TRADINGAGENTS_URL", "http://127.0.0.1:8008").rstrip("/")
    now_iso = datetime.now(IST).isoformat()
    result: dict[str, tuple[str, str]] = {}
    try:
        resp = requests.get(f"{base_url}/api/companies", timeout=3)
        if resp.status_code == 200:
            for item in resp.json() or []:
                sym = str(item.get("company", "")).strip().upper()
                rating = str(item.get("latest_rating", "")).strip()
                latest_date = str(item.get("latest_date", "")).strip()
                if sym and rating:
                    result[sym] = (rating, latest_date)
                    conn.execute(
                        "INSERT OR REPLACE INTO ta_signals (symbol, rating, latest_date, fetched_at) VALUES (?, ?, ?, ?)",
                        (sym, rating, latest_date, now_iso),
                    )
            conn.commit()
            return result
    except Exception:
        pass

    for sym, rating, latest_date in conn.execute("SELECT symbol, rating, latest_date FROM ta_signals").fetchall():
        if sym and rating:
            result[sym] = (rating, latest_date or "")
    return result


def evaluate_ta_shadow(
    symbol: str,
    action: str,
    ta_map: dict[str, tuple[str, str]],
    max_age_days: int,
    now_ist: datetime,
) -> tuple[str | None, str]:
    """Return (ta_rating, verdict) in {'ALIGNED','NEUTRAL','VETO','STALE','MISSING'}."""
    info = ta_map.get(symbol.upper())
    if not info:
        return None, "MISSING"
    rating, latest_date = info
    age_days: int | None = None
    if latest_date:
        try:
            dt = datetime.fromisoformat(latest_date.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (now_ist.date() - dt.astimezone(IST).date()).days
        except Exception:
            age_days = None
    if age_days is not None and age_days > max_age_days:
        return rating, "STALE"

    r_up = rating.upper()
    if r_up in TA_NEUTRAL:
        return rating, "NEUTRAL"
    if (action == "BUY" and r_up in TA_BULLISH) or (action == "SELL" and r_up in TA_BEARISH):
        return rating, "ALIGNED"
    if (action == "BUY" and r_up in TA_BEARISH) or (action == "SELL" and r_up in TA_BULLISH):
        return rating, "VETO"
    return rating, "NEUTRAL"


def run_ta_sync(conn: sqlite3.Connection, env: dict[str, str]) -> dict:
    """Queue async TradingAgents analysis for stale or missing watchlist symbols."""
    base_url = env.get("TRADINGAGENTS_URL", "http://127.0.0.1:8008").rstrip("/")
    max_age_days = int(env.get("TA_MAX_AGE_DAYS", "3"))
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    ta_map = fetch_ta_companies(conn, env)

    fresh: list[dict] = []
    queued: list[dict] = []
    errors: list[dict] = []

    for sym in load_watchlist():
        rating, verdict = evaluate_ta_shadow(sym, "BUY", ta_map, max_age_days, now_ist)
        if verdict not in ("MISSING", "STALE"):
            fresh.append({"symbol": sym, "rating": rating, "latest_date": ta_map[sym][1]})
            continue
        try:
            resp = requests.post(
                f"{base_url}/api/analyze/async",
                json={"ticker": sym, "date": today, "asset_type": "stock"},
                timeout=10,
            )
            data = resp.json() if resp.content else {}
            if resp.status_code == 200:
                queued.append({"symbol": sym, "job_id": data.get("job_id") or data.get("id") or "queued"})
            else:
                errors.append({"symbol": sym, "status": resp.status_code, "error": str(data)[:160]})
        except Exception as exc:
            errors.append({"symbol": sym, "error": str(exc)})

    return {"date": today, "fresh": fresh, "queued": queued, "errors": errors}


def is_openalgo_analyzer_mode(env: dict[str, str]) -> bool:
    api_key = env.get("OPENALGO_API_KEY", "")
    if not api_key:
        return False
    base = env.get("OPENALGO_URL", "http://127.0.0.1:5000/api/v1").rstrip("/")
    try:
        resp = requests.post(f"{base}/analyzer", json={"apikey": api_key}, timeout=10)
        data = resp.json() if resp.content else {}
        return resp.status_code == 200 and bool(data.get("data", {}).get("analyze_mode"))
    except Exception as exc:
        print(f"[timesfm-intraday] OpenAlgo analyzer check failed: {exc}", flush=True)
        return False


def place_openalgo_order(env: dict[str, str], symbol: str, action: str, qty: int) -> str | None:
    if not is_openalgo_analyzer_mode(env):
        print(f"[timesfm-intraday] Skipping OpenAlgo order for {symbol}: Analyzer Mode is not active.", flush=True)
        return None
    api_key = env.get("OPENALGO_API_KEY", "")
    if not api_key:
        return None
    url = f"{env.get('OPENALGO_URL', 'http://127.0.0.1:5000/api/v1').rstrip('/')}/placeorder"
    payload = {
        "apikey": api_key,
        "strategy": env.get("OPENALGO_STRATEGY", "TimesFM_ORB_Paper"),
        "symbol": symbol,
        "action": action,
        "exchange": "NSE",
        "pricetype": "MARKET",
        "product": "MIS",
        "quantity": str(qty),
    }
    resp = requests.post(url, json=payload, timeout=15)
    data = resp.json()
    if resp.status_code == 200 and data.get("status") == "success":
        return str(data.get("orderid", "OK"))
    raise RuntimeError(f"OpenAlgo placeorder failed ({resp.status_code}): {data}")


def close_openalgo_positions(env: dict[str, str]) -> dict:
    if not is_openalgo_analyzer_mode(env):
        return {"skipped": "Analyzer Mode is not active"}
    api_key = env.get("OPENALGO_API_KEY", "")
    if not api_key:
        return {"skipped": "OPENALGO_API_KEY not set"}
    url = f"{env.get('OPENALGO_URL', 'http://127.0.0.1:5000/api/v1').rstrip('/')}/closeposition"
    payload = {
        "apikey": api_key,
        "strategy": env.get("OPENALGO_STRATEGY", "TimesFM_ORB_Paper"),
    }
    resp = requests.post(url, json=payload, timeout=15)
    return resp.json()


def _build_bar_snapshot(
    today_bars: list[tuple[datetime, float, float, float, float, float]],
    latest_date: str,
    now_ist: datetime,
    all_bars: list[tuple[datetime, float, float, float, float, float]] | None = None,
) -> dict | None:
    if not today_bars:
        return None

    latest_ts, _, latest_high, latest_low, live_ltp, _ = today_bars[-1]
    # Exclude currently forming 15m candle from entry signals & pattern detection
    closed_bars = [b for b in today_bars if now_ist >= b[0] + timedelta(minutes=15)]

    snap: dict = {
        "bar_date": latest_date,
        "today_open": float(today_bars[0][1]),
        "live_ltp": live_ltp,
        "latest_high": latest_high,
        "latest_low": latest_low,
        "latest_ts": latest_ts,
        "ready_for_entry": False,
        "signal_price": None,
        "orh": None,
        "orl": None,
        "or_pct": None,
        "vwap": None,
        "vol_ratio": 1.0,
        "atr_pct": 0.55,
        "bars_15m": all_bars or today_bars,
        "pattern": None,
    }

    # Need at least 3 closed 15m bars: bars[0..1] = 30m OR (9:15-9:45), bar[2]+ = breakout
    if len(closed_bars) >= 3:
        opens = [b[1] for b in closed_bars]
        highs = [b[2] for b in closed_bars]
        lows = [b[3] for b in closed_bars]
        closes = [b[4] for b in closed_bars]
        vols = [b[5] for b in closed_bars]

        cum_pv = sum(((h + l + c) / 3.0) * v for h, l, c, v in zip(highs, lows, closes, vols))
        cum_v = sum(vols)
        vwap = (cum_pv / cum_v) if cum_v > 0 else closes[-1]
        orh = max(highs[0], highs[1])
        orl = min(lows[0], lows[1])
        or_pct = ((orh - orl) / orl * 100.0) if orl > 0 else 999.0

        vol_ratio = 1.0
        atr_pct = 0.55
        if all_bars:
            last_closed_ts = closed_bars[-1][0]
            upto_bars = [b for b in all_bars if b[0] <= last_closed_ts]
            prior_vols = [b[5] for b in upto_bars[:-1]][-20:]
            if len(prior_vols) >= 5:
                avg_vol_20 = sum(prior_vols) / len(prior_vols)
                if avg_vol_20 > 0:
                    vol_ratio = vols[-1] / avg_vol_20
            if len(upto_bars) >= 15:
                atr_pct = compute_atr_pct(
                    [b[2] for b in upto_bars],
                    [b[3] for b in upto_bars],
                    [b[4] for b in upto_bars],
                )

        snap.update(
            {
                "ready_for_entry": True,
                "signal_price": closes[-1],
                "orh": orh,
                "orl": orl,
                "or_pct": or_pct,
                "vwap": vwap,
                "vol_ratio": vol_ratio,
                "atr_pct": atr_pct,
                "bars_15m": [b for b in (all_bars or closed_bars) if b[0] <= closed_bars[-1][0]],
                "pattern": detect_candle_patterns(opens, highs, lows, closes),
            }
        )

    return snap


def fetch_latest_15m_openalgo(symbol: str, env: dict[str, str]) -> dict | None:
    api_key = env.get("OPENALGO_API_KEY", "")
    if not api_key:
        return None
    base_url = env.get("OPENALGO_URL", "http://127.0.0.1:5000/api/v1").rstrip("/")
    now_ist = datetime.now(IST)
    start_date = (now_ist - timedelta(days=5)).strftime("%Y-%m-%d")
    end_date = now_ist.strftime("%Y-%m-%d")

    time.sleep(0.4)  # Stay safely under Zerodha 3 req/s historical limit
    resp = requests.post(
        f"{base_url}/history",
        json={
            "apikey": api_key,
            "symbol": symbol,
            "exchange": "NSE",
            "interval": "15m",
            "start_date": start_date,
            "end_date": end_date,
        },
        timeout=10,
    )
    payload = resp.json()
    if resp.status_code != 200 or payload.get("status") != "success":
        return None

    bars = payload.get("data") or []
    if not bars:
        return None

    all_bars = sorted(
        [
            (
                datetime.fromtimestamp(b["timestamp"], tz=IST),
                float(b["open"]),
                float(b["high"]),
                float(b["low"]),
                float(b["close"]),
                float(b.get("volume") or 0.0),
            )
            for b in bars
        ],
        key=lambda x: x[0],
    )
    latest_date = all_bars[-1][0].strftime("%Y-%m-%d")
    today_bars = [b for b in all_bars if b[0].strftime("%Y-%m-%d") == latest_date]
    return _build_bar_snapshot(today_bars, latest_date, now_ist, all_bars=all_bars)


def fetch_latest_15m(symbol: str, env: dict[str, str] | None = None) -> dict | None:
    if env:
        try:
            oa_snap = fetch_latest_15m_openalgo(symbol, env)
            if oa_snap is not None:
                return oa_snap
        except Exception:
            pass

    df = yf.download(f"{symbol}.NS", period="5d", interval="15m", progress=False, auto_adjust=True)
    if df is None or df.empty:
        return None

    now_ist = datetime.now(IST)
    ts_ist = [
        ts.tz_convert(IST) if ts.tzinfo else ts.tz_localize("UTC").tz_convert(IST)
        for ts in df.index
    ]
    latest_date = ts_ist[-1].strftime("%Y-%m-%d")

    def _col(name: str) -> list[float]:
        s = df[name]
        if hasattr(s, "columns"):
            s = s.iloc[:, 0]
        return [float(x) for x in s.to_numpy().reshape(-1)]

    opens = _col("Open")
    highs = _col("High")
    lows = _col("Low")
    closes = _col("Close")
    vols = _col("Volume")

    all_bars = sorted(list(zip(ts_ist, opens, highs, lows, closes, vols)), key=lambda x: x[0])
    today_bars = [b for b in all_bars if b[0].strftime("%Y-%m-%d") == latest_date]
    return _build_bar_snapshot(today_bars, latest_date, now_ist, all_bars=all_bars)


def _check_exit_price(action: str, sl: float, tgt: float, snap: dict, entry_ts_ist: datetime) -> float | None:
    """Return exit price if SL or Target was hit on live price or post-entry bar high/low."""
    ltp = snap["live_ltp"]
    use_hl = snap["latest_ts"] >= entry_ts_ist
    hi = snap["latest_high"] if use_hl else ltp
    lo = snap["latest_low"] if use_hl else ltp

    if action == "BUY":
        if ltp <= sl:
            return ltp
        if lo <= sl:
            return sl
        if ltp >= tgt:
            return ltp
        if hi >= tgt:
            return tgt
    else:
        if ltp >= sl:
            return ltp
        if hi >= sl:
            return sl
        if ltp <= tgt:
            return ltp
        if lo <= tgt:
            return tgt
    return None


def _parse_created_ist(created_at: str) -> datetime:
    dt = datetime.fromisoformat(created_at)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST)


def fetch_live_quote(symbol: str, env: dict[str, str]) -> float | None:
    """Fetch live LTP from OpenAlgo /quotes endpoint."""
    api_key = env.get("OPENALGO_API_KEY", "")
    if not api_key:
        return None
    base_url = env.get("OPENALGO_URL", "http://127.0.0.1:5000/api/v1").rstrip("/")
    try:
        resp = requests.post(
            f"{base_url}/quotes",
            json={"apikey": api_key, "symbol": symbol, "exchange": "NSE"},
            timeout=8,
        )
        data = resp.json() if resp.content else {}
        if resp.status_code == 200 and data.get("status") == "success":
            ltp = float((data.get("data") or {}).get("ltp") or 0.0)
            return ltp if ltp > 0 else None
    except Exception:
        pass
    return None


def compute_trailed_sl(
    action: str,
    entry: float,
    current_sl: float,
    ltp: float,
    be_trigger_pct: float,
    trail_pct: float,
) -> float:
    """Ratchet SL to breakeven (+0.05% fee cushion) and trail behind favorable price."""
    be_frac = be_trigger_pct / 100.0
    trail_frac = trail_pct / 100.0
    if action == "BUY":
        if (ltp - entry) / entry >= be_frac:
            be_sl = round(entry * 1.0005, 2)
            trail_sl = round(ltp * (1.0 - trail_frac), 2)
            return max(current_sl, be_sl, trail_sl)
        return current_sl
    if (entry - ltp) / entry >= be_frac:
        be_sl = round(entry * 0.9995, 2)
        trail_sl = round(ltp * (1.0 + trail_frac), 2)
        return min(current_sl, be_sl, trail_sl)
    return current_sl


def manage_open_trades(conn: sqlite3.Connection, env: dict[str, str], use_quotes: bool = True) -> list[dict]:
    """Trail SLs, book partials if enabled, and close any OPEN trades whose SL or Target was hit."""
    open_rows = conn.execute(
        """
        SELECT id, symbol, action, qty, entry_price, sl_price, target_price,
               target1_price, COALESCE(partial_booked, 0), COALESCE(partial_pnl, 0.0), created_at
        FROM intraday_trades
        WHERE status = 'OPEN'
        """
    ).fetchall()
    if not open_rows:
        return []

    cost_per_trade = float(env.get("ESTIMATED_COST_PER_TRADE", "40"))
    now_ist = datetime.now(IST)
    hhmm = now_ist.strftime("%H:%M")

    closed_now: list[dict] = []
    for tid, sym, action, qty, entry, sl, tgt, t1, partial_booked, partial_pnl, created_at in open_rows:
        ltp = fetch_live_quote(sym, env) if use_quotes else None
        if ltp is None:
            snap = fetch_latest_15m(sym, env)
            ltp = snap["live_ltp"] if snap else None
        if ltp is None:
            continue

        pos = {
            "action": action,
            "qty": qty,
            "entry_price": entry,
            "sl_price": sl,
            "target_price": tgt,
            "target1_price": t1,
            "partial_booked": partial_booked,
        }
        step = evaluate_position_step(pos, ltp, hhmm, env)
        decision = step["decision"]

        if decision == "PARTIAL_EXIT":
            p_qty = int(step["partial_qty"])
            rem_qty = int(step["remaining_qty"])
            exit_px = float(step["exit_price"])
            new_sl = float(step["new_sl"])
            p_gross = (exit_px - entry) * p_qty if action == "BUY" else (entry - exit_px) * p_qty
            new_partial_pnl = round(float(partial_pnl or 0.0) + p_gross, 2)
            exit_action = "SELL" if action == "BUY" else "BUY"
            try:
                place_openalgo_order(env, sym, exit_action, p_qty)
            except Exception:
                pass
            conn.execute(
                "UPDATE intraday_trades SET qty = ?, partial_booked = 1, partial_pnl = ?, sl_price = ? WHERE id = ?",
                (rem_qty, new_partial_pnl, new_sl, tid),
            )
            closed_now.append({"symbol": sym, "partial_qty": p_qty, "exit": round(exit_px, 2), "partial_pnl": round(p_gross, 2)})
        elif decision == "FULL_EXIT":
            exit_px = float(step["exit_price"])
            rem_gross = (exit_px - entry) * qty if action == "BUY" else (entry - exit_px) * qty
            tot_gross = float(partial_pnl or 0.0) + rem_gross
            tot_cost = cost_per_trade + (20.0 if partial_booked else 0.0)
            net_pnl = tot_gross - tot_cost
            exit_action = "SELL" if action == "BUY" else "BUY"
            try:
                place_openalgo_order(env, sym, exit_action, qty)
            except Exception:
                pass
            conn.execute(
                "UPDATE intraday_trades SET exit_price = ?, pnl = ?, net_pnl = ?, status = 'CLOSED', closed_at = ? WHERE id = ?",
                (round(exit_px, 2), round(tot_gross, 2), round(net_pnl, 2), now_ist.isoformat(), tid),
            )
            closed_now.append({"symbol": sym, "exit": round(exit_px, 2), "pnl": round(tot_gross, 2), "net_pnl": round(net_pnl, 2), "reason": step.get("reason")})
        elif decision == "TRAIL_ONLY":
            conn.execute("UPDATE intraday_trades SET sl_price = ? WHERE id = ?", (float(step["new_sl"]), tid))

    conn.commit()
    return closed_now


def run_scan(conn: sqlite3.Connection, env: dict[str, str]) -> dict:
    cash_per_trade = float(env.get("CAPITAL_PER_TRADE", "15000"))
    leverage = float(env.get("MIS_LEVERAGE", "5"))
    trade_value = cash_per_trade * leverage
    max_open = int(env.get("MAX_OPEN_POSITIONS", "2"))
    min_room_pct = float(env.get("MIN_BAND_ROOM_PCT", "0.8"))
    entry_cutoff = env.get("ENTRY_CUTOFF_IST", "11:30")
    ta_max_age_days = int(env.get("TA_MAX_AGE_DAYS", "3"))
    ta_shadow_mode = env.get("TA_SHADOW_MODE", "false").lower() != "false"
    max_ext_pct = float(env.get("MAX_BREAKOUT_EXT_PCT", "0.5"))
    max_or_pct = float(env.get("MAX_OR_RANGE_PCT", "1.8"))
    min_vol_ratio = float(env.get("MIN_VOL_RATIO", "1.2"))
    min_tfm_5d_bias = float(env.get("MIN_TFM_5D_BIAS_PCT", "0.3"))
    max_daily_loss = float(env.get("MAX_DAILY_LOSS", "1000"))
    tv_url = env.get("TV_MCP_URL", "http://127.0.0.1:8085/mcp")

    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    ta_map = fetch_ta_companies(conn, env)

    # 1. Check SL / Trail / Target on open trades first
    closed_now = manage_open_trades(conn, env, use_quotes=True)

    # 2. Shared Daily Loss Circuit Breaker
    kronos_db = Path("/root/kronos-trading/kronos_paper.sqlite")
    breaker_tripped, day_net_pnl = check_daily_loss_breaker([PAPER_DB, kronos_db], today, max_daily_loss)

    open_count = conn.execute("SELECT COUNT(*) FROM intraday_trades WHERE status = 'OPEN'").fetchone()[0]
    opened_now = []
    regime_info = None

    if not breaker_tripped and now_ist.strftime("%H:%M") <= entry_cutoff and open_count < max_open:
        regime_info = get_market_regime(env, today, now_ist)
        if not regime_info.get("is_holiday"):
            playbook = load_daily_playbook(today)
            blacklist = set(playbook.get("blacklist") or [])
            scan_syms = [s for s in prefilter_breakout_candidates(load_watchlist(), env) if s not in blacklist]
            candidates = []
            for sym in scan_syms:
                exists = conn.execute(
                    "SELECT 1 FROM intraday_trades WHERE trade_date = ? AND symbol = ?", (today, sym)
                ).fetchone()
                if exists:
                    continue

                snap = fetch_latest_15m(sym, env)
                if not snap or snap["bar_date"] != today or not snap["ready_for_entry"]:
                    continue
                if snap["or_pct"] is not None and snap["or_pct"] > max_or_pct:
                    continue
                if snap["vol_ratio"] < min_vol_ratio:
                    continue

                ltp = snap["signal_price"]
                orh = snap["orh"]
                orl = snap["orl"]
                vwap = snap["vwap"]
                pattern = snap["pattern"]

                q10, q90, exp_ret_5d = get_timesfm_signal(sym, today_open=snap.get("today_open"))
                if exp_ret_5d is not None and abs(exp_ret_5d) >= min_tfm_5d_bias:
                    bias = 1 if exp_ret_5d > 0 else -1
                else:
                    bias = get_5d_trend(sym, today)

                buy_ext_pct = (ltp - orh) / orh * 100.0
                sell_ext_pct = (orl - ltp) / orl * 100.0
                buy_room_pct = ((q90 - ltp) / ltp * 100.0) if q90 is not None else 2.0
                sell_room_pct = ((ltp - q10) / ltp * 100.0) if q10 is not None else 2.0

                action = None
                if (
                    ltp > orh
                    and buy_ext_pct <= max_ext_pct
                    and ltp > vwap
                    and regime_info.get("allow_buy", True)
                    and bias in (1, 0)
                    and (q90 is None or buy_room_pct >= min_room_pct)
                ):
                    action = "BUY"
                elif (
                    ltp < orl
                    and sell_ext_pct <= max_ext_pct
                    and ltp < vwap
                    and regime_info.get("allow_sell", False)
                    and bias in (-1, 0)
                    and (q10 is None or sell_room_pct >= min_room_pct)
                ):
                    action = "SELL"

                if not action:
                    continue

                ta_rating, ta_verdict = evaluate_ta_shadow(sym, action, ta_map, ta_max_age_days, now_ist)
                if not ta_shadow_mode and ta_verdict == "VETO":
                    continue

                mtf = get_mtf_confirmation(sym, action, bars_15m=snap.get("bars_15m"), tv_url=tv_url)
                if not mtf.get("ok", True):
                    continue

                news = check_news_catalyst(sym, action, env)
                if news.get("block"):
                    continue

                depth = check_orderbook_depth(sym, action, env)
                if not depth.get("ok", True):
                    continue

                ext_pct = buy_ext_pct if action == "BUY" else sell_ext_pct
                tfm_aligned = exp_ret_5d is not None and ((action == "BUY" and exp_ret_5d > 0) or (action == "SELL" and exp_ret_5d < 0))
                fund_bias = int(((playbook.get("fundamentals") or {}).get(sym) or {}).get("fund_bias") or 0)
                fund_aligned = (action == "BUY" and fund_bias == 1) or (action == "SELL" and fund_bias == -1)
                score, tier, size_mult = compute_conviction_tier(
                    {
                        "vol_ratio": snap["vol_ratio"],
                        "ext_pct": ext_pct,
                        "mtf_bonus": mtf.get("score_bonus", 0.0),
                        "ta_verdict": ta_verdict,
                        "tfm_aligned": tfm_aligned,
                        "kronos_aligned": False,
                        "news_bonus": news.get("score_bonus", 0.0),
                        "depth_bonus": depth.get("score_bonus", 0.0),
                        "fund_bias_aligned": fund_aligned,
                        "options_bonus": regime_info.get("options_bonus_buy" if action == "BUY" else "options_bonus_sell", 0.0),
                    }
                )
                if tier == "SKIP" or size_mult <= 0.0:
                    continue

                sl, t1, t2 = compute_atr_stops(action, ltp, float(snap.get("atr_pct") or 0.55), env)
                candidates.append((score, tier, size_mult, sym, action, ltp, orh, orl, q10, q90, vwap, sl, t1, t2, pattern, bias, ta_rating, ta_verdict))

            candidates.sort(key=lambda c: c[0], reverse=True)
            for score, tier, size_mult, sym, action, ltp, orh, orl, q10, q90, vwap, sl, t1, t2, pattern, bias, ta_rating, ta_verdict in candidates[: max_open - open_count]:
                qty = max(1, int((trade_value * size_mult) // ltp))

                order_id = None
                order_note = "local-only"
                try:
                    order_id = place_openalgo_order(env, sym, action, qty)
                    if order_id:
                        order_note = f"openalgo:{order_id}"
                except Exception as exc:
                    order_note = f"openalgo-err:{exc}"

                conn.execute(
                    """
                    INSERT INTO intraday_trades
                    (trade_date, symbol, action, qty, initial_qty, entry_price, orh, orl, timesfm_q10, timesfm_q90, sl_price, target1_price, target_price, status, candle_pattern, strategy_version, ta_rating, ta_shadow_verdict, conviction_tier, conviction_score, openalgo_order_id, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (today, sym, action, qty, qty, round(ltp, 2), round(orh, 2), round(orl, 2), q10, q90, sl, t1, t2, pattern, STRATEGY_VERSION, ta_rating, ta_verdict, tier, score, order_id, now_ist.isoformat()),
                )
                conn.commit()
                open_count += 1
                opened_now.append({
                    "symbol": sym,
                    "action": action,
                    "qty": qty,
                    "tier": tier,
                    "entry": round(ltp, 2),
                    "vwap": round(vwap, 2),
                    "sl": sl,
                    "target1": t1,
                    "target": t2,
                    "bias": bias,
                    "score": round(score, 2),
                    "ta_rating": ta_rating,
                    "ta_shadow_verdict": ta_verdict,
                    "pattern": pattern,
                    "route": order_note,
                })

    return {
        "date": today,
        "version": STRATEGY_VERSION,
        "breaker_tripped": breaker_tripped,
        "day_net_pnl": day_net_pnl,
        "market_regime": regime_info,
        "opened": opened_now,
        "closed": closed_now,
        "open_positions": open_count,
    }


def run_squareoff(conn: sqlite3.Connection, env: dict[str, str]) -> dict:
    cost_per_trade = float(env.get("ESTIMATED_COST_PER_TRADE", "40"))
    now_ist = datetime.now(IST)
    open_rows = conn.execute(
        "SELECT id, symbol, action, qty, entry_price FROM intraday_trades WHERE status = 'OPEN'"
    ).fetchall()

    squared = []
    for tid, sym, action, qty, entry in open_rows:
        snap = fetch_latest_15m(sym, env)
        ltp = snap["live_ltp"] if snap else entry
        pnl = (ltp - entry) * qty if action == "BUY" else (entry - ltp) * qty
        net_pnl = pnl - cost_per_trade
        conn.execute(
            "UPDATE intraday_trades SET exit_price = ?, pnl = ?, net_pnl = ?, status = 'SQUARED_OFF', closed_at = ? WHERE id = ?",
            (round(ltp, 2), round(pnl, 2), round(net_pnl, 2), now_ist.isoformat(), tid),
        )
        squared.append({"symbol": sym, "exit": round(ltp, 2), "pnl": round(pnl, 2), "net_pnl": round(net_pnl, 2)})
    conn.commit()

    oa_res = close_openalgo_positions(env)
    return {"squared_off": squared, "openalgo": oa_res}


def get_report(conn: sqlite3.Connection) -> dict:
    total, closed, total_pnl, total_net_pnl, wins = conn.execute(
        """
        SELECT COUNT(*),
               SUM(CASE WHEN status != 'OPEN' THEN 1 ELSE 0 END),
               COALESCE(SUM(pnl), 0),
               COALESCE(SUM(COALESCE(net_pnl, pnl)), 0),
               SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END)
        FROM intraday_trades
        """
    ).fetchone()
    closed = closed or 0
    wins = wins or 0
    win_rate = round((wins / closed) * 100.0, 1) if closed > 0 else 0.0
    by_version = [
        {
            "version": v or "v1_legacy",
            "trades": n,
            "wins": w or 0,
            "gross_pnl": round(float(gp or 0), 2),
            "net_pnl": round(float(np_ or 0), 2),
        }
        for v, n, w, gp, np_ in conn.execute(
            """
            SELECT strategy_version,
                   COUNT(*),
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END),
                   COALESCE(SUM(pnl), 0),
                   COALESCE(SUM(COALESCE(net_pnl, pnl)), 0)
            FROM intraday_trades
            GROUP BY strategy_version
            """
        ).fetchall()
    ]
    by_ta_shadow = [
        {
            "verdict": v or "UNTRACKED",
            "trades": n,
            "wins": w or 0,
            "gross_pnl": round(float(gp or 0), 2),
            "net_pnl": round(float(np_ or 0), 2),
        }
        for v, n, w, gp, np_ in conn.execute(
            """
            SELECT ta_shadow_verdict,
                   COUNT(*),
                   SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END),
                   COALESCE(SUM(pnl), 0),
                   COALESCE(SUM(COALESCE(net_pnl, pnl)), 0)
            FROM intraday_trades
            GROUP BY ta_shadow_verdict
            """
        ).fetchall()
    ]
    by_pattern = [
        {"pattern": p or "Unknown", "trades": n, "pnl": round(float(pnl or 0), 2)}
        for p, n, pnl in conn.execute(
            "SELECT candle_pattern, COUNT(*), COALESCE(SUM(pnl), 0) FROM intraday_trades GROUP BY candle_pattern"
        ).fetchall()
    ]
    return {
        "capital": 50000,
        "total_trades": total or 0,
        "closed_trades": closed,
        "win_rate_pct": win_rate,
        "total_pnl": round(float(total_pnl or 0), 2),
        "total_net_pnl": round(float(total_net_pnl or 0), 2),
        "by_version": by_version,
        "by_ta_shadow": by_ta_shadow,
        "by_pattern": by_pattern,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TimesFM + OpenAlgo Intraday Paper Engine (50k)")
    parser.add_argument("mode", choices=["scan", "squareoff", "report", "ta-sync", "check-exits", "playbook"])
    args = parser.parse_args()

    env = load_env()
    conn = sqlite3.connect(PAPER_DB)
    init_db(conn)
    try:
        if args.mode == "scan":
            res = run_scan(conn, env)
        elif args.mode == "squareoff":
            res = run_squareoff(conn, env)
        elif args.mode == "ta-sync":
            res = run_ta_sync(conn, env)
        elif args.mode == "playbook":
            res = build_daily_playbook(load_watchlist(), env)
        elif args.mode == "check-exits":
            closed = manage_open_trades(conn, env, use_quotes=True)
            open_cnt = conn.execute("SELECT COUNT(*) FROM intraday_trades WHERE status = 'OPEN'").fetchone()[0]
            res = {"closed": closed, "open_positions": open_cnt}
        else:
            res = get_report(conn)
        print(json.dumps(res, indent=2))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
