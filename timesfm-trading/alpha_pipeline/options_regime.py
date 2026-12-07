#!/usr/bin/env python3
"""
Market regime, NSE holiday check, and NIFTY options sentiment (PCR & OI walls).

Provides:
- is_nse_holiday(today)
- get_nifty_options_sentiment(env)
- get_market_regime(env, today, now_ist)
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_OPENALGO_URL = "http://127.0.0.1:5000/api/v1"

# Host mount path plus Docker named-volume fallback where OpenAlgo stores openalgo.db.
OPENALGO_DB_PATHS = (
    Path("/docker/openalgo/db/openalgo.db"),
    Path("/var/lib/docker/volumes/openalgo_openalgo_db/_data/openalgo.db"),
)

_SENTIMENT_TTL_SEC = 300.0
_SENTIMENT_LOCK = threading.Lock()
_SENTIMENT_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


def _sentiment_error(exc: Exception | str) -> dict[str, Any]:
    return {
        "pcr": None,
        "atm_strike": None,
        "underlying_ltp": None,
        "call_wall": None,
        "put_wall": None,
        "near_call_wall": False,
        "near_put_wall": False,
        "expiry": None,
        "error": str(exc),
    }


def _resolve_holiday_columns(conn: sqlite3.Connection) -> tuple[str, str, str] | None:
    """Inspect market_holidays schema via PRAGMA table_info and map date/name/type columns."""
    rows = conn.execute("PRAGMA table_info(market_holidays)").fetchall()
    if not rows:
        return None
    cols = {str(r[1]).lower(): str(r[1]) for r in rows}
    date_col = next((cols[c] for c in ("holiday_date", "date") if c in cols), None)
    name_col = next(
        (cols[c] for c in ("holiday_name", "description", "name") if c in cols),
        None,
    )
    type_col = next((cols[c] for c in ("holiday_type", "type") if c in cols), None)
    if not (date_col and name_col and type_col):
        return None
    return date_col, name_col, type_col


def is_nse_holiday(today: str) -> tuple[bool, str]:
    """Return (True, holiday_name) if `today` (YYYY-MM-DD) is an NSE TRADING_HOLIDAY."""
    db_path = next((p for p in OPENALGO_DB_PATHS if p.is_file()), None)
    if db_path is None:
        return False, ""

    try:
        uri = f"file:{db_path}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
            col_map = _resolve_holiday_columns(conn)
            if col_map is None:
                return False, ""
            date_col, name_col, type_col = col_map
            rows = conn.execute(
                f"SELECT {name_col}, {type_col} FROM market_holidays WHERE {date_col} = ?",
                (today,),
            ).fetchall()
            for name, holiday_type in rows:
                if str(holiday_type or "").strip().upper() == "TRADING_HOLIDAY":
                    return True, str(name or "TRADING_HOLIDAY")
    except Exception:
        return False, ""
    return False, ""


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)
        return out if out == out else None  # reject NaN
    except (TypeError, ValueError):
        return None


def get_nifty_options_sentiment(env: dict[str, str]) -> dict[str, Any]:
    """Fetch nearest-expiry NIFTY option chain and compute PCR + OI walls (5m TTL cache)."""
    env_map = env or {}
    api_key = env_map.get("OPENALGO_API_KEY", "").strip()
    if not api_key:
        return _sentiment_error("OPENALGO_API_KEY not set")

    base_url = env_map.get("OPENALGO_URL", DEFAULT_OPENALGO_URL).rstrip("/")
    cache_key = (base_url, api_key)
    now_mono = time.monotonic()

    with _SENTIMENT_LOCK:
        cached = _SENTIMENT_CACHE.get(cache_key)
        if cached is not None and (now_mono - cached[0]) < _SENTIMENT_TTL_SEC:
            return dict(cached[1])

    try:
        exp_resp = requests.post(
            f"{base_url}/expiry",
            json={
                "apikey": api_key,
                "symbol": "NIFTY",
                "exchange": "NFO",
                "instrumenttype": "options",
            },
            timeout=8,
        )
        exp_payload = exp_resp.json() if exp_resp.content else {}
        if exp_resp.status_code != 200 or exp_payload.get("status") != "success":
            raise RuntimeError(
                exp_payload.get("message") or f"/expiry HTTP {exp_resp.status_code}"
            )
        expiries = exp_payload.get("data") or []
        if not expiries:
            raise RuntimeError("No NIFTY option expiries returned")

        expiry_fmt = str(expiries[0]).replace("-", "").strip()

        oc_resp = requests.post(
            f"{base_url}/optionchain",
            json={
                "apikey": api_key,
                "underlying": "NIFTY",
                "exchange": "NSE_INDEX",
                "expiry_date": expiry_fmt,
                "strike_count": 8,
            },
            timeout=10,
        )
        oc_payload = oc_resp.json() if oc_resp.content else {}
        if oc_resp.status_code != 200 or oc_payload.get("status") != "success":
            raise RuntimeError(
                oc_payload.get("message") or f"/optionchain HTTP {oc_resp.status_code}"
            )

        ltp = _safe_float(oc_payload.get("underlying_ltp"))
        atm_strike = _safe_float(oc_payload.get("atm_strike"))
        chain = oc_payload.get("chain") or []

        total_ce_oi = 0.0
        total_pe_oi = 0.0
        ref_price = ltp if (ltp is not None and ltp > 0) else (atm_strike or 0.0)

        best_call: tuple[float, float] | None = None  # (oi, strike)
        best_put: tuple[float, float] | None = None  # (oi, strike)

        for row in chain:
            if not isinstance(row, dict):
                continue
            strike = _safe_float(row.get("strike"))
            ce_oi = _safe_float((row.get("ce") or {}).get("oi")) or 0.0
            pe_oi = _safe_float((row.get("pe") or {}).get("oi")) or 0.0
            total_ce_oi += max(0.0, ce_oi)
            total_pe_oi += max(0.0, pe_oi)

            if strike is not None and ref_price > 0:
                if strike >= ref_price and ce_oi > 0:
                    if best_call is None or ce_oi > best_call[0]:
                        best_call = (ce_oi, strike)
                if strike <= ref_price and pe_oi > 0:
                    if best_put is None or pe_oi > best_put[0]:
                        best_put = (pe_oi, strike)

        pcr = round(total_pe_oi / total_ce_oi, 3) if total_ce_oi > 0 else None
        call_wall = best_call[1] if best_call is not None else None
        put_wall = best_put[1] if best_put is not None else None

        near_call_wall = bool(
            call_wall is not None
            and ltp is not None
            and ltp > 0
            and 0.0 < (call_wall - ltp) / ltp * 100.0 <= 0.15
        )
        near_put_wall = bool(
            put_wall is not None
            and ltp is not None
            and ltp > 0
            and 0.0 < (ltp - put_wall) / ltp * 100.0 <= 0.15
        )

        result: dict[str, Any] = {
            "pcr": pcr,
            "atm_strike": atm_strike,
            "underlying_ltp": ltp,
            "call_wall": call_wall,
            "put_wall": put_wall,
            "near_call_wall": near_call_wall,
            "near_put_wall": near_put_wall,
            "expiry": expiry_fmt,
            "error": None,
        }
        with _SENTIMENT_LOCK:
            _SENTIMENT_CACHE[cache_key] = (time.monotonic(), dict(result))
        return result
    except Exception as exc:
        return _sentiment_error(exc)


def _fetch_nifty_bars_openalgo(
    env: dict[str, str], today: str
) -> list[tuple[datetime, float, float, float, float, float]]:
    api_key = env.get("OPENALGO_API_KEY", "").strip()
    if not api_key:
        return []
    base_url = env.get("OPENALGO_URL", DEFAULT_OPENALGO_URL).rstrip("/")
    today_dt = datetime.strptime(today, "%Y-%m-%d")
    start_date = (today_dt - timedelta(days=3)).strftime("%Y-%m-%d")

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
    if resp.status_code != 200 or payload.get("status") != "success":
        return []

    bars: list[tuple[datetime, float, float, float, float, float]] = []
    for b in payload.get("data") or []:
        ts_val = b.get("timestamp")
        if ts_val is None:
            continue
        bars.append(
            (
                datetime.fromtimestamp(float(ts_val), tz=IST),
                float(b["open"]),
                float(b["high"]),
                float(b["low"]),
                float(b["close"]),
                float(b.get("volume") or 0.0),
            )
        )
    return sorted(bars, key=lambda x: x[0])


def _fetch_nifty_bars_yf() -> list[tuple[datetime, float, float, float, float, float]]:
    df = yf.download("^NSEI", period="5d", interval="15m", progress=False, auto_adjust=False)
    if df is None or df.empty:
        return []

    def _col(name: str) -> list[float]:
        s = df[name]
        if hasattr(s, "columns"):
            s = s.iloc[:, 0]
        return [float(x) for x in s.to_numpy().reshape(-1)]

    ts_ist = [
        ts.tz_convert(IST) if ts.tzinfo else ts.tz_localize("UTC").tz_convert(IST)
        for ts in df.index
    ]
    opens = _col("Open")
    highs = _col("High")
    lows = _col("Low")
    closes = _col("Close")
    vols = _col("Volume")

    bars: list[tuple[datetime, float, float, float, float, float]] = []
    for ts, o, h, l, c, v in zip(ts_ist, opens, highs, lows, closes, vols):
        if o != o or h != h or l != l or c != c:  # skip NaN rows
            continue
        bars.append((ts.to_pydatetime(), o, h, l, c, 0.0 if v != v else v))
    return sorted(bars, key=lambda x: x[0])


def _filter_closed_today(
    bars: list[tuple[datetime, float, float, float, float, float]],
    today: str,
    now_norm: datetime,
) -> list[tuple[datetime, float, float, float, float, float]]:
    return [
        b
        for b in bars
        if b[0].strftime("%Y-%m-%d") == today and now_norm >= (b[0] + timedelta(minutes=15))
    ]


def _compute_nifty_dir(
    env: dict[str, str], today: str, now_ist: datetime
) -> tuple[int, float | None, float | None]:
    """Compute NIFTY 15m directional state (+1, -1, 0) from today's closed bars."""
    now_norm = now_ist.replace(tzinfo=IST) if now_ist.tzinfo is None else now_ist.astimezone(IST)
    bars: list[tuple[datetime, float, float, float, float, float]] = []
    try:
        bars = _fetch_nifty_bars_openalgo(env, today)
    except Exception:
        bars = []

    closed_today = _filter_closed_today(bars, today, now_norm)
    # Fall back to yfinance when OpenAlgo fails or lacks any bars for `today`.
    if not closed_today and not any(b[0].strftime("%Y-%m-%d") == today for b in bars):
        try:
            yf_bars = _fetch_nifty_bars_yf()
            closed_today = _filter_closed_today(yf_bars, today, now_norm)
        except Exception:
            pass
    if not closed_today:
        return 0, None, None

    open0 = closed_today[0][1]
    ltp = closed_today[-1][4]
    total_vol = sum(max(0.0, b[5]) for b in closed_today)
    if total_vol > 0:
        vwap_or_twap = (
            sum(((b[2] + b[3] + b[4]) / 3.0) * max(0.0, b[5]) for b in closed_today)
            / total_vol
        )
    else:
        vwap_or_twap = sum((b[2] + b[3] + b[4]) / 3.0 for b in closed_today) / len(closed_today)

    if ltp > vwap_or_twap and ltp >= open0:
        nifty_dir = 1
    elif ltp < vwap_or_twap and ltp <= open0:
        nifty_dir = -1
    else:
        nifty_dir = 0
    return nifty_dir, round(ltp, 2), round(vwap_or_twap, 2)


def get_market_regime(
    env: dict[str, str], today: str, now_ist: datetime
) -> dict[str, Any]:
    """Combine NSE holiday status, NIFTY 15m VWAP/TWAP + open direction, and options sentiment."""
    env_map = env or {}
    is_holiday, holiday_name = is_nse_holiday(today)
    nifty_dir, nifty_ltp, vwap_or_twap = _compute_nifty_dir(env_map, today, now_ist)
    sentiment = get_nifty_options_sentiment(env_map)

    pcr = sentiment.get("pcr")
    atm_strike = sentiment.get("atm_strike")
    call_wall = sentiment.get("call_wall")
    put_wall = sentiment.get("put_wall")
    near_call_wall = bool(sentiment.get("near_call_wall"))
    near_put_wall = bool(sentiment.get("near_put_wall"))

    allow_buy = (not is_holiday) and (nifty_dir >= 0)
    allow_sell = (not is_holiday) and (nifty_dir == -1)
    options_bonus_buy = (
        (5.0 if (pcr is not None and pcr >= 0.90) else (-3.0 if (pcr is not None and pcr < 0.70) else 0.0))
        + (-5.0 if near_call_wall else 0.0)
    )
    options_bonus_sell = (
        (5.0 if (pcr is not None and pcr <= 0.85) else (-3.0 if (pcr is not None and pcr > 1.15) else 0.0))
        + (-5.0 if near_put_wall else 0.0)
    )
    regime = 0 if is_holiday else nifty_dir

    reasons: list[str] = []
    if is_holiday:
        reasons.append(f"holiday:{holiday_name}")
    else:
        reasons.append(f"nifty_dir={nifty_dir}")
        if nifty_ltp is not None and vwap_or_twap is not None:
            reasons.append(f"ltp={nifty_ltp}/twap={vwap_or_twap}")
    if pcr is not None:
        reasons.append(f"pcr={pcr}")
    if near_call_wall:
        reasons.append(f"near_call_wall={call_wall}")
    if near_put_wall:
        reasons.append(f"near_put_wall={put_wall}")
    if sentiment.get("error"):
        reasons.append(f"opt_err={sentiment['error']}")

    return {
        "regime": regime,
        "nifty_dir": nifty_dir,
        "pcr": pcr,
        "atm_strike": atm_strike,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "near_call_wall": near_call_wall,
        "near_put_wall": near_put_wall,
        "is_holiday": is_holiday,
        "allow_buy": allow_buy,
        "allow_sell": allow_sell,
        "options_bonus_buy": options_bonus_buy,
        "options_bonus_sell": options_bonus_sell,
        "reason": "; ".join(reasons),
    }


def _load_dotenv(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    if env_path.is_file():
        for raw_line in env_path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    for key in ("OPENALGO_URL", "OPENALGO_API_KEY"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


if __name__ == "__main__":
    env_file = Path(__file__).resolve().parent.parent / ".env"
    loaded_env = _load_dotenv(env_file)

    print("1. is_nse_holiday('2026-11-24'):", is_nse_holiday("2026-11-24"))
    print("2. is_nse_holiday('2026-11-27'):", is_nse_holiday("2026-11-27"))
    print("3. get_nifty_options_sentiment(env):", get_nifty_options_sentiment(loaded_env))
    print(
        "4. get_market_regime(env, '2026-11-27', now_ist):",
        get_market_regime(loaded_env, "2026-11-27", datetime.now(IST)),
    )
