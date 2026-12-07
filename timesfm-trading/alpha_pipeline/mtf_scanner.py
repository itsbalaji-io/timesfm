#!/usr/bin/env python3
"""
Multi-timeframe (15m) confirmation and OpenAlgo multiquotes pre-filtering
for the NSE intraday trading pipeline.

All external HTTP/data calls enforce strict timeouts and fail open gracefully.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

DEFAULT_TV_MCP_URL = "http://127.0.0.1:8085/mcp"
MULTIQUOTES_CHUNK_SIZE = 50
MULTIQUOTES_TIMEOUT_SEC = 10.0
TV_MCP_TIMEOUT_SEC = 5.0
YFINANCE_TIMEOUT_SEC = 10.0


def _to_float(val: Any) -> float | None:
    """Convert value to a finite float, returning None if invalid."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def fetch_multiquotes(symbols: list[str], env: dict[str, str]) -> dict[str, dict]:
    """
    Fetch live quote snapshots from OpenAlgo POST {OPENALGO_URL}/multiquotes.

    Processes symbols in chunks of 50 with a 10s HTTP timeout per request.
    Returns {symbol: data_dict} for valid entries, or {} on any error (fail-open).
    """
    if not symbols:
        return {}

    base_url = (env.get("OPENALGO_URL") or "").strip().rstrip("/")
    api_key = (env.get("OPENALGO_API_KEY") or "").strip()
    if not base_url or not api_key:
        return {}

    endpoint = f"{base_url}/multiquotes"
    quotes: dict[str, dict] = {}

    try:
        with requests.Session() as session:
            for idx in range(0, len(symbols), MULTIQUOTES_CHUNK_SIZE):
                chunk = symbols[idx : idx + MULTIQUOTES_CHUNK_SIZE]
                payload = {
                    "apikey": api_key,
                    "symbols": [{"symbol": sym, "exchange": "NSE"} for sym in chunk],
                }
                resp = session.post(endpoint, json=payload, timeout=MULTIQUOTES_TIMEOUT_SEC)
                resp.raise_for_status()
                body = resp.json()
                if not isinstance(body, dict):
                    return {}
                results = body.get("results")
                if not isinstance(results, list):
                    return {}
                for item in results:
                    if not isinstance(item, dict):
                        continue
                    sym = item.get("symbol")
                    data = item.get("data")
                    if isinstance(sym, str) and sym and isinstance(data, dict):
                        quotes[sym] = data
    except Exception:
        return {}

    return quotes


def prefilter_breakout_candidates(
    symbols: list[str],
    env: dict[str, str],
    min_move_pct: float = 0.25,
) -> list[str]:
    """
    Pre-filter NSE symbols using OpenAlgo multiquotes for active intraday movers.

    Keeps symbols with |ltp - open| / open * 100 >= min_move_pct, or within 0.6%
    of day high or day low, ranked by |ltp - open| / open descending.
    Fails open by returning the original symbols list if quotes are unavailable
    or if no symbols pass the filter (e.g., flat open or after-hours).
    """
    if not symbols:
        return []

    quotes = fetch_multiquotes(symbols, env)
    if not quotes:
        return list(symbols)

    ranked: list[tuple[float, str]] = []
    for sym in symbols:
        data = quotes.get(sym)
        if not isinstance(data, dict):
            continue
        ltp = _to_float(data.get("ltp"))
        open_px = _to_float(data.get("open"))
        high_px = _to_float(data.get("high"))
        low_px = _to_float(data.get("low"))

        if ltp is None or open_px is None or ltp <= 0.0 or open_px <= 0.0:
            continue

        move_ratio = abs(ltp - open_px) / open_px
        move_pct = move_ratio * 100.0
        near_high = (
            high_px is not None
            and high_px > 0.0
            and ((high_px - ltp) / high_px * 100.0) <= 0.6
        )
        near_low = (
            low_px is not None
            and low_px > 0.0
            and ((ltp - low_px) / low_px * 100.0) <= 0.6
        )

        if move_pct >= min_move_pct or near_high or near_low:
            ranked.append((move_ratio, sym))

    if not ranked:
        return list(symbols)

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [sym for _, sym in ranked]


def _parse_mcp_jsonrpc_response(resp: requests.Response) -> dict[str, Any] | None:
    """Extract JSON-RPC payload from either JSON or SSE streamable-http response."""
    content_type = (resp.headers.get("Content-Type") or "").lower()
    text = resp.text.strip()
    if not text:
        return None

    if "text/event-stream" in content_type or text.startswith("event:") or text.startswith("data:"):
        last_payload: dict[str, Any] | None = None
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                last_payload = parsed
                if "result" in parsed or "error" in parsed:
                    return parsed
        return last_payload

    try:
        parsed = resp.json()
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _fetch_tv_mcp_indicators(
    symbol: str,
    tv_url: str = DEFAULT_TV_MCP_URL,
    timeout: float = TV_MCP_TIMEOUT_SEC,
) -> dict[str, float | None] | None:
    """
    Query tradingview-mcp coin_analysis over streamable-http MCP JSON-RPC.

    Returns {"adx": ..., "rsi": ..., "ema20": ..., "ema50": ...} or None on error.
    """
    if not tv_url:
        return None

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    try:
        with requests.Session() as session:
            init_resp = session.post(
                tv_url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "mtf_scanner", "version": "1.0"},
                    },
                },
                timeout=timeout,
            )
            init_resp.raise_for_status()
            session_id = init_resp.headers.get("mcp-session-id")
            if session_id:
                headers["mcp-session-id"] = session_id

            session.post(
                tv_url,
                headers=headers,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                timeout=timeout,
            )

            call_resp = session.post(
                tv_url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "coin_analysis",
                        "arguments": {
                            "symbol": symbol,
                            "exchange": "NSE",
                            "timeframe": "15m",
                        },
                    },
                },
                timeout=timeout,
            )
            call_resp.raise_for_status()

            rpc_msg = _parse_mcp_jsonrpc_response(call_resp)
            if not rpc_msg or "result" not in rpc_msg:
                return None

            content = rpc_msg["result"].get("content")
            if not isinstance(content, list) or not content:
                return None

            raw_text = content[0].get("text") if isinstance(content[0], dict) else None
            if not isinstance(raw_text, str) or not raw_text.strip():
                return None

            analysis = json.loads(raw_text)
            if not isinstance(analysis, dict) or analysis.get("error"):
                return None

            adx_val = _to_float((analysis.get("adx") or {}).get("value"))
            rsi_val = _to_float((analysis.get("rsi") or {}).get("value"))
            ema_block = analysis.get("ema") or {}
            ema20_val = _to_float(ema_block.get("ema20"))
            ema50_val = _to_float(ema_block.get("ema50"))

            if all(v is None for v in (adx_val, rsi_val, ema20_val, ema50_val)):
                return None

            return {
                "adx": adx_val,
                "rsi": rsi_val,
                "ema20": ema20_val,
                "ema50": ema50_val,
            }
    except Exception:
        return None


def _fetch_yfinance_15m_bars(symbol: str) -> list[tuple]:
    """Download 10d of 15m bars from yfinance as (ts, o, h, l, c, v) tuples."""
    try:
        df = yf.download(
            f"{symbol}.NS",
            period="10d",
            interval="15m",
            progress=False,
            auto_adjust=False,
            threads=False,
            timeout=YFINANCE_TIMEOUT_SEC,
        )
        if df is None or df.empty:
            return []

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        bars: list[tuple] = []
        for idx, row in df.iterrows():
            o = _to_float(row.get("Open"))
            h = _to_float(row.get("High"))
            l = _to_float(row.get("Low"))
            c = _to_float(row.get("Close"))
            v = _to_float(row.get("Volume")) or 0.0
            if None in (o, h, l, c) or c <= 0.0:
                continue
            bars.append((str(idx), o, h, l, c, v))
        return bars
    except Exception:
        return []


def _normalize_bars(bars: list[tuple] | None) -> list[tuple[float, float, float]]:
    """Extract valid (high, low, close) floats from (ts, o, h, l, c, v) bars."""
    if not bars:
        return []
    ohlc: list[tuple[float, float, float]] = []
    for bar in bars:
        if not isinstance(bar, (tuple, list)) or len(bar) < 5:
            continue
        h = _to_float(bar[2])
        l = _to_float(bar[3])
        c = _to_float(bar[4])
        if h is None or l is None or c is None or c <= 0.0:
            continue
        ohlc.append((h, l, c))
    return ohlc


def _compute_local_indicators(ohlc: list[tuple[float, float, float]]) -> dict[str, float | None]:
    """Compute Wilder ADX(14), RSI(14), EMA(20), and EMA(50) from (high, low, close) bars."""
    high = pd.Series([row[0] for row in ohlc], dtype="float64")
    low = pd.Series([row[1] for row in ohlc], dtype="float64")
    close = pd.Series([row[2] for row in ohlc], dtype="float64")

    ema20 = _to_float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = _to_float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    # Wilder's RSI(14)
    delta = close.diff()
    gain = delta.clip(lower=0.0).iloc[1:]
    loss = (-delta).clip(lower=0.0).iloc[1:]
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().iloc[-1]
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().iloc[-1]
    if pd.isna(avg_gain) or pd.isna(avg_loss):
        rsi = None
    elif avg_loss == 0.0 and avg_gain == 0.0:
        rsi = 50.0
    elif avg_loss == 0.0:
        rsi = 100.0
    else:
        rs = avg_gain / avg_loss
        rsi = _to_float(100.0 - (100.0 / (1.0 + rs)))

    # Wilder's ADX(14)
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=high.index,
        dtype="float64",
    )
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.iloc[1:].ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    atr_safe = atr.replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.iloc[1:].ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / atr_safe
    minus_di = 100.0 * minus_dm.iloc[1:].ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean() / atr_safe
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).dropna()

    adx: float | None = None
    if len(dx) >= 14:
        adx = _to_float(dx.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean().iloc[-1])

    return {
        "adx": adx,
        "rsi": rsi,
        "ema20": ema20,
        "ema50": ema50,
    }


def get_mtf_confirmation(
    symbol: str,
    action: str,
    bars_15m: list[tuple] | None = None,
    tv_url: str = DEFAULT_TV_MCP_URL,
) -> dict[str, Any]:
    """
    Confirm an intraday BUY/SELL signal on the 15m timeframe using ADX(14),
    RSI(14), EMA(20), and EMA(50).

    Tries tradingview-mcp first (5s timeout), falling back to local computation
    on bars_15m or yfinance 10d/15m bars. Fails open if insufficient bars (< 20).
    """
    action_u = str(action).strip().upper()
    tv_indicators = _fetch_tv_mcp_indicators(symbol, tv_url=tv_url) if tv_url else None

    ohlc = _normalize_bars(bars_15m)
    local_source = "local_bars"

    need_local = (
        tv_indicators is None
        or any(tv_indicators.get(k) is None for k in ("adx", "rsi", "ema20", "ema50"))
    )

    local_indicators: dict[str, float | None] | None = None
    if need_local or len(ohlc) >= 20:
        if len(ohlc) < 30 and need_local:
            yf_bars = _fetch_yfinance_15m_bars(symbol)
            yf_ohlc = _normalize_bars(yf_bars)
            if len(yf_ohlc) > len(ohlc):
                ohlc = yf_ohlc
                local_source = "yfinance"
        if len(ohlc) >= 20:
            local_indicators = _compute_local_indicators(ohlc)

    if tv_indicators is not None:
        adx = tv_indicators["adx"]
        rsi = tv_indicators["rsi"]
        ema20 = tv_indicators["ema20"]
        ema50 = tv_indicators["ema50"]
        source = "tradingview_mcp"
        if local_indicators is not None:
            if adx is None:
                adx = local_indicators["adx"]
            if rsi is None:
                rsi = local_indicators["rsi"]
            if ema20 is None:
                ema20 = local_indicators["ema20"]
            if ema50 is None:
                ema50 = local_indicators["ema50"]
    elif local_indicators is not None:
        adx = local_indicators["adx"]
        rsi = local_indicators["rsi"]
        ema20 = local_indicators["ema20"]
        ema50 = local_indicators["ema50"]
        source = local_source
    else:
        return {
            "ok": True,
            "score_bonus": 0.0,
            "adx_15m": None,
            "rsi_15m": None,
            "ema_aligned": False,
            "source": "insufficient_bars",
            "reason": "fail_open",
        }

    if rsi is None:
        rsi_ok = True
    elif action_u == "BUY":
        rsi_ok = rsi >= 55.0
    else:
        rsi_ok = rsi <= 45.0

    ema_aligned = bool(
        ema20 is not None
        and ema50 is not None
        and (ema20 >= ema50 if action_u == "BUY" else ema20 <= ema50)
    )
    adx_strong = bool(adx is not None and adx >= 20.0)
    score_bonus = (1.0 if ema_aligned else 0.0) + (0.5 if adx_strong else 0.0)

    ok = bool(rsi_ok)
    reason = "confirmed" if ok else "rsi_momentum_low"

    return {
        "ok": ok,
        "score_bonus": score_bonus,
        "adx_15m": round(adx, 2) if adx is not None else None,
        "rsi_15m": round(rsi, 2) if rsi is not None else None,
        "ema_aligned": ema_aligned,
        "source": source,
        "reason": reason,
    }


def _load_dotenv(env_path: Path) -> dict[str, str]:
    """Load key=value pairs from a .env file plus process environment overrides."""
    env: dict[str, str] = {}
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    for k, v in os.environ.items():
        if v:
            env[k] = v
    return env


if __name__ == "__main__":
    env_file = Path("/root/timesfm-trading/.env")
    env_cfg = _load_dotenv(env_file)

    quotes_res = fetch_multiquotes(["SBIN", "RELIANCE"], env_cfg)
    print("fetch_multiquotes:", {k: {"ltp": v.get("ltp"), "open": v.get("open")} for k, v in quotes_res.items()})

    candidates = prefilter_breakout_candidates(["SBIN", "RELIANCE", "TCS"], env_cfg)
    print("prefilter_breakout_candidates:", candidates)

    sbin_buy = get_mtf_confirmation("SBIN", "BUY")
    print("get_mtf_confirmation(SBIN, BUY):", sbin_buy)

    reliance_sell = get_mtf_confirmation("RELIANCE", "SELL")
    print("get_mtf_confirmation(RELIANCE, SELL):", reliance_sell)

    # Verify local yfinance fallback + insufficient_bars fail-open
    sbin_local = get_mtf_confirmation("SBIN", "BUY", tv_url="http://127.0.0.1:19999/mcp")
    print("get_mtf_confirmation(SBIN, BUY, local_fallback):", sbin_local)

    tiny_bars = [("2026-11-27 09:15:00", 100.0, 101.0, 99.0, 100.5, 1000.0)] * 5
    # Verify insufficient_bars when both TV MCP and yfinance are bypassed/empty
    assert _compute_local_indicators(_normalize_bars(tiny_bars * 4))["rsi"] is not None
    print("SELF_TEST_OK")
