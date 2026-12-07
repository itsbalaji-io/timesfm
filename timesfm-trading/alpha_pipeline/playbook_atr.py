#!/usr/bin/env python3
"""Daily fundamental/TA playbook builder and ATR-adaptive intraday gating helpers."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_PLAYBOOK_PATH = Path(__file__).resolve().parent / "daily_playbook.json"
DEFAULT_BRIDGE_URL = "http://127.0.0.1:5055"
DEFAULT_SCREENER_URL = "http://127.0.0.1:3002"
DEFAULT_TRADINGAGENTS_URL = "http://127.0.0.1:8008"

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_MM_ALIASES = ("M&M", "M%26M", "MAHINDRA", "MM")


def _parse_float(raw: Any) -> float | None:
    """Extract the first numeric value from a string or number."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    cleaned = str(raw).replace(",", "")
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _compute_fund_bias(roe: float | None, pe: float | None) -> int:
    if roe is not None and roe >= 15.0 and (pe is None or pe <= 45.0):
        return 1
    if (roe is not None and roe < 8.0) or (pe is not None and pe > 80.0):
        return -1
    return 0


def _load_bridge_token() -> str:
    tok = os.environ.get("BRIDGE_API_TOKEN", "").strip()
    if tok:
        return tok
    conf = Path("/root/config/bridge_auth.conf")
    if conf.exists():
        try:
            for line in conf.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("BRIDGE_API_TOKEN="):
                    return line.split("=", 1)[1].strip().strip("'\"")
        except Exception:
            pass
    return ""


def _fetch_blacklist(bridge_url: str) -> list[str]:
    url = f"{bridge_url.rstrip('/')}/api/blacklist"
    try:
        tok = _load_bridge_token()
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        resp = requests.get(url, headers=headers, timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("blacklist") if isinstance(payload, dict) else []
        return [str(x).strip().upper() for x in (items or []) if str(x).strip()]
    except Exception as exc:
        logger.warning("Blacklist fetch failed (%s): %s", url, exc)
        return []


def _fetch_fundamentals(watchlist: list[str], screener_url: str) -> dict[str, dict[str, Any]]:
    base = screener_url.rstrip("/")
    fundamentals: dict[str, dict[str, Any]] = {}
    cleaned_symbols = [str(s).strip().upper() for s in watchlist if str(s).strip()]

    for i in range(0, len(cleaned_symbols), 10):
        batch = cleaned_symbols[i : i + 10]
        encoded = ",".join(urllib.parse.quote(sym, safe="") for sym in batch)
        url = f"{base}/api/compare?symbols={encoded}"
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("data") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                continue
            for item in rows:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get("symbol", "")).strip().upper()
                if not sym:
                    continue
                roe = _parse_float(item.get("roe"))
                pe = _parse_float(item.get("pe"))
                fundamentals[sym] = {
                    "roe": roe,
                    "pe": pe,
                    "fund_bias": _compute_fund_bias(roe, pe),
                }
        except Exception as exc:
            logger.warning("Screener batch fetch failed (%s): %s", batch, exc)

    return fundamentals


def _fetch_ta_map(ta_url: str) -> dict[str, dict[str, str]]:
    url = f"{ta_url.rstrip('/')}/api/companies"
    ta_map: dict[str, dict[str, str]] = {}
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("companies") if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            return ta_map
        for item in rows:
            if not isinstance(item, dict):
                continue
            company = str(item.get("company", "")).strip().upper()
            if not company:
                continue
            rating = str(item.get("latest_rating") or item.get("rating") or "").strip()
            latest_date = str(item.get("latest_date") or "").strip()
            ta_map[company] = {
                "rating": rating,
                "latest_date": latest_date,
            }
    except Exception as exc:
        logger.warning("TradingAgents fetch failed (%s): %s", url, exc)
        return ta_map

    if "M&M" not in ta_map:
        for alias in _MM_ALIASES:
            if alias in ta_map:
                ta_map["M&M"] = dict(ta_map[alias])
                break

    return ta_map


def build_daily_playbook(
    watchlist: list[str],
    env: dict[str, str],
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Build and persist the daily pre-market playbook from bridge, screener, and TradingAgents."""
    today = datetime.now(IST).strftime("%Y-%m-%d")
    bridge_url = env.get("BRIDGE_URL") or DEFAULT_BRIDGE_URL
    screener_url = env.get("SCREENER_URL") or DEFAULT_SCREENER_URL
    ta_url = env.get("TRADINGAGENTS_URL") or DEFAULT_TRADINGAGENTS_URL

    playbook: dict[str, Any] = {
        "date": today,
        "generated_at": datetime.now(IST).isoformat(),
        "blacklist": _fetch_blacklist(bridge_url),
        "fundamentals": _fetch_fundamentals(watchlist, screener_url),
        "ta": _fetch_ta_map(ta_url),
    }

    target = Path(output_path) if output_path is not None else DEFAULT_PLAYBOOK_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(playbook, indent=2, sort_keys=True), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed writing daily playbook to %s: %s", target, exc)

    return playbook


def load_daily_playbook(today: str, path: Path | None = None) -> dict[str, Any]:
    """Load daily_playbook.json if present and matching today's date; otherwise return empty skeleton."""
    empty: dict[str, Any] = {
        "date": today,
        "blacklist": [],
        "fundamentals": {},
        "ta": {},
    }
    target = Path(path) if path is not None else DEFAULT_PLAYBOOK_PATH
    if not target.exists():
        return empty
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed reading daily playbook from %s: %s", target, exc)
        return empty

    if not isinstance(data, dict) or data.get("date") != today:
        return empty

    return {
        "date": today,
        "blacklist": list(data.get("blacklist") or []),
        "fundamentals": dict(data.get("fundamentals") or {}),
        "ta": dict(data.get("ta") or {}),
    }


def compute_atr_pct(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    period: int = 14,
) -> float:
    """Compute ATR as a percentage of the latest close; returns 0.55 on insufficient/invalid bars."""
    n = min(len(highs), len(lows), len(closes))
    if period <= 0 or n < period + 1:
        return 0.55
    last_close = float(closes[-1])
    if last_close <= 0:
        return 0.55

    trs: list[float] = []
    for i in range(1, n):
        h = float(highs[i])
        l = float(lows[i])
        prev_c = float(closes[i - 1])
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))

    atr = sum(trs[-period:]) / period
    return (atr / last_close) * 100.0


def compute_atr_stops(
    action: str,
    entry: float,
    atr_pct: float,
    env: dict[str, str],
) -> tuple[float, float, float]:
    """Compute ATR-adaptive (sl_price, target1_price, target2_price) rounded to 2 decimals."""
    del env
    act = action.strip().upper()
    if act not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported action: {action!r}")

    sl_pct = min(max(1.5 * atr_pct, 0.70), 1.10)
    t1_pct = min(max(1.4 * sl_pct, 1.10), 1.30)
    t2_pct = min(max(2.1 * sl_pct, 1.60), 2.00)

    if act == "BUY":
        sl_price = round(entry * (1.0 - sl_pct / 100.0), 2)
        t1_price = round(entry * (1.0 + t1_pct / 100.0), 2)
        t2_price = round(entry * (1.0 + t2_pct / 100.0), 2)
    else:
        sl_price = round(entry * (1.0 + sl_pct / 100.0), 2)
        t1_price = round(entry * (1.0 - t1_pct / 100.0), 2)
        t2_price = round(entry * (1.0 - t2_pct / 100.0), 2)

    return sl_price, t1_price, t2_price


def kronos_atr_passes(
    action: str,
    ltp: float,
    p_low: float,
    p_high: float,
    exp_ret: float,
    atr_pct: float,
) -> tuple[bool, str]:
    """Evaluate whether a Kronos forecast band clears ATR-adaptive return, room, and risk limits."""
    if ltp <= 0:
        return False, "invalid_ltp"

    act = action.strip().upper()
    if act not in ("BUY", "SELL"):
        return False, f"invalid_action:{action}"

    min_exp = max(0.18, min(0.45 * atr_pct, 0.35))
    min_room = max(0.55, min(1.1 * atr_pct, 0.90))
    max_adv = max(0.65, min(1.3 * atr_pct, 1.05))

    if act == "BUY":
        room_pct = (p_high - ltp) / ltp * 100.0
        adv_pct = (ltp - p_low) / ltp * 100.0
        if exp_ret < min_exp:
            return False, f"exp_ret {exp_ret:.2f}% < {min_exp:.2f}%"
    else:
        room_pct = (ltp - p_low) / ltp * 100.0
        adv_pct = (p_high - ltp) / ltp * 100.0
        if exp_ret > -min_exp:
            return False, f"exp_ret {exp_ret:.2f}% > -{min_exp:.2f}%"

    if room_pct < min_room:
        return False, f"room {room_pct:.2f}% < {min_room:.2f}%"
    if adv_pct >= max_adv:
        return False, f"adverse {adv_pct:.2f}% >= {max_adv:.2f}%"

    return True, f"ok(exp={exp_ret:+.2f}%,room={room_pct:.2f}%,adv={adv_pct:.2f}%)"


def compute_conviction_tier(signals: dict[str, Any]) -> tuple[float, str, float]:
    """Score trade conviction (0..100) and map to (score, tier, size_multiplier)."""
    vol_ratio = max(0.0, float(signals.get("vol_ratio") or 0.0))
    ext_pct = max(0.0, float(signals.get("ext_pct") or 0.0))
    mtf_bonus = max(0.0, min(float(signals.get("mtf_bonus") or 0.0), 1.0))
    ta_verdict = str(signals.get("ta_verdict") or "").strip().upper()
    tfm_aligned = bool(signals.get("tfm_aligned", False))
    kronos_aligned = bool(signals.get("kronos_aligned", False))
    news_bonus = max(0.0, min(float(signals.get("news_bonus") or 0.0), 1.5))
    depth_bonus = max(0.0, min(float(signals.get("depth_bonus") or 0.0), 0.75))
    fund_bias_aligned = bool(signals.get("fund_bias_aligned", False))
    options_bonus = max(-8.0, min(float(signals.get("options_bonus") or 0.0), 5.0))

    raw_score = (
        50.0
        + min(vol_ratio, 3.0) * 5.0
        - min(ext_pct, 0.5) * 10.0
        + mtf_bonus * 10.0
        + (10.0 if ta_verdict == "ALIGNED" else 0.0)
        + (8.0 if tfm_aligned else 0.0)
        + (10.0 if kronos_aligned else 0.0)
        + news_bonus * 5.0
        + depth_bonus * 5.0
        + (5.0 if fund_bias_aligned else 0.0)
        + options_bonus
    )
    score = max(0.0, min(100.0, raw_score))
    rounded = round(score, 1)

    if score >= 75.0:
        return rounded, "A+", 1.0
    if score >= 55.0:
        return rounded, "B", 0.5
    return rounded, "SKIP", 0.0


def _load_runtime_env() -> dict[str, str]:
    env: dict[str, str] = {}
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            env[k.strip()] = v.strip()
    for key in ("BRIDGE_URL", "SCREENER_URL", "TRADINGAGENTS_URL"):
        if key in os.environ and os.environ[key]:
            env[key] = os.environ[key]
    return env


def _run_unit_tests() -> None:
    # 1. compute_atr_pct
    assert compute_atr_pct([100.0] * 10, [99.0] * 10, [99.5] * 10) == 0.55
    assert compute_atr_pct([100.0] * 20, [99.0] * 20, [0.0] * 20) == 0.55
    highs = [101.0] * 20
    lows = [99.0] * 20
    closes = [100.0] * 20
    atr_pct = compute_atr_pct(highs, lows, closes, period=14)
    assert abs(atr_pct - 2.0) < 1e-9, f"Expected 2.0, got {atr_pct}"

    # 2. compute_atr_stops
    # atr_pct=0.20 -> sl=0.70, t1=1.10, t2=1.60
    assert compute_atr_stops("BUY", 1000.0, 0.20, {}) == (993.0, 1011.0, 1016.0)
    # atr_pct=0.60 -> sl=0.90, t1=1.26, t2=1.89
    assert compute_atr_stops("SELL", 1000.0, 0.60, {}) == (1009.0, 987.4, 981.1)
    # atr_pct=1.20 -> sl=1.10, t1=1.30, t2=2.00
    assert compute_atr_stops("BUY", 100.0, 1.20, {}) == (98.9, 101.3, 102.0)

    # 3. kronos_atr_passes
    # atr_pct=0.50 -> min_exp=0.225, min_room=0.55, max_adv=0.65
    ok, reason = kronos_atr_passes("BUY", 100.0, 99.5, 100.8, 0.30, 0.50)
    assert ok, reason
    ok, _ = kronos_atr_passes("BUY", 100.0, 99.5, 100.8, 0.15, 0.50)
    assert not ok
    ok, _ = kronos_atr_passes("BUY", 100.0, 99.5, 100.4, 0.30, 0.50)
    assert not ok
    ok, _ = kronos_atr_passes("BUY", 100.0, 99.3, 100.8, 0.30, 0.50)
    assert not ok
    ok, reason = kronos_atr_passes("SELL", 100.0, 99.2, 100.4, -0.30, 0.50)
    assert ok, reason
    ok, _ = kronos_atr_passes("SELL", 100.0, 99.2, 100.4, 0.10, 0.50)
    assert not ok

    # 4. compute_conviction_tier
    assert compute_conviction_tier(
        {
            "vol_ratio": 2.0,
            "ext_pct": 0.1,
            "mtf_bonus": 1.0,
            "ta_verdict": "ALIGNED",
            "tfm_aligned": True,
            "kronos_aligned": True,
            "news_bonus": 1.0,
            "depth_bonus": 0.5,
            "fund_bias_aligned": True,
        }
    ) == (100.0, "A+", 1.0)
    assert compute_conviction_tier({"vol_ratio": 1.5, "ext_pct": 0.2}) == (55.5, "B", 0.5)
    assert compute_conviction_tier({"vol_ratio": 0.0, "ext_pct": 0.5}) == (45.0, "SKIP", 0.0)

    # 5. load_daily_playbook fallback on missing / stale date
    missing = load_daily_playbook("2099-01-01", Path("/tmp/nonexistent_playbook_xyz.json"))
    assert missing == {"date": "2099-01-01", "blacklist": [], "fundamentals": {}, "ta": {}}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build daily playbook and run ATR self-tests.")
    parser.add_argument("--write", action="store_true", help="Write daily_playbook.json to default path.")
    args = parser.parse_args()

    _run_unit_tests()
    env = _load_runtime_env()
    symbols = ["SBIN", "RELIANCE", "TCS", "INFY", "M&M"]

    if args.write:
        pb = build_daily_playbook(symbols, env)
        loaded = load_daily_playbook(pb["date"])
        out_label = str(DEFAULT_PLAYBOOK_PATH)
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "daily_playbook.json"
            pb = build_daily_playbook(symbols, env, output_path=tmp_path)
            loaded = load_daily_playbook(pb["date"], path=tmp_path)
            stale = load_daily_playbook("1999-01-01", path=tmp_path)
            assert stale["fundamentals"] == {}
            out_label = f"{tmp_path} (temp)"

    assert loaded["date"] == pb["date"]
    print(
        f"PASS unit_tests | playbook date={pb['date']} path={out_label} "
        f"blacklist={len(pb['blacklist'])} fundamentals={pb['fundamentals']} "
        f"ta_count={len(pb['ta'])} ta_mm={pb['ta'].get('M&M')}"
    )


if __name__ == "__main__":
    main()
