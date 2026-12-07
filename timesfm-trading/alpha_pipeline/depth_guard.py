"""Orderbook depth guard and imbalance scorer using OpenAlgo /depth."""

from __future__ import annotations

from typing import Any

import requests

DEFAULT_OPENALGO_URL = "http://127.0.0.1:5000/api/v1"
DEPTH_TIMEOUT_SEC = 6
MAX_SPREAD_PCT = 0.15


def _fail_open(buy_qty: float = 0.0, sell_qty: float = 0.0) -> dict[str, Any]:
    return {
        "ok": True,
        "spread_pct": None,
        "imbalance_ratio": None,
        "buy_qty": buy_qty,
        "sell_qty": sell_qty,
        "score_bonus": 0.0,
        "reason": "depth_inactive_fail_open",
    }


def _evaluate_depth(
    action: str,
    spread_pct: float,
    imbalance_ratio: float,
    buy_qty: float,
    sell_qty: float,
) -> dict[str, Any]:
    """Evaluate active orderbook spread and bid/ask imbalance rules."""
    act = action.strip().upper()
    ok = True
    score_bonus = 0.0
    reason = "depth_ok"

    if spread_pct > MAX_SPREAD_PCT:
        ok = False
        reason = "wide_spread"
    elif act == "BUY":
        if imbalance_ratio < 0.85:
            ok = False
            reason = "heavy_ask_wall"
        elif imbalance_ratio >= 1.25:
            score_bonus = 0.75
    elif act == "SELL":
        if imbalance_ratio > 1.15:
            ok = False
            reason = "heavy_bid_wall"
        elif imbalance_ratio <= 0.80:
            score_bonus = 0.75
    else:
        reason = "unknown_action_fail_open"

    return {
        "ok": ok,
        "spread_pct": spread_pct,
        "imbalance_ratio": imbalance_ratio,
        "buy_qty": buy_qty,
        "sell_qty": sell_qty,
        "score_bonus": score_bonus,
        "reason": reason,
    }


def check_orderbook_depth(
    symbol: str,
    action: str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Fetch OpenAlgo orderbook depth for NSE symbol and evaluate entry quality.

    Fails open when API key is missing, request fails, or book is inactive/incomplete.
    """
    api_key = env.get("OPENALGO_API_KEY", "").strip()
    if not api_key:
        return _fail_open()

    base_url = env.get("OPENALGO_URL", DEFAULT_OPENALGO_URL).strip().rstrip("/")
    if not base_url:
        base_url = DEFAULT_OPENALGO_URL

    try:
        resp = requests.post(
            f"{base_url}/depth",
            json={"apikey": api_key, "symbol": symbol, "exchange": "NSE"},
            timeout=DEPTH_TIMEOUT_SEC,
        )
        payload = resp.json() if resp.content else {}
    except Exception:
        return _fail_open()

    if resp.status_code != 200 or not isinstance(payload, dict):
        return _fail_open()
    if payload.get("status") != "success":
        return _fail_open()

    data = payload.get("data")
    if not isinstance(data, dict):
        return _fail_open()

    bids = data.get("bids") or []
    asks = data.get("asks") or []
    if not isinstance(bids, list) or not isinstance(asks, list):
        return _fail_open()

    try:
        best_bid = float((bids[0] or {}).get("price") or 0.0) if bids else 0.0
        best_ask = float((asks[0] or {}).get("price") or 0.0) if asks else 0.0
        buy_qty = sum(float((b or {}).get("quantity") or 0.0) for b in bids)
        sell_qty = sum(float((a or {}).get("quantity") or 0.0) for a in asks)
    except (TypeError, ValueError, AttributeError):
        return _fail_open()

    if best_bid <= 0.0 or best_ask <= 0.0 or buy_qty <= 0.0 or sell_qty <= 0.0:
        return _fail_open(buy_qty=buy_qty, sell_qty=sell_qty)

    spread_pct = round((best_ask - best_bid) / best_bid * 100.0, 4)
    imbalance_ratio = round(buy_qty / sell_qty, 3)
    return _evaluate_depth(action, spread_pct, imbalance_ratio, buy_qty, sell_qty)


if __name__ == "__main__":
    import os
    from pathlib import Path

    env: dict[str, str] = {}
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    for key in ("OPENALGO_URL", "OPENALGO_API_KEY"):
        if os.environ.get(key):
            env[key] = os.environ[key]

    live = check_orderbook_depth("SBIN", "BUY", env)
    assert isinstance(live, dict) and "ok" in live, f"unexpected live result: {live}"
    assert (
        live["reason"] == "depth_inactive_fail_open"
        or (live["spread_pct"] is not None and live["imbalance_ratio"] is not None)
    ), f"invalid live state: {live}"
    print("LIVE SBIN BUY:", live)

    wide = _evaluate_depth("BUY", 0.25, 1.5, 1500.0, 1000.0)
    assert wide["ok"] is False and wide["reason"] == "wide_spread" and wide["score_bonus"] == 0.0, wide

    buy_strong = _evaluate_depth("BUY", 0.05, 1.5, 1500.0, 1000.0)
    assert buy_strong["ok"] is True and buy_strong["score_bonus"] == 0.75, buy_strong

    buy_wall = _evaluate_depth("BUY", 0.05, 0.5, 500.0, 1000.0)
    assert buy_wall["ok"] is False and buy_wall["reason"] == "heavy_ask_wall" and buy_wall["score_bonus"] == 0.0, buy_wall

    sell_strong = _evaluate_depth("SELL", 0.05, 0.6, 600.0, 1000.0)
    assert sell_strong["ok"] is True and sell_strong["score_bonus"] == 0.75, sell_strong

    sell_wall = _evaluate_depth("SELL", 0.05, 1.5, 1500.0, 1000.0)
    assert sell_wall["ok"] is False and sell_wall["reason"] == "heavy_bid_wall" and sell_wall["score_bonus"] == 0.0, sell_wall

    print("SYNTHETIC ASSERTIONS: 5/5 PASSED")
