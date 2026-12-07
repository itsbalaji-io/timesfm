#!/usr/bin/env python3
"""
End-of-Day (EOD) Paper Trading Scorecard for TimesFM & Kronos Intraday Engines.

Reads closed/open trades from:
  - /root/timesfm-trading/intraday_paper.sqlite (TimesFM)
  - /root/kronos-trading/kronos_paper.sqlite (Kronos)
Gracefully handles missing v4 schema columns via PRAGMA table_info.
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

IST = timezone(timedelta(hours=5, minutes=30))

TIMESFM_DB = Path("/root/timesfm-trading/intraday_paper.sqlite")
KRONOS_DB = Path("/root/kronos-trading/kronos_paper.sqlite")
ENV_PATH = Path("/root/timesfm-trading/.env")

TELEGRAM_NOTIFY_URL = "http://127.0.0.1:5055/api/notify/telegram"
OPENWA_SESSIONS_URL = "http://127.0.0.1:2785/api/sessions"
OPENWA_BASE_URL = "http://127.0.0.1:2785"
OPENWA_API_KEY = os.environ.get("OPENWA_API_KEY", "")

DAILY_LOSS_BREAKER_LIMIT = -1000.0


@dataclass(slots=True)
class TradeRecord:
    engine: str
    trade_date: str
    symbol: str
    action: str
    qty: int
    entry_price: float
    exit_price: float | None
    gross_pnl: float
    net_pnl: float
    status: str
    partial_booked: bool
    tier: str | None
    exit_reason: str | None
    strategy_version: str | None


@dataclass(slots=True)
class EngineStats:
    name: str
    total_trades: int
    closed_trades: int
    open_trades: int
    wins: int
    win_pct: float
    gross_pnl: float
    net_pnl: float
    partial_bookings: int
    tier_aplus: int
    tier_b: int
    breaker_triggered: bool


def _load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if ENV_PATH.exists():
        try:
            for line in ENV_PATH.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
        except Exception:
            pass
    for k, v in os.environ.items():
        if v:
            env[k] = v
    return env


def _is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "y"}
    return False


def _detect_partial(row_dict: dict[str, Any]) -> bool:
    for col in ("partial_booked", "partial_exit", "is_partial"):
        if col in row_dict and _is_truthy(row_dict[col]):
            return True
    if "partial_qty" in row_dict and row_dict["partial_qty"] is not None:
        try:
            if float(row_dict["partial_qty"]) > 0:
                return True
        except (TypeError, ValueError):
            pass
    if "partial_pnl" in row_dict and row_dict["partial_pnl"] is not None:
        try:
            if float(row_dict["partial_pnl"]) != 0.0:
                return True
        except (TypeError, ValueError):
            pass
    reason = str(row_dict.get("exit_reason") or "").upper()
    if "PARTIAL" in reason or "T1" in reason:
        return True
    return False


def _detect_tier(row_dict: dict[str, Any]) -> str | None:
    for col in ("conviction_tier", "tier", "signal_tier", "setup_tier", "quality_tier", "trade_tier"):
        raw = row_dict.get(col)
        if raw is not None and str(raw).strip():
            return str(raw).strip().upper()
    return None


def load_engine_trades(db_path: Path, engine_name: str, up_to_date: str) -> list[TradeRecord]:
    """Read trades up to `up_to_date` from SQLite in read-only mode, tolerating missing v4 columns."""
    if not db_path.exists():
        return []

    uri = f"file:{db_path}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "intraday_trades" not in tables:
            return []

        col_info = conn.execute("PRAGMA table_info(intraday_trades)").fetchall()
        cols = [r[1] for r in col_info]
        if not cols:
            return []

        col_sql = ", ".join(f'"{c}"' for c in cols)
        rows = conn.execute(
            f"SELECT {col_sql} FROM intraday_trades WHERE trade_date <= ? ORDER BY trade_date ASC, id ASC",
            (up_to_date,),
        ).fetchall()

        records: list[TradeRecord] = []
        for row in rows:
            rd = dict(zip(cols, row))
            status = str(rd.get("status") or "OPEN").upper()
            raw_pnl = rd.get("pnl")
            raw_net = rd.get("net_pnl")
            gross = float(raw_pnl) if raw_pnl is not None else 0.0
            if raw_net is not None:
                net = float(raw_net)
            elif raw_pnl is not None:
                net = float(raw_pnl)
            else:
                net = 0.0

            records.append(
                TradeRecord(
                    engine=engine_name,
                    trade_date=str(rd.get("trade_date") or ""),
                    symbol=str(rd.get("symbol") or ""),
                    action=str(rd.get("action") or ""),
                    qty=int(rd.get("qty") or 0),
                    entry_price=float(rd.get("entry_price") or 0.0),
                    exit_price=float(rd["exit_price"]) if rd.get("exit_price") is not None else None,
                    gross_pnl=gross,
                    net_pnl=net,
                    status=status,
                    partial_booked=_detect_partial(rd),
                    tier=_detect_tier(rd),
                    exit_reason=str(rd["exit_reason"]) if rd.get("exit_reason") is not None else None,
                    strategy_version=str(rd["strategy_version"]) if rd.get("strategy_version") is not None else None,
                )
            )
        return records
    except Exception as exc:
        print(f"[eod_scorecard] Warning reading {db_path}: {exc}")
        return []
    finally:
        if conn is not None:
            conn.close()


def compute_stats(name: str, trades: list[TradeRecord]) -> EngineStats:
    total = len(trades)
    closed_list = [t for t in trades if t.status != "OPEN"]
    closed = len(closed_list)
    open_cnt = total - closed
    wins = sum(1 for t in closed_list if t.net_pnl > 0.0)
    win_pct = (wins / closed * 100.0) if closed > 0 else 0.0
    gross_pnl = sum(t.gross_pnl for t in closed_list)
    net_pnl = sum(t.net_pnl for t in closed_list)
    partials = sum(1 for t in trades if t.partial_booked)
    tier_aplus = sum(1 for t in trades if t.tier == "A+")
    tier_b = sum(1 for t in trades if t.tier == "B")
    breaker_triggered = net_pnl <= DAILY_LOSS_BREAKER_LIMIT
    return EngineStats(
        name=name,
        total_trades=total,
        closed_trades=closed,
        open_trades=open_cnt,
        wins=wins,
        win_pct=win_pct,
        gross_pnl=gross_pnl,
        net_pnl=net_pnl,
        partial_bookings=partials,
        tier_aplus=tier_aplus,
        tier_b=tier_b,
        breaker_triggered=breaker_triggered,
    )


def _fmt_inr(val: float) -> str:
    sign = "+" if val > 0 else ("-" if val < 0 else "")
    return f"{sign}₹{abs(val):,.2f}"


def build_html_scorecard(
    target_date: str,
    daily_stats: list[EngineStats],
    cum_stats: list[EngineStats],
    day_trades: list[TradeRecord],
) -> str:
    combined_day = daily_stats[-1]
    breaker_label = (
        "TRIGGERED (&lt;= -₹1,000)"
        if combined_day.breaker_triggered
        else f"OK (Buffer: ₹{1000.0 + combined_day.net_pnl:,.2f})"
    )

    lines = [
        f"<b>📊 EOD Intraday Scorecard — {html.escape(target_date)}</b>",
        f"<b>Daily Loss Breaker:</b> {breaker_label}",
        "",
        "<b>📅 Today's Summary</b>",
        "<pre>",
        f"{'Engine':<9} {'Trd':>3} {'Win':>3} {'Win%':>6} {'Gross':>11} {'Net':>11} {'Part':>4} {'A+/B':>5}",
    ]
    for s in daily_stats:
        tiers = f"{s.tier_aplus}/{s.tier_b}"
        lines.append(
            f"{s.name:<9} {s.total_trades:>3d} {s.wins:>3d} {s.win_pct:>5.1f}% "
            f"{_fmt_inr(s.gross_pnl):>11} {_fmt_inr(s.net_pnl):>11} {s.partial_bookings:>4d} {tiers:>5}"
        )
    lines.append("</pre>")

    if day_trades:
        lines.append("<b>📝 Today's Trades</b>")
        lines.append("<pre>")
        for t in day_trades:
            tier_tag = f"[{t.tier}]" if t.tier else ""
            part_tag = " P" if t.partial_booked else ""
            sym_col = html.escape(f"{t.symbol:<11}")
            lines.append(
                f"{t.engine:<7} {sym_col} {t.action:<4} "
                f"{_fmt_inr(t.net_pnl):>10} {t.status}{part_tag} {html.escape(tier_tag)}".rstrip()
            )
        lines.append("</pre>")
    else:
        lines.append("<i>No trades recorded today.</i>")

    lines.extend([
        "",
        f"<b>📈 Cumulative (up to {html.escape(target_date)})</b>",
        "<pre>",
        f"{'Engine':<9} {'Trd':>3} {'Win':>3} {'Win%':>6} {'Gross':>11} {'Net':>11} {'Part':>4} {'A+/B':>5}",
    ])
    for s in cum_stats:
        tiers = f"{s.tier_aplus}/{s.tier_b}"
        lines.append(
            f"{s.name:<9} {s.total_trades:>3d} {s.wins:>3d} {s.win_pct:>5.1f}% "
            f"{_fmt_inr(s.gross_pnl):>11} {_fmt_inr(s.net_pnl):>11} {s.partial_bookings:>4d} {tiers:>5}"
        )
    lines.append("</pre>")
    return "\n".join(lines)


def html_to_plain(html_msg: str) -> str:
    text = re.sub(r"</?(b|i|pre|code)>", "", html_msg)
    return html.unescape(text)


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


def send_telegram(html_msg: str) -> bool:
    try:
        tok = _load_bridge_token()
        headers = {"Authorization": f"Bearer {tok}"} if tok else {}
        resp = requests.post(
            TELEGRAM_NOTIFY_URL,
            json={"text": html_msg},
            headers=headers,
            timeout=10,
        )
        if 200 <= resp.status_code < 300:
            print("[eod_scorecard] Telegram sent successfully.")
            return True
        print(f"[eod_scorecard] Telegram HTTP {resp.status_code}: {resp.text[:200]}")
        return False
    except Exception as exc:
        print(f"[eod_scorecard] Telegram send failed: {exc}")
        return False


def send_whatsapp_if_connected(plain_msg: str, env: dict[str, str]) -> bool:
    headers = {"x-api-key": OPENWA_API_KEY}
    try:
        resp = requests.get(OPENWA_SESSIONS_URL, headers=headers, timeout=5)
        if resp.status_code != 200:
            print("WhatsApp skipped: no connected OpenWA session")
            return False
        payload = resp.json() if resp.content else []
    except Exception as exc:
        print(f"WhatsApp skipped: no connected OpenWA session ({exc})")
        return False

    if isinstance(payload, dict):
        sessions = payload.get("sessions") or payload.get("data") or []
    elif isinstance(payload, list):
        sessions = payload
    else:
        sessions = []

    connected = [
        s for s in sessions
        if isinstance(s, dict) and str(s.get("status", "")).strip().lower() == "connected"
    ]
    if not connected:
        print("WhatsApp skipped: no connected OpenWA session")
        return False

    sess = connected[0]
    session_id = sess.get("id") or sess.get("name")
    recipient = env.get("WHATSAPP_TO") or env.get("OPENWA_TO") or sess.get("phone")
    if not session_id or not recipient:
        print("WhatsApp skipped: missing session id or recipient")
        return False

    try:
        send_resp = requests.post(
            f"{OPENWA_BASE_URL}/api/messages/send",
            headers=headers,
            json={"sessionId": session_id, "to": str(recipient), "text": plain_msg},
            timeout=10,
        )
        if 200 <= send_resp.status_code < 300:
            print("[eod_scorecard] WhatsApp sent successfully.")
            return True
        print(f"[eod_scorecard] WhatsApp HTTP {send_resp.status_code}: {send_resp.text[:200]}")
        return False
    except Exception as exc:
        print(f"[eod_scorecard] WhatsApp send failed: {exc}")
        return False


def generate_scorecard(target_date: str, dry_run: bool = False) -> int:
    timesfm_all = load_engine_trades(TIMESFM_DB, "TimesFM", target_date)
    kronos_all = load_engine_trades(KRONOS_DB, "Kronos", target_date)

    timesfm_day = [t for t in timesfm_all if t.trade_date == target_date]
    kronos_day = [t for t in kronos_all if t.trade_date == target_date]
    combined_day_trades = timesfm_day + kronos_day
    combined_all_trades = timesfm_all + kronos_all

    daily_stats = [
        compute_stats("TimesFM", timesfm_day),
        compute_stats("Kronos", kronos_day),
        compute_stats("Combined", combined_day_trades),
    ]
    cum_stats = [
        compute_stats("TimesFM", timesfm_all),
        compute_stats("Kronos", kronos_all),
        compute_stats("Combined", combined_all_trades),
    ]

    html_msg = build_html_scorecard(target_date, daily_stats, cum_stats, combined_day_trades)
    plain_msg = html_to_plain(html_msg)

    print("=== EOD SCORECARD (TEXT) ===")
    print(plain_msg)
    print("\n=== EOD SCORECARD (HTML) ===")
    print(html_msg)

    if not dry_run:
        env = _load_env()
        send_telegram(html_msg)
        send_whatsapp_if_connected(plain_msg, env)

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_date = datetime.now(IST).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="EOD Paper Trading Scorecard (TimesFM + Kronos)")
    parser.add_argument(
        "--date",
        default=default_date,
        help="Target trade date in YYYY-MM-DD (default: today IST)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print scorecard without sending Telegram or WhatsApp notifications",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        datetime.strptime(args.date, "%Y-%m-%d")
    except ValueError:
        print(f"Invalid --date '{args.date}'; expected YYYY-MM-DD.")
        return 1
    return generate_scorecard(args.date, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
