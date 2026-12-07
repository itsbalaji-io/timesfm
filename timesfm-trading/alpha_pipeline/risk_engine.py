"""Shared risk engine: schema migration, daily loss breaker, trailing SL, and position step evaluation."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_V4_COLUMNS: tuple[tuple[str, str], ...] = (
    ("partial_booked", "INTEGER DEFAULT 0"),
    ("partial_pnl", "REAL DEFAULT 0.0"),
    ("initial_qty", "INTEGER"),
    ("target1_price", "REAL"),
    ("conviction_tier", "TEXT"),
    ("conviction_score", "REAL"),
)


def _get_table_columns(conn: sqlite3.Connection, table: str = "intraday_trades") -> set[str]:
    """Return existing column names for `table` (empty set if table does not exist)."""
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {str(row[1]) for row in rows if len(row) > 1}


def ensure_v4_columns(conn: sqlite3.Connection) -> None:
    """Safely add v4 columns to `intraday_trades` if missing and commit cleanly."""
    existing = _get_table_columns(conn, "intraday_trades")
    if not existing:
        logger.warning("Table intraday_trades not found; skipping v4 column migration.")
        return

    added = False
    for col_name, col_def in _V4_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE intraday_trades ADD COLUMN {col_name} {col_def}")
            added = True

    if added:
        conn.commit()
    else:
        conn.commit()


def check_daily_loss_breaker(
    db_paths: list[str | Path],
    today: str,
    max_daily_loss: float = 1000.0,
) -> tuple[bool, float]:
    """Sum realized and partial intraday net PnL across DBs and check daily loss threshold.

    Uses read-only connections with a strict 5s timeout and fails gracefully per DB.
    """
    total_net = 0.0

    for raw_path in db_paths:
        if not raw_path:
            continue
        path = Path(raw_path)
        if not path.exists():
            continue

        conn: sqlite3.Connection | None = None
        try:
            uri = f"file:{path.resolve()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
            cols = _get_table_columns(conn, "intraday_trades")
            if not cols:
                continue

            closed_row = conn.execute(
                "SELECT COALESCE(SUM(COALESCE(net_pnl, pnl - 40.0)), 0.0) "
                "FROM intraday_trades WHERE trade_date = ? AND status != 'OPEN'",
                (today,),
            ).fetchone()
            closed_pnl = float(closed_row[0]) if closed_row and closed_row[0] is not None else 0.0
            total_net += closed_pnl

            if "partial_pnl" in cols:
                partial_row = conn.execute(
                    "SELECT COALESCE(SUM(COALESCE(partial_pnl, 0.0)), 0.0) "
                    "FROM intraday_trades WHERE trade_date = ? AND status = 'OPEN'",
                    (today,),
                ).fetchone()
                partial_pnl = float(partial_row[0]) if partial_row and partial_row[0] is not None else 0.0
                total_net += partial_pnl
        except Exception as exc:
            logger.warning("Failed reading daily PnL from %s: %s", path, exc)
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    tripped = total_net <= -abs(max_daily_loss)
    return tripped, round(total_net, 2)


def compute_trailed_sl(
    action: str,
    entry: float,
    current_sl: float,
    ltp: float,
    be_trigger_pct: float = 1.1,
    trail_pct: float = 0.75,
) -> float:
    """Compute ratcheted trailing stop-loss once profit reaches `be_trigger_pct`."""
    if entry <= 0:
        return current_sl

    act = str(action).upper().strip()
    be_frac = be_trigger_pct / 100.0
    trail_frac = trail_pct / 100.0

    if act == "BUY":
        if (ltp - entry) / entry >= be_frac:
            return max(
                current_sl,
                round(entry * 1.0005, 2),
                round(ltp * (1.0 - trail_frac), 2),
            )
        return current_sl

    if act == "SELL":
        if (entry - ltp) / entry >= be_frac:
            return min(
                current_sl,
                round(entry * 0.9995, 2),
                round(ltp * (1.0 + trail_frac), 2),
            )
        return current_sl

    return current_sl


def evaluate_position_step(
    pos: dict[str, Any],
    ltp: float,
    hhmm: str,
    env: dict[str, str],
) -> dict[str, Any]:
    """Evaluate one live tick for an open intraday position and return action decision."""
    action = str(pos.get("action", "")).upper().strip()
    qty = int(pos.get("qty", 0))
    entry = float(pos["entry_price"])
    sl = float(pos["sl_price"])
    tgt = float(pos["target_price"])
    partial_booked = bool(pos.get("partial_booked", 0))

    be_trigger_pct = float(env.get("BREAKEVEN_TRIGGER_PCT", "1.1"))
    trail_pct = float(env.get("TRAIL_PCT", "0.75"))
    partial_enabled = env.get("PARTIAL_BOOK_ENABLED", "false").lower() == "true"
    partial_pct = float(env.get("PARTIAL_BOOK_PCT", "1.2"))
    partial_frac = float(env.get("PARTIAL_BOOK_FRAC", "0.5"))

    # 1. Full SL hit
    if (action == "BUY" and ltp <= sl) or (action == "SELL" and ltp >= sl):
        return {"decision": "FULL_EXIT", "reason": "SL", "exit_price": ltp, "new_sl": sl}

    # 2. Full Target2 hit
    if (action == "BUY" and ltp >= tgt) or (action == "SELL" and ltp <= tgt):
        return {"decision": "FULL_EXIT", "reason": "TARGET", "exit_price": ltp, "new_sl": sl}

    # 3. Partial booking at Target1 (when enabled)
    if partial_enabled and not partial_booked and qty >= 2:
        raw_t1 = pos.get("target1_price")
        if raw_t1 is None:
            t1 = entry * (1.0 + partial_pct / 100.0) if action == "BUY" else entry * (1.0 - partial_pct / 100.0)
        else:
            t1 = float(raw_t1)

        if (action == "BUY" and ltp >= t1) or (action == "SELL" and ltp <= t1):
            p_qty = max(1, min(qty - 1, int(qty * partial_frac)))
            rem_qty = qty - p_qty
            be_sl = round(entry * (1.0005 if action == "BUY" else 0.9995), 2)
            new_sl = max(sl, be_sl) if action == "BUY" else min(sl, be_sl)
            return {
                "decision": "PARTIAL_EXIT",
                "partial_qty": p_qty,
                "remaining_qty": rem_qty,
                "exit_price": ltp,
                "new_sl": new_sl,
                "reason": "PARTIAL_T1",
            }

    # 4. End-of-day squareoff
    if hhmm >= "15:05":
        return {"decision": "FULL_EXIT", "reason": "SQUAREOFF", "exit_price": ltp, "new_sl": sl}

    # 5. Trail SL
    new_sl = compute_trailed_sl(action, entry, sl, ltp, be_trigger_pct, trail_pct)
    if new_sl != sl:
        return {"decision": "TRAIL_ONLY", "new_sl": new_sl}
    return {"decision": "HOLD", "new_sl": sl}


if __name__ == "__main__":
    import tempfile

    env_cfg: dict[str, str] = {
        "BREAKEVEN_TRIGGER_PCT": "0.7",
        "TRAIL_PCT": "0.35",
        "PARTIAL_BOOK_ENABLED": "true",
        "PARTIAL_BOOK_PCT": "0.8",
        "PARTIAL_BOOK_FRAC": "0.5",
    }

    # 0. Default full-runner mode (PARTIAL_BOOK_ENABLED=false) holds at +0.8% and trails at +1.1%
    default_pos: dict[str, Any] = {
        "action": "BUY",
        "qty": 10,
        "entry_price": 1000.0,
        "sl_price": 992.0,
        "target_price": 1018.0,
        "partial_booked": 0,
    }
    assert evaluate_position_step(default_pos, ltp=1008.0, hhmm="10:30", env={}) == {"decision": "HOLD", "new_sl": 992.0}
    res_def_trail = evaluate_position_step(default_pos, ltp=1012.0, hhmm="11:00", env={})
    assert res_def_trail == {"decision": "TRAIL_ONLY", "new_sl": 1004.41}, f"Unexpected default trail: {res_def_trail}"

    # 1. BUY lifecycle: partial exit at +0.8%, BE SL, trail at +1.1%, pullback hold, full target exit
    buy_pos: dict[str, Any] = {
        "action": "BUY",
        "qty": 10,
        "entry_price": 1000.0,
        "sl_price": 990.0,
        "target_price": 1015.0,
        "partial_booked": 0,
    }
    res_buy_p1 = evaluate_position_step(buy_pos, ltp=1008.0, hhmm="10:30", env=env_cfg)
    assert res_buy_p1 == {
        "decision": "PARTIAL_EXIT",
        "partial_qty": 5,
        "remaining_qty": 5,
        "exit_price": 1008.0,
        "new_sl": 1000.5,
        "reason": "PARTIAL_T1",
    }, f"Unexpected BUY partial exit: {res_buy_p1}"

    buy_pos["qty"] = res_buy_p1["remaining_qty"]
    buy_pos["sl_price"] = res_buy_p1["new_sl"]
    buy_pos["partial_booked"] = 1

    # Trail at +1.1% (ltp=1011.0 -> 1011 * 0.9965 = 1007.46 > 1000.5)
    res_buy_trail = evaluate_position_step(buy_pos, ltp=1011.0, hhmm="11:00", env=env_cfg)
    assert res_buy_trail == {"decision": "TRAIL_ONLY", "new_sl": 1007.46}, f"Unexpected BUY trail: {res_buy_trail}"
    buy_pos["sl_price"] = res_buy_trail["new_sl"]

    # Pullback to 1009.0 (1009 * 0.9965 = 1005.47 < 1007.46 -> keep SL, HOLD)
    res_buy_hold = evaluate_position_step(buy_pos, ltp=1009.0, hhmm="11:15", env=env_cfg)
    assert res_buy_hold == {"decision": "HOLD", "new_sl": 1007.46}, f"Unexpected BUY pullback hold: {res_buy_hold}"

    # Full target exit at 1015.0
    res_buy_tgt = evaluate_position_step(buy_pos, ltp=1015.0, hhmm="11:45", env=env_cfg)
    assert res_buy_tgt == {
        "decision": "FULL_EXIT",
        "reason": "TARGET",
        "exit_price": 1015.0,
        "new_sl": 1007.46,
    }, f"Unexpected BUY target exit: {res_buy_tgt}"

    # 2. SELL lifecycle: partial exit at -0.8%, BE SL, and SL exit
    sell_pos: dict[str, Any] = {
        "action": "SELL",
        "qty": 5,
        "entry_price": 1000.0,
        "sl_price": 1010.0,
        "target_price": 985.0,
        "partial_booked": False,
    }
    res_sell_p1 = evaluate_position_step(sell_pos, ltp=992.0, hhmm="10:45", env=env_cfg)
    assert res_sell_p1 == {
        "decision": "PARTIAL_EXIT",
        "partial_qty": 2,
        "remaining_qty": 3,
        "exit_price": 992.0,
        "new_sl": 999.5,
        "reason": "PARTIAL_T1",
    }, f"Unexpected SELL partial exit: {res_sell_p1}"

    sell_pos["qty"] = res_sell_p1["remaining_qty"]
    sell_pos["sl_price"] = res_sell_p1["new_sl"]
    sell_pos["partial_booked"] = True

    res_sell_sl = evaluate_position_step(sell_pos, ltp=999.5, hhmm="11:20", env=env_cfg)
    assert res_sell_sl == {
        "decision": "FULL_EXIT",
        "reason": "SL",
        "exit_price": 999.5,
        "new_sl": 999.5,
    }, f"Unexpected SELL SL exit: {res_sell_sl}"

    # 3. ensure_v4_columns + check_daily_loss_breaker on temp SQLite DB
    with tempfile.NamedTemporaryFile(suffix=".sqlite") as tf:
        temp_conn = sqlite3.connect(tf.name)
        temp_conn.execute(
            """
            CREATE TABLE intraday_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trade_date TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                qty INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                sl_price REAL NOT NULL,
                target_price REAL NOT NULL,
                pnl REAL,
                net_pnl REAL,
                status TEXT NOT NULL DEFAULT 'OPEN'
            )
            """
        )
        temp_conn.execute(
            "INSERT INTO intraday_trades (trade_date, symbol, action, qty, entry_price, sl_price, target_price, pnl, net_pnl, status) "
            "VALUES ('2026-11-27', 'INFY', 'BUY', 10, 1000, 990, 1015, -700.0, NULL, 'CLOSED')"
        )
        temp_conn.execute(
            "INSERT INTO intraday_trades (trade_date, symbol, action, qty, entry_price, sl_price, target_price, pnl, net_pnl, status) "
            "VALUES ('2026-11-27', 'TCS', 'SELL', 5, 2000, 2020, 1970, NULL, NULL, 'OPEN')"
        )
        temp_conn.commit()

        # Before migration: partial_pnl does not exist -> closed (-700 - 40 = -740)
        tripped_pre, net_pre = check_daily_loss_breaker([tf.name, "/nonexistent/missing.sqlite"], "2026-11-27", 1000.0)
        assert (tripped_pre, net_pre) == (False, -740.0), f"Unexpected pre-migration breaker: {(tripped_pre, net_pre)}"

        # Migrate and re-run idempotently
        ensure_v4_columns(temp_conn)
        ensure_v4_columns(temp_conn)
        cols_after = _get_table_columns(temp_conn, "intraday_trades")
        for col_name, _ in _V4_COLUMNS:
            assert col_name in cols_after, f"Missing column {col_name}"

        temp_conn.execute("UPDATE intraday_trades SET partial_pnl = -300.0 WHERE symbol = 'TCS'")
        temp_conn.commit()
        temp_conn.close()

        # After migration: -740 + (-300) = -1040 <= -1000 -> trips
        tripped_post, net_post = check_daily_loss_breaker([tf.name], "2026-11-27", 1000.0)
        assert (tripped_post, net_post) == (True, -1040.0), f"Unexpected post-migration breaker: {(tripped_post, net_post)}"

    # 4. Real read-only DB checks
    real_dbs: list[str | Path] = [
        "/root/timesfm-trading/intraday_paper.sqlite",
        "/root/kronos-trading/kronos_paper.sqlite",
    ]
    tripped_18, net_18 = check_daily_loss_breaker(real_dbs, "2026-11-18", 1000.0)
    assert tripped_18 is True and net_18 == -1748.0, f"Unexpected 2026-11-18 breaker: {(tripped_18, net_18)}"

    tripped_27, net_27 = check_daily_loss_breaker(real_dbs, "2026-11-27", 1000.0)
    assert tripped_27 is False and net_27 > -1000.0, f"Unexpected 2026-11-27 breaker: {(tripped_27, net_27)}"

    print(
        f"ALL TESTS PASSED | BUY_P1={res_buy_p1['new_sl']} TRAIL={res_buy_trail['new_sl']} "
        f"SELL_P1={res_sell_p1['new_sl']} | 2026-11-18={(tripped_18, net_18)} "
        f"2026-11-27={(tripped_27, net_27)}"
    )
