#!/usr/bin/env python3
"""
15-Minute Candle Archive & Pattern -> Next Move Tracker.
Stores 15m OHLCV permanently in candles_15m.sqlite and computes
next 15m / 30m / 60m probabilities per candlestick pattern + context.
"""

import argparse
import json
import sqlite3
from datetime import timedelta, timezone
from pathlib import Path
import numpy as np
import yfinance as yf
from candles import detect_candle_patterns

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "candles_15m.sqlite"
WATCHLIST_PATH = BASE_DIR / "watchlist.txt"
IST = timezone(timedelta(hours=5, minutes=30))


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS candles_15m (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            ts_ist TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            pattern TEXT NOT NULL,
            volume_ratio REAL,
            range_pos TEXT,
            next_15m_pct REAL,
            next_30m_pct REAL,
            next_60m_pct REAL,
            UNIQUE(symbol, ts_ist)
        )
        """
    )
    conn.commit()


def load_watchlist() -> list[str]:
    if WATCHLIST_PATH.exists():
        return [
            line.strip().upper()
            for line in WATCHLIST_PATH.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK"]


def sync_symbol(conn: sqlite3.Connection, symbol: str, period: str = "60d") -> int:
    df = yf.download(f"{symbol}.NS", period=period, interval="15m", progress=False, auto_adjust=True)
    if df is None or df.empty or len(df) < 10:
        return 0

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
    timestamps = [ts.tz_convert(IST) if ts.tzinfo else ts.tz_localize("UTC").tz_convert(IST) for ts in df.index]

    n = len(closes)
    day_high = -1.0
    day_low = 1e18
    curr_day = ""
    rows = []

    for i in range(n):
        ts_str = timestamps[i].strftime("%Y-%m-%d %H:%M")
        t_date = timestamps[i].strftime("%Y-%m-%d")
        if t_date != curr_day:
            curr_day = t_date
            day_high = highs[i]
            day_low = lows[i]
        else:
            day_high = max(day_high, highs[i])
            day_low = min(day_low, lows[i])

        start_idx = max(0, i - 2)
        pat_str = detect_candle_patterns(
            opens[start_idx : i + 1],
            highs[start_idx : i + 1],
            lows[start_idx : i + 1],
            closes[start_idx : i + 1],
        )
        # Keep primary pattern name for clean grouping
        primary_pat = pat_str.split(",")[0].strip()

        vol_win = vols[max(0, i - 20) : i]
        avg_vol = float(np.mean(vol_win)) if vol_win and np.mean(vol_win) > 0 else vols[i]
        vol_ratio = round(vols[i] / avg_vol, 2) if avg_vol > 0 else 1.0

        day_rng = day_high - day_low
        if day_rng > 0:
            pos_pct = (closes[i] - day_low) / day_rng
            range_pos = "HIGH" if pos_pct >= 0.7 else ("LOW" if pos_pct <= 0.3 else "MID")
        else:
            range_pos = "MID"

        def _ret(offset: int) -> float | None:
            if i + offset >= n:
                return None
            # Only measure intraday continuation on the same trading day
            if timestamps[i + offset].strftime("%Y-%m-%d") != t_date:
                return None
            return round((closes[i + offset] - closes[i]) / closes[i] * 100.0, 4)

        rows.append(
            (
                symbol,
                ts_str,
                t_date,
                round(opens[i], 2),
                round(highs[i], 2),
                round(lows[i], 2),
                round(closes[i], 2),
                round(vols[i], 0),
                primary_pat,
                vol_ratio,
                range_pos,
                _ret(1),
                _ret(2),
                _ret(4),
            )
        )

    conn.executemany(
        """
        INSERT OR REPLACE INTO candles_15m
        (symbol, ts_ist, trade_date, open, high, low, close, volume, pattern, volume_ratio, range_pos, next_15m_pct, next_30m_pct, next_60m_pct)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def build_report(conn: sqlite3.Connection, min_samples: int = 20) -> dict:
    total_bars = conn.execute("SELECT COUNT(*) FROM candles_15m").fetchone()[0]
    days_count = conn.execute("SELECT COUNT(DISTINCT trade_date) FROM candles_15m").fetchone()[0]

    overall = []
    rows = conn.execute(
        """
        SELECT pattern,
               COUNT(*) as cnt,
               AVG(CASE WHEN next_30m_pct > 0 THEN 100.0 ELSE 0.0 END) as up_30m_pct,
               AVG(next_15m_pct) as avg_15m,
               AVG(next_30m_pct) as avg_30m,
               AVG(next_60m_pct) as avg_60m
        FROM candles_15m
        WHERE next_30m_pct IS NOT NULL
        GROUP BY pattern
        HAVING cnt >= ?
        ORDER BY up_30m_pct DESC
        """,
        (min_samples,),
    ).fetchall()

    for pat, cnt, up30, a15, a30, a60 in rows:
        overall.append(
            {
                "pattern": pat,
                "samples": cnt,
                "up_30m_pct": round(up30, 1),
                "avg_15m_pct": round(a15 or 0.0, 4),
                "avg_30m_pct": round(a30 or 0.0, 4),
                "avg_60m_pct": round(a60 or 0.0, 4),
            }
        )

    # High-volume (>1.5x) + Range Position setups
    context_setups = []
    ctx_rows = conn.execute(
        """
        SELECT pattern,
               range_pos,
               COUNT(*) as cnt,
               AVG(CASE WHEN next_30m_pct > 0 THEN 100.0 ELSE 0.0 END) as up_30m_pct,
               AVG(next_30m_pct) as avg_30m
        FROM candles_15m
        WHERE next_30m_pct IS NOT NULL AND volume_ratio >= 1.5
        GROUP BY pattern, range_pos
        HAVING cnt >= ?
        ORDER BY up_30m_pct DESC
        """,
        (max(10, min_samples // 2),),
    ).fetchall()

    for pat, rpos, cnt, up30, a30 in ctx_rows:
        context_setups.append(
            {
                "pattern": pat,
                "range_pos": rpos,
                "samples": cnt,
                "up_30m_pct": round(up30, 1),
                "avg_30m_pct": round(a30 or 0.0, 4),
            }
        )

    return {
        "total_15m_bars": total_bars,
        "trading_days": days_count,
        "patterns": overall,
        "high_volume_context_setups": context_setups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="15m Candle Archive & Pattern -> Next Move Tracker")
    parser.add_argument("mode", choices=["sync", "report"])
    parser.add_argument("--period", default="60d", help="yfinance period (default: 60d)")
    parser.add_argument("--min-samples", type=int, default=20, help="Min occurrences for report")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    try:
        if args.mode == "sync":
            total_synced = 0
            for sym in load_watchlist():
                total_synced += sync_symbol(conn, sym, period=args.period)
            print(f"Synced {total_synced} 15m candles into {DB_PATH.name}")
            if not args.json:
                rep = build_report(conn, min_samples=args.min_samples)
                _print_report(rep)
        else:
            rep = build_report(conn, min_samples=args.min_samples)
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                _print_report(rep)
    finally:
        conn.close()


def _print_report(rep: dict) -> None:
    print(f"=== 15m Pattern -> Next Move ({rep['total_15m_bars']} bars across {rep['trading_days']} days) ===")
    print(f"{'Pattern':22s} | {'N':>5s} | {'30m UP%':>7s} | {'Avg 15m':>8s} | {'Avg 30m':>8s} | {'Avg 60m':>8s}")
    print("-" * 72)
    for p in rep["patterns"]:
        print(
            f"{p['pattern']:22s} | {p['samples']:5d} | {p['up_30m_pct']:6.1f}% | "
            f"{p['avg_15m_pct']:+7.3f}% | {p['avg_30m_pct']:+7.3f}% | {p['avg_60m_pct']:+7.3f}%"
        )
    if rep["high_volume_context_setups"]:
        print("\nTop High-Volume (>1.5x) + Range Position Setups:")
        for c in rep["high_volume_context_setups"][:10]:
            print(
                f"  {c['pattern']:20s} @ {c['range_pos']:4s} (N={c['samples']:3d}) -> "
                f"30m UP: {c['up_30m_pct']:5.1f}% | Avg 30m: {c['avg_30m_pct']:+.3f}%"
            )


if __name__ == "__main__":
    main()
