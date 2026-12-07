#!/usr/bin/env python3
"""
1-Week Paper Monitor for TimesFM 2.5.
1. Grades any past predictions whose target date has arrived.
2. Generates today's 1-day and 5-day forecasts and logs them to paper_monitor.sqlite.
3. Prints a scorecard with --report.
"""

import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import torch
import yfinance as yf
import timesfm

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "paper_monitor.sqlite"
DEFAULT_WATCHLIST = BASE_DIR / "watchlist.txt"


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_days INTEGER NOT NULL,
            base_date TEXT NOT NULL,
            base_close REAL NOT NULL,
            q10_price REAL NOT NULL,
            median_price REAL NOT NULL,
            q90_price REAL NOT NULL,
            expected_return_pct REAL NOT NULL,
            actual_date TEXT,
            actual_close REAL,
            within_band INTEGER,
            direction_correct INTEGER,
            abs_error_pct REAL,
            UNIQUE(run_date, symbol, horizon_days)
        )
        """
    )
    conn.commit()


def load_symbols(symbols_arg: str | None, watchlist_path: Path) -> list[str]:
    if symbols_arg:
        return [s.strip().upper() for s in symbols_arg.split(",") if s.strip()]
    if watchlist_path.exists():
        return [
            line.strip().upper()
            for line in watchlist_path.read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    return ["RELIANCE", "TCS", "HDFCBANK", "INFY"]


def fetch_history(symbol: str, days: int = 730) -> tuple[list[str], np.ndarray]:
    ticker = symbol if "." in symbol else f"{symbol}.NS"
    df = yf.download(ticker, period=f"{days}d", interval="1d", progress=False, auto_adjust=True)
    if df is None or df.empty or len(df) < 30:
        raise ValueError(f"Insufficient data for {ticker}")
    dates = [d.strftime("%Y-%m-%d") for d in df.index]
    closes = df["Close"].to_numpy(dtype=np.float64).reshape(-1)
    return dates, closes


def grade_pending(conn: sqlite3.Connection, history_cache: dict[str, tuple[list[str], np.ndarray]]) -> int:
    rows = conn.execute(
        """
        SELECT id, symbol, horizon_days, base_date, base_close, q10_price, median_price, q90_price
        FROM forecasts
        WHERE actual_close IS NULL
        """
    ).fetchall()

    graded = 0
    for row_id, sym, horizon, base_date, base_close, q10, median, q90 in rows:
        if sym not in history_cache:
            try:
                history_cache[sym] = fetch_history(sym, days=90)
            except Exception:
                continue
        dates, closes = history_cache[sym]
        if base_date not in dates:
            continue
        idx = dates.index(base_date)
        target_idx = idx + horizon
        if target_idx >= len(dates):
            continue  # Target trading day hasn't happened yet

        actual_date = dates[target_idx]
        actual_close = float(closes[target_idx])
        within_band = 1 if (q10 <= actual_close <= q90) else 0
        pred_dir = median - base_close
        actual_dir = actual_close - base_close
        direction_correct = 1 if (pred_dir * actual_dir > 0) or (pred_dir == 0 and actual_dir == 0) else 0
        abs_error_pct = abs(actual_close - median) / actual_close * 100.0

        conn.execute(
            """
            UPDATE forecasts
            SET actual_date = ?, actual_close = ?, within_band = ?,
                direction_correct = ?, abs_error_pct = ?
            WHERE id = ?
            """,
            (actual_date, round(actual_close, 2), within_band, direction_correct, round(abs_error_pct, 2), row_id),
        )
        graded += 1

    conn.commit()
    return graded


def run_forecasts(conn: sqlite3.Connection, symbols: list[str], horizons: list[int]) -> None:
    torch.set_num_threads(2)
    max_h = max(horizons)

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(
        timesfm.ForecastConfig(
            max_context=512,
            max_horizon=max(max_h, 30),
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            per_core_batch_size=8,
            fix_quantile_crossing=True,
            infer_is_positive=False,
        )
    )

    history_cache: dict[str, tuple[list[str], np.ndarray]] = {}
    graded = grade_pending(conn, history_cache)
    if graded:
        print(f"Graded {graded} past forecast(s) against actual market closes.")

    valid_syms: list[str] = []
    base_dates: list[str] = []
    base_closes: list[float] = []
    inputs: list[np.ndarray] = []

    for sym in symbols:
        try:
            dates, closes = fetch_history(sym, days=730)
            history_cache[sym] = (dates, closes)
            valid_syms.append(sym)
            base_dates.append(dates[-1])
            base_closes.append(float(closes[-1]))
            inputs.append(np.diff(np.log(closes)).astype(np.float32))
        except Exception as exc:
            print(f"[SKIP] {sym}: {exc}")

    if not inputs:
        return

    run_date = datetime.now().strftime("%Y-%m-%d")
    point_fcst, quantile_fcst = model.forecast(horizon=max_h, inputs=inputs)

    for i, sym in enumerate(valid_syms):
        last_close = base_closes[i]
        b_date = base_dates[i]
        for h in horizons:
            cum_med = float(np.sum(point_fcst[i, :h]))
            cum_q10 = float(np.sum(quantile_fcst[i, :h, 1]))
            cum_q90 = float(np.sum(quantile_fcst[i, :h, 9]))

            q10_price = round(last_close * np.exp(cum_q10), 2)
            med_price = round(last_close * np.exp(cum_med), 2)
            q90_price = round(last_close * np.exp(cum_q90), 2)
            ret_pct = round((np.exp(cum_med) - 1.0) * 100.0, 2)

            conn.execute(
                """
                INSERT OR REPLACE INTO forecasts
                (run_date, symbol, horizon_days, base_date, base_close, q10_price, median_price, q90_price, expected_return_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_date, sym, h, b_date, round(last_close, 2), q10_price, med_price, q90_price, ret_pct),
            )
            print(
                f"[{h}d] {sym:12s} | Base ({b_date}): {last_close:8.2f} -> "
                f"[{q10_price:.2f} .. {med_price:.2f} .. {q90_price:.2f}] ({ret_pct:+.2f}%)"
            )

    conn.commit()


def print_report(conn: sqlite3.Connection) -> None:
    total, pending = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN actual_close IS NULL THEN 1 ELSE 0 END) FROM forecasts"
    ).fetchone()
    graded = (total or 0) - (pending or 0)

    print("=== TimesFM 1-Week Paper Monitor Report ===")
    print(f"Total logged: {total or 0} | Graded: {graded} | Pending: {pending or 0}")

    if graded > 0:
        band_hits, dir_hits, avg_err = conn.execute(
            """
            SELECT AVG(within_band) * 100.0,
                   AVG(direction_correct) * 100.0,
                   AVG(abs_error_pct)
            FROM forecasts
            WHERE actual_close IS NOT NULL
            """
        ).fetchone()
        print(f"Inside [q10..q90] band : {band_hits:.1f}% (target ~80%)")
        print(f"Direction accuracy     : {dir_hits:.1f}%")
        print(f"Mean abs error (median): {avg_err:.2f}%")

        print("\nRecent graded predictions:")
        recent = conn.execute(
            """
            SELECT symbol, horizon_days, base_date, base_close, q10_price, median_price, q90_price, actual_close, within_band
            FROM forecasts
            WHERE actual_close IS NOT NULL
            ORDER BY id DESC LIMIT 15
            """
        ).fetchall()
        for sym, h, b_date, b_cls, q10, med, q90, act, ok in recent:
            tag = "OK" if ok else "OUT"
            print(f"  {sym:10s} {h}d ({b_date}) | Pred [{q10:.1f}..{med:.1f}..{q90:.1f}] | Actual: {act:.1f} [{tag}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-week paper monitor for TimesFM")
    parser.add_argument("--symbols", help="Comma-separated NSE symbols")
    parser.add_argument("--watchlist", type=Path, default=DEFAULT_WATCHLIST)
    parser.add_argument("--horizons", default="1,5", help="Forecast horizons in days (default: 1,5)")
    parser.add_argument("--report", action="store_true", help="Show accuracy scorecard without running new forecasts")
    args = parser.parse_args()

    conn = sqlite3.connect(DB_PATH)
    init_db(conn)

    try:
        if args.report:
            history_cache: dict[str, tuple[list[str], np.ndarray]] = {}
            grade_pending(conn, history_cache)
            print_report(conn)
            return

        symbols = load_symbols(args.symbols, args.watchlist)
        horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]
        run_forecasts(conn, symbols, horizons)
        try:
            from pattern_tracker import DB_PATH as PT_DB, init_db as pt_init, sync_symbol as pt_sync
            pt_conn = sqlite3.connect(PT_DB)
            pt_init(pt_conn)
            synced = sum(pt_sync(pt_conn, s, period="5d") for s in symbols)
            pt_conn.close()
            print(f"Archived {synced} 15m candles into {PT_DB.name}")
        except Exception as exc:
            print(f"[WARN] 15m pattern archive skipped: {exc}")
        print()
        print_report(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
