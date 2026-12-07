#!/usr/bin/env python3
"""
Walk-forward intraday ORB backtest comparing v3 Baseline vs v4 Unified
across all symbols in /root/timesfm-trading/candles_15m.sqlite (2026-08-19..2026-11-27).

No external network calls; computes ATR(14)%, ADX(14), RSI(14), EMA(20)/EMA(50),
VWAP, and 20-bar volume ratio locally from historical 15m bars.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

CANDLES_DB = Path("/root/timesfm-trading/candles_15m.sqlite")

TOTAL_CAPITAL = 50_000.0
CAPITAL_PER_TRADE = 15_000.0
MIS_LEVERAGE = 5.0
TRADE_VALUE = CAPITAL_PER_TRADE * MIS_LEVERAGE  # ₹75,000
MAX_OPEN_POSITIONS = 2
BASE_COST = 40.0
PARTIAL_EXTRA_COST = 20.0
DAILY_LOSS_LIMIT = -1_000.0

ENTRY_SLOTS = (
    "09:45",
    "10:00",
    "10:15",
    "10:30",
    "10:45",
    "11:00",
    "11:15",
    "11:30",
)
SQUAREOFF_HHMM = "15:00"

MAX_OR_PCT = 1.8
MIN_VOL_RATIO = 1.2
MAX_EXT_PCT = 0.5

# v3 fixed parameters
V3_SL_PCT = 0.8
V3_TGT_PCT = 1.2

# v4 calibrated adaptive & momentum parameters
V4_RSI_BUY_MIN = 55.0
V4_RSI_SELL_MAX = 45.0
V4_TGT_PCT = 1.8


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


@dataclass(slots=True)
class Bar:
    trade_date: str
    hhmm: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    atr_pct_prior: float | None = None
    adx14: float | None = None
    rsi14: float | None = None
    ema20: float | None = None
    ema50: float | None = None
    vol_ratio: float = 1.0


@dataclass(slots=True)
class Position:
    symbol: str
    action: str
    qty: int
    rem_qty: int
    entry_price: float
    sl_price: float
    t1_price: float
    t2_price: float
    peak_price: float
    partial_booked: bool = False
    realized_gross: float = 0.0


@dataclass(slots=True)
class ClosedTrade:
    trade_date: str
    symbol: str
    action: str
    entry_price: float
    exit_price: float
    qty: int
    partial_booked: bool
    gross_pnl: float
    cost: float
    net_pnl: float
    exit_reason: str


def _compute_symbol_indicators(bars: list[Bar]) -> None:
    """Populate zero-lookahead local 15m indicators in-place on sorted symbol bars."""
    n = len(bars)
    if n == 0:
        return

    # 1. Volume ratio (current bar vs prior 20 bars)
    for i in range(n):
        if i >= 5:
            prior = [bars[j].volume for j in range(max(0, i - 20), i)]
            avg_v = sum(prior) / len(prior)
            bars[i].vol_ratio = (bars[i].volume / avg_v) if avg_v > 0 else 1.0
        else:
            bars[i].vol_ratio = 1.0

    # 2. EMA(20) and EMA(50) up to bar i
    def _fill_ema(period: int, attr: str) -> None:
        if n < period:
            return
        k = 2.0 / (period + 1.0)
        sma = sum(bars[j].close for j in range(period)) / period
        setattr(bars[period - 1], attr, sma)
        ema = sma
        for i in range(period, n):
            ema = bars[i].close * k + ema * (1.0 - k)
            setattr(bars[i], attr, ema)

    _fill_ema(20, "ema20")
    _fill_ema(50, "ema50")

    # 3. Wilder RSI(14) up to bar i
    if n >= 15:
        gains: list[float] = []
        losses: list[float] = []
        for i in range(1, 15):
            diff = bars[i].close - bars[i - 1].close
            gains.append(max(diff, 0.0))
            losses.append(max(-diff, 0.0))
        avg_gain = sum(gains) / 14.0
        avg_loss = sum(losses) / 14.0
        bars[14].rsi14 = 100.0 if avg_loss == 0.0 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        for i in range(15, n):
            diff = bars[i].close - bars[i - 1].close
            g = max(diff, 0.0)
            l = max(-diff, 0.0)
            avg_gain = (avg_gain * 13.0 + g) / 14.0
            avg_loss = (avg_loss * 13.0 + l) / 14.0
            if avg_loss == 0.0 and avg_gain == 0.0:
                bars[i].rsi14 = 50.0
            elif avg_loss == 0.0:
                bars[i].rsi14 = 100.0
            else:
                bars[i].rsi14 = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))

    # 4. Wilder ATR(14)% stored on NEXT bar (strictly prior bars) + Wilder ADX(14) up to bar i
    if n >= 2:
        trs = [bars[0].high - bars[0].low]
        plus_dms = [0.0]
        minus_dms = [0.0]
        for i in range(1, n):
            hi, lo, prev_c = bars[i].high, bars[i].low, bars[i - 1].close
            tr = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
            trs.append(tr)
            up_move = hi - bars[i - 1].high
            dn_move = bars[i - 1].low - lo
            plus_dms.append(up_move if (up_move > dn_move and up_move > 0.0) else 0.0)
            minus_dms.append(dn_move if (dn_move > up_move and dn_move > 0.0) else 0.0)

        # ATR(14) starting at index 14 (bars 1..14)
        if n >= 15:
            atr = sum(trs[1:15]) / 14.0
            if bars[14].close > 0:
                if 15 < n:
                    bars[15].atr_pct_prior = (atr / bars[14].close) * 100.0
            for i in range(15, n):
                atr = (atr * 13.0 + trs[i]) / 14.0
                if i + 1 < n and bars[i].close > 0:
                    bars[i + 1].atr_pct_prior = (atr / bars[i].close) * 100.0

        # ADX(14) starting at index 28
        if n >= 29:
            tr14 = sum(trs[1:15])
            pdm14 = sum(plus_dms[1:15])
            mdm14 = sum(minus_dms[1:15])
            dx_list: list[float] = []

            def _dx(tr_s: float, p_s: float, m_s: float) -> float:
                if tr_s <= 0.0:
                    return 0.0
                pdi = 100.0 * (p_s / tr_s)
                mdi = 100.0 * (m_s / tr_s)
                denom = pdi + mdi
                return (100.0 * abs(pdi - mdi) / denom) if denom > 0.0 else 0.0

            dx_list.append(_dx(tr14, pdm14, mdm14))
            for i in range(15, 28):
                tr14 = tr14 - (tr14 / 14.0) + trs[i]
                pdm14 = pdm14 - (pdm14 / 14.0) + plus_dms[i]
                mdm14 = mdm14 - (mdm14 / 14.0) + minus_dms[i]
                dx_list.append(_dx(tr14, pdm14, mdm14))

            tr14 = tr14 - (tr14 / 14.0) + trs[28]
            pdm14 = pdm14 - (pdm14 / 14.0) + plus_dms[28]
            mdm14 = mdm14 - (mdm14 / 14.0) + minus_dms[28]
            dx_list.append(_dx(tr14, pdm14, mdm14))
            adx = sum(dx_list) / len(dx_list)
            bars[28].adx14 = adx

            for i in range(29, n):
                tr14 = tr14 - (tr14 / 14.0) + trs[i]
                pdm14 = pdm14 - (pdm14 / 14.0) + plus_dms[i]
                mdm14 = mdm14 - (mdm14 / 14.0) + minus_dms[i]
                dx = _dx(tr14, pdm14, mdm14)
                adx = (adx * 13.0 + dx) / 14.0
                bars[i].adx14 = adx


def load_market_data(
    db_path: Path = CANDLES_DB,
) -> tuple[list[str], dict[str, dict[str, dict[str, tuple[Bar, float, float, float, float]]]]]:
    """
    Load all 15m candles and compute indicators + daily ORH/ORL/VWAP.

    Returns:
        (sorted_dates, daily_grid)
        where daily_grid[trade_date][hhmm][symbol] = (bar, orh, orl, or_pct, vwap)
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Candles database not found: {db_path}")

    conn = sqlite3.connect(str(db_path), timeout=10.0)
    try:
        rows = conn.execute(
            """
            SELECT symbol, trade_date, substr(ts_ist, 12, 5) AS hhmm,
                   open, high, low, close, volume
            FROM candles_15m
            ORDER BY symbol ASC, ts_ist ASC
            """
        ).fetchall()
    finally:
        conn.close()

    by_symbol: dict[str, list[Bar]] = {}
    for sym, tdate, hhmm, o, h, l, c, v in rows:
        by_symbol.setdefault(sym, []).append(
            Bar(
                trade_date=tdate,
                hhmm=hhmm,
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v),
            )
        )

    all_dates: set[str] = set()
    daily_grid: dict[str, dict[str, dict[str, tuple[Bar, float, float, float, float]]]] = {}

    for sym, bars in by_symbol.items():
        _compute_symbol_indicators(bars)
        day_groups: dict[str, list[Bar]] = {}
        for b in bars:
            day_groups.setdefault(b.trade_date, []).append(b)
            all_dates.add(b.trade_date)

        for tdate, dbars in day_groups.items():
            if len(dbars) < 3:
                continue
            if dbars[0].hhmm != "09:15" or dbars[1].hhmm != "09:30":
                continue
            orh = max(dbars[0].high, dbars[1].high)
            orl = min(dbars[0].low, dbars[1].low)
            or_pct = ((orh - orl) / orl * 100.0) if orl > 0 else 999.0

            cum_pv = 0.0
            cum_v = 0.0
            for b in dbars:
                tp = (b.high + b.low + b.close) / 3.0
                cum_pv += tp * b.volume
                cum_v += b.volume
                vwap = (cum_pv / cum_v) if cum_v > 0 else b.close
                if b.hhmm >= "09:45":
                    daily_grid.setdefault(tdate, {}).setdefault(b.hhmm, {})[sym] = (
                        b,
                        orh,
                        orl,
                        or_pct,
                        vwap,
                    )

    return sorted(all_dates), daily_grid


def _close_trade(
    trade_date: str,
    pos: Position,
    final_exit_price: float,
    reason: str,
) -> ClosedTrade:
    if pos.action == "BUY":
        rem_gross = (final_exit_price - pos.entry_price) * pos.rem_qty
    else:
        rem_gross = (pos.entry_price - final_exit_price) * pos.rem_qty
    gross = pos.realized_gross + rem_gross
    cost = BASE_COST + (PARTIAL_EXTRA_COST if pos.partial_booked else 0.0)
    net = gross - cost
    return ClosedTrade(
        trade_date=trade_date,
        symbol=pos.symbol,
        action=pos.action,
        entry_price=pos.entry_price,
        exit_price=final_exit_price,
        qty=pos.qty,
        partial_booked=pos.partial_booked,
        gross_pnl=gross,
        cost=cost,
        net_pnl=net,
        exit_reason=reason,
    )


def _step_position_v3(pos: Position, bar: Bar, trade_date: str) -> ClosedTrade | None:
    if pos.action == "BUY":
        if bar.open <= pos.sl_price:
            return _close_trade(trade_date, pos, bar.open, "SL_GAP")
        if bar.low <= pos.sl_price:
            return _close_trade(trade_date, pos, pos.sl_price, "SL")
        if bar.high >= pos.t1_price:
            return _close_trade(trade_date, pos, pos.t1_price, "TARGET")
    else:
        if bar.open >= pos.sl_price:
            return _close_trade(trade_date, pos, bar.open, "SL_GAP")
        if bar.high >= pos.sl_price:
            return _close_trade(trade_date, pos, pos.sl_price, "SL")
        if bar.low <= pos.t1_price:
            return _close_trade(trade_date, pos, pos.t1_price, "TARGET")
    return None


def _step_position_v4(pos: Position, bar: Bar, trade_date: str) -> ClosedTrade | None:
    trail_frac = V4_TRAIL_PCT / 100.0
    if pos.action == "BUY":
        if not pos.partial_booked:
            if bar.open <= pos.sl_price:
                return _close_trade(trade_date, pos, bar.open, "SL_GAP")
            if bar.low <= pos.sl_price:
                return _close_trade(trade_date, pos, pos.sl_price, "SL")
            if bar.high >= pos.t1_price:
                q1 = pos.qty // 2
                if q1 > 0:
                    pos.realized_gross += (pos.t1_price - pos.entry_price) * q1
                    pos.rem_qty = pos.qty - q1
                    pos.partial_booked = True
                if bar.high >= pos.t2_price:
                    return _close_trade(trade_date, pos, pos.t2_price, "T1_T2")
                pos.peak_price = max(pos.peak_price, bar.high)
                pos.sl_price = max(pos.sl_price, pos.entry_price, pos.peak_price * (1.0 - trail_frac))
        else:
            if bar.open <= pos.sl_price:
                return _close_trade(trade_date, pos, bar.open, "TRAIL_SL_GAP")
            if bar.low <= pos.sl_price:
                return _close_trade(trade_date, pos, pos.sl_price, "TRAIL_SL")
            if bar.high >= pos.t2_price:
                return _close_trade(trade_date, pos, pos.t2_price, "T2")
            pos.peak_price = max(pos.peak_price, bar.high)
            pos.sl_price = max(pos.sl_price, pos.entry_price, pos.peak_price * (1.0 - trail_frac))
    else:
        if not pos.partial_booked:
            if bar.open >= pos.sl_price:
                return _close_trade(trade_date, pos, bar.open, "SL_GAP")
            if bar.high >= pos.sl_price:
                return _close_trade(trade_date, pos, pos.sl_price, "SL")
            if bar.low <= pos.t1_price:
                q1 = pos.qty // 2
                if q1 > 0:
                    pos.realized_gross += (pos.entry_price - pos.t1_price) * q1
                    pos.rem_qty = pos.qty - q1
                    pos.partial_booked = True
                if bar.low <= pos.t2_price:
                    return _close_trade(trade_date, pos, pos.t2_price, "T1_T2")
                pos.peak_price = min(pos.peak_price, bar.low)
                pos.sl_price = min(pos.sl_price, pos.entry_price, pos.peak_price * (1.0 + trail_frac))
        else:
            if bar.open >= pos.sl_price:
                return _close_trade(trade_date, pos, bar.open, "TRAIL_SL_GAP")
            if bar.high >= pos.sl_price:
                return _close_trade(trade_date, pos, pos.sl_price, "TRAIL_SL")
            if bar.low <= pos.t2_price:
                return _close_trade(trade_date, pos, pos.t2_price, "T2")
            pos.peak_price = min(pos.peak_price, bar.low)
            pos.sl_price = min(pos.sl_price, pos.entry_price, pos.peak_price * (1.0 + trail_frac))
    return None


def run_strategy(
    dates: list[str],
    daily_grid: dict[str, dict[str, dict[str, tuple[Bar, float, float, float, float]]]],
    mode: str,
) -> list[ClosedTrade]:
    """Simulate 'v3' or 'v4' chronologically across all dates and 15m slots."""
    is_v4 = mode == "v4"
    closed_trades: list[ClosedTrade] = []

    for tdate in dates:
        day_slots = daily_grid.get(tdate)
        if not day_slots:
            continue

        slots = sorted(hhmm for hhmm in day_slots if hhmm <= SQUAREOFF_HHMM)
        if not slots:
            continue

        open_positions: list[Position] = []
        traded_today: set[str] = set()
        day_realized_net = 0.0
        breaker_tripped = False

        for hhmm in slots:
            slot_data = day_slots[hhmm]

            # 1. Manage existing open positions on current bar
            still_open: list[Position] = []
            for pos in open_positions:
                tup = slot_data.get(pos.symbol)
                if tup is None:
                    still_open.append(pos)
                    continue
                bar = tup[0]
                closed = _step_position_v3(pos, bar, tdate)
                if closed is not None:
                    closed_trades.append(closed)
                    day_realized_net += closed.net_pnl
                    if is_v4 and day_realized_net <= DAILY_LOSS_LIMIT:
                        breaker_tripped = True
                else:
                    still_open.append(pos)
            open_positions = still_open

            # 2. Square off at end-of-day slot
            if hhmm == SQUAREOFF_HHMM or hhmm == slots[-1]:
                for pos in open_positions:
                    tup = slot_data.get(pos.symbol)
                    exit_px = tup[0].close if tup is not None else pos.entry_price
                    closed = _close_trade(tdate, pos, exit_px, "SQUAREOFF")
                    closed_trades.append(closed)
                    day_realized_net += closed.net_pnl
                open_positions = []
                continue

            # 3. Entry scan within entry window
            if hhmm not in ENTRY_SLOTS:
                continue
            if len(open_positions) >= MAX_OPEN_POSITIONS:
                continue
            if is_v4 and breaker_tripped:
                continue

            candidates: list[tuple[float, str, str, Bar]] = []
            for sym, (bar, orh, orl, or_pct, vwap) in slot_data.items():
                if sym in traded_today:
                    continue
                if or_pct > MAX_OR_PCT:
                    continue
                if bar.vol_ratio < MIN_VOL_RATIO:
                    continue

                ltp = bar.close
                buy_ext = (ltp - orh) / orh * 100.0 if orh > 0 else 999.0
                sell_ext = (orl - ltp) / orl * 100.0 if orl > 0 else 999.0

                action: str | None = None
                ext_pct = 0.0
                if ltp > orh and buy_ext <= MAX_EXT_PCT and ltp > vwap:
                    action = "BUY"
                    ext_pct = buy_ext
                elif ltp < orl and sell_ext <= MAX_EXT_PCT and ltp < vwap:
                    action = "SELL"
                    ext_pct = sell_ext

                if action is None:
                    continue

                if is_v4:
                    if bar.rsi14 is not None:
                        if action == "BUY" and bar.rsi14 < V4_RSI_BUY_MIN:
                            continue
                        if action == "SELL" and bar.rsi14 > V4_RSI_SELL_MAX:
                            continue

                ema_ok = (
                    bar.ema20 is not None
                    and bar.ema50 is not None
                    and ((bar.ema20 > bar.ema50) if action == "BUY" else (bar.ema20 < bar.ema50))
                )
                rsi_bonus = 0.0
                if bar.rsi14 is not None:
                    rsi_bonus = ((bar.rsi14 - 50.0) / 25.0) if action == "BUY" else ((50.0 - bar.rsi14) / 25.0)
                score = min(bar.vol_ratio, 4.0) * 1.5 - ext_pct * 2.0 + ((2.0 if ema_ok else 0.0) + rsi_bonus if is_v4 else 0.0)
                candidates.append((score, sym, action, bar))

            candidates.sort(key=lambda c: c[0], reverse=True)
            slots_free = MAX_OPEN_POSITIONS - len(open_positions)
            for _, sym, action, bar in candidates[:slots_free]:
                entry = bar.close
                qty = max(1, int(TRADE_VALUE // entry))
                if is_v4:
                    sl_pct = clamp(1.5 * (bar.atr_pct_prior or 0.55), 0.70, 1.10)
                    t1_pct = V4_TGT_PCT
                    t2_pct = V4_TGT_PCT
                else:
                    sl_pct = V3_SL_PCT
                    t1_pct = V3_TGT_PCT
                    t2_pct = V3_TGT_PCT

                if action == "BUY":
                    sl = entry * (1.0 - sl_pct / 100.0)
                    t1 = entry * (1.0 + t1_pct / 100.0)
                    t2 = entry * (1.0 + t2_pct / 100.0)
                else:
                    sl = entry * (1.0 + sl_pct / 100.0)
                    t1 = entry * (1.0 - t1_pct / 100.0)
                    t2 = entry * (1.0 - t2_pct / 100.0)

                open_positions.append(
                    Position(
                        symbol=sym,
                        action=action,
                        qty=qty,
                        rem_qty=qty,
                        entry_price=entry,
                        sl_price=sl,
                        t1_price=t1,
                        t2_price=t2,
                        peak_price=entry,
                    )
                )
                traded_today.add(sym)

    return closed_trades


def summarize(trades: list[ClosedTrade], all_dates: list[str]) -> dict:
    n = len(trades)
    if n == 0:
        return {
            "trades": 0,
            "wins": 0,
            "win_pct": 0.0,
            "gross_pnl": 0.0,
            "net_pnl": 0.0,
            "avg_net": 0.0,
            "max_dd": 0.0,
            "profit_factor": 0.0,
            "worst_day": 0.0,
            "worst_day_date": "-",
            "partials": 0,
        }

    wins = sum(1 for t in trades if t.net_pnl > 0.0)
    gross_pnl = sum(t.gross_pnl for t in trades)
    net_pnl = sum(t.net_pnl for t in trades)
    avg_net = net_pnl / n
    partials = sum(1 for t in trades if t.partial_booked)

    gross_win = sum(t.net_pnl for t in trades if t.net_pnl > 0.0)
    gross_loss = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0.0))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else float("inf")

    equity = TOTAL_CAPITAL
    peak = equity
    max_dd = 0.0
    daily_pnl: dict[str, float] = {d: 0.0 for d in all_dates}
    for t in trades:
        equity += t.net_pnl
        if equity > peak:
            peak = equity
        dd = peak - equity
        if dd > max_dd:
            max_dd = dd
        daily_pnl[t.trade_date] = daily_pnl.get(t.trade_date, 0.0) + t.net_pnl

    worst_day_date = min(daily_pnl, key=lambda d: daily_pnl[d])
    worst_day = daily_pnl[worst_day_date]

    return {
        "trades": n,
        "wins": wins,
        "win_pct": (wins / n) * 100.0,
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "avg_net": avg_net,
        "max_dd": max_dd,
        "profit_factor": profit_factor,
        "worst_day": worst_day,
        "worst_day_date": worst_day_date,
        "partials": partials,
    }


def format_comparison_table(s_v3: dict, s_v4: dict, date_range: str) -> str:
    lines = [
        f"Walk-Forward ORB Backtest ({date_range}, Capital ₹{TOTAL_CAPITAL:,.0f}, Trade Value ₹{TRADE_VALUE:,.0f}, Max Open {MAX_OPEN_POSITIONS})",
        "-" * 116,
        f"{'Strategy':<14} {'Trades':>7} {'Win%':>7} {'Gross PnL':>12} {'Net PnL':>12} {'Avg Net':>10} {'Max DD':>11} {'PF':>7} {'Worst Day':>22}",
        "-" * 116,
    ]
    for name, s in (("v3 Baseline", s_v3), ("v4 Unified", s_v4)):
        pf_str = f"{s['profit_factor']:.2f}" if s["profit_factor"] != float("inf") else "INF"
        worst_str = f"₹{s['worst_day']:,.2f} ({s['worst_day_date']})"
        lines.append(
            f"{name:<14} {s['trades']:>7d} {s['win_pct']:>6.1f}% "
            f"₹{s['gross_pnl']:>10,.2f} ₹{s['net_pnl']:>10,.2f} "
            f"₹{s['avg_net']:>8,.2f} ₹{s['max_dd']:>9,.2f} {pf_str:>7} {worst_str:>22}"
        )
    lines.append("-" * 116)
    lines.append(
        f"v4 Partial Bookings: {s_v4['partials']}/{s_v4['trades']} trades | "
        f"Net PnL Delta (v4 - v3): ₹{s_v4['net_pnl'] - s_v3['net_pnl']:+,.2f} | "
        f"Max DD Delta: ₹{s_v4['max_dd'] - s_v3['max_dd']:+,.2f}"
    )
    return "\n".join(lines)


def main() -> int:
    dates, daily_grid = load_market_data()
    if not dates:
        print("No candle data found.")
        return 1

    v3_trades = run_strategy(dates, daily_grid, mode="v3")
    v4_trades = run_strategy(dates, daily_grid, mode="v4")

    s_v3 = summarize(v3_trades, dates)
    s_v4 = summarize(v4_trades, dates)
    print(format_comparison_table(s_v3, s_v4, f"{dates[0]}..{dates[-1]}, {len(dates)} days"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
