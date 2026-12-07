#!/usr/bin/env python3
"""
TimesFM 2.5 stock forecast script tuned for 2-vCPU / 8GB RAM CPU-only Linux.
Forecasts daily log-returns and converts them into expected price + 10%/90% bands.
"""

import argparse
import json
import sys
import numpy as np
import torch
import yfinance as yf
import timesfm


def fetch_series(symbol: str, days: int) -> tuple[float, np.ndarray]:
    ticker = symbol if "." in symbol else f"{symbol}.NS"
    df = yf.download(ticker, period=f"{days}d", interval="1d", progress=False, auto_adjust=True)
    if df is None or df.empty or len(df) < 30:
        raise ValueError(f"Not enough historical bars for {ticker}")

    closes = df["Close"].to_numpy(dtype=np.float64).reshape(-1)
    last_close = float(closes[-1])
    log_returns = np.diff(np.log(closes)).astype(np.float32)
    return last_close, log_returns


def main() -> None:
    parser = argparse.ArgumentParser(description="TimesFM 2.5 NSE/BSE stock range forecaster")
    parser.add_argument("--symbols", required=True, help="Comma-separated NSE symbols (e.g. RELIANCE,TCS)")
    parser.add_argument("--horizon", type=int, default=5, help="Forecast horizon in trading days (default: 5)")
    parser.add_argument("--days", type=int, default=365, help="Calendar days of history to fetch (default: 365)")
    parser.add_argument("--json", action="store_true", help="Output JSON for n8n / trading agents")
    args = parser.parse_args()

    # Tune PyTorch for 2-vCPU / CPU-only machine
    torch.set_num_threads(2)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not symbols:
        print("No symbols provided.", file=sys.stderr)
        sys.exit(1)

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(
        timesfm.ForecastConfig(
            max_context=512,
            max_horizon=max(args.horizon, 30),
            normalize_inputs=True,
            use_continuous_quantile_head=True,
            per_core_batch_size=8,
            fix_quantile_crossing=True,
            infer_is_positive=False,
        )
    )

    valid_symbols: list[str] = []
    last_closes: list[float] = []
    inputs: list[np.ndarray] = []
    errors: dict[str, str] = {}

    for sym in symbols:
        try:
            last_close, log_ret = fetch_series(sym, args.days)
            valid_symbols.append(sym)
            last_closes.append(last_close)
            inputs.append(log_ret)
        except Exception as exc:
            errors[sym] = str(exc)

    results = []
    if inputs:
        point_fcst, quantile_fcst = model.forecast(horizon=args.horizon, inputs=inputs)
        for i, sym in enumerate(valid_symbols):
            last_close = last_closes[i]
            # quantile_fcst[i] shape: (horizon, 10) -> index 1 is q10, index 5 is q50, index 9 is q90
            cum_med = float(np.sum(point_fcst[i]))
            cum_q10 = float(np.sum(quantile_fcst[i, :, 1]))
            cum_q90 = float(np.sum(quantile_fcst[i, :, 9]))

            results.append({
                "symbol": sym,
                "last_close": round(last_close, 2),
                "horizon_days": args.horizon,
                "expected_return_pct": round((np.exp(cum_med) - 1.0) * 100, 2),
                "q10_price": round(last_close * np.exp(cum_q10), 2),
                "median_price": round(last_close * np.exp(cum_med), 2),
                "q90_price": round(last_close * np.exp(cum_q90), 2),
            })

    if args.json:
        print(json.dumps({"results": results, "errors": errors}, indent=2))
        return

    for r in results:
        print(
            f"{r['symbol']:12s} | Last: {r['last_close']:8.2f} | "
            f"{r['horizon_days']}d Range: [{r['q10_price']:.2f} .. {r['median_price']:.2f} .. {r['q90_price']:.2f}] "
            f"({r['expected_return_pct']:+.2f}%)"
        )
    for sym, err in errors.items():
        print(f"{sym:12s} | ERROR: {err}", file=sys.stderr)


if __name__ == "__main__":
    main()
