"""Pure-Python OHLC candlestick pattern detector."""

from typing import Sequence


def detect_candle_patterns(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
) -> str:
    """Return a comma-separated list of detected candlestick pattern names on the latest bar."""
    n = len(closes)
    if n == 0:
        return "Unknown"

    o, h, l, c = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    rng = h - l
    if rng <= 0:
        return "Flat"

    body = abs(c - o)
    upper = h - max(o, c)
    lower = min(o, c) - l
    bull = c > o
    bear = c < o
    patterns: list[str] = []

    # 1-candle patterns
    if body <= 0.1 * rng:
        if upper <= 0.1 * rng and lower >= 0.6 * rng:
            patterns.append("Dragonfly Doji")
        elif lower <= 0.1 * rng and upper >= 0.6 * rng:
            patterns.append("Gravestone Doji")
        else:
            patterns.append("Doji")
    elif body >= 0.85 * rng:
        patterns.append("Bullish Marubozu" if bull else "Bearish Marubozu")
    elif lower >= 2.0 * body and upper <= 0.35 * body:
        patterns.append("Hammer")
    elif upper >= 2.0 * body and lower <= 0.35 * body:
        patterns.append("Inverted Hammer" if bull else "Shooting Star")
    elif body <= 0.3 * rng and upper >= 0.25 * rng and lower >= 0.25 * rng:
        patterns.append("Spinning Top")

    # 2-candle patterns
    if n >= 2:
        o1, h1, l1, c1 = float(opens[-2]), float(highs[-2]), float(lows[-2]), float(closes[-2])
        b1 = abs(c1 - o1)
        bull1, bear1 = c1 > o1, c1 < o1

        if bear1 and bull and o <= c1 and c >= o1 and body > b1:
            patterns.append("Bullish Engulfing")
        elif bull1 and bear and o >= c1 and c <= o1 and body > b1:
            patterns.append("Bearish Engulfing")
        elif bear1 and bull and o > c1 and c < o1 and body < b1:
            patterns.append("Bullish Harami")
        elif bull1 and bear and o < c1 and c > o1 and body < b1:
            patterns.append("Bearish Harami")
        elif bear1 and bull and o < l1 and c > (o1 + c1) / 2 and c < o1:
            patterns.append("Piercing Line")
        elif bull1 and bear and o > h1 and c < (o1 + c1) / 2 and c > o1:
            patterns.append("Dark Cloud Cover")
        elif abs(h - h1) <= 0.001 * h and bull1 and bear:
            patterns.append("Tweezer Top")
        elif abs(l - l1) <= 0.001 * l and bear1 and bull:
            patterns.append("Tweezer Bottom")

    # 3-candle patterns
    if n >= 3:
        o2, c2 = float(opens[-3]), float(closes[-3])
        o1, c1 = float(opens[-2]), float(closes[-2])
        b2 = abs(c2 - o2)
        b1 = abs(c1 - o1)

        if c2 < o2 and b1 < 0.4 * b2 and bull and c > (o2 + c2) / 2:
            patterns.append("Morning Star")
        elif c2 > o2 and b1 < 0.4 * b2 and bear and c < (o2 + c2) / 2:
            patterns.append("Evening Star")
        elif c2 > o2 and c1 > o1 and bull and c1 > c2 and c > c1:
            patterns.append("Three White Soldiers")
        elif c2 < o2 and c1 < o1 and bear and c1 < c2 and c < c1:
            patterns.append("Three Black Crows")

    if not patterns:
        patterns.append("Bullish Candle" if bull else ("Bearish Candle" if bear else "Neutral"))

    return ", ".join(patterns)
