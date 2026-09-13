"""
stonkfly/composite_display.py
=============================
Generates a structured 320x180 RGB visual canvas for the Virtual Fly Brain.
Maps multi-timeframe XRP price action, orderbook depth imbalance, volatility,
and filtered BTC/ETH macro context into distinct spatial regions that stimulate
the fly's photoreceptors (R1-R6 and R8).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image, ImageDraw


def generate_composite_frame(
    product: str,
    xrp_candles: List[Dict[str, float]],
    bid: float,
    ask: float,
    imbalance: float,
    volatility: float,
    context: Dict[str, Any],
) -> np.ndarray:
    """
    Renders 320x180 RGB visual frame.
    """
    # Base background: Deep navy blue
    im = Image.new("RGB", (320, 180), (16, 24, 40))
    d = ImageDraw.Draw(im)

    # 1. Top Bar: Header (Y: 0 - 20)
    d.rectangle((0, 0, 319, 20), fill=(24, 34, 56))
    d.text((8, 4), f"{product} 100x DEMO", fill=(220, 230, 250))
    d.text((160, 4), f"BID {bid:.4f}  ASK {ask:.4f}", fill=(180, 210, 245))

    # 2. Main Candlestick Chart Area (X: 10 to 310, Y: 24 to 110)
    chart_x1, chart_y1, chart_x2, chart_y2 = 10, 24, 310, 110
    d.rectangle((chart_x1, chart_y1, chart_x2, chart_y2), fill=(12, 18, 30), outline=(36, 48, 75))

    # Gridlines
    for y in range(chart_y1 + 20, chart_y2, 20):
        d.line((chart_x1, y, chart_x2, y), fill=(24, 34, 52))

    if xrp_candles and len(xrp_candles) > 1:
        candles = xrp_candles[-30:]  # Last 30 candles
        lows = [c["low"] for c in candles]
        highs = [c["high"] for c in candles]
        min_p = min(lows)
        max_p = max(highs)
        p_range = max(max_p - min_p, 0.0005)

        candle_width = max(2, (chart_x2 - chart_x1 - 10) // len(candles))
        for i, c in enumerate(candles):
            cx = chart_x1 + 6 + i * candle_width
            # Coordinates
            y_open = int(chart_y2 - (c["open"] - min_p) / p_range * (chart_y2 - chart_y1 - 6) - 3)
            y_close = int(chart_y2 - (c["close"] - min_p) / p_range * (chart_y2 - chart_y1 - 6) - 3)
            y_high = int(chart_y2 - (c["high"] - min_p) / p_range * (chart_y2 - chart_y1 - 6) - 3)
            y_low = int(chart_y2 - (c["low"] - min_p) / p_range * (chart_y2 - chart_y1 - 6) - 3)

            is_green = c["close"] >= c["open"]
            color = (34, 197, 94) if is_green else (239, 68, 68)  # Green or Red

            # Wick
            d.line((cx, y_high, cx, y_low), fill=color, width=1)
            # Body
            top_b = min(y_open, y_close)
            bot_b = max(y_open, y_close)
            d.rectangle((cx - 2, top_b, cx + 2, max(top_b + 1, bot_b)), fill=color)

    # 3. Order Book Depth Imbalance Bar (X: 10 to 310, Y: 114 to 128)
    d.rectangle((10, 114, 310, 128), fill=(24, 30, 48), outline=(40, 50, 75))
    # Neutral center is x=160. Imbalance ranges from -1.0 (all ask) to +1.0 (all bid)
    center_x = 160
    imbalance_clamped = max(-1.0, min(1.0, imbalance))
    bar_width = int(imbalance_clamped * 140)
    if bar_width > 0:
        # Green bar extending right
        d.rectangle((center_x, 116, center_x + bar_width, 126), fill=(34, 197, 94))
    elif bar_width < 0:
        # Red bar extending left
        d.rectangle((center_x + bar_width, 116, center_x, 126), fill=(239, 68, 68))
    # Center marker
    d.line((center_x, 114, center_x, 128), fill=(255, 255, 255), width=2)
    d.text((12, 115), "BID/ASK DEPTH", fill=(140, 160, 200))

    # 4. Contextual Signal Tiles: BTC & ETH Filtered Context (Y: 132 to 175)
    # Left: XRP Volatility & Momentum Box
    d.rectangle((10, 132, 150, 175), fill=(18, 26, 44), outline=(36, 48, 75))
    d.text((16, 136), f"VOL: {volatility:.3f}%", fill=(200, 215, 240))
    d.text((16, 152), f"IMB: {imbalance:+.2f}", fill=(34, 197, 94) if imbalance > 0 else (239, 68, 68))

    # Right: BTC & ETH Filtered Signals
    d.rectangle((160, 132, 310, 175), fill=(18, 26, 44), outline=(36, 48, 75))
    regime = context.get("regime", "NEUTRAL")
    btc_chg = context.get("btc_change_1m", 0.0)
    eth_chg = context.get("eth_change_1m", 0.0)

    regime_color = (
        (34, 197, 94) if "BULL" in regime
        else (239, 68, 68) if "BEAR" in regime
        else (160, 175, 200)
    )
    d.text((166, 136), f"CONTEXT: {regime[:14]}", fill=regime_color)
    d.text((166, 152), f"BTC: {btc_chg:+.2f}%  ETH: {eth_chg:+.2f}%", fill=(180, 200, 230))

    return np.asarray(im, dtype=np.uint8)
