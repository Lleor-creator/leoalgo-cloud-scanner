#!/usr/bin/env python3
"""
LEOALGO GOLD SCANNER (XAUUSDm) — H4 EMA20/50 PULLBACK
Locked from 2.4-year backtest (2024-08-02 to 2026-12-23):
  - Timeframe: 4h (All Hours)
  - Entry:     H4 EMA20/50 trend pullback + directional close
  - SL:        max(2.0 * ATR14, $4.00)
  - TP1:       1.0R (50% close, move SL to Break-Even)
  - TP2:       2.5R (50% runner)
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

API_KEY = os.getenv("TWELVEDATA_API_KEY", "")
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SL_MULT = 2.0
MIN_SL = 4.0
TP1_RR = 1.0
TP2_RR = 2.5
SPREAD = 0.25


def fetch_gold_h4(outputsize: int = 120) -> pd.DataFrame:
    if API_KEY == "YOUR_TWELVEDATA_KEY":
        raise RuntimeError("Set TWELVEDATA_API_KEY or paste your key in gold_scanner.py.")
    params = urllib.parse.urlencode({
        "symbol": "XAU/USD",
        "interval": "4h",
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": API_KEY,
    })
    url = f"https://api.twelvedata.com/time_series?{params}"
    raw = json.loads(urllib.request.urlopen(url, timeout=30).read().decode("utf-8"))
    if raw.get("status") != "ok" or "values" not in raw:
        raise RuntimeError(f"Twelve Data error: {raw.get('message', raw)}")
    df = pd.DataFrame(raw["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df.set_index("time")[["open", "high", "low", "close"]].sort_index()


def send_telegram(text: str) -> None:
    if not TG_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TG_CHAT_ID, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    urllib.request.urlopen(req, timeout=15).read()


def check_signal(df: pd.DataFrame) -> dict:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df = df.copy()
    df["atr"] = tr.rolling(14).mean()
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df = df.dropna()

    # Use last COMPLETED H4 bar (-2) to avoid repainting
    bar = df.iloc[-2]
    prev = df.iloc[-3]
    c_now, l_now, h_now = float(bar["close"]), float(bar["low"]), float(bar["high"])
    e20, e50, atr = float(bar["ema20"]), float(bar["ema50"]), float(bar["atr"])
    c_prev = float(prev["close"])

    direction = None
    if e20 > e50 and l_now <= e20 and c_now > e20 and c_now > c_prev:
        direction = "BUY"
    elif e20 < e50 and h_now >= e20 and c_now < e20 and c_now < c_prev:
        direction = "SELL"

    if direction is None:
        return {"status": "NO_SETUP", "bar_time_utc": str(df.index[-2]), "timeframe": "4h"}

    sl_dist = max(SL_MULT * atr, MIN_SL)
    if direction == "BUY":
        entry = c_now + SPREAD
        sl = entry - sl_dist
        tp1 = entry + TP1_RR * sl_dist
        tp2 = entry + TP2_RR * sl_dist
    else:
        entry = c_now - SPREAD
        sl = entry + sl_dist
        tp1 = entry - TP1_RR * sl_dist
        tp2 = entry - TP2_RR * sl_dist

    sig = {
        "status": "SIGNAL",
        "symbol": "XAUUSDm",
        "timeframe": "4h",
        "direction": direction,
        "bar_time_utc": str(df.index[-2]),
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "sl_dist": round(sl_dist, 2),
        "tp1_50pct": round(tp1, 2),
        "tp2_50pct": round(tp2, 2),
        "note": "Close 50% at TP1 and move SL to Entry (BE). Let 50% run to TP2.",
        "scanned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }

    msg = (
        f"🟡 *LEOALGO GOLD (H4) SIGNAL*\n"
        f"Pair: `XAUUSDm` | Action: *{direction}*\n"
        f"Entry ~: `{sig['entry']}`\n"
        f"SL: `{sig['sl']}` (`${sig['sl_dist']}`)\n"
        f"TP1 (1.0R, 50%): `{sig['tp1_50pct']}` → *Move SL to BE*\n"
        f"TP2 (2.5R, 50%): `{sig['tp2_50pct']}`\n"
        f"Bar UTC: `{sig['bar_time_utc']}`"
    )
    send_telegram(msg)
    return sig


if __name__ == "__main__":
    result = check_signal(fetch_gold_h4())
    print(json.dumps(result, indent=2))