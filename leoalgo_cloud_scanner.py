#!/usr/bin/env python3
"""
LEOALGO CLOUD SCANNER (ZERO-MT5 LINUX/GITHUB ACTIONS EDITION)
=============================================================
Runs the exact 7-pair Peak-WR strategy using TwelveData OHLCV feeds
and pushes ready-to-execute trade cards to Telegram (@leoalgo_live_bot).
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pandas as pd

import leoalgo_v2_step2a_FROZEN as core
from edge_lab import make_structural_chooser
from symbol_configs import CorrelationBucket, SymbolConfig

PEAK_WR_HOURS: Set[int] = {7, 8, 11, 12, 14, 16, 19}
RISK_PCT: float = 0.05

TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "9277857411:AAGUdusfLB12hdpXm-YzlQ2fmAd0_J3Ic48")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "7943499721")
TWELVEDATA_API_KEY: str = os.getenv("TWELVEDATA_API_KEY", "YOUR_TWELVEDATA_KEY")
ACCOUNT_BALANCE_USD: float = float(os.getenv("ACCOUNT_BALANCE_USD", "100.0"))
ACCOUNT_MODE: str = os.getenv("ACCOUNT_MODE", "STANDARD").upper()  # STANDARD (m) or CENT (c)

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "cloud_state.json"

TD_MAP = {
    "EURUSDm": ("EUR/USD", 5, 0.0001, "USD"),
    "USDCHFm": ("USD/CHF", 5, 0.0001, "CHF"),
    "AUDJPYm": ("AUD/JPY", 3, 0.01, "JPY"),
    "AUDUSDm": ("AUD/USD", 5, 0.0001, "USD"),
    "GBPJPYm": ("GBP/JPY", 3, 0.01, "JPY"),
    "CADJPYm": ("CAD/JPY", 3, 0.01, "JPY"),
    "EURCADm": ("EUR/CAD", 5, 0.0001, "CAD"),
}

LIVE_SYMBOL_CONFIGS: Dict[str, SymbolConfig] = {
    "EURUSDm": SymbolConfig("EURUSDm", CorrelationBucket.EUR_USD_CORE, min_rr=2.0, max_spread_pips=1.2, enabled=True),
    "USDCHFm": SymbolConfig("USDCHFm", CorrelationBucket.CAD_CHF_BLOCK, min_rr=2.0, max_spread_pips=2.5, enabled=True),
    "AUDJPYm": SymbolConfig("AUDJPYm", CorrelationBucket.JPY_CROSSES, min_rr=2.0, max_spread_pips=2.6, enabled=True),
    "AUDUSDm": SymbolConfig("AUDUSDm", CorrelationBucket.AUD_NZD_BLOCK, min_rr=1.25, max_spread_pips=1.6, enabled=True),
    "GBPJPYm": SymbolConfig("GBPJPYm", CorrelationBucket.JPY_CROSSES, min_rr=1.5, max_spread_pips=2.8, enabled=True),
    "CADJPYm": SymbolConfig("CADJPYm", CorrelationBucket.JPY_CROSSES, min_rr=1.25, max_spread_pips=2.8, enabled=True),
    "EURCADm": SymbolConfig("EURCADm", CorrelationBucket.EUR_USD_CORE, min_rr=1.25, max_spread_pips=2.6, enabled=True),
}

LIVE_PROFILES: Dict[str, Dict[str, object]] = {
    "EURUSDm": {"engine": "CORE_DEFAULT", "max_spread_pips": 1.2, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "tp1_rr": 2.0, "tp2_rr": 2.0, "split1": 0.40, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "USDCHFm": {"engine": "CORE_DEFAULT", "max_spread_pips": 2.5, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "tp1_rr": 2.0, "tp2_rr": 2.0, "split1": 0.40, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "AUDJPYm": {"engine": "CORE_DEFAULT", "max_spread_pips": 2.6, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "tp1_rr": 2.0, "tp2_rr": 2.0, "split1": 0.40, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 65.0, "min_fvg_pips": 0.4, "max_fvg_pips": 18.0, "sweep_min_pips": 0.5, "sweep_max_pips": 30.0},
    "AUDUSDm": {"engine": "C_NY_CONT_125R", "max_spread_pips": 1.6, "reversal_enabled": False, "continuation_enabled": True, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 3, "tp1_rr": 1.25, "tp2_rr": 2.0, "split1": 0.40, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "GBPJPYm": {"engine": "A_HTF_REV_50FVG", "max_spread_pips": 2.8, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "tp1_rr": 1.5, "tp2_rr": 3.0, "split1": 0.40, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 75.0, "min_fvg_pips": 0.4, "max_fvg_pips": 20.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
    "CADJPYm": {"engine": "E_PDH_PDL_RAID", "max_spread_pips": 2.8, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 18.0, "min_quality": 4, "tp1_rr": 1.25, "tp2_rr": 2.25, "split1": 0.50, "split2": 0.30, "min_stop_pips": 6.0, "max_stop_pips": 75.0, "min_fvg_pips": 0.4, "max_fvg_pips": 22.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
    "EURCADm": {"engine": "E_PDH_PDL_RAID", "max_spread_pips": 2.6, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 18.0, "min_quality": 4, "tp1_rr": 1.25, "tp2_rr": 2.25, "split1": 0.50, "split2": 0.30, "min_stop_pips": 5.0, "max_stop_pips": 70.0, "min_fvg_pips": 0.4, "max_fvg_pips": 20.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
}

_GBPJPY_CHOOSER = make_structural_chooser(require_htf_rev=True, ce_50_entry=True)


def send_tg(text: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)


def _find_pdh_pdl_raid(A, p, i, pip):
    a = A["arr"]
    for d in (1, -1):
        htf_ok = bool(a["h1_bull"][i] or a["h4_bull"][i]) if d == 1 else bool(a["h1_bear"][i] or a["h4_bear"][i])
        if not htf_ok:
            continue
        ph, pl = a["ph"][i], a["pl"][i]
        if not (np.isfinite(ph) and np.isfinite(pl) and ph > pl):
            continue
        swept_idx, extreme = None, np.nan
        for k in range(max(2, i - 3), i + 1):
            if d == 1 and a["l"][k] < pl and a["c"][i] > pl:
                swept_idx, extreme = k, min(a["l"][m] for m in range(k, i + 1))
                break
            if d == -1 and a["h"][k] > ph and a["c"][i] < ph:
                swept_idx, extreme = k, max(a["h"][m] for m in range(k, i + 1))
                break
        if swept_idx is None:
            continue
        bull_bar = d == 1 and a["c"][i] > a["o"][i] and a["br"][i] >= 0.55 and a["bd"][i] >= 0.75 * a["atr5"][i]
        bear_bar = d == -1 and a["c"][i] < a["o"][i] and a["br"][i] >= 0.55 and a["bd"][i] >= 0.75 * a["atr5"][i]
        if not (bull_bar or bear_bar):
            continue
        level = pl if d == 1 else ph
        sweep_dist = abs(extreme - level)
        if sweep_dist < 1.5 * pip or sweep_dist > 35.0 * pip:
            continue
        pad = max(1.0 * pip, 0.25 * a["atr5"][i])
        lo = (a["c"][i] - pad) if d == 1 else a["c"][i]
        hi = a["c"][i] if d == 1 else (a["c"][i] + pad)
        return d, {
            "setup_type": "LIQUIDITY_REVERSAL",
            "sweep_idx": swept_idx,
            "disp_idx": i,
            "fvg_idx": i,
            "entry_signal_idx": i,
            "sweep_extreme": extreme,
            "sweep_level": level,
            "fvg_low": lo,
            "fvg_high": hi,
            "quality": 5,
            "htf_alignment": True,
            "regime": "EXPANSION",
        }
    return None


def choose_symbol_setup(symbol: str, A, p, i, pip):
    engine = LIVE_PROFILES[symbol]["engine"]
    if engine == "A_HTF_REV_50FVG":
        return _GBPJPY_CHOOSER(A, p, i, pip)
    if engine == "E_PDH_PDL_RAID":
        return _find_pdh_pdl_raid(A, p, i, pip)
    return core.choose_setup(A, p, i, pip)


def fetch_td_series(td_symbol: str, interval: str, outputsize: int) -> pd.DataFrame:
    params = urllib.parse.urlencode({
        "symbol": td_symbol,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": TWELVEDATA_API_KEY,
    })
    url = f"https://api.twelvedata.com/time_series?{params}"
    raw = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
    if raw.get("status") != "ok" or "values" not in raw:
        raise RuntimeError(f"TwelveData error for {td_symbol} {interval}: {raw.get('message', raw)}")
    df = pd.DataFrame(raw["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df = df.set_index("time")[["open", "high", "low", "close"]].sort_index()
    # Drop the still-forming candle so only closed candles are evaluated
    return df.iloc[:-1]


def fetch_all_frames(symbol: str) -> dict[str, pd.DataFrame]:
    td_sym, _, _, _ = TD_MAP[symbol]
    specs = [("M5", "5min", 500), ("M15", "15min", 350), ("H1", "1h", 250), ("H4", "4h", 200)]
    frames = {}
    for key, iv, size in specs:
        frames[key] = fetch_td_series(td_sym, iv, size)
        time.sleep(8.0)
    return frames


def estimate_pip_value_usd(symbol: str, price: float, ref_prices: dict[str, float]) -> float:
    _, _, pip, quote_ccy = TD_MAP[symbol]
    contract = 100000.0
    if quote_ccy == "USD":
        return contract * pip
    if quote_ccy == "CHF":
        return (contract * pip) / price
    if quote_ccy == "CAD":
        return (contract * pip) / price
    if quote_ccy == "JPY":
        # Approximate USDJPY using AUDUSD * AUDJPY when available
        usdjpy = ref_prices.get("USDJPY", 152.0)
        return (contract * pip) / usdjpy
    return 10.0


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"last_alerted": {}}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    now_london = pd.Timestamp.now(tz="Europe/London")
    force_scan = os.getenv("FORCE_SCAN", "0") == "1"
    if not force_scan and now_london.hour not in PEAK_WR_HOURS:
        print(f"London hour {now_london.hour} not in PEAK_WR_HOURS {sorted(PEAK_WR_HOURS)}; skipping.")
        return

    if TWELVEDATA_API_KEY == "YOUR_TWELVEDATA_KEY":
        raise RuntimeError("Set TWELVEDATA_API_KEY before running.")

    state = load_state()
    ref_prices: dict[str, float] = {}
    frames_cache: dict[str, dict[str, pd.DataFrame]] = {}

    for sym in LIVE_SYMBOL_CONFIGS:
        frames = fetch_all_frames(sym)
        frames_cache[sym] = frames
        if sym == "AUDUSDm":
            ref_prices["AUDUSD"] = float(frames["M5"]["close"].iloc[-1])
        elif sym == "AUDJPYm":
            ref_prices["AUDJPY"] = float(frames["M5"]["close"].iloc[-1])

    if "AUDUSD" in ref_prices and "AUDJPY" in ref_prices:
        ref_prices["USDJPY"] = ref_prices["AUDJPY"] / ref_prices["AUDUSD"]

    for sym, frames in frames_cache.items():
        _, digits, pip, _ = TD_MAP[sym]
        meta = core.Meta(symbol=sym, digits=digits, point=pip / 10.0, pip=pip)
        cfg = LIVE_PROFILES[sym]
        p = replace(
            core.Params(),
            max_spread_pips=float(cfg["max_spread_pips"]),
            reversal_enabled=bool(cfg["reversal_enabled"]),
            continuation_enabled=bool(cfg["continuation_enabled"]),
            session_start_local=float(cfg["session_start_local"]),
            session_end_local=float(cfg["session_end_local"]),
            adx_min=float(cfg["adx_min"]),
            min_quality=int(cfg["min_quality"]),
            tp1_rr=float(cfg["tp1_rr"]),
            tp2_rr=float(cfg["tp2_rr"]),
            split1=float(cfg["split1"]),
            split2=float(cfg["split2"]),
            min_stop_pips=float(cfg["min_stop_pips"]),
            max_stop_pips=float(cfg["max_stop_pips"]),
            min_fvg_pips=float(cfg["min_fvg_pips"]),
            max_fvg_pips=float(cfg["max_fvg_pips"]),
            sweep_min_pips=float(cfg["sweep_min_pips"]),
            sweep_max_pips=float(cfg["sweep_max_pips"]),
        )

        A = core.build_arrays(frames, meta, test_start=frames["M5"].index[80], spread_multiplier=1.0)
        i = A["n"] - 1
        arr = A["arr"]
        bar_ts = str(frames["M5"].index[-1])

        if state.get("last_alerted", {}).get(sym) == bar_ts:
            continue
        if not arr["valid"][i]:
            continue
        hr = int(arr["hr_local"][i])
        if not force_scan and hr not in PEAK_WR_HOURS:
            continue
        if float(arr["adx"][i]) < p.adx_min:
            continue

        chosen = choose_symbol_setup(sym, A, p, i, pip)
        if not chosen:
            continue
        d, setup = chosen

        entry = float(arr["c"][i])
        atr_buf = p.atr_sl_buffer_mult * float(arr["atr15"][i])
        if d == 1:
            sl_ref = float(setup["sweep_extreme"]) - atr_buf
            sl_dist = max(entry - sl_ref, p.min_stop_pips * pip)
            sl_price = round(entry - sl_dist, digits)
            tp1_price = round(entry + p.tp1_rr * sl_dist, digits)
            tp2_price = round(entry + p.tp2_rr * sl_dist, digits)
            be_price = round(entry + p.be_offset_pips * pip, digits)
        else:
            sl_ref = float(setup["sweep_extreme"]) + atr_buf
            sl_dist = max(sl_ref - entry, p.min_stop_pips * pip)
            sl_price = round(entry + sl_dist, digits)
            tp1_price = round(entry - p.tp1_rr * sl_dist, digits)
            tp2_price = round(entry - p.tp2_rr * sl_dist, digits)
            be_price = round(entry - p.be_offset_pips * pip, digits)

        sl_pips = sl_dist / pip
        if sl_pips > p.max_stop_pips:
            continue

        pip_val = estimate_pip_value_usd(sym, entry, ref_prices)
        risk_usd = ACCOUNT_BALANCE_USD * RISK_PCT
        lots = core.floor_volume(risk_usd / (sl_pips * pip_val), meta)
        lots = max(lots, 0.01)

        exness_sym = sym[:-1] + ("c" if ACCOUNT_MODE == "CENT" else "m")
        side = "BUY" if d == 1 else "SELL"
        bucket = LIVE_SYMBOL_CONFIGS[sym].bucket.value.upper()

        card = (
            f"<b>LEOALGO TRADE SIGNAL</b>\n"
            f"<b>Pair:</b> <code>{exness_sym}</code> ({bucket})\n"
            f"<b>Action:</b> <b>{side}</b> | Quality {setup['quality']}/6\n"
            f"<b>Lots (5% Risk):</b> <code>{lots:.2f}</code> (${risk_usd:.2f})\n"
            f"<b>Entry ~:</b> <code>{entry:.{digits}f}</code>\n"
            f"<b>Stop Loss:</b> <code>{sl_price:.{digits}f}</code> ({sl_pips:.1f} pips)\n"
            f"<b>TP1 ({int(p.split1*100)}% + BE @{be_price:.{digits}f}):</b> <code>{tp1_price:.{digits}f}</code> ({p.tp1_rr}R)\n"
            f"<b>TP2 ({int(p.split2*100)}%):</b> <code>{tp2_price:.{digits}f}</code> ({p.tp2_rr}R)\n"
            f"<b>Bar UTC:</b> {bar_ts}"
        )
        send_tg(card)
        state.setdefault("last_alerted", {})[sym] = bar_ts
        print(f"Sent alert for {exness_sym} {side}")

    save_state(state)


if __name__ == "__main__":
    main()
