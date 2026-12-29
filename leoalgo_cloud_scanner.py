#!/usr/bin/env python3
"""
LEOALGO CLOUD SCANNER (ZERO-MT5 LINUX/GITHUB ACTIONS EDITION)
=============================================================
- Mirrors a 5,000 USC Cent account on a 5,000 USD Standard demo (1:1 unit parity).
- Syncs live account balance via Telegram replies (/bal 5240 or 5240).
- Supports '/test' in Telegram to send a sample 4-leg trade card immediately.
- Sends an hourly heartbeat ping at the top of each Peak-WR hour.
- Splits 5.0% max risk cleanly across 4 target orders (1.25% each: TP1-TP4).
- Scans the last 6 closed M5 candles (30-min lookback) with 0.5R max-drift check.
- Writes latest live signal to signal.json for MT5 WebRequest polling.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.parse
import urllib.error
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
TOTAL_RISK_PCT: float = 0.05  # 5.0% max total risk across all 4 TP legs (1.25% each)

TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "7943499721")
TWELVEDATA_API_KEY: str = os.getenv("TWELVEDATA_API_KEY", "YOUR_TWELVEDATA_KEY")
DEFAULT_BALANCE_UNITS: float = float(os.getenv("ACCOUNT_BALANCE_USD", "5000.0"))
ACCOUNT_MODE: str = os.getenv("ACCOUNT_MODE", "STANDARD").upper()  # STANDARD (m) for 5000 demo, CENT (c) for live

BASE_DIR = Path(__file__).resolve().parent
STATE_FILE = BASE_DIR / "cloud_state.json"
SIGNAL_FILE = BASE_DIR / "signal.json"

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
    "EURUSDm": SymbolConfig("EURUSDm", CorrelationBucket.EUR_USD_CORE, min_rr=1.0, max_spread_pips=1.2, enabled=True),
    "USDCHFm": SymbolConfig("USDCHFm", CorrelationBucket.EUR_USD_CORE, min_rr=2.0, max_spread_pips=2.5, enabled=True),
    "AUDJPYm": SymbolConfig("AUDJPYm", CorrelationBucket.JPY_CROSSES, min_rr=2.0, max_spread_pips=2.6, enabled=False),
    "AUDUSDm": SymbolConfig("AUDUSDm", CorrelationBucket.AUD_NZD_BLOCK, min_rr=1.0, max_spread_pips=1.6, enabled=True),
    "GBPJPYm": SymbolConfig("GBPJPYm", CorrelationBucket.JPY_CROSSES, min_rr=1.5, max_spread_pips=2.8, enabled=True),
    "CADJPYm": SymbolConfig("CADJPYm", CorrelationBucket.JPY_CROSSES, min_rr=1.25, max_spread_pips=2.8, enabled=True),
    "EURCADm": SymbolConfig("EURCADm", CorrelationBucket.EUR_USD_CORE, min_rr=1.25, max_spread_pips=2.6, enabled=True),
}

LIVE_PROFILES: Dict[str, Dict[str, object]] = {
    "EURUSDm": {"engine": "CORE_DEFAULT", "max_spread_pips": 1.2, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "USDCHFm": {"engine": "CORE_DEFAULT", "max_spread_pips": 2.5, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "AUDJPYm": {"engine": "CORE_DEFAULT", "max_spread_pips": 2.6, "reversal_enabled": True, "continuation_enabled": True, "session_start_local": 7.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "min_stop_pips": 5.0, "max_stop_pips": 65.0, "min_fvg_pips": 0.4, "max_fvg_pips": 18.0, "sweep_min_pips": 0.5, "sweep_max_pips": 30.0},
    "AUDUSDm": {"engine": "C_NY_CONT_125R", "max_spread_pips": 1.6, "reversal_enabled": False, "continuation_enabled": True, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 22.0, "min_quality": 3, "min_stop_pips": 5.0, "max_stop_pips": 55.0, "min_fvg_pips": 0.4, "max_fvg_pips": 15.0, "sweep_min_pips": 0.5, "sweep_max_pips": 25.0},
    "GBPJPYm": {"engine": "A_HTF_REV_50FVG", "max_spread_pips": 2.8, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 20.0, "min_quality": 4, "min_stop_pips": 5.0, "max_stop_pips": 75.0, "min_fvg_pips": 0.4, "max_fvg_pips": 20.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
    "CADJPYm": {"engine": "E_PDH_PDL_RAID", "max_spread_pips": 2.8, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 18.0, "min_quality": 4, "min_stop_pips": 6.0, "max_stop_pips": 75.0, "min_fvg_pips": 0.4, "max_fvg_pips": 22.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
    "EURCADm": {"engine": "E_PDH_PDL_RAID", "max_spread_pips": 2.6, "reversal_enabled": True, "continuation_enabled": False, "session_start_local": 12.0, "session_end_local": 20.0, "adx_min": 18.0, "min_quality": 4, "min_stop_pips": 5.0, "max_stop_pips": 70.0, "min_fvg_pips": 0.4, "max_fvg_pips": 20.0, "sweep_min_pips": 0.5, "sweep_max_pips": 35.0},
}

_GBPJPY_CHOOSER = make_structural_chooser(require_htf_rev=True, ce_50_entry=True)


def compute_h1_rsi_reversion(frames: dict, hr_utc: int) -> tuple[int, dict] | None:
    """Proven NY-session (12-20 UTC) H1 RSI(14) mean-reversion signal."""
    if hr_utc < 12 or hr_utc >= 20:
        return None
    h1 = frames.get("H1")
    if h1 is None or len(h1) < 20:
        return None
    close = h1["close"].astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = float((100.0 - (100.0 / (1.0 + rs))).iloc[-2])  # last closed H1 candle
    if np.isnan(rsi):
        return None
    if rsi < 30.0:
        return (1, {"name": "H1_RSI_REV_BUY", "quality": 4, "sweep_extreme": float("nan")})
    if rsi > 70.0:
        return (-1, {"name": "H1_RSI_REV_SELL", "quality": 4, "sweep_extreme": float("nan")})
    return None

def compute_h1_atr(frames: dict, period: int = 14) -> float | None:
    h1 = frames.get("H1")
    if h1 is None or len(h1) < period + 2:
        return None
    hi = h1["high"].astype(float)
    lo = h1["low"].astype(float)
    cl = h1["close"].astype(float)
    tr = pd.concat([(hi - lo), (hi - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
    val = float(tr.rolling(period).mean().iloc[-2])
    return val if np.isfinite(val) and val > 0 else None

RSI_REV_PAIRS = {"EURCADm", "USDCHFm", "GBPJPYm", "CADJPYm"}

def write_signal_json(
    sym: str,
    side: str,
    sl_price: float,
    leg_lots: float,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
    bar_ts: str,
) -> None:
    """Writes the latest live 4-position signal to signal.json for MT5 WebRequest polling."""
    exness_sym = sym[:-1] + ("c" if ACCOUNT_MODE == "CENT" else "m")
    payload = {
        "symbol": exness_sym,
        "action": side.upper(),
        "sl": float(sl_price),
        "lot": float(leg_lots),
        "tp1": float(tp1),
        "tp2": float(tp2),
        "tp3": float(tp3),
        "tp4": float(tp4),
        "bar_utc": str(bar_ts),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    SIGNAL_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def send_tg(text: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10)


def process_telegram_commands(state: dict) -> tuple[float, bool]:
    """Reads '/bal <number>' and '/test' replies from @leoalgo_live_bot."""
    bal = float(state.get("balance", DEFAULT_BALANCE_UNITS))
    last_update_id = int(state.get("last_tg_update_id", 0))
    send_test_card = False

    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return bal, send_test_card

    try:
        params = urllib.parse.urlencode({"offset": last_update_id + 1, "timeout": 2})
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates?{params}"
        raw = json.loads(urllib.request.urlopen(url, timeout=10).read().decode("utf-8"))
        if not raw.get("ok"):
            return bal, send_test_card

        updated_bal = False
        for item in raw.get("result", []):
            uid = int(item.get("update_id", 0))
            if uid > last_update_id:
                last_update_id = uid
            msg = item.get("message", {})
            if str(msg.get("chat", {}).get("id", "")) != str(TELEGRAM_CHAT_ID):
                continue
            text = str(msg.get("text", "")).strip()
            if text.lower() in {"/test", "test"}:
                send_test_card = True
                continue
            m = re.match(r"^(?:/bal(?:ance)?\s+)?([0-9]+(?:\.[0-9]+)?)$", text, flags=re.IGNORECASE)
            if m:
                new_val = float(m.group(1))
                if new_val > 0:
                    bal = new_val
                    updated_bal = True

        state["last_tg_update_id"] = last_update_id
        state["balance"] = bal
        if updated_bal:
            unit = "USC" if ACCOUNT_MODE == "CENT" else "USD"
            send_tg(
                f"<b>Balance Synced:</b> <code>{bal:,.2f} {unit}</code>\n"
                f"Next 5% risk budget: <code>{bal * TOTAL_RISK_PCT:,.2f} {unit}</code> "
                f"(<code>{bal * TOTAL_RISK_PCT / 4:,.2f}</code> per TP leg)"
            )
    except Exception as exc:
        print(f"Telegram command sync warning: {exc}")

    return bal, send_test_card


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
    raw = None
    for attempt in range(4):
        try:
            raw = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 3:
                print(f"TwelveData 429 rate limit for {td_symbol} {interval}; sleeping 65s (retry {attempt + 1}/3)...")
                time.sleep(65)
            else:
                raise
    if raw is None:
        raise RuntimeError(f"TwelveData failed after retries for {td_symbol} {interval}")
    if raw.get("status") != "ok" or "values" not in raw:
        raise RuntimeError(f"TwelveData error for {td_symbol} {interval}: {raw.get('message', raw)}")
    df = pd.DataFrame(raw["values"])
    df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(None)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df = df.set_index("time")[["open", "high", "low", "close"]].sort_index()
    return df.iloc[:-1]


def fetch_all_frames(symbol: str) -> dict[str, pd.DataFrame]:
    td_sym, _, _, _ = TD_MAP[symbol]
    specs = [("M5", "5min", 500), ("M15", "15min", 350), ("H1", "1h", 250), ("H4", "4h", 200)]
    frames = {}
    for key, iv, size in specs:
        frames[key] = fetch_td_series(td_sym, iv, size)
        time.sleep(8.0)
    return frames


def estimate_pip_value_per_lot(symbol: str, price: float, ref_prices: dict[str, float]) -> float:
    """Returns pip value per 1.00 lot in account units (1:1 parity between 5000 USD demo and 5000 USC cent)."""
    _, _, pip, quote_ccy = TD_MAP[symbol]
    contract = 100000.0
    if quote_ccy == "USD":
        return contract * pip
    if quote_ccy in ("CHF", "CAD"):
        return (contract * pip) / price
    if quote_ccy == "JPY":
        usdjpy = ref_prices.get("USDJPY", 152.0)
        return (contract * pip) / usdjpy
    return 10.0


def format_trade_card(
    sym: str,
    side: str,
    quality: int,
    entry: float,
    sl_price: float,
    sl_pips: float,
    tp1: float,
    tp2: float,
    tp3: float,
    tp4: float,
    digits: int,
    balance_units: float,
    pip_val: float,
    bar_ts: str,
    is_sample: bool = False,
) -> tuple[str, float]:
    total_risk_units = balance_units * TOTAL_RISK_PCT
    per_leg_risk_units = total_risk_units / 4.0
    leg_lots = math.floor(((per_leg_risk_units / (sl_pips * pip_val)) + 1e-9) / 0.01) * 0.01
    leg_lots = round(max(leg_lots, 0.01), 2)
    combined_lots = round(leg_lots * 4.0, 2)
    actual_total_risk = combined_lots * sl_pips * pip_val

    unit = "USC" if ACCOUNT_MODE == "CENT" else "USD"
    exness_sym = sym[:-1] + ("c" if ACCOUNT_MODE == "CENT" else "m")
    bucket = LIVE_SYMBOL_CONFIGS[sym].bucket.value.upper()
    header = "<b>[SAMPLE TEST] LEOALGO 4-POSITION SIGNAL</b>" if is_sample else "<b>LEOALGO 4-POSITION SIGNAL (5% MAX RISK)</b>"

    card = (
        f"{header}\n"
        f"<b>Balance:</b> <code>{balance_units:,.2f} {unit}</code>\n"
        f"<b>Pair:</b> <code>{exness_sym}</code> ({bucket})\n"
        f"<b>Action:</b> <b>{side}</b> | Quality {quality}/6\n"
        f"<b>Entry ~:</b> <code>{entry:.{digits}f}</code>\n"
        f"<b>Shared SL:</b> <code>{sl_price:.{digits}f}</code> ({sl_pips:.1f} pips)\n"
        f"<b>Per-Order Size:</b> <code>{leg_lots:.2f}</code> lots × 4 = <code>{combined_lots:.2f}</code> total ({actual_total_risk:,.2f} {unit} risk)\n\n"
        f"<b>Order 1 (TP1 — 1.5R):</b> <code>{tp1:.{digits}f}</code> | <code>{leg_lots:.2f}</code> lots\n"
        f"<b>Order 2 (TP2 — 2.0R):</b> <code>{tp2:.{digits}f}</code> | <code>{leg_lots:.2f}</code> lots\n"
        f"<b>Order 3 (TP3 — 3.0R):</b> <code>{tp3:.{digits}f}</code> | <code>{leg_lots:.2f}</code> lots\n"
        f"<b>Order 4 (TP4 — 4.0R):</b> <code>{tp4:.{digits}f}</code> | <code>{leg_lots:.2f}</code> lots\n"
        f"<b>Bar UTC:</b> {bar_ts}"
    )
    return card, leg_lots


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {"balance": DEFAULT_BALANCE_UNITS, "last_tg_update_id": 0, "last_heartbeat_hour": "", "last_alerted": {}}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    state = load_state()
    balance_units, send_test_card = process_telegram_commands(state)
    unit = "USC" if ACCOUNT_MODE == "CENT" else "USD"

    if send_test_card:
        sample, _ = format_trade_card(
            sym="EURUSDm",
            side="BUY",
            quality=5,
            entry=1.08500,
            sl_price=1.08350,
            sl_pips=15.0,
            tp1=1.08725,
            tp2=1.08800,
            tp3=1.08950,
            tp4=1.09100,
            digits=5,
            balance_units=balance_units,
            pip_val=10.0,
            bar_ts="SAMPLE-TEST",
            is_sample=True,
        )
        send_tg(sample)

    now_london = pd.Timestamp.now(tz="Europe/London")
    force_scan = os.getenv("FORCE_SCAN", "0") == "1"
    if not force_scan and now_london.hour not in PEAK_WR_HOURS:
        save_state(state)
        print(f"London hour {now_london.hour} not in PEAK_WR_HOURS {sorted(PEAK_WR_HOURS)}; balance={balance_units:.2f}; skipping.")
        return

    if TWELVEDATA_API_KEY == "YOUR_TWELVEDATA_KEY":
        raise RuntimeError("Set TWELVEDATA_API_KEY before running.")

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

    signals_sent = 0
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
            min_stop_pips=float(cfg["min_stop_pips"]),
            max_stop_pips=float(cfg["max_stop_pips"]),
            min_fvg_pips=float(cfg["min_fvg_pips"]),
            max_fvg_pips=float(cfg["max_fvg_pips"]),
            sweep_min_pips=float(cfg["sweep_min_pips"]),
            sweep_max_pips=float(cfg["sweep_max_pips"]),
        )

        A = core.build_arrays(frames, meta, test_start=frames["M5"].index[80], spread_multiplier=1.0)
        arr = A["arr"]
        latest_idx = A["n"] - 1
        current_price = float(arr["c"][latest_idx])

        # Check the last 6 closed M5 candles (30 min) instead of only the newest one
        for i in range(max(80, A["n"] - 6), A["n"]):
            bar_ts = str(frames["M5"].index[i])

            if state.get("last_alerted", {}).get(sym) == bar_ts:
                continue
            last_sent_str = state.get("last_alerted_at", {}).get(sym)
            if last_sent_str:
                try:
                    last_sent_dt = pd.Timestamp(last_sent_str)
                    if (pd.Timestamp.utcnow() - last_sent_dt).total_seconds() < 4 * 3600:
                        continue
                except Exception:
                    pass
            if not arr["valid"][i]:
                continue
            hr = int(arr["hr_local"][i])
            if not force_scan and hr not in PEAK_WR_HOURS:
                continue
            if float(arr["adx"][i]) < p.adx_min:
                continue

            chosen = compute_h1_rsi_reversion(frames, frames["M5"].index[i].hour) if sym in RSI_REV_PAIRS else choose_symbol_setup(sym, A, p, i, pip)
            if not chosen:
                continue
            d, setup = chosen

            entry = float(arr["c"][i])
            atr_buf = p.atr_sl_buffer_mult * float(arr["atr15"][i])
            if d == 1:
                ref = float(setup["sweep_extreme"]) if np.isfinite(setup["sweep_extreme"]) else (float(arr["sw_low"][i]) if np.isfinite(arr["sw_low"][i]) else float(arr["l"][i]))
                sl_ref = ref - atr_buf
                h1_atr = compute_h1_atr(frames) if sym in RSI_REV_PAIRS else None; sl_dist = max(2.0 * h1_atr if h1_atr else (entry - sl_ref), p.min_stop_pips * pip)
                sl_price = round(entry - sl_dist, digits)
                rr_tuple = (1.0, 1.5, 2.0, 2.5) if sym in RSI_REV_PAIRS else (1.0, 2.0, 2.5, 3.0); tp1, tp2, tp3, tp4 = [round(entry + r * sl_dist, digits) for r in rr_tuple]
            else:
                ref = float(setup["sweep_extreme"]) if np.isfinite(setup["sweep_extreme"]) else (float(arr["sw_high"][i]) if np.isfinite(arr["sw_high"][i]) else float(arr["h"][i]))
                sl_ref = ref + atr_buf
                h1_atr = compute_h1_atr(frames) if sym in RSI_REV_PAIRS else None; sl_dist = max(2.0 * h1_atr if h1_atr else (sl_ref - entry), p.min_stop_pips * pip)
                sl_price = round(entry + sl_dist, digits)
                rr_tuple = (1.0, 1.5, 2.0, 2.5) if sym in RSI_REV_PAIRS else (1.0, 2.0, 2.5, 3.0); tp1, tp2, tp3, tp4 = [round(entry - r * sl_dist, digits) for r in rr_tuple]

            sl_pips = sl_dist / pip
            if sl_pips > p.max_stop_pips:
                continue

            # Skip if price has already moved more than 0.5R away from the signal candle
            if abs(current_price - entry) > (0.5 * sl_dist):
                continue

            pip_val = estimate_pip_value_per_lot(sym, entry, ref_prices)
            side = "BUY" if d == 1 else "SELL"
            card, leg_lots = format_trade_card(
                sym=sym,
                side=side,
                quality=int(setup["quality"]),
                entry=current_price,
                sl_price=sl_price,
                sl_pips=sl_pips,
                tp1=tp1,
                tp2=tp2,
                tp3=tp3,
                tp4=tp4,
                digits=digits,
                balance_units=balance_units,
                pip_val=pip_val,
                bar_ts=bar_ts,
                is_sample=False,
            )
            send_tg(card)
            write_signal_json(
                sym=sym,
                side=side,
                sl_price=sl_price,
                leg_lots=leg_lots,
                tp1=tp1,
                tp2=tp2,
                tp3=tp3,
                tp4=tp4,
                bar_ts=bar_ts,
            )
            state.setdefault("last_alerted", {})[sym] = bar_ts
            state.setdefault("last_alerted_at", {})[sym] = pd.Timestamp.utcnow().isoformat()
            signals_sent += 1
            print(f"Sent 4-leg position signal for {sym} {side} ({bar_ts}) and wrote signal.json")
            break  # Only take the newest valid setup per symbol per scan

    hour_key = now_london.strftime("%Y-%m-%d-%H")
    if force_scan or state.get("last_heartbeat_hour") != hour_key:
        state["last_heartbeat_hour"] = hour_key
        send_tg(
            f"<b>LeoAlgo Heartbeat ({now_london.strftime('%H:%M')} London)</b>\n"
            f"Scanned all 7 pairs cleanly | Balance: <code>{balance_units:,.2f} {unit}</code> | Setups triggered: <code>{signals_sent}</code>"
        )

    save_state(state)
    print(f"Scan finished cleanly. Signals sent: {signals_sent}")


if __name__ == "__main__":
    main()
