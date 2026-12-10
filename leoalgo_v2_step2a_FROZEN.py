#!/usr/bin/env python3
"""
PHASE 1 BACKTESTER v4.1
=======================
Event-driven redesign of Phase 1 v3 (with USD/USC pip-value fix, causal M15
swings, and dynamic pip-size handling).

Research goal
-------------
Replace the old additive score trigger with explicit setup sequences:

  REVERSAL:
      HTF context -> liquidity sweep -> displacement -> FVG -> retracement
      into the FVG -> next M5 open entry.

  CONTINUATION:
      HTF trend -> displacement -> FVG -> controlled pullback/retest
      -> next M5 open entry.

The execution engine remains deliberately conservative:
  * closed M5 signal -> next M5 open
  * spread paid on the correct side
  * entry/stop slippage
  * gap-through-stop handling
  * stop-first same-bar ordering
  * partial TP1/TP2 + structure runner
  * Friday flatten and swap model
  * broker volume rounding and margin gate
  * daily monetary loss gate + loss-count gate
  * stateful Monte Carlo
  * locked holdout support

This is a research/backtesting program. It does not place live orders.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

SYMBOL = "EURUSDm"
HISTORY_DAYS = 730
WARMUP_DAYS = 90
CACHE_DIR = Path("bt_cache")
OUTPUT_DIR = Path("bt_output_v4")
LONDON_TZ = "Europe/London"
ROLLOVER_HOUR_UTC = 21
FALLBACK_SPREAD_PIPS = 1.0
DEFAULT_SPREAD_MULTIPLIER = 1.25
TF_DELTA = {"M5": timedelta(minutes=5), "M15": timedelta(minutes=15), "H1": timedelta(hours=1), "H4": timedelta(hours=4)}


@dataclass(frozen=True)
class Params:
    starting_balance_usc: float = 5000.0
    base_risk_pct: float = 0.02
    throttled_risk_pct: float = 0.01
    dd_throttle_limit: float = 0.06
    max_daily_loss_pct: float = 0.04
    max_trades_per_day: int = 2
    max_losses_per_day: int = 2
    cooldown_bars_after_loss: int = 0

    # Setup gates
    adx_min: float = 18.0
    min_quality: int = 3
    reversal_enabled: bool = True
    continuation_enabled: bool = False
    reversal_lookback_bars: int = 12
    displacement_lookahead_bars: int = 5
    retrace_max_bars: int = 12
    min_displacement_body_atr: float = 0.55
    min_fvg_pips: float = 0.4
    max_fvg_pips: float = 8.0
    max_entry_distance_fvg_atr: float = 0.80
    sweep_min_pips: float = 0.5
    sweep_max_pips: float = 15.0
    continuation_pullback_min: float = 0.25
    continuation_pullback_max: float = 1.00

    # Market filters
    max_spread_pips: float = 1.2
    min_stop_pips: float = 5.0
    max_stop_pips: float = 35.0
    max_cost_r: float = 0.20
    atr_sl_buffer_mult: float = 0.15
    adr_remaining_min_pct: float = 0.15
    block_news: bool = True
    spread_multiplier: float = DEFAULT_SPREAD_MULTIPLIER
    historical_leverage: float = 500.0

    # Exit model: 30% at TP1, 30% at TP2, 40% runner.
    split1: float = 0.25
    split2: float = 0.0
    tp1_rr: float = 2.0
    tp2_rr: float = 2.0
    max_runner_rr: float = 999.0
    be_offset_pips: float = 0.5
    flatten_friday_hour_utc: int = 20
    time_stop_hours: float = 0.0
    session_start_local: float = 7.0
    session_end_local: float = 19.0
    allow_ny_overlap: bool = True

    entry_slip_pips: float = 0.3
    exit_slip_pips: float = 0.2
    stop_slip_pips: float = 0.3
    limit_fill_buffer_pips: float = 0.1
    commission_per_lot_per_side_usc: float = 0.0
    swap_long_pips: float = 0.5
    swap_short_pips: float = 0.5
    swap_rollover3days: int = 2


@dataclass
class Meta:
    symbol: str
    digits: int = 5
    point: float = 0.00001
    pip: float = 0.0001
    contract_size: float = 100000.0
    vol_min: float = 0.01
    vol_step: float = 0.01
    vol_max: float = 100.0
    volume_limit: float = 0.0
    tick_size: float = 0.00001
    tick_value_profit: float = 0.0
    tick_value_loss: float = 0.0
    margin_initial: float = 0.0
    leverage: float = 500.0
    trade_stops_level: int = 0
    trade_freeze_level: int = 0
    swap_long: float = 0.0
    swap_short: float = 0.0
    swap_rollover3days: int = 2
    currency_base: str = ""
    currency_profit: str = ""
    currency_margin: str = ""
    trade_calc_mode: int = -1
    broker: str = ""
    server: str = ""
    account_currency: str = ""


def rates_to_frame(rates):
    df = pd.DataFrame(rates)
    if df.empty or "time" not in df:
        raise RuntimeError("MT5 returned no usable rates")
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(None)
    df = df.set_index("time").sort_index()
    return df[~df.index.duplicated(keep="last")]


def _field(info, name, default):
    value = getattr(info, name, default)
    return default if value is None else value


def fetch_mt5(symbol, start_utc, end_utc):
    if mt5 is None:
        raise RuntimeError("MetaTrader5 is not installed. Run on the MT5 Windows machine or use --cache.")
    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Could not select {symbol}: {mt5.last_error()}")
        info = mt5.symbol_info(symbol)
        if info is None:
            raise RuntimeError(f"No symbol info for {symbol}")
        acct = mt5.account_info()
        acct_ccy = str(getattr(acct, "currency", "") or "")
        digits = int(info.digits)
        meta = Meta(
            symbol=symbol,
            digits=digits,
            point=float(info.point),
            pip=float(info.point) * 10.0 if digits in (3, 5) else float(info.point),
            contract_size=float(_field(info, "trade_contract_size", 100000.0)),
            vol_min=float(_field(info, "volume_min", 0.01)),
            vol_step=float(_field(info, "volume_step", 0.01)),
            vol_max=float(_field(info, "volume_max", 100.0)),
            volume_limit=float(_field(info, "volume_limit", 0.0)),
            tick_size=float(_field(info, "trade_tick_size", info.point)),
            tick_value_profit=float(_field(info, "trade_tick_value_profit", 0.0)),
            tick_value_loss=float(_field(info, "trade_tick_value_loss", 0.0)),
            margin_initial=float(_field(info, "margin_initial", 0.0)),
            leverage=float(_field(info, "trade_leverage", 0.0) or 0.0),
            trade_stops_level=int(_field(info, "trade_stops_level", 0)),
            trade_freeze_level=int(_field(info, "trade_freeze_level", 0)),
            swap_long=float(_field(info, "swap_long", 0.0)),
            swap_short=float(_field(info, "swap_short", 0.0)),
            swap_rollover3days=int(_field(info, "swap_rollover3days", 2)),
            currency_base=str(_field(info, "currency_base", "")),
            currency_profit=str(_field(info, "currency_profit", "")),
            currency_margin=str(_field(info, "currency_margin", "")),
            trade_calc_mode=int(_field(info, "trade_calc_mode", -1)),
            broker=str(_field(info, "path", "")),
            server=str(_field(info, "server", "")),
            account_currency=acct_ccy,
        )
        tfs = {"M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4}
        frames = {}
        pad = timedelta(days=5)
        for name, tf in tfs.items():
            rates = mt5.copy_rates_range(symbol, tf, start_utc - pad, end_utc + pad)
            if rates is None or len(rates) == 0:
                raise RuntimeError(f"No {name} data returned: {mt5.last_error()}")
            frames[name] = rates_to_frame(rates)
        return frames, meta
    finally:
        mt5.shutdown()


def save_cache(frames, meta):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_csv(CACHE_DIR / f"{meta.symbol}_{name}.csv", index_label="time")
    (CACHE_DIR / f"{meta.symbol}_meta.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")


def load_cache(symbol):
    frames = {}
    for name in TF_DELTA:
        path = CACHE_DIR / f"{symbol}_{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing cache file: {path}")
        df = pd.read_csv(path, index_col="time", parse_dates=True).sort_index()
        if df.index.tz is not None:
            df.index = df.index.tz_convert(None)
        frames[name] = df[~df.index.duplicated(keep="last")]
    raw_meta = json.loads((CACHE_DIR / f"{symbol}_meta.json").read_text(encoding="utf-8"))
    valid_keys = {f.name for f in Meta.__dataclass_fields__.values()}
    filtered_meta = {k: v for k, v in raw_meta.items() if k in valid_keys}
    meta = Meta(**filtered_meta)
    return frames, meta


def cache_exists(symbol):
    return all((CACHE_DIR / f"{symbol}_{x}.csv").exists() for x in TF_DELTA) and (CACHE_DIR / f"{symbol}_meta.json").exists()


def validate_frames(frames, meta, requested_days, warmup_days):
    req = {"open", "high", "low", "close"}
    for name, df in frames.items():
        missing = req - set(df.columns)
        if missing:
            raise RuntimeError(f"{name}: missing {sorted(missing)}")
        if len(df) < 100:
            raise RuntimeError(f"{name}: too few bars")
        if not df.index.is_monotonic_increasing or df.index.has_duplicates:
            raise RuntimeError(f"{name}: timestamps must be strictly increasing and unique")
        bad = ((df[list(req)] <= 0).any(axis=1) |
               (df.high < df.low) |
               (df.high < df[["open", "close"]].max(axis=1)) |
               (df.low > df[["open", "close"]].min(axis=1)))
        if bad.any():
            raise RuntimeError(f"{name}: invalid OHLC rows={int(bad.sum())}")
        gaps = df.index.to_series().diff().dropna()
        expected = TF_DELTA[name]
        midweek = (gaps > max(timedelta(hours=3), expected * 3)) & (gaps < timedelta(hours=40))
        print(f"  {name:>3}: {len(df):>7} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}; midweek gaps={int(midweek.sum())}")
        if int(midweek.sum()) > 5:
            raise RuntimeError(f"{name}: excessive midweek gaps")
    m5 = frames["M5"]
    if "spread" in m5:
        zero = float((m5.spread <= 0).mean())
        print(f"  M5 zero/missing spread share: {zero*100:.1f}%")
        if zero > 0.5:
            print("  WARNING: spread history is weak; cost conclusions are fragile.")
    if (m5.index[-1] - m5.index[0]).days < requested_days + warmup_days:
        raise RuntimeError("Insufficient calendar history for requested test + warmup")
    if meta.vol_min <= 0 or meta.vol_step <= 0 or meta.vol_max < meta.vol_min:
        raise RuntimeError("Invalid broker volume specification")


def wilder(s, n):
    return s.ewm(alpha=1.0/n, adjust=False).mean()


def true_range(df):
    pc = df.close.shift(1)
    return pd.concat([df.high-df.low, (df.high-pc).abs(), (df.low-pc).abs()], axis=1).max(axis=1)


def compute_adx(df, n=14):
    up, down = df.high.diff(), -df.low.diff()
    plus = np.where((up > down) & (up > 0), up, 0.0)
    minus = np.where((down > up) & (down > 0), down, 0.0)
    atr = wilder(true_range(df), n)
    pdi = 100*wilder(pd.Series(plus,index=df.index),n)/atr
    mdi = 100*wilder(pd.Series(minus,index=df.index),n)/atr
    dx = 100*(pdi-mdi).abs()/(pdi+mdi).replace(0,np.nan)
    return wilder(dx.fillna(0), n)


def align(df, tf, decision_index):
    x = df.copy()
    x.index = x.index + TF_DELTA[tf]
    return x.reindex(decision_index, method="ffill")


def session_hours(dec):
    local = dec.tz_localize("UTC").tz_convert(LONDON_TZ)
    return local.hour.to_numpy(float) + local.minute.to_numpy(float)/60.0


def news_mask(dec, custom_csv):
    mask = np.zeros(len(dec), dtype=bool)
    wd = dec.day_of_week.to_numpy()
    mask |= ((wd==4) & (dec.day.to_numpy()<=7) & (dec.hour.to_numpy()>=12) & (dec.hour.to_numpy()<15))
    if custom_csv and custom_csv.exists():
        cal = pd.read_csv(custom_csv)
        needed={"event_time_utc","currency","importance","blackout_before_min","blackout_after_min"}
        if not needed.issubset(cal.columns):
            raise RuntimeError(f"News calendar missing {sorted(needed-set(cal.columns))}")
        for _, row in cal.iterrows():
            if str(row.importance).lower() not in {"high","3","3.0"}:
                continue
            t=pd.Timestamp(row.event_time_utc)
            if t.tzinfo is not None: t=t.tz_convert(None)
            mask |= (dec >= t-timedelta(minutes=float(row.blackout_before_min))) & (dec <= t+timedelta(minutes=float(row.blackout_after_min)))
    return mask


def spread_array(m5, meta, path, multiplier):
    if path is None:
        raw=m5.spread.to_numpy(float) if "spread" in m5 else np.zeros(len(m5))
        px=np.where(raw>0, raw*meta.point, FALLBACK_SPREAD_PIPS*meta.pip)
    else:
        d=pd.read_csv(path)
        if not {"time","spread_pips"}.issubset(d.columns):
            raise RuntimeError("Spread CSV requires time,spread_pips")
        t=pd.to_datetime(d.time,utc=True).dt.tz_convert(None)
        s=pd.Series(d.spread_pips.astype(float).to_numpy(),index=t).sort_index()
        grouped=s.groupby(s.index.floor("5min")).median()
        v=grouped.reindex(m5.index).to_numpy(float)
        raw=m5.spread.to_numpy(float) if "spread" in m5 else np.zeros(len(m5))
        fallback=np.where(raw>0,raw*meta.point,FALLBACK_SPREAD_PIPS*meta.pip)
        px=np.where(np.isfinite(v)&(v>0),v*meta.pip,fallback)
    return px*float(multiplier)


def _previous_daily_levels(m5):
    d=m5.resample("1D", origin="start_day").agg(high=("high","max"),low=("low","min"),close=("close","last"))
    d["ph"]=d.high.shift(1); d["pl"]=d.low.shift(1)
    d["pw"]=d.high.shift(5); d["pwl"]=d.low.shift(5)
    wk=m5.resample("W-MON", label="left", closed="left").agg(high=("high","max"),low=("low","min"))
    wk["pwh"]=wk.high.shift(1); wk["pwl2"]=wk.low.shift(1)
    return d, wk


def build_arrays(frames, meta, test_start, news_csv=None, spread_csv=None, spread_multiplier=1.0):
    m5,m15,h1,h4=(frames[k].copy() for k in ("M5","M15","H1","H4"))
    dec=pd.DatetimeIndex(m5.index+TF_DELTA["M5"])

    # HTF context, all aligned by bar CLOSE time.
    for d in (h4,h1):
        d["ema20"]=d.close.ewm(span=20,adjust=False).mean()
        d["ema50"]=d.close.ewm(span=50,adjust=False).mean()
        d["atr"]=wilder(true_range(d),14)
    h1["adx"]=compute_adx(h1)
    a4=align(h4[["close","ema20","ema50","atr"]],"H4",dec)
    a1=align(h1[["close","ema20","ema50","atr","adx"]],"H1",dec)
    h4_bull=(a4.close>a4.ema20)&(a4.ema20>a4.ema50)
    h4_bear=(a4.close<a4.ema20)&(a4.ema20<a4.ema50)
    h1_bull=(a1.close>a1.ema20)&(a1.ema20>a1.ema50)
    h1_bear=(a1.close<a1.ema20)&(a1.ema20<a1.ema50)
    adx=a1.adx.to_numpy(float)

    # Strictly causal M15 structure and confirmed pivots (no future bar shift(-1)).
    m15["atr"]=wilder(true_range(m15),14)
    swl=(m15.low.shift(1)<m15.low.shift(2))&(m15.low.shift(1)<m15.low)
    swh=(m15.high.shift(1)>m15.high.shift(2))&(m15.high.shift(1)>m15.high)
    m15["swing_low"]=m15.low.shift(1).where(swl).ffill()
    m15["swing_high"]=m15.high.shift(1).where(swh).ffill()
    m15["liq_low"]=m15.low.rolling(16).min().shift(1)
    m15["liq_high"]=m15.high.rolling(16).max().shift(1)
    a15=align(m15[["open","high","low","close","atr","swing_low","swing_high","liq_low","liq_high"]],"M15",dec)
    get=lambda c:a15[c].to_numpy(float)
    m15o,m15h,m15l,m15c,atr15,sw_low,sw_high,liq_low,liq_high=[get(x) for x in ["open","high","low","close","atr","swing_low","swing_high","liq_low","liq_high"]]

    # M5 geometry.
    o,h,l,c=[m5[x].to_numpy(float) for x in ["open","high","low","close"]]
    body=(m5.close-m5.open).abs()
    rng=(m5.high-m5.low).replace(0,np.nan)
    avg_body=body.rolling(20).mean()
    atr5=wilder(true_range(m5),14).to_numpy(float)
    br=(body/rng).fillna(0).to_numpy(float)
    bd=body.to_numpy(float)
    ab=avg_body.to_numpy(float)
    bull_fvg=((m5.low>m5.high.shift(2))&(m5.close.shift(1)>m5.open.shift(1))&(body.shift(1)>1.15*avg_body)).to_numpy(bool)
    bear_fvg=((m5.high<m5.low.shift(2))&(m5.close.shift(1)<m5.open.shift(1))&(body.shift(1)>1.15*avg_body)).to_numpy(bool)
    bull_fvg_low=m5.high.shift(2).to_numpy(float)
    bull_fvg_high=m5.low.to_numpy(float)
    bear_fvg_low=m5.high.to_numpy(float)
    bear_fvg_high=m5.low.shift(2).to_numpy(float)

    sp=spread_array(m5,meta,spread_csv,spread_multiplier)
    hr_local=session_hours(dec); wd=dec.day_of_week.to_numpy(); hr=dec.hour.to_numpy(); mn=dec.minute.to_numpy()
    roll_day=np.where(wd==2,3,1)
    roll=np.where((hr==ROLLOVER_HOUR_UTC)&(mn==0),roll_day,0)
    news=news_mask(dec,news_csv)
    day=m5.index.normalize(); day_id=((day-pd.Timestamp("1970-01-01")).days).to_numpy(int)
    dayhi=m5.high.groupby(day).cummax().to_numpy(float); daylo=m5.low.groupby(day).cummin().to_numpy(float)
    daily=m5.resample("1D").agg(high=("high","max"),low=("low","min")); daily["adr14"]=(daily.high-daily.low).rolling(14).mean().shift(1)
    adr=daily.adr14.reindex(day).to_numpy(float)
    pdaily,_=_previous_daily_levels(m5)
    ph=pdaily.ph.reindex(m5.index,method="ffill").to_numpy(float)
    pl=pdaily.pl.reindex(m5.index,method="ffill").to_numpy(float)
    wk=m5.resample("W-MON",label="left",closed="left").agg(high=("high","max"),low=("low","min"))
    pwh=wk.high.shift(1).reindex(m5.index,method="ffill").to_numpy(float)
    pwl=wk.low.shift(1).reindex(m5.index,method="ffill").to_numpy(float)

    valid=np.isfinite(a4.close.to_numpy(float))&np.isfinite(a1.close.to_numpy(float))&np.isfinite(atr15)&np.isfinite(adx)&np.isfinite(ab)
    htf_bull=(h4_bull.to_numpy()&h1_bull.to_numpy())
    htf_bear=(h4_bear.to_numpy()&h1_bear.to_numpy())
    trend_b=(h1_bull.to_numpy()|htf_bull); trend_s=(h1_bear.to_numpy()|htf_bear)

    arr={"o":o,"h":h,"l":l,"c":c,"sp_px":sp,"adx":adx,"atr15":atr15,"atr5":atr5,"br":br,"bd":bd,"ab":ab,
         "m15c":m15c,"m15o":m15o,"sw_low":sw_low,"sw_high":sw_high,"liq_low":liq_low,"liq_high":liq_high,
         "bull_fvg":bull_fvg,"bear_fvg":bear_fvg,"bull_fvg_low":bull_fvg_low,"bull_fvg_high":bull_fvg_high,"bear_fvg_low":bear_fvg_low,"bear_fvg_high":bear_fvg_high,
         "h1_bull":h1_bull.to_numpy(),"h1_bear":h1_bear.to_numpy(),"h4_bull":h4_bull.to_numpy(),"h4_bear":h4_bear.to_numpy(),
         "trend_b":trend_b,"trend_s":trend_s,"ph":ph,"pl":pl,"pwh":pwh,"pwl":pwl,"dayhi":dayhi,"daylo":daylo,"adr":adr,
         "day_id":day_id,"wd":wd,"hr":hr,"hr_local":hr_local,"roll":roll,"news":news,"valid":valid}
    i_start=int(dec.searchsorted(pd.Timestamp(test_start)))
    return {"n":len(m5),"dec":dec,"i_start":i_start,"L":{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in arr.items()},"arr":arr}


def audit_lookahead(frames,meta,test_start,news_csv=None,spread_csv=None,spread_multiplier=1.0,n_checks=10,seed=7):
    A=build_arrays(frames,meta,test_start,news_csv,spread_csv,spread_multiplier)
    rng=np.random.default_rng(seed); lo,hi=A["i_start"],A["n"]-2
    if hi<=lo:return True
    picks=rng.choice(np.arange(lo,hi),size=min(n_checks,hi-lo),replace=False)
    fields=["adx","atr15","atr5","bull_fvg","bear_fvg","sw_low","sw_high","ph","pl","pwh","pwl","valid"]
    for i in picks:
        t=A["dec"][i]
        cut={name:df[(df.index+TF_DELTA[name])<=t] for name,df in frames.items()}
        B=build_arrays(cut,meta,test_start,news_csv,spread_csv,spread_multiplier)
        j=B["n"]-1
        if B["dec"][j]!=t: raise RuntimeError(f"Lookahead alignment failed at {t}")
        for k in fields:
            x,y=A["arr"][k][i],B["arr"][k][j]
            if isinstance(x,(bool,np.bool_)):
                if bool(x)!=bool(y): raise RuntimeError(f"LOOKAHEAD DETECTED {k} at {t}")
            elif not np.isclose(x,y,equal_nan=True):
                raise RuntimeError(f"LOOKAHEAD DETECTED {k} at {t}: {x} vs {y}")
    print(f"  Lookahead audit: PASS ({len(picks)} random decision points)")
    return True


def volume_decimals(step):
    s=f"{step:.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def floor_volume(raw,meta):
    if raw<=0:return 0.0
    q=math.floor(raw/meta.vol_step+1e-12)*meta.vol_step
    return round(min(q,meta.vol_max),volume_decimals(meta.vol_step))


def _is_cent_account(meta):
    ccy = str(getattr(meta, "account_currency", "") or "").upper()
    if ccy == "USC":
        return True
    if ccy == "USD":
        return False
    # Infer from symbol suffix or contract size when account_currency is absent in old cache
    if str(meta.symbol).endswith("c") or meta.contract_size <= 10000.0:
        return True
    return False


def pip_value_usc(meta,price):
    """Return pip value per 1.00 lot in account units (USD on Standard, USC on Cent)."""
    scale = 100.0 if (_is_cent_account(meta) and meta.contract_size >= 50000.0) else 1.0
    if meta.tick_size>0 and meta.tick_value_profit>0:
        return meta.tick_value_profit*(meta.pip/meta.tick_size)*scale
    if meta.contract_size>0:
        return meta.contract_size*meta.pip*scale
    raise RuntimeError("Cannot derive pip value")


def margin_model_usc(lots,price,meta,leverage):
    if lots<=0:return 0.0
    if meta.margin_initial>0:return lots*meta.margin_initial
    lev=leverage if leverage>0 else meta.leverage
    if lev<=0:return float("inf")
    scale = 100.0 if (_is_cent_account(meta) and meta.contract_size >= 50000.0) else 1.0
    return lots*meta.contract_size*price*scale/lev


def _session_name(hr_local):
    if 8.0<=hr_local<13.0:return "London"
    if 13.0<=hr_local<17.0:return "NY_Overlap"
    return "Other"


def _fvg_width(arr,i,d):
    if d==1:
        return arr["bull_fvg_high"][i]-arr["bull_fvg_low"][i]
    return arr["bear_fvg_high"][i]-arr["bear_fvg_low"][i]


def find_reversal_setup(A,p,i,d,pip):
    """Return a setup dict only when the complete event sequence is visible by close i."""
    a=A["arr"]
    start=max(2,i-p.reversal_lookback_bars); end=i
    sweep_idx=None; sweep_extreme=None; sweep_level=None; sweep_q=0
    for k in range(end-1,start-1,-1):
        if d==1:
            sw=a["sw_low"][k]
            swept=bool(np.isfinite(sw) and a["l"][k] < sw and a["c"][k] > sw)
            level=sw if swept else np.nan; extreme=a["l"][k]
        else:
            sw=a["sw_high"][k]
            swept=bool(np.isfinite(sw) and a["h"][k] > sw and a["c"][k] < sw)
            level=sw if swept else np.nan; extreme=a["h"][k]
        if swept:
            sweep_size=abs(extreme-level)
            if sweep_size < p.sweep_min_pips*pip or sweep_size > p.sweep_max_pips*pip: continue
            sweep_idx=k;sweep_extreme=extreme;sweep_level=level;sweep_q=2
            break
    if sweep_idx is None:return None

    disp_idx=None; fvg_idx=None
    for k in range(sweep_idx+1,min(i+1,sweep_idx+p.displacement_lookahead_bars+1)):
        body_atr=a["bd"][k]/a["atr5"][k] if a["atr5"][k]>0 else 0
        bull=(d==1 and a["c"][k]>a["o"][k])
        bear=(d==-1 and a["c"][k]<a["o"][k])
        disp=(bull or bear) and body_atr>=p.min_displacement_body_atr and a["br"][k]>=0.55
        fvg=(a["bull_fvg"][k] if d==1 else a["bear_fvg"][k])
        if disp and fvg:
            disp_idx=k;fvg_idx=k;break
    if disp_idx is None:return None

    width=_fvg_width(a,fvg_idx,d)
    if not np.isfinite(width) or width < p.min_fvg_pips*pip or width > p.max_fvg_pips*pip:return None
    lo=a["bull_fvg_low"][fvg_idx] if d==1 else a["bear_fvg_low"][fvg_idx]
    hi=a["bull_fvg_high"][fvg_idx] if d==1 else a["bear_fvg_high"][fvg_idx]
    if not (np.isfinite(lo) and np.isfinite(hi) and hi>lo):return None

    retrace_idx=None
    for k in range(disp_idx+1,min(i+1,disp_idx+p.retrace_max_bars+1)):
        touched=(a["l"][k]<=hi and a["h"][k]>=lo)
        if not touched:continue
        confirm=(a["c"][k]>hi if d==1 else a["c"][k]<lo)
        if confirm:
            retrace_idx=k
            break
    if retrace_idx is None or retrace_idx!=i:return None

    htf=bool(a["h1_bull"][i] or a["h4_bull"][i]) if d==1 else bool(a["h1_bear"][i] or a["h4_bear"][i])
    disp_quality=2 if (a["bd"][disp_idx]/a["atr5"][disp_idx])>=0.9 else 1
    fvg_quality=2 if (width/pip)>=0.8 else 1
    quality=sweep_q+disp_quality+fvg_quality+(1 if htf else 0)
    return {"setup_type":"LIQUIDITY_REVERSAL","sweep_idx":sweep_idx,"disp_idx":disp_idx,"fvg_idx":fvg_idx,"entry_signal_idx":i,
            "sweep_extreme":sweep_extreme,"sweep_level":sweep_level,"fvg_low":lo,"fvg_high":hi,"quality":quality,
            "htf_alignment":htf,"regime":"RANGE" if a["adx"][i]<p.adx_min else "EXPANSION"}


def find_continuation_setup(A,p,i,d,pip):
    a=A["arr"]
    if d==1 and not (a["h1_bull"][i] and a["h4_bull"][i]):return None
    if d==-1 and not (a["h1_bear"][i] and a["h4_bear"][i]):return None
    if a["adx"][i] < p.adx_min:return None
    start=max(2,i-p.reversal_lookback_bars)
    disp_idx=None
    for k in range(i-1,start-1,-1):
        body_atr=a["bd"][k]/a["atr5"][k] if a["atr5"][k]>0 else 0
        direction=(a["c"][k]>a["o"][k]) if d==1 else (a["c"][k]<a["o"][k])
        fvg=a["bull_fvg"][k] if d==1 else a["bear_fvg"][k]
        if direction and fvg and body_atr>=p.min_displacement_body_atr:
            disp_idx=k;break
    if disp_idx is None:return None
    width=_fvg_width(a,disp_idx,d)
    if not np.isfinite(width) or width<p.min_fvg_pips*pip or width>p.max_fvg_pips*pip:return None
    lo=a["bull_fvg_low"][disp_idx] if d==1 else a["bear_fvg_low"][disp_idx]
    hi=a["bull_fvg_high"][disp_idx] if d==1 else a["bear_fvg_high"][disp_idx]
    if not(np.isfinite(lo) and np.isfinite(hi) and hi>lo):return None
    if d==1:
        touched=a["l"][i]<=hi and a["l"][i]>=lo-p.max_entry_distance_fvg_atr*a["atr5"][i]
        confirm=a["c"][i]>a["o"][i]
    else:
        touched=a["h"][i]>=lo and a["h"][i]<=hi+p.max_entry_distance_fvg_atr*a["atr5"][i]
        confirm=a["c"][i]<a["o"][i]
    if not(touched and confirm):return None
    pullback=(a["c"][i]-lo)/(hi-lo) if d==1 else (hi-a["c"][i])/(hi-lo)
    if not(p.continuation_pullback_min<=pullback<=p.continuation_pullback_max):return None
    quality=3+(1 if bool(a["h4_bull"][i] if d==1 else a["h4_bear"][i]) else 0)+(1 if a["adx"][i]>=25 else 0)
    return {"setup_type":"TREND_CONTINUATION","sweep_idx":None,"disp_idx":disp_idx,"fvg_idx":disp_idx,"entry_signal_idx":i,
            "sweep_extreme":np.nan,"sweep_level":np.nan,"fvg_low":lo,"fvg_high":hi,"quality":quality,
            "htf_alignment":True,"regime":"TREND"}


def choose_setup(A,p,i,pip):
    candidates=[]
    if p.reversal_enabled:
        for d in (1,-1):
            x=find_reversal_setup(A,p,i,d,pip)
            if x and x["quality"]>=p.min_quality:candidates.append((x["quality"],d,x))
    if p.continuation_enabled:
        for d in (1,-1):
            x=find_continuation_setup(A,p,i,d,pip)
            if x and x["quality"]>=p.min_quality:candidates.append((x["quality"],d,x))
    if not candidates:return None
    candidates.sort(key=lambda z:(z[0],int(z[2]["htf_alignment"])),reverse=True)
    q,d,x=candidates[0]
    return d,x


def run_backtest(A,meta,p,start_ts=None,end_ts=None,start_balance=None):
    L=A["L"];n=A["n"];pip=meta.pip;dec=A["dec"]
    i0=max(A["i_start"],int(dec.searchsorted(pd.Timestamp(start_ts)))) if start_ts is not None else A["i_start"]
    i1=n if end_ts is None else min(n,int(dec.searchsorted(pd.Timestamp(end_ts))))
    if i0>=i1:return {"trades":pd.DataFrame(),"balance":p.starting_balance_usc,"peak":p.starting_balance_usc,"skipped":{}}
    keys=["o","h","l","c","sp_px","adx","atr15","atr5","m15c","m15o","sw_low","sw_high","dayhi","daylo","adr","day_id","wd","hr","hr_local","roll","news","valid"]
    o,h,l,c,sp,adx,atr15,atr5,m15c,m15o,sw_low,sw_high,dayhi,daylo,adr,day_id,wd,hr,hr_local,roll,news,valid=[L[k] for k in keys]
    balance=p.starting_balance_usc if start_balance is None else float(start_balance);peak=balance
    trades=[];skipped=defaultdict(int);dstat=defaultdict(lambda:{"opened":0,"losses":0,"wins":0,"realized_pnl":0.0,"day_start":None})
    active=None;cool_until=-1;pip_val=pip_value_usc(meta,c[i0])
    if p.split1+p.split2>=1:raise ValueError("split1 + split2 must leave a runner")

    def commission(lots):return lots*p.commission_per_lot_per_side_usc*2
    def finish(t,i,exit_u,reason):
        nonlocal balance,peak,active,cool_until
        exit_r=(exit_u-t["e"])/t["sl_dist"]
        gross_r=t["banked"]+t["rem"]*exit_r
        pnl=t["risk"]*gross_r-commission(t["lots"])
        balance+=pnl;peak=max(peak,balance)
        t["trough"]=min(t["trough"],balance)
        st=dstat[t["day_id"]];st["realized_pnl"]+=pnl
        if pnl<0:
            st["losses"]+=1
            if p.cooldown_bars_after_loss:cool_until=i+1+p.cooldown_bars_after_loss
        elif pnl>0:st["wins"]+=1
        trades.append({
            "id":len(trades)+1,"signal_time":dec[t["signal_i"]],"entry_time":dec[t["entry_i"]],"exit_time":dec[i],
            "direction":"BUY" if t["d"]==1 else "SELL","setup_type":t["setup_type"],"regime":t["regime"],"setup_quality":t["quality"],
            "session":t["session"],"hour_london":int(t["hour_london"]),"entry":round(t["entry_price"],meta.digits),"sl":round(t["sl_price"],meta.digits),
            "tp1":round(t["tp1_price"],meta.digits),"tp2":round(t["tp2_price"],meta.digits),"sl_pips":round(t["sl_dist"]/pip,2),
            "spread_pips":round(t["spread"]/pip,3),"entry_slip_pips":p.entry_slip_pips,"stop_slip_pips":p.stop_slip_pips,
            "cost_r":round(t["cost_r"],4),"lots":t["lots"],"risk_pct":round(t["risk_pct"]*100,3),"risk_usc":round(t["risk"],2),
            "tp1_hit":bool(t["tp1"]),"tp2_hit":bool(t["tp2"]),"exit_reason":reason,"realized_r":round(pnl/t["risk"],4) if t["risk"] else 0.0,
            "pnl_usc":round(pnl,2),"balance_after":round(balance,2),"trough_equity":round(t["trough"],2),"mae_r":round(t["mae"],3),"mfe_r":round(t["mfe"],3),
            "hold_hours":round((dec[i]-dec[t["entry_i"]]).total_seconds()/3600,2),"fvg_width_pips":round(t["fvg_width"]/pip,3),
            "sweep_size_pips":round(t["sweep_size"]/pip,3) if np.isfinite(t["sweep_size"]) else None,
        });active=None

    for i in range(i0,i1):
        if active is not None:
            t=active;d=t["d"];e=t["e"];sd=t["sl_dist"];s=sp[i]
            if d==1:u_op,u_hi,u_lo,u_cl=o[i],h[i],l[i],c[i]
            else:u_op,u_hi,u_lo,u_cl=-(o[i]+s),-(l[i]+s),-(h[i]+s),-(c[i]+s)
            t["mae"]=max(t["mae"],(e-u_lo)/sd);t["mfe"]=max(t["mfe"],(u_hi-e)/sd)
            stop=t["stop_u"]
            if u_lo<=stop:
                fill=u_op if u_op<=stop else stop-p.stop_slip_pips*pip
                finish(t,i,fill,"BE_STOP" if t["be"] else "FULL_SL");continue
            worst=(u_lo-e)/sd;t["trough"]=min(t["trough"],t["bal0"]+t["risk"]*(t["banked"]+t["rem"]*worst))
            buf=p.limit_fill_buffer_pips*pip
            if not t["tp1"] and u_hi>=t["tp1_u"]+buf:
                t["tp1"]=True;t["banked"]+=p.split1*p.tp1_rr;t["rem"]-=p.split1;t["stop_u"]=e+p.be_offset_pips*pip;t["be"]=True
                if u_lo<=t["stop_u"]:
                    finish(t,i,t["stop_u"]-p.stop_slip_pips*pip,"BE_STOP");continue
            if t["tp1"] and not t["tp2"] and u_hi>=t["tp2_u"]+buf:
                t["tp2"]=True;t["banked"]+=p.split2*p.tp2_rr;t["rem"]-=p.split2
                if u_lo<=t["stop_u"]:
                    finish(t,i,t["stop_u"]-p.stop_slip_pips*pip,"BE_STOP");continue
            if t["tp2"]:
                if d==1:
                    ref=sw_low[i] if np.isfinite(sw_low[i]) else l[i]
                    choch=np.isfinite(ref) and m15c[i]<ref and m15c[i]<m15o[i]
                else:
                    ref=sw_high[i] if np.isfinite(sw_high[i]) else h[i]
                    choch=np.isfinite(ref) and m15c[i]>ref and m15c[i]>m15o[i]
                if choch:
                    finish(t,i,u_cl-p.exit_slip_pips*pip,"M15_CHOCH_EXIT");continue
                if u_hi>=t["max_u"]+buf:
                    finish(t,i,t["max_u"],"MAX_RUNNER");continue
            if p.time_stop_hours>0 and (i-t["entry_i"])*5/60>=p.time_stop_hours:
                finish(t,i,u_cl-p.exit_slip_pips*pip,"TIME_STOP");continue
            if wd[i]==4 and hr[i]>=p.flatten_friday_hour_utc:
                finish(t,i,u_cl-p.exit_slip_pips*pip,"WEEKEND_FLAT");continue
            if roll[i]>0:
                swap=p.swap_long_pips if d==1 else p.swap_short_pips
                t["banked"]-=t["rem"]*swap*roll[i]*pip/sd
            continue

        # Signal on closed bar, then next-bar-open execution.
        if i>=i1-1:continue
        if not valid[i]:skipped["invalid_context"]+=1;continue
        if hr_local[i]<p.session_start_local or hr_local[i]>=p.session_end_local:skipped["session"]+=1;continue
        if not p.allow_ny_overlap and hr_local[i]>=13.0:skipped["ny_overlap_disabled"]+=1;continue
        if wd[i]==4 and hr[i]>=p.flatten_friday_hour_utc:continue
        if p.block_news and news[i]:skipped["news"]+=1;continue
        if i<cool_until:skipped["cooldown"]+=1;continue
        st=dstat[day_id[i]]
        if st["day_start"] is None:st["day_start"]=balance
        if -min(0.0,st["realized_pnl"])>=st["day_start"]*p.max_daily_loss_pct:skipped["daily_loss_pct"]+=1;continue
        if st["opened"]>=p.max_trades_per_day:skipped["max_trades_day"]+=1;continue
        if st["losses"]>=p.max_losses_per_day:skipped["max_losses_day"]+=1;continue
        if a:=adr[i]:
            if np.isfinite(a) and a>0 and max(0.0,1-(dayhi[i]-daylo[i])/a)<p.adr_remaining_min_pct:skipped["adr_used"]+=1;continue
        if adx[i]<p.adx_min:skipped["adx"]+=1;continue
        if sp[i]/pip>p.max_spread_pips:skipped["spread"]+=1;continue
        chosen=choose_setup(A,p,i,pip)
        if not chosen:continue
        d,setup=chosen;j=i+1
        if d==1:entry=o[j]+sp[j]+p.entry_slip_pips*pip
        else:entry=o[j]-p.entry_slip_pips*pip
        atr_buf=p.atr_sl_buffer_mult*atr15[i]
        if not np.isfinite(atr_buf):skipped["bad_atr"]+=1;continue
        if d==1:
            ref=setup["sweep_extreme"] if setup["setup_type"]=="LIQUIDITY_REVERSAL" else (sw_low[i] if np.isfinite(sw_low[i]) else l[i])
            sl_ref=ref-atr_buf
            sl_dist=max(entry-sl_ref,p.min_stop_pips*pip)
        else:
            ref=setup["sweep_extreme"] if setup["setup_type"]=="LIQUIDITY_REVERSAL" else (sw_high[i] if np.isfinite(sw_high[i]) else h[i])
            sl_ref=ref+atr_buf+sp[j]
            sl_dist=max(sl_ref-entry,p.min_stop_pips*pip)
        sl_pips=sl_dist/pip
        if sl_pips>p.max_stop_pips:skipped["stop_too_wide"]+=1;continue
        cost_r=(sp[j]+p.entry_slip_pips*pip)/sl_dist
        if sp[j]/pip>p.max_spread_pips:skipped["spread_next_open"]+=1;continue
        if cost_r>p.max_cost_r:skipped["cost_too_high"]+=1;continue
        dd=(peak-balance)/peak if peak>0 else 0;risk_pct=p.throttled_risk_pct if dd>=p.dd_throttle_limit else p.base_risk_pct
        raw=(balance*risk_pct)/(sl_pips*pip_val);lots=floor_volume(raw,meta)
        if lots<meta.vol_min:skipped["below_min_lot"]+=1;continue
        risk_real=lots*sl_pips*pip_val;margin=margin_model_usc(lots,entry,meta,p.historical_leverage)
        if margin>balance*0.50:skipped["margin"]+=1;continue
        if meta.trade_stops_level>0 and sl_dist<meta.trade_stops_level*meta.point:skipped["stops_level"]+=1;continue
        names=[]
        if setup["htf_alignment"]:names.append("HTF")
        if setup["setup_type"]=="LIQUIDITY_REVERSAL":names.extend(["SWEEP","DISPLACEMENT","FVG","RETRACE"])
        else:names.extend(["TREND","DISPLACEMENT","FVG","RETEST"])
        st["opened"]+=1
        sweep_size=abs(setup["sweep_extreme"]-setup["sweep_level"]) if np.isfinite(setup["sweep_extreme"]) and np.isfinite(setup["sweep_level"]) else np.nan
        fvg_width=abs(setup["fvg_high"]-setup["fvg_low"])
        active={"d":d,"e":d*entry,"sl_dist":sl_dist,"stop_u":d*entry-sl_dist,"tp1_u":d*entry+p.tp1_rr*sl_dist,"tp2_u":d*entry+p.tp2_rr*sl_dist,"max_u":d*entry+p.max_runner_rr*sl_dist,"tp1":False,"tp2":False,"be":False,"banked":0.0,"rem":1.0,"mae":0.0,"mfe":0.0,"signal_i":i,"entry_i":j,"bal0":balance,"trough":balance,"risk":risk_real,"risk_pct":risk_pct,"lots":lots,"spread":sp[j],"cost_r":cost_r,"setup_type":setup["setup_type"],"regime":setup["regime"],"quality":setup["quality"],"session":_session_name(hr_local[i]),"hour_london":hr_local[i],"day_id":day_id[i],"entry_price":entry,"sl_price":entry-sl_dist if d==1 else entry+sl_dist,"tp1_price":entry+p.tp1_rr*sl_dist if d==1 else entry-p.tp1_rr*sl_dist,"tp2_price":entry+p.tp2_rr*sl_dist if d==1 else entry-p.tp2_rr*sl_dist,"factors":",".join(names),"sweep_size":sweep_size,"fvg_width":fvg_width}

    if active is not None:
        i=i1-1;u_cl=c[i] if active["d"]==1 else -(c[i]+sp[i]);finish(active,i,u_cl-p.exit_slip_pips*pip,"END_OF_DATA")
    return {"trades":pd.DataFrame(trades),"balance":balance,"peak":peak,"skipped":dict(skipped)}


def trade_stats(df):
    if df.empty:return None
    r=df.realized_r.to_numpy(float);n=len(r);wins=int((r>0.05).sum());losses=int((r<-0.05).sum());sd=float(r.std(ddof=1)) if n>1 else np.nan;se=sd/math.sqrt(n) if n>1 else np.nan
    pos=r[r>0].sum();neg=-r[r<0].sum();streak=best=0
    for x in r:streak=streak+1 if x<-0.05 else 0;best=max(best,streak)
    return {"n":n,"wins":wins,"losses":losses,"scratch":n-wins-losses,"net_r":float(r.sum()),"exp":float(r.mean()),"sd":sd,"ci_lo":float(r.mean()-1.96*se) if n>1 else np.nan,"ci_hi":float(r.mean()+1.96*se) if n>1 else np.nan,"pf":float(pos/neg) if neg>0 else np.inf,"max_consec_loss":best,"tp1_rate":float(df.tp1_hit.mean()),"tp2_rate":float(df.tp2_hit.mean()),"avg_mae":float(df.mae_r.mean()),"avg_mfe":float(df.mfe_r.mean()),"avg_cost_r":float(df.cost_r.mean()),"avg_hold":float(df.hold_hours.mean())}


def bootstrap_ci(r,n_boot=5000,seed=42):
    r=np.asarray(r,float)
    if len(r)<2:return np.nan,np.nan
    rng=np.random.default_rng(seed);m=rng.choice(r,size=(n_boot,len(r)),replace=True).mean(axis=1)
    return float(np.percentile(m,2.5)),float(np.percentile(m,97.5))


def block_bootstrap_ci(r,block=5,n_boot=3000,seed=43):
    r=np.asarray(r,float)
    if len(r)<max(2,block):return np.nan,np.nan
    blocks=[r[i:i+block] for i in range(0,len(r),block)];rng=np.random.default_rng(seed);means=[]
    for _ in range(n_boot):
        sample=np.concatenate([blocks[j] for j in rng.integers(0,len(blocks),size=len(blocks))])[:len(r)];means.append(sample.mean())
    return float(np.percentile(means,2.5)),float(np.percentile(means,97.5))


def stateful_monte_carlo(r,p,n_sims=5000,seed=42):
    r=np.asarray(r,float)
    if len(r)<10:return None
    rng=np.random.default_rng(seed);finals=[];dds=[]
    for _ in range(n_sims):
        bal=p.starting_balance_usc;peak=bal;worst=0
        for x in rng.choice(r,size=len(r),replace=True):
            dd=(peak-bal)/peak if peak>0 else 0;risk=p.throttled_risk_pct if dd>=p.dd_throttle_limit else p.base_risk_pct
            bal=max(1e-9,bal*(1+risk*x));peak=max(peak,bal);worst=max(worst,(peak-bal)/peak if peak>0 else 0)
        finals.append(bal);dds.append(worst)
    finals=np.asarray(finals);dds=np.asarray(dds)
    return {"p_loss":float((finals<p.starting_balance_usc).mean()),"p_dd50":float((dds>=.5).mean()),"final_p5":float(np.percentile(finals,5)),"final_p50":float(np.percentile(finals,50)),"final_p95":float(np.percentile(finals,95)),"dd_p50":float(np.percentile(dds,50)*100),"dd_p95":float(np.percentile(dds,95)*100)}


def drawdown_pct(df,start):
    if df.empty:return 0,0
    peak=start;closed=floating=0
    for bal,trough in zip(df.balance_after,df.trough_equity):
        floating=max(floating,(peak-min(trough,bal))/peak);closed=max(closed,(peak-bal)/peak);peak=max(peak,bal)
    return closed*100,floating*100


def breakdown(df,col,title,min_n=1):
    if df.empty or col not in df:return
    g=df.groupby(col).realized_r.agg(["count","sum","mean"]);g=g[g["count"]>=min_n]
    if g.empty:return
    print(f"\n{title}")
    for key,row in g.iterrows():print(f"  {str(key):<22} n={int(row['count']):>4} net={row['sum']:+7.2f}R avg={row['mean']:+.3f}R")


def grid_search(A,meta,base,grid,start,end):
    rows=[]
    for combo in itertools.product(*grid.values()):
        p=replace(base,**dict(zip(grid,combo)));d=run_backtest(A,meta,p,start,end)["trades"];s=trade_stats(d)
        rows.append({**dict(zip(grid,combo)),"n":len(d),"exp":s["exp"] if s else np.nan,"net_r":s["net_r"] if s else 0,"pf":s["pf"] if s else np.nan})
    return pd.DataFrame(rows)


def robust_rank(res):
    x=res.copy();x["valid"]=x.n>=15
    if not x.valid.any():return x
    med=x.loc[x.valid,"exp"].median();x["distance_from_median"]=(x.exp-med).abs();x["robust_score"]=(x.exp.fillna(-999)*np.sqrt(x.n.clip(lower=0))-0.10*x.distance_from_median.fillna(999)).where(x.valid,-np.inf)
    return x.sort_values("robust_score",ascending=False)


DEFAULT_GRID={"min_quality":[3,4,5],"tp1_rr":[1.25,1.5,1.75],"allow_ny_overlap":[False,True]}


def robustness_grid(A,meta,base,start,end):
    ranked=robust_rank(grid_search(A,meta,base,DEFAULT_GRID,start,end));print("\nPARAMETER ROBUSTNESS GRID (research only)");print(ranked.round(3).to_string(index=False));return ranked


def walk_forward(A,meta,base,train_days=120,test_days=30,step_days=30,min_trades=15):
    dec=A["dec"];t0,tend=dec[A["i_start"]],dec[-1];parts=[];fold=0;start=t0
    while start+timedelta(days=train_days+test_days)<=tend:
        tr_end=start+timedelta(days=train_days);te_end=tr_end+timedelta(days=test_days);train=robust_rank(grid_search(A,meta,base,DEFAULT_GRID,start,tr_end));valid=train[train.n>=min_trades];fold+=1
        if valid.empty:print(f"  Fold {fold}: no valid setting; flat")
        else:
            b=valid.iloc[0];p=replace(base,min_quality=int(b.min_quality),tp1_rr=float(b.tp1_rr),allow_ny_overlap=bool(b.allow_ny_overlap));test=run_backtest(A,meta,p,tr_end,te_end)["trades"];parts.append(test) if not test.empty else None;s=trade_stats(test);print(f"  Fold {fold}: quality={p.min_quality}, tp1={p.tp1_rr}, NY={p.allow_ny_overlap}; OOS n={len(test)} exp={(s['exp'] if s else np.nan):+.3f}R")
        start+=timedelta(days=step_days)
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()


def print_stats(df,label):
    s=trade_stats(df);print(f"\n--- {label}: {len(df)} trades ---")
    if not s:return
    b=bootstrap_ci(df.realized_r.to_numpy());blk=block_bootstrap_ci(df.realized_r.to_numpy())
    print(f"wins/scratch/losses: {s['wins']}/{s['scratch']}/{s['losses']} | win rate={s['wins']/s['n']*100:.1f}%")
    print(f"net={s['net_r']:+.2f}R | expectancy={s['exp']:+.3f}R | naive CI={s['ci_lo']:+.3f}..{s['ci_hi']:+.3f}")
    print(f"bootstrap CI={b[0]:+.3f}..{b[1]:+.3f} | block bootstrap={blk[0]:+.3f}..{blk[1]:+.3f}")
    print(f"PF={s['pf']:.2f} | max loss streak={s['max_consec_loss']} | avg cost={s['avg_cost_r']:.3f}R | MAE={s['avg_mae']:.2f}R | MFE={s['avg_mfe']:.2f}R")


def data_hash(frames):
    h=hashlib.sha256()
    for name in sorted(frames):h.update(name.encode());h.update(pd.util.hash_pandas_object(frames[name],index=True).values.tobytes())
    return h.hexdigest()


def research_log(entry):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    with open(OUTPUT_DIR/"research_log.jsonl","a",encoding="utf-8") as f:f.write(json.dumps(entry,sort_keys=True)+"\n")


def export_results(df,res,A,meta,p,frames,args,holdout=None):
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True);out=df.copy()
    for col in ["signal_time","entry_time","exit_time"]:
        if col in out:out[col]=out[col].astype(str)
    out.to_csv(OUTPUT_DIR/"phase1_v4_trades.csv",index=False);out.to_json(OUTPUT_DIR/"phase1_v4_journal.json",orient="records",indent=2)
    manifest={"version":"4.1","symbol":meta.symbol,"params":asdict(p),"meta":asdict(meta),"data_hash":data_hash(frames),"python":sys.version,"platform":platform.platform(),"command":" ".join(sys.argv),"tested_from":str(A["dec"][A["i_start"]]),"tested_to":str(A["dec"][-1]),"execution_model":"CLOSED_M5_SIGNAL_TO_NEXT_M5_OPEN","architecture":"EVENT_DRIVEN_REVERSAL_PLUS_CONTINUATION","spread_model":"MT5_BAR_SPREAD_STRESSED_OR_EXTERNAL_SPREAD_CSV","holdout_days":args.holdout_days,"holdout_present":holdout is not None}
    (OUTPUT_DIR/"v4_run_manifest.json").write_text(json.dumps(manifest,indent=2,default=str),encoding="utf-8")
    return manifest


def verdict(df,holdout):
    if df.empty:return "REJECT"
    s=trade_stats(df)
    if s["n"]<30:return "FRAGILE"
    if s["exp"]<=0:return "REJECT"
    if s["ci_lo"]<=0:return "FRAGILE"
    if holdout is not None and not holdout.empty and trade_stats(holdout)["exp"]<=0:return "FRAGILE"
    return "PASS"


def make_params(overrides):
    p=Params();kw={}
    for item in overrides:
        k,v=item.split("=",1)
        if not hasattr(p,k):raise SystemExit(f"Unknown parameter '{k}'")
        cur=getattr(p,k);kw[k]=v.lower() in {"1","true","yes","on"} if isinstance(cur,bool) else type(cur)(v)
    return replace(p,**kw)


def main():
    ap=argparse.ArgumentParser(description="Phase 1 Backtester v4.1 event-driven")
    ap.add_argument("--symbol",default=SYMBOL);ap.add_argument("--days",type=int,default=HISTORY_DAYS);ap.add_argument("--cache",action="store_true");ap.add_argument("--refresh",action="store_true");ap.add_argument("--wfo",action="store_true");ap.add_argument("--grid",action="store_true");ap.add_argument("--no-mc",action="store_true");ap.add_argument("--skip-audit",action="store_true");ap.add_argument("--holdout-days",type=int,default=60);ap.add_argument("--news-csv",type=Path,default=None);ap.add_argument("--spread-csv",type=Path,default=None);ap.add_argument("--set",action="append",default=[])
    args=ap.parse_args();p=make_params(args.set)
    if p.split1+p.split2>=1:raise SystemExit("split1 + split2 must be below 1")
    if args.cache and cache_exists(args.symbol) and not args.refresh:frames,meta=load_cache(args.symbol)
    else:
        end=datetime.now(timezone.utc);start=end-timedelta(days=args.days+WARMUP_DAYS+args.holdout_days);frames,meta=fetch_mt5(args.symbol,start,end);save_cache(frames,meta)
    unit = "USC" if _is_cent_account(meta) else "USD"
    pv = pip_value_usc(meta, float(frames["M5"]["close"].iloc[-1]))
    print(f"\nPHASE 1 BACKTESTER v4.1 | {meta.symbol} ({unit})")
    print("Architecture: EVENT-DRIVEN LIQUIDITY REVERSAL + TREND CONTINUATION")
    print("Execution: CLOSED M5 SIGNAL -> NEXT M5 OPEN")
    print(f"Pip value: {pv:.4f} {unit} per 1.00 lot per pip | Sizing check (2% risk, 10-pip SL on {p.starting_balance_usc:.2f}): {floor_volume((p.starting_balance_usc*p.base_risk_pct)/(10.0*pv), meta):.2f} lots")
    validate_frames(frames,meta,args.days+args.holdout_days,WARMUP_DAYS)
    data_end=frames["M5"].index[-1]+TF_DELTA["M5"];test_start=data_end-timedelta(days=args.days);A=build_arrays(frames,meta,test_start,args.news_csv,args.spread_csv,p.spread_multiplier)
    if not args.skip_audit:audit_lookahead(frames,meta,test_start,args.news_csv,args.spread_csv,p.spread_multiplier)
    main_end=data_end-timedelta(days=args.holdout_days) if args.holdout_days>0 else None
    res=run_backtest(A,meta,p,test_start,main_end);df=res["trades"];print(f"\nStart balance={p.starting_balance_usc:.2f} {unit} | End={res['balance']:.2f} {unit}")
    if not df.empty:
        dc,dfloat=drawdown_pct(df,p.starting_balance_usc);print(f"Return={(res['balance']/p.starting_balance_usc-1)*100:+.2f}% | DD closed={dc:.2f}% | DD floating={dfloat:.2f}%")
    print_stats(df,"MAIN SAMPLE");breakdown(df,"direction","BY DIRECTION");breakdown(df,"setup_type","BY SETUP");breakdown(df,"regime","BY REGIME");breakdown(df,"session","BY SESSION");breakdown(df,"exit_reason","BY EXIT");print(f"\nSkipped entries: {res['skipped']}")
    if args.grid:robustness_grid(A,meta,p,test_start,main_end)
    if args.wfo:
        oos=walk_forward(A,meta,p);print_stats(oos,"STITCHED WALK-FORWARD OOS")
    holdout=None
    if args.holdout_days>0:
        holdout=run_backtest(A,meta,p,main_end,data_end)["trades"];print_stats(holdout,"LOCKED FINAL HOLDOUT");print("WARNING: do not retune against this holdout and continue calling it untouched.")
    if not args.no_mc and not df.empty:
        mc=stateful_monte_carlo(df.realized_r.to_numpy(float),p)
        if mc:print(f"\nSTATEFUL MONTE CARLO\nP(final < start)={mc['p_loss']*100:.1f}% | P(DD >= 50%)={mc['p_dd50']*100:.1f}%\nFinal balance P5/P50/P95={mc['final_p5']:.0f}/{mc['final_p50']:.0f}/{mc['final_p95']:.0f} {unit}\nMax DD median/P95={mc['dd_p50']:.1f}%/{mc['dd_p95']:.1f}%")
    v=verdict(df,holdout);print(f"\nVERDICT: {v}")
    if v=="PASS":print("PASS means the configured research gates did not reject this sample. It does not prove future profitability.")
    elif v=="FRAGILE":print("FRAGILE: evidence is incomplete. More data, OOS stability and execution validation are required.")
    else:print("REJECT: no sufficient positive edge detected under this run's assumptions.")
    manifest=export_results(df,res,A,meta,p,frames,args,holdout);research_log({"run_utc":datetime.now(timezone.utc).isoformat(),"version":"4.1","data_hash":manifest["data_hash"],"command":manifest["command"],"days":args.days,"holdout_days":args.holdout_days,"grid":bool(args.grid),"wfo":bool(args.wfo),"n_trades":len(df),"verdict":v})


if __name__=="__main__":main()
