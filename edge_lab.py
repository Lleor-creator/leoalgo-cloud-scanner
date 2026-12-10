# edge_lab.py
"""
LeoAlgo Edge Lab: Structural Hypothesis Testing on In-Sample (339d) Data
Leaves frozen_live_profiles.py, leoalgo_v2_step2a_FROZEN.py, and the 60d holdout untouched.

Tests three structural changes on non-frozen cached pairs:
1. HTF-Aligned Reversals Only (eliminates counter-H1/H4 stop-hunt fades)
2. 50% FVG Consequent Encroachment Entry (requires deeper discount/premium fill)
3. Asymmetric Split Targets (TP1=1.5R @ 40%, TP2=3.0R @ 30%, 30% M15 CHoCH runner)
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Dict, List
import numpy as np
import pandas as pd

import leoalgo_v2_step2a_FROZEN as core
try:
    from leoalgo_v2_step2b_multipair import load_cent_normalized_cache
except ImportError:
    load_cent_normalized_cache = None

REMAINING_PAIRS: Dict[str, Dict[str, float]] = {
    "XAUUSDm": {"spread": 50.0, "min_sl": 25.0, "max_sl": 1500.0, "min_fvg": 2.0, "max_fvg": 400.0, "sw_min": 2.0, "sw_max": 600.0},
    "GBPUSDm": {"spread": 1.6, "min_sl": 5.0, "max_sl": 55.0, "min_fvg": 0.4, "max_fvg": 15.0, "sw_min": 0.5, "sw_max": 25.0},
    "GBPJPYm": {"spread": 2.8, "min_sl": 5.0, "max_sl": 75.0, "min_fvg": 0.5, "max_fvg": 20.0, "sw_min": 0.5, "sw_max": 35.0},
    "USDCADm": {"spread": 2.5, "min_sl": 5.0, "max_sl": 55.0, "min_fvg": 0.4, "max_fvg": 15.0, "sw_min": 0.5, "sw_max": 25.0},
    "CADJPYm": {"spread": 2.8, "min_sl": 5.0, "max_sl": 65.0, "min_fvg": 0.4, "max_fvg": 18.0, "sw_min": 0.5, "sw_max": 30.0},
    "USDJPYm": {"spread": 2.0, "min_sl": 5.0, "max_sl": 55.0, "min_fvg": 0.4, "max_fvg": 15.0, "sw_min": 0.5, "sw_max": 25.0},
    "NZDUSDm": {"spread": 1.8, "min_sl": 5.0, "max_sl": 50.0, "min_fvg": 0.4, "max_fvg": 14.0, "sw_min": 0.5, "sw_max": 22.0},
    "EURGBPm": {"spread": 1.8, "min_sl": 3.0, "max_sl": 40.0, "min_fvg": 0.3, "max_fvg": 10.0, "sw_min": 0.3, "sw_max": 18.0},
}


def make_structural_chooser(require_htf_rev: bool, ce_50_entry: bool):
    """Builds a custom choose_setup function testing HTF-gated reversals & 50% FVG entry."""

    def find_rev_v2(A, p, i, d, pip):
        a = A["arr"]
        if require_htf_rev:
            htf_ok = bool(a["h1_bull"][i] or a["h4_bull"][i]) if d == 1 else bool(a["h1_bear"][i] or a["h4_bear"][i])
            if not htf_ok:
                return None

        start = max(2, i - p.reversal_lookback_bars)
        sweep_idx = sweep_extreme = sweep_level = None
        for k in range(i - 1, start - 1, -1):
            if d == 1:
                sw = a["sw_low"][k]
                swept = bool(np.isfinite(sw) and a["l"][k] < sw and a["c"][k] > sw)
                level = sw if swept else np.nan
                extreme = a["l"][k]
            else:
                sw = a["sw_high"][k]
                swept = bool(np.isfinite(sw) and a["h"][k] > sw and a["c"][k] < sw)
                level = sw if swept else np.nan
                extreme = a["h"][k]
            if swept:
                sweep_size = abs(extreme - level)
                if sweep_size < p.sweep_min_pips * pip or sweep_size > p.sweep_max_pips * pip:
                    continue
                sweep_idx, sweep_extreme, sweep_level = k, extreme, level
                break
        if sweep_idx is None:
            return None

        disp_idx = None
        for k in range(sweep_idx + 1, min(i + 1, sweep_idx + p.displacement_lookahead_bars + 1)):
            body_atr = a["bd"][k] / a["atr5"][k] if a["atr5"][k] > 0 else 0
            bull = d == 1 and a["c"][k] > a["o"][k]
            bear = d == -1 and a["c"][k] < a["o"][k]
            disp = (bull or bear) and body_atr >= p.min_displacement_body_atr and a["br"][k] >= 0.55
            fvg = a["bull_fvg"][k] if d == 1 else a["bear_fvg"][k]
            if disp and fvg:
                disp_idx = k
                break
        if disp_idx is None:
            return None

        width = core._fvg_width(a, disp_idx, d)
        if not np.isfinite(width) or width < p.min_fvg_pips * pip or width > p.max_fvg_pips * pip:
            return None
        lo = a["bull_fvg_low"][disp_idx] if d == 1 else a["bear_fvg_low"][disp_idx]
        hi = a["bull_fvg_high"][disp_idx] if d == 1 else a["bear_fvg_high"][disp_idx]
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            return None

        mid = 0.5 * (lo + hi)
        retrace_idx = None
        for k in range(disp_idx + 1, min(i + 1, disp_idx + p.retrace_max_bars + 1)):
            if ce_50_entry:
                touched = (a["l"][k] <= mid and a["h"][k] >= lo) if d == 1 else (a["h"][k] >= mid and a["l"][k] <= hi)
            else:
                touched = a["l"][k] <= hi and a["h"][k] >= lo
            if not touched:
                continue
            confirm = (a["c"][k] > hi) if d == 1 else (a["c"][k] < lo)
            if confirm:
                retrace_idx = k
                break
        if retrace_idx is None or retrace_idx != i:
            return None

        htf = bool(a["h1_bull"][i] or a["h4_bull"][i]) if d == 1 else bool(a["h1_bear"][i] or a["h4_bear"][i])
        disp_q = 2 if (a["bd"][disp_idx] / a["atr5"][disp_idx]) >= 0.9 else 1
        fvg_q = 2 if (width / pip) >= 0.8 else 1
        quality = 2 + disp_q + fvg_q + (1 if htf else 0)
        return {
            "setup_type": "LIQUIDITY_REVERSAL",
            "sweep_idx": sweep_idx,
            "disp_idx": disp_idx,
            "fvg_idx": disp_idx,
            "entry_signal_idx": i,
            "sweep_extreme": sweep_extreme,
            "sweep_level": sweep_level,
            "fvg_low": lo,
            "fvg_high": hi,
            "quality": quality,
            "htf_alignment": htf,
            "regime": "RANGE" if a["adx"][i] < p.adx_min else "EXPANSION",
        }

    def custom_choose(A, p, i, pip):
        cands = []
        if p.reversal_enabled:
            for d in (1, -1):
                x = find_rev_v2(A, p, i, d, pip)
                if x and x["quality"] >= p.min_quality:
                    cands.append((x["quality"], d, x))
        if p.continuation_enabled:
            for d in (1, -1):
                x = core.find_continuation_setup(A, p, i, d, pip)
                if x and x["quality"] >= p.min_quality:
                    cands.append((x["quality"], d, x))
        if not cands:
            return None
        cands.sort(key=lambda z: (z[0], int(z[2]["htf_alignment"])), reverse=True)
        q, d, x = cands[0]
        return d, x

    return custom_choose


def run_edge_lab(days: int = 339, holdout_days: int = 60):
    orig_choose = core.choose_setup
    modes = [
        {"name": "A_HTF_REV_50FVG", "rev": True, "cont": False, "htf_rev": True, "ce50": True, "tp1": 1.5, "tp2": 3.0, "s1": 0.40, "s2": 0.30, "pb_min": 0.25},
        {"name": "B_HTF_HYBRID_ASYM", "rev": True, "cont": True, "htf_rev": True, "ce50": True, "tp1": 1.5, "tp2": 3.0, "s1": 0.40, "s2": 0.30, "pb_min": 0.30},
        {"name": "C_CONT_DEEP_ASYM", "rev": False, "cont": True, "htf_rev": True, "ce50": True, "tp1": 1.5, "tp2": 3.0, "s1": 0.40, "s2": 0.30, "pb_min": 0.35},
    ]

    rows = []
    try:
        for sym, spec in REMAINING_PAIRS.items():
            frames, meta = load_cent_normalized_cache(sym)
            data_end = frames["M5"].index[-1] + core.TF_DELTA["M5"]
            test_start = data_end - timedelta(days=days)
            main_end = data_end - timedelta(days=holdout_days)
            A = core.build_arrays(frames, meta, test_start, spread_multiplier=core.DEFAULT_SPREAD_MULTIPLIER)

            for m in modes:
                core.choose_setup = make_structural_chooser(bool(m["htf_rev"]), bool(m["ce50"]))
                p = replace(
                    core.Params(),
                    starting_balance_usc=5181.16,
                    base_risk_pct=0.0275,
                    max_spread_pips=spec["spread"],
                    reversal_enabled=bool(m["rev"]),
                    continuation_enabled=bool(m["cont"]),
                    session_start_local=7.0,
                    session_end_local=20.0,
                    adx_min=20.0,
                    min_quality=4 if m["rev"] else 3,
                    tp1_rr=float(m["tp1"]),
                    tp2_rr=float(m["tp2"]),
                    split1=float(m["s1"]),
                    split2=float(m["s2"]),
                    continuation_pullback_min=float(m["pb_min"]),
                    min_stop_pips=spec["min_sl"],
                    max_stop_pips=spec["max_sl"],
                    min_fvg_pips=spec["min_fvg"],
                    max_fvg_pips=spec["max_fvg"],
                    sweep_min_pips=spec["sw_min"],
                    sweep_max_pips=spec["sw_max"],
                )
                df = core.run_backtest(A, meta, p, test_start, main_end)["trades"]
                st = core.trade_stats(df)
                if st and st["n"] >= 10:
                    rows.append({
                        "symbol": sym,
                        "mode": m["name"],
                        "in_n": st["n"],
                        "trades_mo": round(st["n"] / (days / 30.4), 2),
                        "win_pct": round((st["wins"] / st["n"]) * 100.0, 1),
                        "exp_r": round(st["exp"], 3),
                        "pf": round(st["pf"], 2),
                        "net_r": round(st["net_r"], 2),
                    })
    finally:
        core.choose_setup = orig_choose

    out = pd.DataFrame(rows)
    print("=== EDGE LAB: STRUCTURAL UPGRADES ON IN-SAMPLE (339D ONLY, HOLDOUT UNTOUCHED) ===")
    if out.empty:
        print("No setups met minimum sample threshold.")
    else:
        print(out.to_string(index=False))
        winners = out[out["exp_r"] > 0.12]
        if not winners.empty:
            print("\n=== POSITIVE STRUCTURAL DISCOVERIES (> +0.12R IN-SAMPLE) ===")
            print(winners.to_string(index=False))


if __name__ == "__main__":
    run_edge_lab()
