# symbol_configs.py
"""
LeoAlgo Multi-Symbol Registry, Correlation Buckets & Cent-Lot Sizing Engine
Aligned with cached MT5 symbols (m-suffix) and live Exness Cent symbols (c-suffix).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable


class CorrelationBucket(Enum):
    EUR_USD_CORE = "eur_usd_core"
    GBP_BLOCK = "gbp_block"
    AUD_NZD_BLOCK = "aud_nzd_block"
    CAD_CHF_BLOCK = "cad_chf_block"
    JPY_CROSSES = "jpy_crosses"
    METALS = "metals"


@dataclass(frozen=True)
class SymbolConfig:
    symbol: str
    bucket: CorrelationBucket
    min_rr: float = 2.0
    max_spread_pips: float = 1.5
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 100.0
    enabled: bool = True


SYMBOL_CONFIGS: Dict[str, SymbolConfig] = {
    "EURUSDm": SymbolConfig("EURUSDm", CorrelationBucket.EUR_USD_CORE, min_rr=2.0, max_spread_pips=1.2, enabled=True),
    "GBPUSDm": SymbolConfig("GBPUSDm", CorrelationBucket.GBP_BLOCK, min_rr=2.0, max_spread_pips=1.5, enabled=True),
    "AUDUSDm": SymbolConfig("AUDUSDm", CorrelationBucket.AUD_NZD_BLOCK, min_rr=2.0, max_spread_pips=1.5, enabled=True),
    "USDCADm": SymbolConfig("USDCADm", CorrelationBucket.CAD_CHF_BLOCK, min_rr=2.0, max_spread_pips=1.6, enabled=True),
    "USDCHFm": SymbolConfig("USDCHFm", CorrelationBucket.CAD_CHF_BLOCK, min_rr=2.0, max_spread_pips=1.6, enabled=True),
    "USDJPYm": SymbolConfig("USDJPYm", CorrelationBucket.JPY_CROSSES, min_rr=2.0, max_spread_pips=1.5, enabled=True),
    "EURJPYm": SymbolConfig("EURJPYm", CorrelationBucket.JPY_CROSSES, min_rr=2.0, max_spread_pips=1.8, enabled=True),
    "GBPJPYm": SymbolConfig("GBPJPYm", CorrelationBucket.JPY_CROSSES, min_rr=2.0, max_spread_pips=2.2, enabled=True),
}


def normalize_symbol(symbol: str) -> str:
    """Maps live 'c' cent suffix to cached 'm' suffix when looking up configs."""
    if symbol in SYMBOL_CONFIGS:
        return symbol
    if symbol.endswith("c") and (symbol[:-1] + "m") in SYMBOL_CONFIGS:
        return symbol[:-1] + "m"
    return symbol


def has_correlated_exposure(
    candidate_symbol: str,
    open_symbols: Iterable[str],
    configs: Dict[str, SymbolConfig] = SYMBOL_CONFIGS,
) -> bool:
    """Returns True if any open position shares the candidate's correlation bucket."""
    cand_key = normalize_symbol(candidate_symbol)
    cand_cfg = configs.get(cand_key)
    if cand_cfg is None:
        return True

    for sym in open_symbols:
        open_cfg = configs.get(normalize_symbol(sym))
        if open_cfg and open_cfg.bucket == cand_cfg.bucket:
            return True
    return False


def calculate_cent_lots(
    risk_amount_usc: float,
    sl_distance_price: float,
    tick_value_usc: float,
    tick_size: float,
    cfg: SymbolConfig,
) -> float:
    """Computes floor-rounded lot size so actual risk never exceeds risk_amount_usc."""
    if risk_amount_usc <= 0 or sl_distance_price <= 0 or tick_value_usc <= 0 or tick_size <= 0:
        return 0.0

    ticks_at_risk = sl_distance_price / tick_size
    loss_per_one_lot_usc = ticks_at_risk * tick_value_usc
    if loss_per_one_lot_usc <= 0:
        return 0.0

    raw_lots = risk_amount_usc / loss_per_one_lot_usc
    steps = math.floor((raw_lots + 1e-9) / cfg.lot_step)
    sized_lots = round(steps * cfg.lot_step, 2)

    if sized_lots < cfg.min_lot:
        return 0.0
    return min(sized_lots, cfg.max_lot)