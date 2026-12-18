"""Strategy configuration and signal generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from backtest_lab.indicators import (
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
)

_VALID_COMBINATION_MODES = ("all", "any")
_VALID_MACD_MODES = ("cross", "trend")


@dataclass(frozen=True)
class StrategyConfig:
    """Configuration for indicator conditions and risk exits."""

    use_rsi: bool = True
    rsi_period: int = 14
    rsi_oversold: float = 35.0
    rsi_overbought: float = 70.0

    use_macd: bool = True
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    macd_mode: str = "cross"

    use_bb: bool = False
    bb_period: int = 20
    bb_std: float = 2.0

    entry_mode: str = "all"
    exit_mode: str = "any"

    stop_loss_pct: float | None = 0.05
    take_profit_pct: float | None = 0.10
    trailing_stop_pct: float | None = None

    def __post_init__(self) -> None:
        if not (self.use_rsi or self.use_macd or self.use_bb):
            raise ValueError("At least one indicator (RSI, MACD, or BB) must be enabled.")
        if self.entry_mode not in _VALID_COMBINATION_MODES:
            raise ValueError(f"entry_mode must be one of {_VALID_COMBINATION_MODES}.")
        if self.exit_mode not in _VALID_COMBINATION_MODES:
            raise ValueError(f"exit_mode must be one of {_VALID_COMBINATION_MODES}.")
        if self.macd_mode not in _VALID_MACD_MODES:
            raise ValueError(f"macd_mode must be one of {_VALID_MACD_MODES}.")
        if self.rsi_period < 1:
            raise ValueError("rsi_period must be >= 1.")
        if self.rsi_oversold >= self.rsi_overbought:
            raise ValueError("rsi_oversold must be strictly less than rsi_overbought.")
        if self.macd_fast < 1 or self.macd_slow < 1 or self.macd_signal < 1:
            raise ValueError("MACD periods must be >= 1.")
        if self.macd_fast >= self.macd_slow:
            raise ValueError("macd_fast must be strictly less than macd_slow.")
        if self.bb_period < 1 or self.bb_std <= 0:
            raise ValueError("bb_period must be >= 1 and bb_std must be > 0.")
        if self.stop_loss_pct is not None and not (0.0 < self.stop_loss_pct < 1.0):
            raise ValueError("stop_loss_pct must be between 0 and 1 (exclusive).")
        if self.trailing_stop_pct is not None and not (0.0 < self.trailing_stop_pct < 1.0):
            raise ValueError("trailing_stop_pct must be between 0 and 1 (exclusive).")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be > 0.")

    @property
    def label(self) -> str:
        """Compact human-readable identifier for this parameter set."""
        parts: list[str] = []
        if self.use_rsi:
            parts.append(f"RSI({int(self.rsi_oversold)}/{int(self.rsi_overbought)})")
        if self.use_macd:
            parts.append(f"MACD({self.macd_mode})")
        if self.use_bb:
            parts.append(f"BB({self.bb_period},{self.bb_std:g})")
        combo = "&" if self.entry_mode == "all" else "|"
        risk: list[str] = []
        if self.stop_loss_pct is not None:
            risk.append(f"SL{self.stop_loss_pct * 100:.1f}%")
        if self.take_profit_pct is not None:
            risk.append(f"TP{self.take_profit_pct * 100:.1f}%")
        if self.trailing_stop_pct is not None:
            risk.append(f"TS{self.trailing_stop_pct * 100:.1f}%")
        risk_str = " ".join(risk) if risk else "NoRisk"
        return f"{combo.join(parts)} [{risk_str}]"

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to plain dict."""
        return asdict(self)


def _combine_conditions(conditions: list[pd.Series], mode: str, index: pd.Index) -> pd.Series:
    if not conditions:
        return pd.Series(False, index=index, dtype=bool)
    combined = conditions[0].fillna(False).astype(bool)
    for cond in conditions[1:]:
        clean = cond.fillna(False).astype(bool)
        if mode == "all":
            combined = combined & clean
        else:
            combined = combined | clean
    return combined


def generate_signals(df: pd.DataFrame, config: StrategyConfig) -> pd.DataFrame:
    """Compute configured indicators and boolean entry/exit signals on OHLCV data."""
    out = df.copy()
    close = out["Close"]

    entry_conditions: list[pd.Series] = []
    exit_conditions: list[pd.Series] = []

    if config.use_rsi:
        rsi = compute_rsi(close, period=config.rsi_period)
        out["RSI"] = rsi
        entry_conditions.append((rsi <= config.rsi_oversold).fillna(False).astype(bool))
        exit_conditions.append((rsi >= config.rsi_overbought).fillna(False).astype(bool))

    if config.use_macd:
        macd_line, signal_line, macd_hist = compute_macd(
            close,
            fast=config.macd_fast,
            slow=config.macd_slow,
            signal=config.macd_signal,
        )
        out["MACD"] = macd_line
        out["MACD_Signal"] = signal_line
        out["MACD_Hist"] = macd_hist

        above = (macd_line > signal_line).fillna(False).astype(bool)
        below = (macd_line < signal_line).fillna(False).astype(bool)
        if config.macd_mode == "cross":
            prev_above = above.shift(1, fill_value=False)
            prev_below = below.shift(1, fill_value=False)
            entry_conditions.append(above & (~prev_above))
            exit_conditions.append(below & (~prev_below))
        else:
            entry_conditions.append(above)
            exit_conditions.append(below)

    if config.use_bb:
        bb_mid, bb_upper, bb_lower = compute_bollinger_bands(
            close,
            period=config.bb_period,
            std_dev=config.bb_std,
        )
        out["BB_Mid"] = bb_mid
        out["BB_Upper"] = bb_upper
        out["BB_Lower"] = bb_lower
        entry_conditions.append((close <= bb_lower).fillna(False).astype(bool))
        exit_conditions.append((close >= bb_upper).fillna(False).astype(bool))

    out["entry_signal"] = _combine_conditions(entry_conditions, config.entry_mode, out.index)
    out["exit_signal"] = _combine_conditions(exit_conditions, config.exit_mode, out.index)
    return out
