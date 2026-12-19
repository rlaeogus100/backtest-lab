"""Strategy configuration and signal generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from backtest_lab.indicators import (
    compute_atr,
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
    compute_sma,
)

_VALID_COMBINATION_MODES = ("all", "any")
_VALID_MACD_MODES = ("cross", "trend", "hist_pos")
_VALID_RSI_MODES = ("threshold", "band")
_VALID_MA_MODES = ("close_and_cross", "close_above")


@dataclass(frozen=True)
class StrategyConfig:
    """Configuration for indicator conditions, scaling, and risk exits."""

    use_rsi: bool = True
    rsi_period: int = 14
    rsi_oversold: float = 35.0
    rsi_overbought: float = 70.0
    rsi_mode: str = "threshold"

    use_macd: bool = True
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    macd_mode: str = "cross"
    macd_exit_enabled: bool = True

    use_bb: bool = False
    bb_period: int = 20
    bb_std: float = 2.0

    use_ma: bool = False
    ma_fast: int = 5
    ma_slow: int = 20
    ma_mode: str = "close_and_cross"

    entry_mode: str = "all"
    exit_mode: str = "any"
    use_indicator_exit: bool = True
    indicator_exit_only_before_partial: bool = False

    use_long_ma_filter: bool = False
    long_ma_short_period: int = 20
    long_ma_period: int = 50

    stop_loss_pct: float | None = 0.05
    take_profit_pct: float | None = 0.10
    trailing_stop_pct: float | None = None

    atr_period: int = 14
    max_atr_pct: float | None = None
    sl_atr_mult: float | None = None
    sl_max_loss_pct: float | None = None
    tp_atr_mult: float | None = None
    ts_atr_mult: float | None = None

    partial_tp_pct: float | None = None
    partial_tp_atr_mult: float | None = None
    partial_tp_ratio: float = 0.5
    trailing_activate_on_partial: bool = False
    trailing_floor_pct: float | None = None

    max_hold_days: int | None = None
    pause_max_hold_on_trailing: bool = True

    scale_in_enabled: bool = False
    initial_entry_ratio: float = 0.5
    scale_in_drop_pct: float = 0.02

    use_benchmark_filter: bool = False
    benchmark_ma_period: int = 20

    name: str | None = None

    def __post_init__(self) -> None:
        if not (self.use_rsi or self.use_macd or self.use_bb or self.use_ma):
            raise ValueError("At least one indicator (RSI, MACD, BB, or MA) must be enabled.")
        if self.entry_mode not in _VALID_COMBINATION_MODES:
            raise ValueError(f"entry_mode must be one of {_VALID_COMBINATION_MODES}.")
        if self.exit_mode not in _VALID_COMBINATION_MODES:
            raise ValueError(f"exit_mode must be one of {_VALID_COMBINATION_MODES}.")
        if self.rsi_mode not in _VALID_RSI_MODES:
            raise ValueError(f"rsi_mode must be one of {_VALID_RSI_MODES}.")
        if self.macd_mode not in _VALID_MACD_MODES:
            raise ValueError(f"macd_mode must be one of {_VALID_MACD_MODES}.")
        if self.ma_mode not in _VALID_MA_MODES:
            raise ValueError(f"ma_mode must be one of {_VALID_MA_MODES}.")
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
        if self.ma_fast < 1 or self.ma_slow < 1 or self.ma_fast >= self.ma_slow:
            raise ValueError("ma_fast and ma_slow must be >= 1 with ma_fast < ma_slow.")
        if self.stop_loss_pct is not None and not (0.0 < self.stop_loss_pct < 1.0):
            raise ValueError("stop_loss_pct must be between 0 and 1 (exclusive).")
        if self.trailing_stop_pct is not None and not (0.0 < self.trailing_stop_pct < 1.0):
            raise ValueError("trailing_stop_pct must be between 0 and 1 (exclusive).")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0.0:
            raise ValueError("take_profit_pct must be > 0.")
        if self.atr_period < 1:
            raise ValueError("atr_period must be >= 1.")
        if self.max_atr_pct is not None and not (0.0 < self.max_atr_pct < 1.0):
            raise ValueError("max_atr_pct must be between 0 and 1 (exclusive).")
        for mult_name in ("sl_atr_mult", "tp_atr_mult", "ts_atr_mult", "partial_tp_atr_mult"):
            val = getattr(self, mult_name)
            if val is not None and val <= 0.0:
                raise ValueError(f"{mult_name} must be > 0.")
        if self.sl_max_loss_pct is not None and not (0.0 < self.sl_max_loss_pct < 1.0):
            raise ValueError("sl_max_loss_pct must be between 0 and 1 (exclusive).")
        if self.partial_tp_pct is not None and self.partial_tp_pct <= 0.0:
            raise ValueError("partial_tp_pct must be > 0.")
        if not (0.0 < self.partial_tp_ratio < 1.0):
            raise ValueError("partial_tp_ratio must be between 0 and 1 (exclusive).")
        if self.trailing_floor_pct is not None and self.trailing_floor_pct < 0.0:
            raise ValueError("trailing_floor_pct must be >= 0.")
        if self.max_hold_days is not None and self.max_hold_days < 1:
            raise ValueError("max_hold_days must be >= 1.")
        if not (0.0 < self.initial_entry_ratio < 1.0):
            raise ValueError("initial_entry_ratio must be between 0 and 1 (exclusive).")
        if not (0.0 < self.scale_in_drop_pct < 1.0):
            raise ValueError("scale_in_drop_pct must be between 0 and 1 (exclusive).")
        if self.benchmark_ma_period < 1:
            raise ValueError("benchmark_ma_period must be >= 1.")
        if (
            self.long_ma_short_period < 1
            or self.long_ma_period < 1
            or self.long_ma_short_period >= self.long_ma_period
        ):
            raise ValueError(
                "long_ma_short_period and long_ma_period must be >= 1 "
                "with long_ma_short_period < long_ma_period."
            )

    @property
    def label(self) -> str:
        """Compact human-readable identifier for this parameter set."""
        if self.name:
            return self.name
        parts: list[str] = []
        if self.use_ma:
            parts.append(f"MA({self.ma_fast}/{self.ma_slow})")
        if self.use_rsi:
            parts.append(f"RSI({int(self.rsi_oversold)}/{int(self.rsi_overbought)})")
        if self.use_macd:
            parts.append(f"MACD({self.macd_mode})")
        if self.use_bb:
            parts.append(f"BB({self.bb_period},{self.bb_std:g})")
        combo = "&" if self.entry_mode == "all" else "|"
        risk: list[str] = []
        if self.sl_atr_mult is not None:
            risk.append(f"SL{self.sl_atr_mult:g}ATR")
        elif self.stop_loss_pct is not None:
            risk.append(f"SL{self.stop_loss_pct * 100:.1f}%")
        if self.partial_tp_atr_mult is not None:
            risk.append(f"PTP{self.partial_tp_atr_mult:g}ATR")
        elif self.partial_tp_pct is not None:
            risk.append(f"PTP{self.partial_tp_pct * 100:.1f}%")
        elif self.tp_atr_mult is not None:
            risk.append(f"TP{self.tp_atr_mult:g}ATR")
        elif self.take_profit_pct is not None:
            risk.append(f"TP{self.take_profit_pct * 100:.1f}%")
        if self.ts_atr_mult is not None:
            risk.append(f"TS{self.ts_atr_mult:g}ATR")
        elif self.trailing_stop_pct is not None:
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


def generate_signals(
    df: pd.DataFrame,
    config: StrategyConfig,
    benchmark_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute configured indicators and boolean entry/exit signals on OHLCV data."""
    out = df.copy()
    close = out["Close"]

    entry_conditions: list[pd.Series] = []
    exit_conditions: list[pd.Series] = []

    if config.use_ma:
        ma_fast = compute_sma(close, period=config.ma_fast)
        ma_slow = compute_sma(close, period=config.ma_slow)
        out["MA_Fast"] = ma_fast
        out["MA_Slow"] = ma_slow
        above_slow = (close > ma_slow).fillna(False).astype(bool)
        below_slow = (close < ma_slow).fillna(False).astype(bool)
        if config.ma_mode == "close_and_cross":
            fast_gt_slow = (ma_fast > ma_slow).fillna(False).astype(bool)
            entry_conditions.append(above_slow & fast_gt_slow)
        else:
            entry_conditions.append(above_slow)
        exit_conditions.append(below_slow)

    if config.use_rsi:
        rsi = compute_rsi(close, period=config.rsi_period)
        out["RSI"] = rsi
        if config.rsi_mode == "band":
            in_band = (rsi >= config.rsi_oversold) & (rsi <= config.rsi_overbought)
            entry_conditions.append(in_band.fillna(False).astype(bool))
        else:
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

        if config.macd_mode == "hist_pos":
            entry_conditions.append((macd_hist > 0.0).fillna(False).astype(bool))
            if config.macd_exit_enabled:
                exit_conditions.append((macd_hist < 0.0).fillna(False).astype(bool))
        else:
            above = (macd_line > signal_line).fillna(False).astype(bool)
            below = (macd_line < signal_line).fillna(False).astype(bool)
            if config.macd_mode == "cross":
                prev_above = above.shift(1, fill_value=False)
                prev_below = below.shift(1, fill_value=False)
                entry_conditions.append(above & (~prev_above))
                if config.macd_exit_enabled:
                    exit_conditions.append(below & (~prev_below))
            else:
                entry_conditions.append(above)
                if config.macd_exit_enabled:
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

    uses_atr = any(
        val is not None
        for val in (
            config.max_atr_pct,
            config.sl_atr_mult,
            config.tp_atr_mult,
            config.ts_atr_mult,
            config.partial_tp_atr_mult,
        )
    )
    if uses_atr:
        out["ATR"] = compute_atr(
            out["High"],
            out["Low"],
            out["Close"],
            period=config.atr_period,
        )

    entry_signal = _combine_conditions(entry_conditions, config.entry_mode, out.index)

    if config.max_atr_pct is not None:
        atr_pct = out["ATR"] / close.astype(float).replace(0.0, float("nan"))
        out["ATR_Pct"] = atr_pct
        entry_signal = entry_signal & (atr_pct <= config.max_atr_pct).fillna(False).astype(bool)

    if config.use_long_ma_filter:
        long_ma_short = compute_sma(close, period=config.long_ma_short_period)
        long_ma = compute_sma(close, period=config.long_ma_period)
        out["MA_LongShort"] = long_ma_short
        out["MA_Long"] = long_ma
        long_ma_ok = ((close > long_ma) & (long_ma_short > long_ma)).fillna(False).astype(bool)
        out["Long_MA_OK"] = long_ma_ok
        entry_signal = entry_signal & long_ma_ok

    if config.use_benchmark_filter:
        if benchmark_df is None or benchmark_df.empty:
            raise ValueError("benchmark_df is required when use_benchmark_filter=True.")
        bm_close = benchmark_df["Close"].astype(float)
        bm_ma = compute_sma(bm_close, period=config.benchmark_ma_period)
        bm_close_aligned = bm_close.reindex(out.index).ffill()
        bm_ma_aligned = bm_ma.reindex(out.index).ffill()
        bm_ok = (bm_close_aligned > bm_ma_aligned).fillna(False).astype(bool)
        out["Benchmark_OK"] = bm_ok
        entry_signal = entry_signal & bm_ok

    out["entry_signal"] = entry_signal
    if config.use_indicator_exit:
        out["exit_signal"] = _combine_conditions(exit_conditions, config.exit_mode, out.index)
    else:
        out["exit_signal"] = pd.Series(False, index=out.index, dtype=bool)
    return out
