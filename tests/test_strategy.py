"""Tests for StrategyConfig validation and signal generation."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest_lab.strategy import StrategyConfig, generate_signals


def test_strategy_config_validation() -> None:
    with pytest.raises(ValueError, match="At least one indicator"):
        StrategyConfig(use_rsi=False, use_macd=False, use_bb=False)

    with pytest.raises(ValueError, match="rsi_oversold"):
        StrategyConfig(rsi_oversold=75.0, rsi_overbought=70.0)

    with pytest.raises(ValueError, match="stop_loss_pct"):
        StrategyConfig(stop_loss_pct=1.2)


def test_generate_signals_modes(synthetic_ohlcv: pd.DataFrame) -> None:
    cfg_all = StrategyConfig(
        use_rsi=True,
        rsi_oversold=45.0,
        rsi_overbought=65.0,
        use_macd=True,
        macd_mode="trend",
        use_bb=True,
        entry_mode="all",
        exit_mode="any",
    )
    sig_all = generate_signals(synthetic_ohlcv, cfg_all)
    assert sig_all["entry_signal"].dtype == bool
    assert sig_all["exit_signal"].dtype == bool
    assert {"RSI", "MACD", "MACD_Signal", "BB_Upper", "BB_Lower"}.issubset(sig_all.columns)

    cfg_any = StrategyConfig(
        use_rsi=True,
        rsi_oversold=45.0,
        rsi_overbought=65.0,
        use_macd=True,
        macd_mode="trend",
        use_bb=True,
        entry_mode="any",
        exit_mode="any",
    )
    sig_any = generate_signals(synthetic_ohlcv, cfg_any)
    assert int(sig_any["entry_signal"].sum()) >= int(sig_all["entry_signal"].sum())
