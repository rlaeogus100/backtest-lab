"""Tests for Next-Open execution, conservative intraday stops, and grid search."""

from __future__ import annotations

import pandas as pd
import pytest

import backtest_lab.engine as engine_mod
from backtest_lab.engine import ExecutionConfig, grid_search, run_backtest
from backtest_lab.strategy import StrategyConfig


def _mock_signals_df(rows: list[tuple[float, float, float, float, bool, bool]]) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=len(rows), freq="B")
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close", "entry_signal", "exit_signal"])
    df["Volume"] = 1000.0
    df.index = dates
    return df


def test_next_open_execution_and_same_bar_stop_loss_priority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bar 0: signal BUY -> enters at Bar 1 Open (100)
    # Bar 1: Low=94 hits 5% SL (95) AND High=115 hits 10% TP (110) -> SL MUST win
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.0, 99.5, True, False),
            (100.0, 115.0, 94.0, 105.0, False, False),
            (105.0, 106.0, 104.0, 105.0, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg: mock_df.copy())

    strat = StrategyConfig(use_rsi=True, use_macd=False, stop_loss_pct=0.05, take_profit_pct=0.10)
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        currency="USD",
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
        allow_fractional=False,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert len(res.trades) == 1
    trade = res.trades[0]
    assert trade.entry_date == "2026-01-02"
    assert trade.entry_price == pytest.approx(100.0)
    assert trade.exit_reason == "stop_loss"
    assert trade.exit_price == pytest.approx(95.0)
    assert trade.shares == pytest.approx(10.0)
    assert res.metrics.final_equity == pytest.approx(950.0)


def test_gap_down_below_stop_loss_exits_at_open(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_df = _mock_signals_df(
        [
            (100.0, 101.0, 99.0, 100.0, True, False),
            (100.0, 102.0, 99.0, 101.0, False, False),
            (88.0, 90.0, 87.0, 89.0, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg: mock_df.copy())

    strat = StrategyConfig(use_rsi=True, use_macd=False, stop_loss_pct=0.05, take_profit_pct=0.20)
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "stop_loss"
    assert res.trades[0].exit_price == pytest.approx(88.0)


def test_trailing_stop_and_end_of_data_and_skipped_buys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bar 0: signal BUY -> Bar 1 Open=100 (peak starts 100, then updated to 110 at close)
    # Bar 2: Open=108, Low=103 -> 5% trailing stop from peak 110 = 104.5 -> triggers at 104.5
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.0, 99.0, True, False),
            (100.0, 110.0, 99.0, 109.0, False, False),
            (108.0, 109.0, 103.0, 104.0, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg: mock_df.copy())

    strat = StrategyConfig(
        use_rsi=True,
        use_macd=False,
        stop_loss_pct=0.10,
        take_profit_pct=None,
        trailing_stop_pct=0.05,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "trailing_stop"
    assert res.trades[0].exit_price == pytest.approx(104.5)

    # Insufficient capital for 1 whole share increments skipped_buys
    low_cap = ExecutionConfig(initial_capital=50.0, allow_fractional=False)
    res_skip = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, low_cap)
    assert res_skip.metrics.skipped_buys == 1
    assert len(res_skip.trades) == 0


def test_grid_search_max_combinations_and_memory_pruning(synthetic_ohlcv: pd.DataFrame) -> None:
    configs = [
        StrategyConfig(
            use_rsi=True,
            rsi_oversold=ov,
            use_macd=False,
            stop_loss_pct=sl,
            take_profit_pct=0.08,
        )
        for ov in (30.0, 35.0, 40.0)
        for sl in (0.03, 0.05)
    ]

    with pytest.raises(ValueError, match="max_combinations"):
        grid_search(synthetic_ohlcv, configs, max_combinations=3)

    results, bh_eq, bh_metrics = grid_search(
        synthetic_ohlcv,
        configs,
        execution=ExecutionConfig(initial_capital=1000.0, currency="USD"),
        top_n_series=2,
        max_combinations=10,
    )
    assert len(results) == 6
    assert results[0].equity_curve is not None
    assert results[0].signals_df is not None
    assert results[1].equity_curve is not None
    assert results[1].signals_df is None
    assert all(r.equity_curve is None for r in results[2:])
    assert len(bh_eq) == len(synthetic_ohlcv)
    assert bh_metrics.final_equity > 0
