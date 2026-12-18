"""Tests for performance metrics and Buy & Hold calculations."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from backtest_lab.metrics import (
    compute_buy_and_hold,
    compute_drawdown_series,
    compute_metrics,
)


@dataclass
class _DummyTrade:
    pnl: float
    return_pct: float


def test_compute_metrics_and_flat_sharpe() -> None:
    dates = pd.date_range("2026-01-01", periods=5, freq="B")
    flat_eq = pd.Series([1000.0] * 5, index=dates)
    m_flat = compute_metrics(flat_eq, [], initial_capital=1000.0)
    assert m_flat.sharpe_ratio == 0.0
    assert m_flat.mdd_pct == 0.0
    assert m_flat.profit_factor == 0.0

    eq = pd.Series([1000.0, 1200.0, 900.0, 1100.0, 1300.0], index=dates)
    dd = compute_drawdown_series(eq)
    assert dd.min() == pytest.approx(-25.0)

    trades = [_DummyTrade(pnl=200.0, return_pct=20.0), _DummyTrade(pnl=-50.0, return_pct=-5.0)]
    m = compute_metrics(eq, trades, initial_capital=1000.0)
    assert m.total_return_pct == pytest.approx(30.0)
    assert m.mdd_pct == pytest.approx(25.0)
    assert m.win_rate_pct == pytest.approx(50.0)
    assert m.profit_factor == pytest.approx(4.0)

    m_no_loss = compute_metrics(
        eq, [_DummyTrade(pnl=100.0, return_pct=10.0)], initial_capital=1000.0
    )
    assert m_no_loss.profit_factor is None


def test_compute_buy_and_hold_whole_shares() -> None:
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    df = pd.DataFrame(
        {
            "Open": [300.0, 310.0, 320.0],
            "High": [305.0, 315.0, 325.0],
            "Low": [295.0, 305.0, 315.0],
            "Close": [300.0, 330.0, 360.0],
            "Volume": [100, 100, 100],
        },
        index=dates,
    )
    eq, metrics = compute_buy_and_hold(df, initial_capital=700.0, allow_fractional=False)
    # 700 // 300 = 2 shares + 100 cash -> final = 100 + 2 * 360 = 820
    assert eq.iloc[-1] == pytest.approx(820.0)
    assert metrics.skipped_buys == 0

    eq_skip, metrics_skip = compute_buy_and_hold(df, initial_capital=200.0, allow_fractional=False)
    assert eq_skip.iloc[-1] == pytest.approx(200.0)
    assert metrics_skip.skipped_buys == 1
