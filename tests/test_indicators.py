"""Tests for pure pandas/numpy technical indicators."""

from __future__ import annotations

import pandas as pd
import pytest

from backtest_lab.indicators import (
    compute_bollinger_bands,
    compute_macd,
    compute_rsi,
)


def test_compute_rsi_edge_cases() -> None:
    flat = pd.Series([100.0] * 30)
    rsi_flat = compute_rsi(flat, period=14)
    assert rsi_flat.iloc[:14].isna().all()
    assert (rsi_flat.iloc[14:] == 50.0).all()

    up = pd.Series([float(i) for i in range(1, 30)])
    rsi_up = compute_rsi(up, period=14)
    assert rsi_up.iloc[-1] == pytest.approx(100.0)

    down = pd.Series([float(100 - i) for i in range(30)])
    rsi_down = compute_rsi(down, period=14)
    assert rsi_down.iloc[-1] == pytest.approx(0.0)


def test_compute_macd_and_bollinger() -> None:
    close = pd.Series([100.0 + i * 0.5 for i in range(50)])
    macd, sig, hist = compute_macd(close, fast=12, slow=26, signal=9)
    assert len(macd) == 50
    assert (hist - (macd - sig)).abs().max() < 1e-12
    assert macd.iloc[-1] > 0.0

    mid, upper, lower = compute_bollinger_bands(close, period=20, std_dev=2.0)
    assert mid.iloc[:19].isna().all()
    assert (upper.iloc[19:] > mid.iloc[19:]).all()
    assert (mid.iloc[19:] > lower.iloc[19:]).all()

    with pytest.raises(ValueError):
        compute_macd(close, fast=26, slow=12)
