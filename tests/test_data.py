"""Tests for data normalization, interval validation, and YFinanceProvider."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_lab.data import (
    YFinanceProvider,
    infer_market,
    normalize_ohlcv,
    validate_interval_range,
)


def test_infer_market() -> None:
    assert infer_market("069500.KS") == "kr"
    assert infer_market("247540.kq") == "kr"
    assert infer_market("QQQM") == "us"


def test_validate_interval_range() -> None:
    validate_interval_range("2024-01-01", "2026-01-01", "1d")
    validate_interval_range("2026-01-01", "2026-01-07", "1m")

    with pytest.raises(ValueError, match="at most 7 days"):
        validate_interval_range("2026-01-01", "2026-01-20", "1m")

    with pytest.raises(ValueError, match="at most 60 days"):
        validate_interval_range("2025-01-01", "2025-06-01", "5m")

    with pytest.raises(ValueError, match="earlier than end"):
        validate_interval_range("2026-02-01", "2026-01-01", "1d")


def test_normalize_ohlcv_handles_multiindex_and_anomalies() -> None:
    dates = pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-04"], utc=True)
    cols = pd.MultiIndex.from_tuples(
        [
            ("Open", "QQQM"),
            ("High", "QQQM"),
            ("Low", "QQQM"),
            ("Close", "QQQM"),
            ("Volume", "QQQM"),
        ]
    )
    raw = pd.DataFrame(
        [
            [102.0, 105.0, 101.0, 104.0, 0.0],
            [100.0, 101.0, 99.0, 100.5, 5000.0],
            [np.nan, 102.0, 98.0, 101.0, 3000.0],
            [103.0, 106.0, -1.0, 105.0, 1000.0],
        ],
        index=dates,
        columns=cols,
    )

    clean, dropped, zero_vol = normalize_ohlcv(raw, "QQQM")
    assert dropped == 2
    assert zero_vol == 1
    assert list(clean.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert clean.index.tz is None
    assert clean.index.is_monotonic_increasing
    assert len(clean) == 2


def test_normalize_ohlcv_handles_ticker_first_multiindex_and_empty() -> None:
    dates = pd.date_range("2026-01-01", periods=2, freq="B")
    cols = pd.MultiIndex.from_tuples(
        [
            ("069500.KS", "open"),
            ("069500.KS", "high"),
            ("069500.KS", "low"),
            ("069500.KS", "close"),
            ("069500.KS", "volume"),
        ]
    )
    raw = pd.DataFrame(
        [[100, 102, 99, 101, 10], [101, 103, 100, 102, 20]],
        index=dates,
        columns=cols,
    )
    clean, dropped, zero_vol = normalize_ohlcv(raw, "069500.KS")
    assert dropped == 0
    assert zero_vol == 0
    assert list(clean.columns) == ["Open", "High", "Low", "Close", "Volume"]

    with pytest.raises(ValueError, match="No market data"):
        normalize_ohlcv(pd.DataFrame(), "QQQM")


def test_yfinance_provider_retries_on_transient_error() -> None:
    dates = pd.date_range("2026-01-01", periods=3, freq="B")
    sample = pd.DataFrame(
        {
            "Open": [10.0, 11.0, 12.0],
            "High": [11.0, 12.0, 13.0],
            "Low": [9.5, 10.5, 11.5],
            "Close": [10.5, 11.5, 12.5],
            "Volume": [100, 200, 300],
        },
        index=dates,
    )
    calls = {"count": 0}

    def flaky_downloader(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ConnectionError("temporary failure")
        return sample

    provider = YFinanceProvider(max_retries=1, retry_delay=0.0, downloader=flaky_downloader)
    md = provider.fetch("SPY", "2026-01-01", "2026-01-10", "1d")
    assert calls["count"] == 2
    assert md.total_bars == 3
    assert md.start_date == "2026-01-01"
