"""Shared synthetic OHLCV fixtures for offline unit tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def synthetic_ohlcv() -> pd.DataFrame:
    """Create deterministic 90-bar oscillating OHLCV data with dips and rallies."""
    dates = pd.date_range("2025-01-01", periods=90, freq="B")
    idx = np.arange(90, dtype=float)
    closes = 100.0 + 12.0 * np.sin(idx / 5.0) + 0.15 * idx
    opens = np.roll(closes, 1)
    opens[0] = closes[0] * 0.995
    highs = np.maximum(opens, closes) * 1.015
    lows = np.minimum(opens, closes) * 0.985
    volumes = 100_000.0 + 10_000.0 * np.cos(idx / 3.0)
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
        },
        index=dates,
    )
