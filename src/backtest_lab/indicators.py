"""Pure pandas/numpy technical indicators (no external C/TA-Lib dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_sma(close: pd.Series, period: int) -> pd.Series:
    """Compute Simple Moving Average (SMA)."""
    if period < 1:
        raise ValueError("SMA period must be >= 1.")
    return close.astype(float).rolling(window=period, min_periods=period).mean()


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute Wilder's Average True Range (ATR)."""
    if period < 1:
        raise ValueError("ATR period must be >= 1.")

    h = high.astype(float)
    low_s = low.astype(float)
    c = close.astype(float)
    prev_c = c.shift(1)

    tr1 = h - low_s
    tr2 = (h - prev_c).abs()
    tr3 = (low_s - prev_c).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's Relative Strength Index (RSI)."""
    if period < 1:
        raise ValueError("RSI period must be >= 1.")

    series = close.astype(float)
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rsi = pd.Series(np.nan, index=series.index, dtype=float)
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    loss_zero = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    gain_zero = valid & (avg_gain == 0.0) & (avg_loss > 0.0)
    normal = valid & (avg_gain > 0.0) & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[loss_zero] = 100.0
    rsi.loc[gain_zero] = 0.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute MACD line, signal line, and histogram."""
    if fast < 1 or slow < 1 or signal < 1:
        raise ValueError("MACD periods must be >= 1.")
    if fast >= slow:
        raise ValueError("MACD fast period must be strictly less than slow period.")

    series = close.astype(float)
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute Bollinger Bands (middle SMA, upper band, lower band)."""
    if period < 1:
        raise ValueError("Bollinger Band period must be >= 1.")
    if std_dev <= 0:
        raise ValueError("Bollinger Band std_dev must be > 0.")

    series = close.astype(float)
    middle = series.rolling(window=period, min_periods=period).mean()
    std = series.rolling(window=period, min_periods=period).std(ddof=0)
    upper = middle + (std_dev * std)
    lower = middle - (std_dev * std)
    return middle, upper, lower
