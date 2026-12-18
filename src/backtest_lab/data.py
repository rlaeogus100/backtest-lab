"""Public market data fetching and OHLCV normalization."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

import pandas as pd
import yfinance as yf

MARKET_PRESETS: dict[str, dict[str, Any]] = {
    "kr": {
        "currency": "KRW",
        "commission_pct": 0.00015,
        "sell_tax_pct": 0.0018,
        "slippage_pct": 0.0005,
        "default_capital": 1_000_000.0,
    },
    "us": {
        "currency": "USD",
        "commission_pct": 0.0009,
        "sell_tax_pct": 0.0,
        "slippage_pct": 0.0005,
        "default_capital": 700.0,
    },
}

INTRADAY_MAX_DAYS: dict[str, int] = {
    "1m": 7,
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "60m": 730,
    "90m": 60,
    "1h": 730,
}

SUPPORTED_INTERVALS: set[str] = set(INTRADAY_MAX_DAYS) | {"1d", "5d", "1wk", "1mo"}

_CANONICAL_COLUMNS = {
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "volume": "Volume",
}
_REQUIRED_OHLC = ("Open", "High", "Low", "Close")


@dataclass(frozen=True)
class MarketData:
    """Normalized OHLCV dataset and basic data-quality metadata."""

    ticker: str
    interval: str
    df: pd.DataFrame
    missing_rows_dropped: int
    zero_volume_rows: int
    start_date: str
    end_date: str
    total_bars: int


class MarketDataProvider(Protocol):
    """Protocol for stateless market data providers."""

    def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
        """Fetch and normalize OHLCV data for a ticker and date range."""
        ...


def infer_market(ticker: str) -> str:
    """Infer market ('kr' or 'us') from ticker suffix."""
    upper = ticker.strip().upper()
    if upper.endswith((".KS", ".KQ")):
        return "kr"
    return "us"


def validate_interval_range(start: str, end: str, interval: str) -> None:
    """Validate ISO dates, interval support, and yfinance intraday history limits."""
    if interval not in SUPPORTED_INTERVALS:
        supported = ", ".join(sorted(SUPPORTED_INTERVALS))
        raise ValueError(f"Unsupported interval '{interval}'. Supported: {supported}")

    try:
        start_dt = datetime.strptime(start, "%Y-%m-%d")
        end_dt = datetime.strptime(end, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError("start and end must be valid ISO dates (YYYY-MM-DD).") from exc

    if start_dt >= end_dt:
        raise ValueError(f"start ({start}) must be earlier than end ({end}).")

    max_days = INTRADAY_MAX_DAYS.get(interval)
    if max_days is not None:
        span_days = (end_dt - start_dt).days
        if span_days > max_days:
            raise ValueError(
                f"Interval '{interval}' supports at most {max_days} days in yfinance "
                f"(requested {span_days} days). Use '1d' for multi-year backtests."
            )


def _extract_single_ticker_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Handle yfinance MultiIndex columns in either (Price, Ticker) or (Ticker, Price) order."""
    if not isinstance(raw.columns, pd.MultiIndex):
        return raw.copy()

    ohlc_keys = {"open", "high", "low", "close"}
    lvl0 = {str(col).strip().lower() for col in raw.columns.get_level_values(0)}
    lvl1 = {str(col).strip().lower() for col in raw.columns.get_level_values(1)}

    if lvl0 & ohlc_keys:
        price_level = 0
        ticker_level = 1
    elif lvl1 & ohlc_keys:
        price_level = 1
        ticker_level = 0
    else:
        raise ValueError("MultiIndex columns do not contain OHLC fields.")

    available_tickers = list(dict.fromkeys(raw.columns.get_level_values(ticker_level)))
    target = next(
        (t for t in available_tickers if str(t).strip().upper() == ticker.strip().upper()),
        available_tickers[0],
    )
    sliced = raw.xs(target, axis=1, level=ticker_level)
    if isinstance(sliced.columns, pd.MultiIndex):
        sliced.columns = sliced.columns.get_level_values(price_level)
    return sliced.copy()


def normalize_ohlcv(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, int, int]:
    """Normalize raw OHLCV data, drop invalid bars, and count data quality anomalies."""
    if raw is None or raw.empty:
        raise ValueError(f"No market data returned for '{ticker}'.")

    df = _extract_single_ticker_frame(raw, ticker)

    rename_map: dict[Any, str] = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in _CANONICAL_COLUMNS and _CANONICAL_COLUMNS[key] not in rename_map.values():
            rename_map[col] = _CANONICAL_COLUMNS[key]

    df = df.rename(columns=rename_map)
    missing_cols = [col for col in _REQUIRED_OHLC if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required OHLC columns for '{ticker}': {missing_cols}")

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]

    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    valid_ohlc = df[list(_REQUIRED_OHLC)].notna().all(axis=1) & (df[list(_REQUIRED_OHLC)] > 0).all(
        axis=1
    )
    missing_rows_dropped = int((~valid_ohlc).sum())
    df = df.loc[valid_ohlc].copy()

    if df.empty:
        raise ValueError(f"All OHLCV rows were invalid or empty for '{ticker}'.")

    df["Volume"] = df["Volume"].fillna(0.0)
    zero_volume_rows = int((df["Volume"] <= 0).sum())

    return df.astype(float), missing_rows_dropped, zero_volume_rows


class YFinanceProvider:
    """Stateless Yahoo Finance market data provider with retry and normalization."""

    def __init__(
        self,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        timeout: int = 15,
        auto_adjust: bool = True,
        downloader: Callable[..., pd.DataFrame] | None = None,
    ) -> None:
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.timeout = timeout
        self.auto_adjust = auto_adjust
        self._downloader = downloader or yf.download

    def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
        """Fetch OHLCV data for a single ticker with exponential backoff retries."""
        clean_ticker = ticker.strip()
        if not clean_ticker:
            raise ValueError("ticker must not be empty.")

        validate_interval_range(start, end, interval)

        last_exc: Exception | None = None
        raw: pd.DataFrame | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self._downloader(
                    clean_ticker,
                    start=start,
                    end=end,
                    interval=interval,
                    auto_adjust=self.auto_adjust,
                    progress=False,
                    timeout=self.timeout,
                )
                break
            except ValueError:
                raise
            except Exception as exc:  # pragma: no cover - defensive around network errors
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * (2**attempt))

        if raw is None:
            raise RuntimeError(
                f"Failed to download market data for '{clean_ticker}' after "
                f"{self.max_retries + 1} attempts: {last_exc}"
            ) from last_exc

        df, dropped, zero_vol = normalize_ohlcv(raw, clean_ticker)
        return MarketData(
            ticker=clean_ticker,
            interval=interval,
            df=df,
            missing_rows_dropped=dropped,
            zero_volume_rows=zero_vol,
            start_date=df.index[0].strftime("%Y-%m-%d"),
            end_date=df.index[-1].strftime("%Y-%m-%d"),
            total_bars=len(df),
        )


def fetch_ohlcv(
    ticker: str,
    start: str,
    end: str,
    interval: str = "1d",
    provider: MarketDataProvider | None = None,
) -> MarketData:
    """Convenience helper to fetch normalized market data."""
    active_provider = provider or YFinanceProvider()
    return active_provider.fetch(ticker=ticker, start=start, end=end, interval=interval)
