"""Tests for CLI parsing, grid expansion, and end-to-end execution with mocked provider."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from backtest_lab.cli import expand_strategy_configs, main
from backtest_lab.data import MarketData


class _FakeProvider:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df
        self.called = 0

    def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
        self.called += 1
        return MarketData(
            ticker=ticker,
            interval=interval,
            df=self.df,
            missing_rows_dropped=0,
            zero_volume_rows=0,
            start_date=self.df.index[0].strftime("%Y-%m-%d"),
            end_date=self.df.index[-1].strftime("%Y-%m-%d"),
            total_bars=len(self.df),
        )


def test_expand_strategy_configs_skips_invalid_pairs() -> None:
    configs, skipped = expand_strategy_configs(
        {
            "use_rsi": [True],
            "use_macd": [False],
            "rsi_oversold": [30.0, 75.0],
            "rsi_overbought": [70.0],
        }
    )
    assert len(configs) == 1
    assert skipped == 1


def test_cli_fail_fast_on_max_combinations(
    synthetic_ohlcv: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = _FakeProvider(synthetic_ohlcv)
    code = main(
        [
            "--ticker",
            "QQQM",
            "--start",
            "2025-01-01",
            "--end",
            "2025-06-01",
            "--rsi-oversold",
            "25",
            "30",
            "35",
            "--stop-loss",
            "0.03",
            "0.05",
            "--max-combinations",
            "3",
        ],
        provider=provider,
    )
    assert code == 1
    assert provider.called == 0
    assert "max-combinations" in capsys.readouterr().err


def test_cli_end_to_end_creates_report_and_summaries(
    tmp_path: Path,
    synthetic_ohlcv: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = _FakeProvider(synthetic_ohlcv)
    out_html = tmp_path / "out" / "qqqm.html"
    code = main(
        [
            "--config",
            "configs/us_sample.json",
            "--output",
            str(out_html),
            "--stop-loss",
            "0.04",
            "--take-profit",
            "0.08",
            "--trailing-stop",
            "none",
        ],
        provider=provider,
    )
    assert code == 0
    assert provider.called == 1
    assert out_html.exists()
    assert (tmp_path / "out" / "qqqm_summary.md").exists()
    assert (tmp_path / "out" / "qqqm_summary.json").exists()
    stdout = capsys.readouterr().out
    assert "AI summary" in stdout
