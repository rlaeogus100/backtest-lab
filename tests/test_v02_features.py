"""Offline unit tests for v0.2 strategy, engine, metrics, and experiment features."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import backtest_lab.engine as engine_mod
from backtest_lab.cli import main
from backtest_lab.data import MarketData
from backtest_lab.engine import ExecutionConfig, run_backtest
from backtest_lab.experiment import (
    load_experiment_suite,
    run_experiment_suite,
    write_experiment_reports,
)
from backtest_lab.indicators import compute_atr, compute_sma
from backtest_lab.report import HANDOFF_PROMPT
from backtest_lab.strategy import StrategyConfig, generate_signals


def _mock_signals_df(rows: list[tuple[float, float, float, float, bool, bool]]) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=len(rows), freq="B")
    df = pd.DataFrame(
        rows,
        columns=["Open", "High", "Low", "Close", "entry_signal", "exit_signal"],
    )
    df["Volume"] = 1000.0
    df.index = dates
    return df


def test_sma_and_atr_calculations() -> None:
    close = pd.Series([10.0, 12.0, 14.0, 16.0, 18.0])
    sma = compute_sma(close, period=3)
    assert sma.iloc[:2].isna().all()
    assert sma.iloc[2] == pytest.approx(12.0)
    assert sma.iloc[4] == pytest.approx(16.0)

    high = pd.Series([11.0, 13.0, 15.0, 17.0, 19.0])
    low = pd.Series([9.0, 11.0, 13.0, 15.0, 17.0])
    atr = compute_atr(high, low, close, period=3)
    assert atr.iloc[:2].isna().all()
    assert atr.iloc[2] > 0.0


def test_v02_signal_modes_and_benchmark_filter() -> None:
    dates = pd.date_range("2025-01-01", periods=35, freq="B")
    df = pd.DataFrame(
        {
            "Open": [100.0 + i for i in range(35)],
            "High": [102.0 + i for i in range(35)],
            "Low": [99.0 + i for i in range(35)],
            "Close": [101.0 + i for i in range(35)],
            "Volume": [10_000.0] * 35,
        },
        index=dates,
    )
    # Downtrending benchmark keeps Benchmark_OK False at the end
    bm_df = pd.DataFrame(
        {
            "Open": [200.0 - i for i in range(35)],
            "High": [201.0 - i for i in range(35)],
            "Low": [199.0 - i for i in range(35)],
            "Close": [200.0 - i for i in range(35)],
            "Volume": [10_000.0] * 35,
        },
        index=dates,
    )

    cfg = StrategyConfig(
        use_ma=True,
        ma_fast=5,
        ma_slow=20,
        ma_mode="close_and_cross",
        use_rsi=True,
        rsi_oversold=45.0,
        rsi_overbought=65.0,
        rsi_mode="band",
        use_macd=True,
        macd_mode="hist_pos",
        entry_mode="any",
        use_indicator_exit=False,
        use_benchmark_filter=True,
        benchmark_ma_period=5,
    )
    sig = generate_signals(df, cfg, benchmark_df=bm_df)
    assert not sig["entry_signal"].any()
    assert not sig["exit_signal"].any()

    with pytest.raises(ValueError, match="benchmark_df"):
        generate_signals(df, cfg, benchmark_df=None)


def test_partial_tp_and_trailing_floor_and_position_aggregation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bar 0: signal BUY -> Bar 1 Open=100, buy 10 shares
    # Bar 2: High=107 hits +6% partial TP (106) -> sells 5 shares, activates trailing
    # Bar 3: Low=102 hits trailing floor +2.5% (102.5) -> sells remaining 5 shares
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.0, 99.0, True, False),
            (100.0, 101.0, 99.0, 100.5, False, False),
            (101.0, 107.0, 100.5, 106.0, False, False),
            (105.0, 105.5, 102.0, 102.5, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg, benchmark_df=None: mock_df)

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.04,
        take_profit_pct=None,
        partial_tp_pct=0.06,
        partial_tp_ratio=0.5,
        trailing_stop_pct=0.05,
        trailing_floor_pct=0.025,
        trailing_activate_on_partial=True,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        currency="USD",
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
        allow_fractional=False,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert len(res.trades) == 2
    assert res.trades[0].exit_reason == "partial_tp"
    assert res.trades[0].shares == pytest.approx(5.0)
    assert res.trades[1].exit_reason == "trailing_floor"
    assert res.trades[1].exit_price == pytest.approx(102.5)
    assert res.metrics.num_trades == 1
    assert res.metrics.partial_tp_count == 1
    assert res.metrics.exposure_pct + res.metrics.avg_cash_ratio_pct == pytest.approx(100.0)


def test_partial_tp_single_share_activates_trailing_without_partial_sell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.0, 99.0, True, False),
            (100.0, 101.0, 99.0, 100.0, False, False),
            (101.0, 108.0, 100.5, 107.0, False, False),
            (107.0, 107.5, 104.0, 104.5, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg, benchmark_df=None: mock_df)

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.05,
        take_profit_pct=None,
        partial_tp_pct=0.06,
        partial_tp_ratio=0.5,
        trailing_stop_pct=0.02,
        trailing_floor_pct=0.025,
        trailing_activate_on_partial=True,
        max_hold_days=2,
        pause_max_hold_on_trailing=True,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=150.0,
        currency="USD",
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
        allow_fractional=False,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert res.metrics.partial_tp_count == 0
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "trailing_stop"


def test_max_hold_days_exits_when_trailing_inactive(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.0, 99.0, True, False),
            (100.0, 101.0, 99.0, 100.0, False, False),
            (100.0, 101.0, 99.0, 100.5, False, False),
            (100.5, 101.5, 99.5, 101.0, False, False),
            (101.0, 102.0, 100.0, 101.5, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg, benchmark_df=None: mock_df)

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.05,
        take_profit_pct=None,
        partial_tp_pct=0.06,
        trailing_stop_pct=0.02,
        trailing_activate_on_partial=True,
        max_hold_days=3,
        pause_max_hold_on_trailing=True,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "max_hold"
    assert res.trades[0].bars_held == 3
    assert res.metrics.avg_bars_held == pytest.approx(3.0)


def test_scale_in_recalculates_avg_entry_for_stop_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bar 1: Open=100, 50% budget (500) -> 5 shares @ 100
    # Bar 2: Low=97.5 triggers -2% scale-in (98) -> remaining 500 buys 5 shares @ 98 -> avg=99.0
    # Bar 3: Low=94.5 hits 4% SL from avg 99.0 (= 95.04)
    mock_df = _mock_signals_df(
        [
            (99.0, 100.0, 98.5, 99.0, True, False),
            (100.0, 101.0, 99.0, 100.0, False, False),
            (99.5, 100.0, 97.5, 98.5, False, False),
            (98.5, 99.0, 94.5, 95.0, False, False),
        ]
    )
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg, benchmark_df=None: mock_df)

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.04,
        take_profit_pct=None,
        scale_in_enabled=True,
        initial_entry_ratio=0.5,
        scale_in_drop_pct=0.02,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_backtest(mock_df[["Open", "High", "Low", "Close", "Volume"]], strat, exec_cfg)
    assert res.metrics.scale_in_count == 1
    assert len(res.trades) == 1
    assert res.trades[0].exit_reason == "stop_loss"
    assert res.trades[0].shares == pytest.approx(10.0)
    assert res.trades[0].exit_price == pytest.approx(99.0 * 0.96)


def test_atr_exits_and_eval_window_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_df = _mock_signals_df(
        [
            (99.0, 101.0, 98.0, 100.0, False, False),
            (100.0, 102.0, 99.0, 100.0, True, False),
            (100.0, 101.0, 96.0, 97.0, False, False),
        ]
    )
    mock_df["ATR"] = [2.0, 2.5, 3.0]
    monkeypatch.setattr(engine_mod, "generate_signals", lambda df, cfg, benchmark_df=None: mock_df)

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=None,
        take_profit_pct=None,
        sl_atr_mult=1.2,
    )
    exec_cfg = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    # Eval starts at bar 1 -> prior bar ATR (2.0) is preserved via shift(1) before slicing
    res = run_backtest(
        mock_df[["Open", "High", "Low", "Close", "Volume"]],
        strat,
        exec_cfg,
        eval_start="2025-01-02",
        eval_end="2025-01-03",
    )
    assert len(res.trades) == 1
    # Entry at bar 2 (2025-01-03) uses prior bar ATR (2.5) -> SL = 100 - 1.2 * 2.5 = 97.0
    assert res.trades[0].exit_reason == "stop_loss"
    assert res.trades[0].exit_price == pytest.approx(97.0)


def test_experiment_suite_end_to_end_and_real_configs(
    tmp_path: Path,
    synthetic_ohlcv: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    us_suite = load_experiment_suite(Path("configs/us_v02_experiment.json"))
    kr_suite = load_experiment_suite(Path("configs/kr_v02_experiment.json"))
    assert len(us_suite.tickers) == 6
    assert len(kr_suite.tickers) == 7
    assert kr_suite.benchmark_ticker == "^KS11"
    k2_group = next(g for g in kr_suite.groups if g.name.startswith("K2"))
    assert len(k2_group.strategies) == 4
    for strat in k2_group.strategies:
        assert strat.scale_in_enabled is False
        assert strat.stop_loss_pct == pytest.approx(0.04)

    class _FakeProvider:
        def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
            return MarketData(
                ticker=ticker,
                interval=interval,
                df=synthetic_ohlcv,
                missing_rows_dropped=0,
                zero_volume_rows=0,
                start_date=synthetic_ohlcv.index[0].strftime("%Y-%m-%d"),
                end_date=synthetic_ohlcv.index[-1].strftime("%Y-%m-%d"),
                total_bars=len(synthetic_ohlcv),
            )

    exp_cfg = {
        "name": "Test Suite",
        "market": "kr",
        "benchmark_ticker": "^KS11",
        "tickers": ["005930.KS", "000660.KS"],
        "fetch_start": "2025-01-01",
        "fetch_end": "2025-05-10",
        "periods": [
            {"name": "전체", "start": "2025-02-01", "end": "2025-05-06"},
            {"name": "전반", "start": "2025-02-01", "end": "2025-03-20"},
        ],
        "groups": [
            {
                "name": "G1",
                "description": "Filter test",
                "strategies": [
                    {
                        "name": "S_OFF",
                        "use_ma": True,
                        "use_rsi": False,
                        "use_macd": False,
                        "use_benchmark_filter": False,
                    },
                    {
                        "name": "S_ON",
                        "use_ma": True,
                        "use_rsi": False,
                        "use_macd": False,
                        "use_benchmark_filter": True,
                    },
                ],
            }
        ],
    }
    cfg_path = tmp_path / "exp.json"
    cfg_path.write_text(json.dumps(exp_cfg), encoding="utf-8")
    loaded = load_experiment_suite(cfg_path)
    result = run_experiment_suite(loaded, provider=_FakeProvider())
    assert len(result["groups"][0]["periods"]) == 2

    out_html_hint = tmp_path / "out" / "mock_exp.html"
    exit_code = main(
        ["--experiment", str(cfg_path), "--output", str(out_html_hint)],
        provider=_FakeProvider(),
    )
    assert exit_code == 0
    md_path = tmp_path / "out" / "mock_exp_summary.md"
    json_path = tmp_path / "out" / "mock_exp_summary.json"
    assert md_path.exists() and json_path.exists()

    md_text = md_path.read_text(encoding="utf-8")
    assert "Exposure %" in md_text
    assert "현금유휴%" in md_text
    assert "평균보유일" in md_text
    assert "스킵(0주)" in md_text
    assert HANDOFF_PROMPT in md_text

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["handoff_prompt"] == HANDOFF_PROMPT
    assert "AI summary" in capsys.readouterr().out

    # Direct write_experiment_reports smoke check
    md2, json2 = write_experiment_reports(result, tmp_path / "direct", "demo")
    assert md2.exists() and json2.exists()
