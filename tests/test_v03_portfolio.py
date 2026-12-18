"""Offline unit tests for v0.3 shared-pool portfolio rotation and experiment runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import backtest_lab.portfolio as portfolio_mod
from backtest_lab.cli import main
from backtest_lab.data import MarketData
from backtest_lab.metrics import compute_buy_and_hold, compute_metrics
from backtest_lab.portfolio import (
    PortfolioExecutionConfig,
    compute_equal_weight_buy_and_hold,
    run_portfolio_backtest,
)
from backtest_lab.portfolio_experiment import load_portfolio_suite
from backtest_lab.report import HANDOFF_PROMPT
from backtest_lab.strategy import StrategyConfig, generate_signals


def _make_ohlcv(closes: list[float], start: str = "2025-01-01") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(closes), freq="B")
    c = np.asarray(closes, dtype=float)
    o = np.roll(c, 1)
    o[0] = c[0]
    h = np.maximum(o, c) * 1.01
    low = np.minimum(o, c) * 0.99
    return pd.DataFrame(
        {"Open": o, "High": h, "Low": low, "Close": c, "Volume": np.full(len(c), 10_000.0)},
        index=dates,
    )


def test_momentum_ranking_and_zero_share_skip_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3 tickers, max_slots=1, initial_capital=1500
    # T_EXPENSIVE has highest 20d momentum, Open=2000 (> 1500) -> skipped without consuming slot!
    # T_FAST has 2nd highest momentum -> gets the slot!
    # T_SLOW has lowest momentum -> left out.
    dates = pd.date_range("2025-01-01", periods=25, freq="B")

    def make_sig_df(open_px: float, closes: list[float], buy_bar: int) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "Open": [open_px] * len(dates),
                "High": [open_px * 1.01] * len(dates),
                "Low": [open_px * 0.99] * len(dates),
                "Close": closes,
                "Volume": [1000.0] * len(dates),
                "entry_signal": [i == buy_bar for i in range(len(dates))],
                "exit_signal": [False] * len(dates),
            },
            index=dates,
        )
        return df

    c_exp = [100.0] * 21 + [150.0, 150.0, 150.0, 150.0]  # +50% 20d mom at bar 21
    c_fast = [100.0] * 21 + [130.0, 130.0, 130.0, 130.0]  # +30% 20d mom at bar 21
    c_slow = [100.0] * 21 + [110.0, 110.0, 110.0, 110.0]  # +10% 20d mom at bar 21

    sig_map = {
        "T_EXP": make_sig_df(2000.0, c_exp, buy_bar=21),
        "T_FAST": make_sig_df(100.0, c_fast, buy_bar=21),
        "T_SLOW": make_sig_df(100.0, c_slow, buy_bar=21),
    }
    monkeypatch.setattr(
        portfolio_mod,
        "generate_signals",
        lambda df, cfg, benchmark_df=None: sig_map[df.attrs["name"]].copy(),
    )

    data_map = {}
    for k, s_df in sig_map.items():
        base = s_df[["Open", "High", "Low", "Close", "Volume"]].copy()
        base.attrs["name"] = k
        data_map[k] = base

    strat = StrategyConfig(use_ma=True, use_rsi=False, use_macd=False, use_indicator_exit=False)
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=1,
        momentum_period=20,
        commission_pct=0.0,
        slippage_pct=0.0,
        allow_fractional=False,
    )
    res = run_portfolio_backtest(data_map, strat, exec_cfg)
    assert res.skipped_by_ticker["T_EXP"] == 1
    assert res.trades_by_ticker["T_EXP"] == 0
    assert res.trades_by_ticker["T_FAST"] == 1
    assert res.trades_by_ticker["T_SLOW"] == 0


def test_gap_down_open_fill_for_stop_loss_and_scale_in_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Bar 0: signal BUY -> Bar 1 Open=100, slot_budget=1000, scale_in 50% -> 5 shares @ 100,
    # reserved_cash=500 (so T2 cannot steal the reserved 500 on Bar 1!)
    # Bar 2: T1 gaps down to Open=80 (below -2% scale-in 98 AND below -4% SL 96) -> SL hits at
    # Open=80 (gap-realistic!), NOT 96!
    dates = pd.date_range("2025-01-01", periods=4, freq="B")
    t1_sig = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 80.0, 100.0],
            "High": [101.0, 101.0, 82.0, 101.0],
            "Low": [99.0, 99.0, 79.0, 99.0],
            "Close": [100.0, 100.0, 81.0, 100.0],
            "Volume": [1000.0] * 4,
            "entry_signal": [True, False, False, False],
            "exit_signal": [False] * 4,
        },
        index=dates,
    )
    t2_sig = pd.DataFrame(
        {
            "Open": [600.0, 600.0, 600.0, 600.0],
            "High": [601.0, 601.0, 601.0, 601.0],
            "Low": [599.0, 599.0, 599.0, 599.0],
            "Close": [600.0, 600.0, 600.0, 600.0],
            "Volume": [1000.0] * 4,
            "entry_signal": [False, True, False, False],
            "exit_signal": [False] * 4,
        },
        index=dates,
    )
    sig_map = {"T1": t1_sig, "T2": t2_sig}
    monkeypatch.setattr(
        portfolio_mod,
        "generate_signals",
        lambda df, cfg, benchmark_df=None: sig_map[df.attrs["name"]].copy(),
    )

    data_map = {}
    for k, s_df in sig_map.items():
        base = s_df[["Open", "High", "Low", "Close", "Volume"]].copy()
        base.attrs["name"] = k
        data_map[k] = base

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
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=2000.0,
        max_slots=2,
        momentum_period=1,
        commission_pct=0.0,
        slippage_pct=0.0,
        allow_fractional=False,
    )
    res = run_portfolio_backtest(data_map, strat, exec_cfg)
    # On Bar 1: T1 bought 5 shares ($500) + reserved $500 = $1000 slot; remaining free_cash=$1000
    # So T2's 50% entry budget is $500 (< $600 Open) -> skipped (reserved cash protected!),
    # and T1 stops out at gap Open=80
    t1_trade = next(t for t in res.trades if t.ticker == "T1")
    assert t1_trade.exit_reason == "stop_loss"
    assert t1_trade.exit_price == pytest.approx(80.0)
    assert res.skipped_by_ticker["T2"] == 1
    assert res.trades_by_ticker["T2"] == 0


def test_scale_in_gap_down_open_fill(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bar 1: Open=100, 50% entry -> 5 shares @ 100, reserved=500
    # Bar 2: Open=97 (< -2% trigger 98, > -10% SL 90) -> scale-in fills at Open=97 (gap realistic)
    dates = pd.date_range("2025-01-01", periods=4, freq="B")
    t1_sig = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 97.0, 98.0],
            "High": [101.0, 101.0, 98.0, 99.0],
            "Low": [99.0, 99.0, 96.5, 97.5],
            "Close": [100.0, 100.0, 97.5, 98.0],
            "Volume": [1000.0] * 4,
            "entry_signal": [True, False, False, False],
            "exit_signal": [False] * 4,
        },
        index=dates,
    )
    t1_sig.attrs["name"] = "T1"
    monkeypatch.setattr(
        portfolio_mod,
        "generate_signals",
        lambda df, cfg, benchmark_df=None: t1_sig.copy(),
    )

    strat = StrategyConfig(
        use_ma=True,
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.10,
        take_profit_pct=None,
        scale_in_enabled=True,
        initial_entry_ratio=0.5,
        scale_in_drop_pct=0.02,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1000.0,
        max_slots=1,
        momentum_period=1,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_portfolio_backtest(
        {"T1": t1_sig[["Open", "High", "Low", "Close", "Volume"]]},
        strat,
        exec_cfg,
    )
    assert res.metrics.scale_in_count == 1
    assert len(res.trades) == 1
    assert res.trades[0].shares == pytest.approx(10.0)
    # 5 shares @ 100 + 5 shares @ 97 -> avg = 98.5
    assert res.trades[0].entry_price == pytest.approx(98.5)


def test_p4_indicator_exit_only_before_partial_and_long_ma_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify long_ma_filter blocks entry in downtrend and allows in uptrend
    up = _make_ohlcv([100.0 + i * 1.5 for i in range(60)])
    strat_long = StrategyConfig(
        use_ma=True,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_long_ma_filter=True,
        long_ma_short_period=20,
        long_ma_period=50,
    )
    sig_up = generate_signals(up, strat_long)
    assert sig_up["Long_MA_OK"].iloc[-1]
    assert sig_up["entry_signal"].iloc[-1]
    assert not sig_up["exit_signal"].iloc[-1]

    # Verify P4 ignores indicator exit after partial TP
    dates = pd.date_range("2025-01-01", periods=5, freq="B")
    p4_sig = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 106.5, 107.0],
            "High": [101.0, 101.0, 108.0, 107.5, 108.0],
            "Low": [99.0, 99.0, 99.5, 106.2, 106.5],
            "Close": [100.0, 100.0, 106.5, 107.0, 107.5],
            "Volume": [1000.0] * 5,
            "ATR": [2.0] * 5,
            "entry_signal": [True, False, False, False, False],
            # exit_signal fires on bar 3 AFTER partial TP on bar 2 -> must be ignored!
            "exit_signal": [False, False, False, True, False],
        },
        index=dates,
    )
    monkeypatch.setattr(
        portfolio_mod,
        "generate_signals",
        lambda df, cfg, benchmark_df=None: p4_sig.copy(),
    )

    strat_p4 = StrategyConfig(
        use_ma=True,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=True,
        macd_mode="trend",
        macd_exit_enabled=False,
        use_indicator_exit=True,
        indicator_exit_only_before_partial=True,
        sl_atr_mult=1.5,
        ts_atr_mult=1.0,
        stop_loss_pct=None,
        take_profit_pct=None,
        partial_tp_pct=0.06,
        partial_tp_ratio=0.5,
        trailing_activate_on_partial=True,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1000.0,
        max_slots=1,
        momentum_period=1,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    res = run_portfolio_backtest(
        {"T1": p4_sig[["Open", "High", "Low", "Close", "Volume"]]},
        strat_p4,
        exec_cfg,
    )
    assert [t.exit_reason for t in res.trades] == ["partial_tp", "end_of_data"]


def test_calmar_consecutive_losses_cost_and_equal_weight_bh() -> None:
    @dataclass
    class _PosTrade:
        pnl: float
        return_pct: float
        exit_date: str
        position_id: int
        bars_held: int = 2
        cost_basis: float = 100.0

    dates = pd.date_range("2025-01-01", periods=252, freq="B")
    eq = pd.Series(np.linspace(1000.0, 1200.0, 252), index=dates)
    eq.iloc[100] = 900.0  # 100 -> peak ~1079 -> 900 (~16.6% DD)
    trades = [
        _PosTrade(pnl=-10.0, return_pct=-10.0, exit_date="2025-02-01", position_id=1),
        _PosTrade(pnl=-5.0, return_pct=-5.0, exit_date="2025-02-03", position_id=2),
        _PosTrade(pnl=-8.0, return_pct=-8.0, exit_date="2025-02-05", position_id=3),
        _PosTrade(pnl=30.0, return_pct=30.0, exit_date="2025-02-10", position_id=4),
        _PosTrade(pnl=-2.0, return_pct=-2.0, exit_date="2025-02-12", position_id=5),
    ]
    m = compute_metrics(eq, trades, initial_capital=1000.0, total_cost_amount=12.34)
    assert m.max_consecutive_losses == 3
    assert m.calmar_ratio == pytest.approx(m.cagr_pct / m.mdd_pct)
    assert m.total_cost_amount == pytest.approx(12.34)

    df1 = _make_ohlcv([100.0, 110.0, 120.0])
    df2 = _make_ohlcv([100.0, 100.0, 100.0])
    ew_eq, ew_m = compute_equal_weight_buy_and_hold(
        {"A": df1, "B": df2},
        initial_capital=1000.0,
    )
    assert ew_eq.iloc[-1] == pytest.approx(1100.0)
    assert ew_m.total_return_pct == pytest.approx(10.0)


def test_v03_real_configs_and_portfolio_cli_end_to_end(
    tmp_path: Path,
    synthetic_ohlcv: pd.DataFrame,
    capsys: pytest.CaptureFixture[str],
) -> None:
    us_suite = load_portfolio_suite(Path("configs/us_v03_portfolio.json"))
    kr_suite = load_portfolio_suite(Path("configs/kr_v03_portfolio.json"))
    assert len(us_suite.tickers) == 15
    assert us_suite.execution.initial_capital == pytest.approx(1500.0)
    assert us_suite.execution.max_slots == 3
    assert len(us_suite.periods) == 4
    assert len(kr_suite.tickers) == 7
    assert kr_suite.execution.initial_capital == pytest.approx(1_000_000.0)
    assert kr_suite.execution.max_slots == 2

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

    cfg = {
        "name": "Mock Portfolio",
        "market": "us",
        "regime_benchmark_ticker": "QQQM",
        "include_equal_weight_bh": True,
        "benchmarks": [{"label": "QQQM B&H", "ticker": "QQQM", "allow_fractional": False}],
        "tickers": ["SHOP", "PLTR", "CSCO", "NVDA"],
        "fetch_start": "2025-01-01",
        "fetch_end": "2025-05-10",
        "execution": {"initial_capital": 1500, "currency": "USD", "max_slots": 2},
        "periods": [{"name": "전체", "start": "2025-02-01", "end": "2025-05-06"}],
        "groups": [
            {
                "name": "A",
                "description": "Test group",
                "scenarios": [
                    {
                        "name": "P2_TEST",
                        "use_ma": True,
                        "ma_mode": "close_and_cross",
                        "use_rsi": True,
                        "rsi_oversold": 35,
                        "rsi_overbought": 70,
                        "rsi_mode": "band",
                        "use_macd": False,
                        "use_indicator_exit": False,
                        "stop_loss_pct": 0.05,
                        "take_profit_pct": None,
                        "partial_tp_pct": 0.06,
                        "trailing_stop_pct": 0.02,
                        "trailing_activate_on_partial": True,
                    }
                ],
            }
        ],
    }
    cfg_path = tmp_path / "p.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_hint = tmp_path / "out" / "mock_port.html"
    code = main(
        ["--portfolio", str(cfg_path), "--output", str(out_hint)],
        provider=_FakeProvider(),
    )
    assert code == 0
    md_path = tmp_path / "out" / "mock_port_summary.md"
    json_path = tmp_path / "out" / "mock_port_summary.json"
    assert md_path.exists() and json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    for col in ("칼마", "Exposure %", "현금유휴%", "최대연손", "총비용", "스킵(0주)"):
        assert col in md_text
    assert HANDOFF_PROMPT in md_text
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["handoff_prompt"] == HANDOFF_PROMPT
    assert "AI summary" in capsys.readouterr().out


def test_max_atr_pct_filter_and_weighted_buy_and_hold() -> None:
    dates = pd.date_range("2025-01-01", periods=25, freq="B")
    # High-volatility asset: 10% daily range -> ATR_Pct ~ 0.10 (> 0.05)
    volatile_df = pd.DataFrame(
        {
            "Open": [100.0] * 25,
            "High": [105.0] * 25,
            "Low": [95.0] * 25,
            "Close": [100.0 + i * 0.2 for i in range(25)],
            "Volume": [10_000.0] * 25,
        },
        index=dates,
    )
    cfg_tight = StrategyConfig(
        use_ma=True,
        ma_fast=5,
        ma_slow=10,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        max_atr_pct=0.05,
    )
    sig_tight = generate_signals(volatile_df, cfg_tight)
    assert "ATR_Pct" in sig_tight.columns
    assert not sig_tight["entry_signal"].any()

    cfg_loose = StrategyConfig(
        use_ma=True,
        ma_fast=5,
        ma_slow=10,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        max_atr_pct=0.15,
    )
    sig_loose = generate_signals(volatile_df, cfg_loose)
    assert sig_loose["entry_signal"].any()

    # Weighted Buy & Hold (40% invested + 60% cash) on clean +50% rally -> +20% portfolio return
    rally_df = _make_ohlcv([100.0, 125.0, 150.0])
    eq, metrics = compute_buy_and_hold(
        rally_df,
        initial_capital=1000.0,
        allow_fractional=True,
        invest_ratio=0.4,
    )
    assert eq.iloc[-1] == pytest.approx(1200.0)
    assert metrics.total_return_pct == pytest.approx(20.0)
    assert metrics.avg_cash_ratio_pct > 45.0


def test_v04_real_configs_parse(tmp_path: Path) -> None:
    from backtest_lab.portfolio_experiment import write_portfolio_reports

    us_suite = load_portfolio_suite(Path("configs/us_v04_portfolio.json"))
    kr_suite = load_portfolio_suite(Path("configs/kr_v04_portfolio.json"))
    assert len(us_suite.tickers) == 15
    assert len(us_suite.benchmarks) == 4
    assert any(bm.weight == pytest.approx(0.4) for bm in us_suite.benchmarks)
    assert len(us_suite.ai_notes) >= 3
    assert len(kr_suite.ai_notes) >= 3
    g2 = us_suite.groups[1]
    assert [sc.strategy.max_atr_pct for sc in g2.scenarios] == [None, 0.05, 0.06]
    assert len(kr_suite.tickers) == 20
    assert kr_suite.execution.max_slots == 2

    dummy_result = {
        "suite": {
            "name": us_suite.name,
            "market": us_suite.market,
            "tickers": ["AAPL"],
            "regime_benchmark_ticker": "QQQM",
            "fetch_start": "2024-01-01",
            "fetch_end": "2024-02-01",
            "interval": "1d",
            "periods": [{"name": "p1", "start": "2024-01-02", "end": "2024-02-01"}],
        },
        "execution": us_suite.execution.to_dict(),
        "data_quality": {
            "AAPL": {
                "start_date": "2024-01-02",
                "end_date": "2024-02-01",
                "total_bars": 20,
                "missing_rows_dropped": 0,
                "zero_volume_rows": 0,
            }
        },
        "groups": [],
        "ai_notes": us_suite.ai_notes,
        "handoff_prompt": HANDOFF_PROMPT,
    }
    md_path, _ = write_portfolio_reports(dummy_result, tmp_path, "ai_notes_check")
    md_text = md_path.read_text(encoding="utf-8")
    assert "## AI 분석 안내 (자동매매 컨텍스트용)" in md_text
    assert us_suite.ai_notes[0] in md_text
    assert HANDOFF_PROMPT in md_text
