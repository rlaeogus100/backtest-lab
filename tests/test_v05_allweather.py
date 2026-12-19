"""Offline unit tests for v0.5 All-Weather regime overlays."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from backtest_lab.data import MarketData
from backtest_lab.engine import ExecutionConfig, run_backtest
from backtest_lab.portfolio import (
    PortfolioExecutionConfig,
    RegimeOverlayConfig,
    run_portfolio_backtest,
)
from backtest_lab.portfolio_experiment import (
    load_portfolio_suite,
    run_portfolio_suite,
    write_portfolio_reports,
)
from backtest_lab.report import HANDOFF_PROMPT
from backtest_lab.strategy import StrategyConfig


def _make_ohlcv(
    closes: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=len(closes))
    c = pd.Series(closes, index=dates, dtype=float)
    o = pd.Series(opens if opens is not None else closes, index=dates, dtype=float)
    h = pd.Series(
        highs if highs is not None else [max(x, y) * 1.005 for x, y in zip(o, c, strict=True)],
        index=dates,
    )
    lo = pd.Series(
        lows if lows is not None else [min(x, y) * 0.995 for x, y in zip(o, c, strict=True)],
        index=dates,
    )
    return pd.DataFrame(
        {"Open": o, "High": h, "Low": lo, "Close": c, "Volume": 10_000.0},
        index=dates,
    )


def test_overlay_none_matches_default() -> None:
    df_a = _make_ohlcv([100.0 + i * 0.5 for i in range(40)])
    df_b = _make_ohlcv([50.0 + i * 0.3 for i in range(40)])
    bm = _make_ohlcv([100.0 + i * 0.2 for i in range(40)])
    strat = StrategyConfig(
        use_ma=True,
        ma_fast=3,
        ma_slow=5,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        stop_loss_pct=0.05,
        take_profit_pct=0.10,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=2,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    res_default = run_portfolio_backtest(
        {"A": df_a, "B": df_b},
        strat,
        exec_cfg,
        benchmark_df=bm,
    )
    res_none = run_portfolio_backtest(
        {"A": df_a, "B": df_b},
        strat,
        exec_cfg,
        benchmark_df=bm,
        overlay=RegimeOverlayConfig(mode="none"),
    )
    assert res_default.metrics.final_equity == pytest.approx(res_none.metrics.final_equity)
    assert len(res_default.trades) == len(res_none.trades)


def test_v2_three_gear_slot_cap_and_scout_sizing() -> None:
    bm_closes = [
        100.0, 100.0, 100.0, 100.0, 100.0, 100.0,
        96.0, 92.0, 88.0, 84.0, 80.0,
        84.0, 86.0, 87.0,
        95.0, 98.0, 101.0, 103.0, 105.0, 107.0,
    ]
    bm_df = _make_ohlcv(bm_closes)
    data_map = {
        "T1": _make_ohlcv([20.0 + i * 0.5 for i in range(20)]),
        "T2": _make_ohlcv([20.0 + i * 0.4 for i in range(20)]),
        "T3": _make_ohlcv([20.0 + i * 0.3 for i in range(20)]),
    }
    strat = StrategyConfig(
        use_ma=True,
        ma_fast=2,
        ma_slow=4,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.20,
        take_profit_pct=None,
        use_benchmark_filter=False,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=3,
        momentum_period=3,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    overlay = RegimeOverlayConfig(
        mode="three_gear",
        regime_short_ma=3,
        regime_long_ma=6,
        mid_gear_slots=1,
    )
    res = run_portfolio_backtest(data_map, strat, exec_cfg, benchmark_df=bm_df, overlay=overlay)

    first_trade = sorted(res.trades, key=lambda t: t.entry_date)[0]
    first_notional = first_trade.shares * first_trade.entry_price
    # Scout enters at 1/3 of capital (~$500), never 100% all-in
    assert first_notional <= 550.0
    assert len(res.trades) == 3

    bad_strat = StrategyConfig(
        use_ma=True,
        ma_fast=2,
        ma_slow=4,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_benchmark_filter=True,
    )
    with pytest.raises(ValueError, match="use_benchmark_filter=False"):
        run_portfolio_backtest(data_map, bad_strat, exec_cfg, benchmark_df=bm_df, overlay=overlay)


def test_v3_defensive_rotation_fallback_and_regime_exit() -> None:
    bm_closes = (
        [100.0] * 6
        + [85.0, 82.0, 80.0, 78.0, 79.0, 80.0, 81.0, 82.0]
        + [105.0, 108.0, 110.0, 112.0, 114.0, 116.0]
    )
    xle_closes = [50.0] * 5 + [55.0, 58.0, 62.0, 65.0, 68.0, 40.0, 38.0, 37.0] + [36.0] * 7
    xlp_closes = [50.0] * 5 + [52.0, 54.0, 56.0, 58.0, 60.0, 42.0, 40.0, 39.0] + [38.0] * 7
    xlv_closes = [50.0] * 10 + [40.0] * 10
    iaum_closes = [2000.0] * 20
    sgov_closes = [100.0 + i * 0.05 for i in range(20)]

    data_map = {"OFF1": _make_ohlcv([30.0 + i * 0.2 for i in range(20)])}
    overlay_map = {
        "XLE": _make_ohlcv(xle_closes),
        "XLP": _make_ohlcv(xlp_closes),
        "XLV": _make_ohlcv(xlv_closes),
        "IAUM": _make_ohlcv(iaum_closes),
        "SGOV": _make_ohlcv(sgov_closes),
    }
    bm_df = _make_ohlcv(bm_closes)

    strat = StrategyConfig(
        use_ma=True,
        ma_fast=2,
        ma_slow=4,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_benchmark_filter=True,
        benchmark_ma_period=5,
        stop_loss_pct=0.20,
        take_profit_pct=None,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=3,
        momentum_period=3,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    overlay = RegimeOverlayConfig(
        mode="defensive_rotation",
        regime_long_ma=5,
        defensive_tickers=("XLE", "XLP", "XLV", "IAUM", "SGOV"),
        defensive_fallback_ticker="SGOV",
        defensive_max_slots=2,
        defensive_ma_period=5,
    )
    res = run_portfolio_backtest(
        data_map,
        strat,
        exec_cfg,
        benchmark_df=bm_df,
        overlay=overlay,
        overlay_data_map=overlay_map,
    )
    def_trades = [t for t in res.trades if t.mode == "defensive"]
    assert len(def_trades) >= 2
    assert any(
        t.ticker in ("XLE", "XLP") and t.exit_reason == "defensive_rotate" for t in def_trades
    )
    assert any(t.ticker == "SGOV" and t.exit_reason == "regime_exit" for t in def_trades)
    assert "defensive" in res.mode_summary
    assert res.mode_summary["defensive"]["trades"] == len(def_trades)


def test_v4_fear_dip_entry_exit_and_stop_loss() -> None:
    # Flat warmup -> single sharp dip (<8% from entry so SL isn't hit) -> bounce > MA5
    bm_closes = [100.0] * 16 + [97.0, 96.0, 95.5, 96.5, 99.0, 102.0, 103.0]
    bm_df = _make_ohlcv(bm_closes)
    data_map = {"OFF1": _make_ohlcv([100.0 - i * 0.5 for i in range(len(bm_closes))])}
    strat = StrategyConfig(
        use_ma=True,
        ma_fast=3,
        ma_slow=6,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_benchmark_filter=True,
        benchmark_ma_period=10,
        stop_loss_pct=0.10,
        take_profit_pct=None,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=3,
        momentum_period=3,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    overlay = RegimeOverlayConfig(
        mode="fear_dip",
        regime_long_ma=10,
        fear_ticker="QQQM",
        fear_rsi_period=14,
        fear_rsi_entry=30.0,
        fear_rsi_exit=50.0,
        fear_exit_ma_period=5,
        fear_cash_ratio=0.5,
        fear_stop_loss_pct=0.08,
    )
    res_sig = run_portfolio_backtest(
        data_map,
        strat,
        exec_cfg,
        benchmark_df=bm_df,
        overlay=overlay,
        overlay_data_map={"QQQM": bm_df},
    )
    fear_trades = [t for t in res_sig.trades if t.mode == "fear"]
    assert len(fear_trades) == 1
    assert fear_trades[0].exit_reason == "fear_signal"
    assert fear_trades[0].shares * fear_trades[0].entry_price <= 760.0

    # Scenario B: QQQM keeps crashing after fear entry -> triggers gap-down fear_stop_loss (-8%)
    crash_closes = [100.0] * 16 + [97.0, 96.0, 85.0]
    crash_df = _make_ohlcv(crash_closes, opens=crash_closes)
    off_crash = _make_ohlcv([100.0 - i * 0.5 for i in range(len(crash_closes))])
    res_sl = run_portfolio_backtest(
        {"OFF1": off_crash},
        strat,
        exec_cfg,
        benchmark_df=crash_df,
        overlay=overlay,
        overlay_data_map={"QQQM": crash_df},
    )
    sl_trades = [t for t in res_sl.trades if t.mode == "fear"]
    assert len(sl_trades) == 1
    assert sl_trades[0].exit_reason == "fear_stop_loss"


def test_v05_config_and_mode_summary_report(tmp_path: Path) -> None:
    suite = load_portfolio_suite(Path("configs/us_v05_allweather.json"))
    assert len(suite.groups) == 1
    scenarios = suite.groups[0].scenarios
    assert [s.name for s in scenarios] == [
        "P4_레짐OFF",
        "V1_현금대기",
        "V2_3단기어",
        "V3_방어자산로테이션",
        "V4_공포장_과매도줍기",
    ]
    assert scenarios[2].overlay is not None and scenarios[2].overlay.mode == "three_gear"
    assert scenarios[3].overlay is not None
    assert scenarios[3].overlay.defensive_fallback_ticker == "SGOV"
    assert scenarios[4].overlay is not None and scenarios[4].overlay.fear_ticker == "QQQM"

    class FakeProvider:
        auto_adjust = True

        def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
            dates = pd.bdate_range("2021-09-01", "2026-11-30")
            base = 40.0 if ticker not in ("NFLX", "META") else 120.0
            closes = [base + (i % 60) * 0.3 for i in range(len(dates))]
            if ticker == "QQQM":
                closes = [80.0 + ((i % 90) - 45) * 0.4 for i in range(len(dates))]
            df = pd.DataFrame(
                {
                    "Open": closes,
                    "High": [c * 1.01 for c in closes],
                    "Low": [c * 0.99 for c in closes],
                    "Close": closes,
                    "Volume": 100_000.0,
                },
                index=dates,
            )
            return MarketData(
                ticker=ticker,
                interval=interval,
                df=df,
                missing_rows_dropped=0,
                zero_volume_rows=0,
                start_date=dates[0].strftime("%Y-%m-%d"),
                end_date=dates[-1].strftime("%Y-%m-%d"),
                total_bars=len(df),
            )

    fast_suite = replace(suite, periods=[suite.periods[0]])
    result = run_portfolio_suite(fast_suite, provider=FakeProvider())
    md_path, _ = write_portfolio_reports(result, tmp_path, "v05_smoke")
    md_text = md_path.read_text(encoding="utf-8")

    assert "배당·분할 수정주가(`auto_adjust`)" in md_text
    assert "모드별 거래수 · 손익 기여도 · 스킵" in md_text
    assert "## AI 분석 안내 (자동매매 컨텍스트용)" in md_text
    assert HANDOFF_PROMPT in md_text

    for sc in result["groups"][0]["periods"][0]["scenarios"]:
        ms_sum = sum(v["pnl"] for v in sc["mode_summary"].values())
        equity_diff = sc["metrics"]["final_equity"] - result["execution"]["initial_capital"]
        assert ms_sum == pytest.approx(equity_diff, abs=1e-4)


def test_v5_three_gear_fear_combo() -> None:
    # Part A: In middle gear (MA_short < Close <= MA_long), fear_dip does NOT enter even if RSI<30;
    # 1 offensive scout enters at ~1/3 budget.
    bm_mid_closes = [100.0] * 14 + [85.0, 88.0, 89.0, 90.0]
    bm_mid = _make_ohlcv(bm_mid_closes)
    eval_start_mid = bm_mid.index[16].strftime("%Y-%m-%d")
    off_mid = {
        "T1": _make_ohlcv([20.0 + i * 0.4 for i in range(len(bm_mid_closes))]),
        "T2": _make_ohlcv([20.0 + i * 0.3 for i in range(len(bm_mid_closes))]),
    }
    strat = StrategyConfig(
        use_ma=True,
        ma_fast=2,
        ma_slow=4,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_indicator_exit=False,
        stop_loss_pct=0.20,
        take_profit_pct=None,
        use_benchmark_filter=False,
    )
    exec_cfg = PortfolioExecutionConfig(
        initial_capital=1500.0,
        max_slots=3,
        momentum_period=3,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    overlay = RegimeOverlayConfig(
        mode="three_gear_fear",
        regime_short_ma=3,
        regime_long_ma=10,
        mid_gear_slots=1,
        fear_ticker="QQQM",
        fear_rsi_period=14,
        fear_rsi_entry=30.0,
        fear_rsi_exit=50.0,
        fear_exit_ma_period=3,
        fear_cash_ratio=0.5,
        fear_stop_loss_pct=0.08,
    )
    res_mid = run_portfolio_backtest(
        off_mid,
        strat,
        exec_cfg,
        benchmark_df=bm_mid,
        eval_start=eval_start_mid,
        overlay=overlay,
        overlay_data_map={"QQQM": bm_mid},
    )
    assert all(t.mode == "offensive" for t in res_mid.trades)
    assert res_mid.mode_summary["fear"]["trades"] == 0
    assert res_mid.mode_summary["offensive"]["trades"] == 1
    first_off = res_mid.trades[0]
    assert first_off.shares * first_off.entry_price <= 550.0

    # Part B: Sharp drop (Close <= MA_short and RSI14 < 30) triggers fear_dip and exits on bounce
    bm_fear_closes = [100.0] * 16 + [97.0, 96.0, 95.5, 96.5, 99.0, 102.0, 103.0]
    bm_fear = _make_ohlcv(bm_fear_closes)
    off_down = {"T1": _make_ohlcv([100.0 - i * 0.5 for i in range(len(bm_fear_closes))])}
    res_fear = run_portfolio_backtest(
        off_down,
        strat,
        exec_cfg,
        benchmark_df=bm_fear,
        overlay=overlay,
        overlay_data_map={"QQQM": bm_fear},
    )
    fear_trades = [t for t in res_fear.trades if t.mode == "fear"]
    assert len(fear_trades) == 1
    assert fear_trades[0].exit_reason == "fear_signal"
    ms_sum = sum(v["pnl"] for v in res_fear.mode_summary.values())
    assert ms_sum == pytest.approx(res_fear.metrics.final_equity - 1500.0, abs=1e-6)

    # Validation check: three_gear_fear requires use_benchmark_filter=False
    bad_strat = StrategyConfig(
        use_ma=True,
        ma_fast=2,
        ma_slow=4,
        ma_mode="close_above",
        use_rsi=False,
        use_macd=False,
        use_benchmark_filter=True,
    )
    with pytest.raises(ValueError, match="use_benchmark_filter=False"):
        run_portfolio_backtest(
            off_down, bad_strat, exec_cfg, benchmark_df=bm_fear, overlay=overlay,
            overlay_data_map={"QQQM": bm_fear},
        )


def test_sl_max_loss_pct_cap_portfolio_and_engine() -> None:
    for bad in (0.0, 1.0, -0.05):
        with pytest.raises(ValueError, match="sl_max_loss_pct"):
            StrategyConfig(
                use_ma=True,
                ma_fast=2,
                ma_slow=4,
                use_rsi=False,
                use_macd=False,
                sl_atr_mult=1.5,
                sl_max_loss_pct=bad,
            )

    # Create high-volatility bars so ATR(14) ≈ 6.0 -> 1.5 * ATR = 9.0 (9% below 100).
    # Entry happens on bar 15 open=100.0; bar 15 low=94.5 breaches -5% cap (95.0)
    # but stays above uncapped -9% stop (91.0).
    closes = [100.0] * 14 + [100.5, 98.0, 99.0]
    opens = [100.0] * 15 + [100.0, 98.0]
    highs = [103.0] * 15 + [100.5, 99.5]
    lows = [97.0] * 15 + [94.5, 97.5]
    df = _make_ohlcv(closes, opens=opens, highs=highs, lows=lows)

    base_kwargs = {
        "use_ma": True,
        "ma_fast": 2,
        "ma_slow": 4,
        "ma_mode": "close_above",
        "use_rsi": False,
        "use_macd": False,
        "use_indicator_exit": False,
        "atr_period": 14,
        "sl_atr_mult": 1.5,
        "stop_loss_pct": None,
        "take_profit_pct": None,
        "trailing_stop_pct": None,
    }
    strat_uncap = StrategyConfig(**base_kwargs, sl_max_loss_pct=None)
    strat_cap5 = StrategyConfig(**base_kwargs, sl_max_loss_pct=0.05)

    p_exec = PortfolioExecutionConfig(
        initial_capital=1000.0,
        max_slots=1,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res_p_uncap = run_portfolio_backtest(
        {"AAA": df}, strat_uncap, p_exec, eval_start=df.index[14].strftime("%Y-%m-%d")
    )
    res_p_cap5 = run_portfolio_backtest(
        {"AAA": df}, strat_cap5, p_exec, eval_start=df.index[14].strftime("%Y-%m-%d")
    )
    assert res_p_uncap.trades[0].exit_reason == "end_of_data"
    assert res_p_cap5.trades[0].exit_reason == "stop_loss"
    assert res_p_cap5.trades[0].exit_price == pytest.approx(95.0, abs=1e-6)

    e_exec = ExecutionConfig(
        initial_capital=1000.0,
        commission_pct=0.0,
        sell_tax_pct=0.0,
        slippage_pct=0.0,
    )
    res_e_uncap = run_backtest(
        df, strat_uncap, e_exec, eval_start=df.index[14].strftime("%Y-%m-%d")
    )
    res_e_cap5 = run_backtest(
        df, strat_cap5, e_exec, eval_start=df.index[14].strftime("%Y-%m-%d")
    )
    assert res_e_uncap.trades[0].exit_reason == "end_of_data"
    assert res_e_cap5.trades[0].exit_reason == "stop_loss"
    assert res_e_cap5.trades[0].exit_price == pytest.approx(95.0, abs=1e-6)

    # Tighter ATR stop (ATR ≈ 2.0 -> 1.5*ATR = 3.0%) stays tighter than 7% cap (97.0 > 93.0).
    highs_tight = [101.0] * 15 + [100.5, 99.5]
    lows_tight = [99.0] * 15 + [96.5, 97.5]
    df_tight = _make_ohlcv(closes, opens=opens, highs=highs_tight, lows=lows_tight)
    strat_cap7 = StrategyConfig(**base_kwargs, sl_max_loss_pct=0.07)
    res_p_cap7 = run_portfolio_backtest(
        {"AAA": df_tight}, strat_cap7, p_exec, eval_start=df_tight.index[14].strftime("%Y-%m-%d")
    )
    assert res_p_cap7.trades[0].exit_reason == "stop_loss"
    assert res_p_cap7.trades[0].exit_price == pytest.approx(97.0, abs=0.2)


def test_v052_stress44_config_and_report_features(tmp_path: Path) -> None:
    cfg_path = Path("configs/us_v052_stress44.json")
    suite = load_portfolio_suite(cfg_path)
    assert len(suite.tickers) == 44
    assert len(set(suite.tickers)) == 44
    assert len(suite.periods) == 3

    scenarios = suite.groups[0].scenarios
    assert len(scenarios) == 4
    assert [sc.initial_capital for sc in scenarios] == [1500.0, 1500.0, 1500.0, 800.0]
    assert [sc.max_slots for sc in scenarios] == [3, 3, 3, 2]
    assert [sc.strategy.sl_max_loss_pct for sc in scenarios] == [None, 0.07, 0.05, None]

    subset = ["NVDA", "AMD", "AAPL", "MSFT", "XOM", "SOFI", "QQQM", "SPY"]
    dates = pd.bdate_range("2021-09-01", "2024-03-29")

    class FakeProvider:
        auto_adjust = True

        def fetch(self, ticker: str, start: str, end: str, interval: str = "1d") -> MarketData:
            del start, end, interval
            base = 50.0 + (sum(ord(ch) for ch in ticker) % 60)
            vals = [base * (1.0 + 0.001 * i) for i in range(len(dates))]
            df = _make_ohlcv(vals, start="2021-09-01")
            df.index = dates
            return MarketData(
                ticker=ticker,
                interval="1d",
                df=df,
                missing_rows_dropped=0,
                zero_volume_rows=0,
                start_date=dates[0].strftime("%Y-%m-%d"),
                end_date=dates[-1].strftime("%Y-%m-%d"),
                total_bars=len(df),
            )

    fast_suite = replace(
        suite,
        tickers=subset,
        periods=[replace(suite.periods[0], start="2022-01-03", end="2023-12-29")],
    )
    result = run_portfolio_suite(fast_suite, provider=FakeProvider())
    md_path, _ = write_portfolio_reports(result, tmp_path, "v052_smoke")
    md_text = md_path.read_text(encoding="utf-8")

    assert "| 전략 | 자본 | 슬롯 |" in md_text
    assert "종목별 손익 상위 5 / 하위 5 & 스킵 요약" in md_text
    assert "$800" in md_text
    assert "## AI 분석 안내 (자동매매 컨텍스트용)" in md_text
    assert HANDOFF_PROMPT in md_text
