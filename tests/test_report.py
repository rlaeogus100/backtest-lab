"""Tests for HTML report and AI summary outputs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from backtest_lab.data import MarketData
from backtest_lab.engine import ExecutionConfig, grid_search
from backtest_lab.report import (
    HANDOFF_PROMPT,
    _build_grid_analysis_figure,
    format_console_table,
    generate_html_report,
    generate_summary_files,
)
from backtest_lab.strategy import StrategyConfig


def test_generate_html_and_summary_files(tmp_path: Path, synthetic_ohlcv: pd.DataFrame) -> None:
    md = MarketData(
        ticker="<TEST&TICKER>",
        interval="1d",
        df=synthetic_ohlcv,
        missing_rows_dropped=1,
        zero_volume_rows=0,
        start_date=synthetic_ohlcv.index[0].strftime("%Y-%m-%d"),
        end_date=synthetic_ohlcv.index[-1].strftime("%Y-%m-%d"),
        total_bars=len(synthetic_ohlcv),
    )
    configs = [
        StrategyConfig(
            use_rsi=True,
            rsi_oversold=35.0,
            use_macd=True,
            use_bb=True,
            entry_mode="any",
            stop_loss_pct=sl,
            take_profit_pct=tp,
        )
        for sl in (0.03, 0.05)
        for tp in (0.06, 0.10)
    ]
    exec_cfg = ExecutionConfig(initial_capital=700.0, currency="USD")
    results, bh_eq, bh_metrics = grid_search(synthetic_ohlcv, configs, execution=exec_cfg)

    html_out = tmp_path / "nested" / "sample_report.html"
    generated_html = generate_html_report(
        market_data=md,
        results=results,
        bh_equity=bh_eq,
        bh_metrics=bh_metrics,
        execution=exec_cfg,
        output_path=html_out,
    )
    assert generated_html.exists()
    content = generated_html.read_text(encoding="utf-8")
    assert "&lt;TEST&amp;TICKER&gt;" in content
    assert "Buy &amp; Hold" in content or "Buy & Hold" in content

    md_path, json_path = generate_summary_files(
        market_data=md,
        results=results,
        bh_metrics=bh_metrics,
        execution=exec_cfg,
        html_path=generated_html,
    )
    assert md_path.exists() and json_path.exists()

    parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed_json["metadata"]["total_combinations"] == 4
    assert parsed_json["handoff_prompt"] == HANDOFF_PROMPT

    md_text = md_path.read_text(encoding="utf-8")
    assert "Buy & Hold" in md_text
    assert HANDOFF_PROMPT in md_text

    console = format_console_table(results, bh_metrics, md, exec_cfg)
    assert "<TEST&TICKER>" in console


def test_scatter_fallback_when_single_sl_tp(tmp_path: Path, synthetic_ohlcv: pd.DataFrame) -> None:
    md = MarketData(
        ticker="SPY",
        interval="1d",
        df=synthetic_ohlcv,
        missing_rows_dropped=0,
        zero_volume_rows=0,
        start_date=synthetic_ohlcv.index[0].strftime("%Y-%m-%d"),
        end_date=synthetic_ohlcv.index[-1].strftime("%Y-%m-%d"),
        total_bars=len(synthetic_ohlcv),
    )
    configs = [
        StrategyConfig(use_rsi=True, rsi_oversold=ov, stop_loss_pct=0.05, take_profit_pct=0.10)
        for ov in (30.0, 40.0)
    ]
    exec_cfg = ExecutionConfig(initial_capital=700.0, currency="USD")
    results, bh_eq, bh_metrics = grid_search(synthetic_ohlcv, configs, execution=exec_cfg)

    html_out = tmp_path / "scatter.html"
    generate_html_report(md, results, bh_eq, bh_metrics, exec_cfg, html_out)
    assert "Parameter Sets" in html_out.read_text(encoding="utf-8")
    fig = _build_grid_analysis_figure(results, bh_metrics)
    assert fig.layout.title.text == "파라미터 조합별 수익률 vs MDD 분포"
