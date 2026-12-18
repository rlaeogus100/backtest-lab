"""Multi-ticker, multi-period experiment suite runner and summary reporter."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backtest_lab.data import MARKET_PRESETS, MarketData, MarketDataProvider, YFinanceProvider
from backtest_lab.engine import ExecutionConfig, _slice_eval_window, run_backtest
from backtest_lab.metrics import compute_buy_and_hold
from backtest_lab.report import HANDOFF_PROMPT, _fmt_currency, _fmt_pf, _sanitize_json_value
from backtest_lab.strategy import StrategyConfig


@dataclass(frozen=True)
class PeriodWindow:
    """Evaluation date window."""

    name: str
    start: str
    end: str


@dataclass(frozen=True)
class ExperimentGroup:
    """Named group of StrategyConfigs for A/B comparison."""

    name: str
    description: str
    strategies: list[StrategyConfig]


@dataclass(frozen=True)
class ExperimentSuiteConfig:
    """Configuration for a multi-ticker, multi-period experiment suite."""

    name: str
    market: str
    tickers: list[str]
    fetch_start: str
    fetch_end: str
    interval: str
    execution: ExecutionConfig
    periods: list[PeriodWindow]
    groups: list[ExperimentGroup]
    benchmark_ticker: str | None = None
    output_stem: str | None = None


def load_experiment_suite(path: Path) -> ExperimentSuiteConfig:
    """Load and validate an experiment suite JSON file."""
    if not path.exists():
        raise ValueError(f"Experiment config file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))

    market = raw["market"]
    if market not in MARKET_PRESETS:
        raise ValueError(f"Unsupported market '{market}' in experiment config.")
    preset = MARKET_PRESETS[market]

    exec_raw = raw.get("execution", {})
    execution = ExecutionConfig(
        initial_capital=float(exec_raw.get("initial_capital", preset["default_capital"])),
        currency=str(exec_raw.get("currency", preset["currency"])),
        commission_pct=float(exec_raw.get("commission_pct", preset["commission_pct"])),
        sell_tax_pct=float(exec_raw.get("sell_tax_pct", preset["sell_tax_pct"])),
        slippage_pct=float(exec_raw.get("slippage_pct", preset["slippage_pct"])),
        allow_fractional=bool(exec_raw.get("allow_fractional", False)),
        risk_free_rate=float(exec_raw.get("risk_free_rate", 0.0)),
    )

    periods = [
        PeriodWindow(name=p["name"], start=p["start"], end=p["end"])
        for p in raw.get("periods", [])
    ]
    if not periods:
        raise ValueError("Experiment config must define at least one period.")

    groups: list[ExperimentGroup] = []
    for grp in raw.get("groups", []):
        strategies = [StrategyConfig(**s) for s in grp.get("strategies", [])]
        if not strategies:
            raise ValueError(f"Group '{grp.get('name')}' must define at least one strategy.")
        groups.append(
            ExperimentGroup(
                name=grp["name"],
                description=grp.get("description", ""),
                strategies=strategies,
            )
        )
    if not groups:
        raise ValueError("Experiment config must define at least one group.")

    tickers = [str(t) for t in raw.get("tickers", [])]
    if not tickers:
        raise ValueError("Experiment config must define at least one ticker.")

    return ExperimentSuiteConfig(
        name=raw["name"],
        market=market,
        tickers=tickers,
        fetch_start=raw["fetch_start"],
        fetch_end=raw["fetch_end"],
        interval=raw.get("interval", "1d"),
        execution=execution,
        periods=periods,
        groups=groups,
        benchmark_ticker=raw.get("benchmark_ticker"),
        output_stem=raw.get("output_stem"),
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_experiment_suite(
    suite: ExperimentSuiteConfig,
    provider: MarketDataProvider | None = None,
) -> dict[str, Any]:
    """Fetch all required market data once and evaluate all groups and periods."""
    active_provider = provider or YFinanceProvider()

    market_datasets: dict[str, MarketData] = {}
    for ticker in suite.tickers:
        market_datasets[ticker] = active_provider.fetch(
            ticker=ticker,
            start=suite.fetch_start,
            end=suite.fetch_end,
            interval=suite.interval,
        )

    benchmark_data: MarketData | None = None
    if suite.benchmark_ticker:
        benchmark_data = active_provider.fetch(
            ticker=suite.benchmark_ticker,
            start=suite.fetch_start,
            end=suite.fetch_end,
            interval=suite.interval,
        )
    benchmark_df = benchmark_data.df if benchmark_data is not None else None

    # Precompute Buy & Hold per (period, ticker)
    bh_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for period in suite.periods:
        for ticker in suite.tickers:
            sliced_df = _slice_eval_window(market_datasets[ticker].df, period.start, period.end)
            _, bh_metrics = compute_buy_and_hold(
                df=sliced_df,
                initial_capital=suite.execution.initial_capital,
                commission_pct=suite.execution.commission_pct,
                slippage_pct=suite.execution.slippage_pct,
                allow_fractional=suite.execution.allow_fractional,
                risk_free_rate=suite.execution.risk_free_rate,
                periods_per_year=suite.execution.periods_per_year,
            )
            bh_cache[(period.name, ticker)] = bh_metrics.to_dict()

    group_outputs: list[dict[str, Any]] = []
    for group in suite.groups:
        period_outputs: list[dict[str, Any]] = []
        for period in suite.periods:
            ticker_rows: dict[str, list[dict[str, Any]]] = {s.label: [] for s in group.strategies}
            bh_list = [bh_cache[(period.name, t)] for t in suite.tickers]

            for ticker in suite.tickers:
                df_ticker = market_datasets[ticker].df
                bh_m = bh_cache[(period.name, ticker)]
                for strat in group.strategies:
                    res = run_backtest(
                        df=df_ticker,
                        strategy=strat,
                        execution=suite.execution,
                        keep_series=False,
                        keep_signals=False,
                        benchmark_df=benchmark_df,
                        eval_start=period.start,
                        eval_end=period.end,
                    )
                    m_dict = res.metrics.to_dict()
                    ticker_rows[strat.label].append(
                        {
                            "ticker": ticker,
                            "metrics": m_dict,
                            "bh_return_pct": bh_m["total_return_pct"],
                            "bh_mdd_pct": bh_m["mdd_pct"],
                            "warnings": res.warnings,
                        }
                    )

            agg_rows: list[dict[str, Any]] = []
            for strat in group.strategies:
                rows = ticker_rows[strat.label]
                finite_pfs = [
                    float(r["metrics"]["profit_factor"])
                    for r in rows
                    if r["metrics"]["profit_factor"] is not None
                    and math.isfinite(float(r["metrics"]["profit_factor"]))
                ]
                agg_rows.append(
                    {
                        "strategy": strat.label,
                        "config": strat.to_dict(),
                        "tickers_count": len(rows),
                        "avg_return_pct": _mean([r["metrics"]["total_return_pct"] for r in rows]),
                        "avg_bh_return_pct": _mean([r["bh_return_pct"] for r in rows]),
                        "avg_mdd_pct": _mean([r["metrics"]["mdd_pct"] for r in rows]),
                        "avg_sharpe_ratio": _mean([r["metrics"]["sharpe_ratio"] for r in rows]),
                        "avg_win_rate_pct": _mean([r["metrics"]["win_rate_pct"] for r in rows]),
                        "avg_trades": _mean([float(r["metrics"]["num_trades"]) for r in rows]),
                        "total_trades": sum(int(r["metrics"]["num_trades"]) for r in rows),
                        "avg_profit_factor": _mean(finite_pfs) if finite_pfs else None,
                        "avg_exposure_pct": _mean([r["metrics"]["exposure_pct"] for r in rows]),
                        "avg_cash_ratio_pct": _mean(
                            [r["metrics"]["avg_cash_ratio_pct"] for r in rows]
                        ),
                        "avg_bars_held": _mean([r["metrics"]["avg_bars_held"] for r in rows]),
                        "total_skipped_buys": sum(int(r["metrics"]["skipped_buys"]) for r in rows),
                        "total_partial_tp_count": sum(
                            int(r["metrics"]["partial_tp_count"]) for r in rows
                        ),
                        "total_scale_in_count": sum(
                            int(r["metrics"]["scale_in_count"]) for r in rows
                        ),
                    }
                )

            bh_agg = {
                "avg_return_pct": _mean([b["total_return_pct"] for b in bh_list]),
                "avg_mdd_pct": _mean([b["mdd_pct"] for b in bh_list]),
                "avg_sharpe_ratio": _mean([b["sharpe_ratio"] for b in bh_list]),
                "avg_exposure_pct": _mean([b["exposure_pct"] for b in bh_list]),
                "avg_cash_ratio_pct": _mean([b["avg_cash_ratio_pct"] for b in bh_list]),
                "total_skipped_buys": sum(int(b["skipped_buys"]) for b in bh_list),
            }

            period_outputs.append(
                {
                    "period": {"name": period.name, "start": period.start, "end": period.end},
                    "benchmark_avg": bh_agg,
                    "benchmark_by_ticker": {
                        t: bh_cache[(period.name, t)] for t in suite.tickers
                    },
                    "aggregates": agg_rows,
                    "by_strategy": ticker_rows,
                }
            )

        group_outputs.append(
            {
                "name": group.name,
                "description": group.description,
                "periods": period_outputs,
            }
        )

    data_quality = {
        ticker: {
            "start_date": md.start_date,
            "end_date": md.end_date,
            "total_bars": md.total_bars,
            "missing_rows_dropped": md.missing_rows_dropped,
            "zero_volume_rows": md.zero_volume_rows,
        }
        for ticker, md in market_datasets.items()
    }
    if benchmark_data is not None:
        data_quality[benchmark_data.ticker] = {
            "start_date": benchmark_data.start_date,
            "end_date": benchmark_data.end_date,
            "total_bars": benchmark_data.total_bars,
            "missing_rows_dropped": benchmark_data.missing_rows_dropped,
            "zero_volume_rows": benchmark_data.zero_volume_rows,
        }

    return {
        "suite": {
            "name": suite.name,
            "market": suite.market,
            "tickers": suite.tickers,
            "benchmark_ticker": suite.benchmark_ticker,
            "fetch_start": suite.fetch_start,
            "fetch_end": suite.fetch_end,
            "interval": suite.interval,
            "periods": [{"name": p.name, "start": p.start, "end": p.end} for p in suite.periods],
        },
        "execution": suite.execution.to_dict(),
        "data_quality": data_quality,
        "groups": group_outputs,
        "handoff_prompt": HANDOFF_PROMPT,
    }


def write_experiment_reports(
    suite_result: dict[str, Any],
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    """Write multi-ticker experiment JSON and Markdown summary files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}_summary.json"
    md_path = output_dir / f"{stem}_summary.md"

    json_text = json.dumps(
        _sanitize_json_value(suite_result),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    json_path.write_text(json_text, encoding="utf-8")

    s_info = suite_result["suite"]
    ex = suite_result["execution"]
    lines: list[str] = [
        f"# backtest-lab 실험 리포트 — {s_info['name']}",
        "",
        "## 1. 실행 정보 & 비용 가정",
        f"- **시장 / 대상 티커**: `{s_info['market'].upper()}` · {', '.join(s_info['tickers'])}",
        f"- **벤치마크 필터 티커**: `{s_info['benchmark_ticker'] or '없음'}`",
        f"- **조회 범위(워밍업 포함)**: {s_info['fetch_start']} ~ {s_info['fetch_end']} "
        f"(`{s_info['interval']}`)",
        "- **평가 구간**: "
        + ", ".join(f"{p['name']}({p['start']}~{p['end']})" for p in s_info["periods"]),
        f"- **종목당 초기자본 / 체결**: "
        f"{_fmt_currency(ex['initial_capital'], ex['currency'])} "
        f"(정수 주수: {'아니오' if ex['allow_fractional'] else '예'})",
        f"- **비용 가정**: 수수료 {ex['commission_pct']*100:.3f}%, "
        f"매도세 {ex['sell_tax_pct']*100:.3f}%, 슬리피지 {ex['slippage_pct']*100:.3f}%",
        "",
        "## 2. 데이터 품질",
        "",
        "| 티커 | 시작일 | 종료일 | 봉 수 | 결측 제거 | 거래량 0 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for ticker, dq in suite_result["data_quality"].items():
        lines.append(
            f"| `{ticker}` | {dq['start_date']} | {dq['end_date']} | {dq['total_bars']} | "
            f"{dq['missing_rows_dropped']} | {dq['zero_volume_rows']} |"
        )

    for grp in suite_result["groups"]:
        lines.extend(["", f"## {grp['name']}", f"{grp['description']}", ""])
        for p_block in grp["periods"]:
            p = p_block["period"]
            bh_avg = p_block["benchmark_avg"]
            lines.extend(
                [
                    f"### 구간: {p['name']} (`{p['start']} ~ {p['end']}`)",
                    f"- **Buy & Hold 평균**: 수익률 **{bh_avg['avg_return_pct']:+.2f}%** | "
                    f"MDD -{bh_avg['avg_mdd_pct']:.2f}% | 샤프 {bh_avg['avg_sharpe_ratio']:.2f} | "
                    f"Exposure {bh_avg['avg_exposure_pct']:.1f}% | "
                    f"현금유휴 {bh_avg['avg_cash_ratio_pct']:.1f}% | "
                    f"스킵 {bh_avg['total_skipped_buys']}회",
                    "",
                    "| 전략 | 평균수익률 | B&H평균 | 평균MDD | 평균샤프 | 평균승률 | "
                    "거래수(총/평균) | 평균PF | Exposure % | 현금유휴% | 평균보유일 | "
                    "스킵(0주) | 부분익절/물타기 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in p_block["aggregates"]:
                lines.append(
                    f"| `{row['strategy']}` | {row['avg_return_pct']:+.2f}% | "
                    f"{row['avg_bh_return_pct']:+.2f}% | -{row['avg_mdd_pct']:.2f}% | "
                    f"{row['avg_sharpe_ratio']:.2f} | {row['avg_win_rate_pct']:.1f}% | "
                    f"{row['total_trades']} ({row['avg_trades']:.1f}) | "
                    f"{_fmt_pf(row['avg_profit_factor'])} | {row['avg_exposure_pct']:.1f}% | "
                    f"{row['avg_cash_ratio_pct']:.1f}% | {row['avg_bars_held']:.1f}일 | "
                    f"{row['total_skipped_buys']} | "
                    f"{row['total_partial_tp_count']}/{row['total_scale_in_count']} |"
                )

            lines.extend(
                [
                    "",
                    "<details>",
                    f"<summary>종목별 상세 ({grp['name']} · {p['name']})</summary>",
                    "",
                    "| 전략 | 티커 | 수익률 | B&H | MDD | 샤프 | 승률 | 거래수 | "
                    "Exposure % | 현금유휴% | 평균보유일 | 스킵 |",
                    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for strat_name, t_rows in p_block["by_strategy"].items():
                for tr in t_rows:
                    m = tr["metrics"]
                    lines.append(
                        f"| `{strat_name}` | `{tr['ticker']}` | {m['total_return_pct']:+.2f}% | "
                        f"{tr['bh_return_pct']:+.2f}% | -{m['mdd_pct']:.2f}% | "
                        f"{m['sharpe_ratio']:.2f} | {m['win_rate_pct']:.1f}% | "
                        f"{m['num_trades']} | {m['exposure_pct']:.1f}% | "
                        f"{m['avg_cash_ratio_pct']:.1f}% | {m['avg_bars_held']:.1f}일 | "
                        f"{m['skipped_buys']} |"
                    )
            lines.extend(["", "</details>", ""])

    lines.extend(
        [
            "## 한계 고지",
            "- 공개 `yfinance` 일봉 기반(생존자 편향 가능), 종가 시그널 다음 거래일 시가 체결.",
            "- 같은 날 손절/트레일링과 물타기/익절이 겹치면 보수적으로 손절 우선 적용.",
            "- 장중 분봉·호가·체결강도·환율·AI/뉴스 필터는 미반영이므로 실전 파라미터를 "
            "그대로 복사하지 마세요.",
            "",
            "## 다른 대화창 전달용 프롬프트",
            "```text",
            HANDOFF_PROMPT,
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def format_experiment_console_summary(suite_result: dict[str, Any]) -> str:
    """Format concise cross-ticker average tables for terminal output."""
    s_info = suite_result["suite"]
    ex = suite_result["execution"]
    lines = [
        f"=== backtest-lab Experiment: {s_info['name']} ===",
        f"Market: {s_info['market'].upper()} | Tickers: {', '.join(s_info['tickers'])} | "
        f"Capital: {_fmt_currency(ex['initial_capital'], ex['currency'])}",
    ]
    for grp in suite_result["groups"]:
        lines.append("")
        lines.append(f"[{grp['name']}] {grp['description']}")
        for p_block in grp["periods"]:
            p = p_block["period"]
            bh = p_block["benchmark_avg"]
            lines.append(
                f"  -- {p['name']} ({p['start']}~{p['end']}) | "
                f"B&H Avg: {bh['avg_return_pct']:+.2f}% "
                f"(MDD -{bh['avg_mdd_pct']:.2f}%, Exp {bh['avg_exposure_pct']:.1f}%)"
            )
            lines.append(
                f"     {'Strategy':<28} {'Ret':>8} {'MDD':>8} {'Sharpe':>6} "
                f"{'Win%':>6} {'Trd':>5} {'Exp%':>6} {'Cash%':>6} {'Hold':>5} {'Skip':>4}"
            )
            for row in p_block["aggregates"]:
                lines.append(
                    f"     {row['strategy']:<28} {row['avg_return_pct']:>+7.2f}% "
                    f"{-row['avg_mdd_pct']:>7.2f}% {row['avg_sharpe_ratio']:>6.2f} "
                    f"{row['avg_win_rate_pct']:>5.1f}% {row['total_trades']:>5} "
                    f"{row['avg_exposure_pct']:>5.1f}% {row['avg_cash_ratio_pct']:>5.1f}% "
                    f"{row['avg_bars_held']:>4.1f}d {row['total_skipped_buys']:>4}"
                )
    return "\n".join(lines)
