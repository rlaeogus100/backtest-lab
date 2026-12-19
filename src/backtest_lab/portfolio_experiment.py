"""Multi-period shared-pool portfolio experiment runner and summary reporter."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from backtest_lab.data import MARKET_PRESETS, MarketData, MarketDataProvider, YFinanceProvider
from backtest_lab.engine import _slice_eval_window
from backtest_lab.experiment import PeriodWindow
from backtest_lab.metrics import compute_buy_and_hold
from backtest_lab.portfolio import (
    PortfolioExecutionConfig,
    RegimeOverlayConfig,
    compute_equal_weight_buy_and_hold,
    run_portfolio_backtest,
)
from backtest_lab.report import HANDOFF_PROMPT, _fmt_currency, _fmt_pf, _sanitize_json_value
from backtest_lab.strategy import StrategyConfig


@dataclass(frozen=True)
class PortfolioScenario:
    """Single portfolio scenario with optional max_slots, initial_capital, and regime overlay."""

    name: str
    strategy: StrategyConfig
    max_slots: int | None = None
    initial_capital: float | None = None
    overlay: RegimeOverlayConfig | None = None


@dataclass(frozen=True)
class PortfolioGroup:
    """Named group of portfolio scenarios for A/B comparison."""

    name: str
    description: str
    scenarios: list[PortfolioScenario]


@dataclass(frozen=True)
class BenchmarkSpec:
    """Single-ticker Buy & Hold benchmark specification."""

    label: str
    ticker: str
    allow_fractional: bool = False
    weight: float = 1.0


@dataclass(frozen=True)
class PortfolioSuiteConfig:
    """Configuration for a multi-period shared-pool portfolio suite."""

    name: str
    market: str
    tickers: list[str]
    fetch_start: str
    fetch_end: str
    interval: str
    execution: PortfolioExecutionConfig
    periods: list[PeriodWindow]
    groups: list[PortfolioGroup]
    benchmarks: list[BenchmarkSpec]
    regime_benchmark_ticker: str | None = None
    include_equal_weight_bh: bool = True
    output_stem: str | None = None
    ai_notes: list[str] = field(default_factory=list)


def _fmt_ratio(val: float | None) -> str:
    if val is None:
        return "∞"
    return f"{val:.2f}"


def _fmt_cost(amount: float, currency: str) -> str:
    if currency.upper() == "KRW":
        return f"{amount:,.0f}"
    return f"${amount:,.2f}"


def _fmt_pnl(pnl: float, currency: str) -> str:
    if currency.upper() == "KRW":
        return f"{pnl:+,.0f}"
    return f"{pnl:+.2f}"


def load_portfolio_suite(path: Path) -> PortfolioSuiteConfig:
    """Load and validate a portfolio rotation suite JSON file."""
    if not path.exists():
        raise ValueError(f"Portfolio config file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))

    market = raw["market"]
    if market not in MARKET_PRESETS:
        raise ValueError(f"Unsupported market '{market}' in portfolio config.")
    preset = MARKET_PRESETS[market]

    exec_raw = raw.get("execution", {})
    execution = PortfolioExecutionConfig(
        initial_capital=float(exec_raw.get("initial_capital", preset["default_capital"])),
        currency=str(exec_raw.get("currency", preset["currency"])),
        max_slots=int(exec_raw.get("max_slots", 3)),
        momentum_period=int(exec_raw.get("momentum_period", 20)),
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
        raise ValueError("Portfolio config must define at least one period.")

    groups: list[PortfolioGroup] = []
    for grp in raw.get("groups", []):
        scenarios: list[PortfolioScenario] = []
        for sc in grp.get("scenarios", []):
            sc_copy = dict(sc)
            max_slots_override = sc_copy.pop("max_slots", None)
            capital_override = sc_copy.pop("initial_capital", None)
            if capital_override is not None and float(capital_override) <= 0.0:
                raise ValueError("Scenario initial_capital must be > 0.")
            ov_raw = sc_copy.pop("overlay", None)
            overlay_cfg: RegimeOverlayConfig | None = None
            if ov_raw is not None:
                ov_copy = dict(ov_raw)
                if "defensive_tickers" in ov_copy and ov_copy["defensive_tickers"] is not None:
                    ov_copy["defensive_tickers"] = tuple(
                        str(t) for t in ov_copy["defensive_tickers"]
                    )
                overlay_cfg = RegimeOverlayConfig(**ov_copy)
            strat = StrategyConfig(**sc_copy)
            scenarios.append(
                PortfolioScenario(
                    name=strat.label,
                    strategy=strat,
                    max_slots=int(max_slots_override) if max_slots_override is not None else None,
                    initial_capital=(
                        float(capital_override) if capital_override is not None else None
                    ),
                    overlay=overlay_cfg,
                )
            )
        if not scenarios:
            raise ValueError(f"Group '{grp.get('name')}' must define at least one scenario.")
        groups.append(
            PortfolioGroup(
                name=grp["name"],
                description=grp.get("description", ""),
                scenarios=scenarios,
            )
        )
    if not groups:
        raise ValueError("Portfolio config must define at least one group.")

    tickers = [str(t) for t in raw.get("tickers", [])]
    if not tickers:
        raise ValueError("Portfolio config must define at least one ticker.")

    benchmarks = [
        BenchmarkSpec(
            label=str(b["label"]),
            ticker=str(b["ticker"]),
            allow_fractional=bool(b.get("allow_fractional", False)),
            weight=float(b.get("weight", 1.0)),
        )
        for b in raw.get("benchmarks", [])
    ]

    return PortfolioSuiteConfig(
        name=raw["name"],
        market=market,
        tickers=tickers,
        fetch_start=raw["fetch_start"],
        fetch_end=raw["fetch_end"],
        interval=raw.get("interval", "1d"),
        execution=execution,
        periods=periods,
        groups=groups,
        benchmarks=benchmarks,
        regime_benchmark_ticker=raw.get("regime_benchmark_ticker"),
        include_equal_weight_bh=bool(raw.get("include_equal_weight_bh", True)),
        output_stem=raw.get("output_stem"),
        ai_notes=[str(note) for note in raw.get("ai_notes", [])],
    )


def run_portfolio_suite(
    suite: PortfolioSuiteConfig,
    provider: MarketDataProvider | None = None,
) -> dict[str, Any]:
    """Fetch all required tickers once and evaluate all groups and periods."""
    active_provider = provider or YFinanceProvider()

    unique_tickers: list[str] = list(dict.fromkeys(suite.tickers))
    for bm in suite.benchmarks:
        if bm.ticker not in unique_tickers:
            unique_tickers.append(bm.ticker)
    if suite.regime_benchmark_ticker and suite.regime_benchmark_ticker not in unique_tickers:
        unique_tickers.append(suite.regime_benchmark_ticker)
    for group in suite.groups:
        for scenario in group.scenarios:
            if scenario.overlay is not None:
                for ov_ticker in scenario.overlay.required_tickers():
                    if ov_ticker not in unique_tickers:
                        unique_tickers.append(ov_ticker)

    datasets: dict[str, MarketData] = {}
    for ticker in unique_tickers:
        datasets[ticker] = active_provider.fetch(
            ticker=ticker,
            start=suite.fetch_start,
            end=suite.fetch_end,
            interval=suite.interval,
        )

    universe_data_map = {t: datasets[t].df for t in suite.tickers}
    regime_df = (
        datasets[suite.regime_benchmark_ticker].df if suite.regime_benchmark_ticker else None
    )

    benchmarks_by_period: dict[str, list[dict[str, Any]]] = {}
    for period in suite.periods:
        period_bms: list[dict[str, Any]] = []
        for bm in suite.benchmarks:
            sliced_bm = _slice_eval_window(datasets[bm.ticker].df, period.start, period.end)
            _, bm_metrics = compute_buy_and_hold(
                df=sliced_bm,
                initial_capital=suite.execution.initial_capital,
                commission_pct=suite.execution.commission_pct,
                slippage_pct=suite.execution.slippage_pct,
                allow_fractional=bm.allow_fractional,
                risk_free_rate=suite.execution.risk_free_rate,
                periods_per_year=suite.execution.periods_per_year,
                invest_ratio=bm.weight,
            )
            period_bms.append(
                {
                    "label": bm.label,
                    "ticker": bm.ticker,
                    "allow_fractional": bm.allow_fractional,
                    "metrics": bm_metrics.to_dict(),
                }
            )

        if suite.include_equal_weight_bh:
            _, ew_metrics = compute_equal_weight_buy_and_hold(
                data_map=universe_data_map,
                initial_capital=suite.execution.initial_capital,
                commission_pct=suite.execution.commission_pct,
                slippage_pct=suite.execution.slippage_pct,
                eval_start=period.start,
                eval_end=period.end,
                risk_free_rate=suite.execution.risk_free_rate,
                periods_per_year=suite.execution.periods_per_year,
            )
            period_bms.append(
                {
                    "label": f"{len(suite.tickers)}종목 동일가중 B&H (이론치, 소수점)",
                    "ticker": "EQUAL_WEIGHT",
                    "allow_fractional": True,
                    "metrics": ew_metrics.to_dict(),
                }
            )
        benchmarks_by_period[period.name] = period_bms

    group_outputs: list[dict[str, Any]] = []
    for group in suite.groups:
        period_outputs: list[dict[str, Any]] = []
        for period in suite.periods:
            scenario_rows: list[dict[str, Any]] = []
            for scenario in group.scenarios:
                exec_overrides: dict[str, Any] = {}
                if scenario.max_slots is not None:
                    exec_overrides["max_slots"] = scenario.max_slots
                if scenario.initial_capital is not None:
                    exec_overrides["initial_capital"] = scenario.initial_capital
                run_exec = (
                    replace(suite.execution, **exec_overrides)
                    if exec_overrides
                    else suite.execution
                )
                ov_map = (
                    {t: datasets[t].df for t in scenario.overlay.required_tickers()}
                    if scenario.overlay is not None
                    else None
                )
                res = run_portfolio_backtest(
                    data_map=universe_data_map,
                    strategy=scenario.strategy,
                    execution=run_exec,
                    benchmark_df=regime_df,
                    eval_start=period.start,
                    eval_end=period.end,
                    keep_series=False,
                    overlay=scenario.overlay,
                    overlay_data_map=ov_map,
                )
                scenario_rows.append(
                    {
                        "name": scenario.name,
                        "max_slots": run_exec.max_slots,
                        "initial_capital": run_exec.initial_capital,
                        "config": scenario.strategy.to_dict(),
                        "overlay": scenario.overlay.to_dict() if scenario.overlay else None,
                        "metrics": res.metrics.to_dict(),
                        "mode_summary": res.mode_summary,
                        "skipped_by_ticker": res.skipped_by_ticker,
                        "trades_by_ticker": res.trades_by_ticker,
                        "pnl_by_ticker": res.pnl_by_ticker,
                        "warnings": res.warnings,
                    }
                )
            period_outputs.append(
                {
                    "period": {"name": period.name, "start": period.start, "end": period.end},
                    "benchmarks": benchmarks_by_period[period.name],
                    "scenarios": scenario_rows,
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
        for ticker, md in datasets.items()
    }

    return {
        "suite": {
            "name": suite.name,
            "market": suite.market,
            "tickers": suite.tickers,
            "regime_benchmark_ticker": suite.regime_benchmark_ticker,
            "fetch_start": suite.fetch_start,
            "fetch_end": suite.fetch_end,
            "interval": suite.interval,
            "auto_adjust": bool(getattr(active_provider, "auto_adjust", True)),
            "periods": [{"name": p.name, "start": p.start, "end": p.end} for p in suite.periods],
        },
        "execution": suite.execution.to_dict(),
        "data_quality": data_quality,
        "groups": group_outputs,
        "ai_notes": list(suite.ai_notes),
        "handoff_prompt": HANDOFF_PROMPT,
    }


def write_portfolio_reports(
    suite_result: dict[str, Any],
    output_dir: Path,
    stem: str,
) -> tuple[Path, Path]:
    """Write portfolio rotation JSON and Markdown summary reports."""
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
    currency = str(ex["currency"])

    lines: list[str] = [
        f"# backtest-lab 포트폴리오 순환 리포트 — {s_info['name']}",
        "",
        "## 1. 실행 정보 & 포트폴리오 규칙",
        f"- **시장 / 유니버스 ({len(s_info['tickers'])}종목)**: "
        f"`{s_info['market'].upper()}` · {', '.join(s_info['tickers'])}",
        f"- **레짐 필터 벤치마크**: `{s_info['regime_benchmark_ticker'] or '없음'}`",
        f"- **조회 범위(워밍업 포함)**: {s_info['fetch_start']} ~ {s_info['fetch_end']} "
        f"(`{s_info['interval']}`)",
        "- **평가 구간**: "
        + ", ".join(f"{p['name']}({p['start']}~{p['end']})" for p in s_info["periods"]),
        f"- **초기자본 / 기본 슬롯 / 우선순위**: "
        f"{_fmt_currency(ex['initial_capital'], currency)} · 최대 {ex['max_slots']}슬롯 "
        f"(정수 주수: {'아니오' if ex['allow_fractional'] else '예'}) · "
        f"전일 종가 기준 {ex['momentum_period']}일 모멘텀 상위 순",
        f"- **비용 가정**: 수수료 {ex['commission_pct']*100:.3f}%, "
        f"매도세 {ex['sell_tax_pct']*100:.3f}%, 슬리피지 {ex['slippage_pct']*100:.3f}%",
        f"- **배당·분할 수정주가(`auto_adjust`)**: "
        f"{'사용 (True)' if s_info.get('auto_adjust', True) else '미사용 (False)'}",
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
            lines.append(f"### 구간: {p['name']} (`{p['start']} ~ {p['end']}`)")
            for bm in p_block["benchmarks"]:
                bm_m = bm["metrics"]
                lines.append(
                    f"- **{bm['label']}**: 수익률 **{bm_m['total_return_pct']:+.2f}%** | "
                    f"CAGR {bm_m['cagr_pct']:+.2f}% | MDD -{bm_m['mdd_pct']:.2f}% | "
                    f"샤프 {bm_m['sharpe_ratio']:.2f} | "
                    f"칼마 {_fmt_ratio(bm_m['calmar_ratio'])} | "
                    f"Exposure {bm_m['exposure_pct']:.1f}% | "
                    f"총비용 {_fmt_cost(bm_m['total_cost_amount'], currency)} | "
                    f"스킵 {bm_m['skipped_buys']}회"
                )
            cap_values = {
                float(sc.get("initial_capital", ex["initial_capital"]))
                for sc in p_block["scenarios"]
            }
            show_cap_col = len(cap_values) > 1
            if show_cap_col:
                lines.extend(
                    [
                        "",
                        "| 전략 | 자본 | 슬롯 | 수익률 | CAGR | MDD | 샤프 | 칼마 | 승률 | PF | "
                        "거래수 | Exposure % | 현금유휴% | 평균보유일 | 최대연손 | 총비용 | "
                        "스킵(0주) |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                        "---:|---:|---:|",
                    ]
                )
            else:
                lines.extend(
                    [
                        "",
                        "| 전략 | 슬롯 | 수익률 | CAGR | MDD | 샤프 | 칼마 | 승률 | PF | 거래수 | "
                        "Exposure % | 현금유휴% | 평균보유일 | 최대연손 | 총비용 | 스킵(0주) |",
                        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
                        "---:|---:|",
                    ]
                )
            for sc in p_block["scenarios"]:
                m = sc["metrics"]
                cap_val = float(sc.get("initial_capital", ex["initial_capital"]))
                cap_cell = f" {_fmt_currency(cap_val, currency)} |" if show_cap_col else ""
                lines.append(
                    f"| `{sc['name']}` |{cap_cell} {sc['max_slots']} | "
                    f"{m['total_return_pct']:+.2f}% | {m['cagr_pct']:+.2f}% | "
                    f"-{m['mdd_pct']:.2f}% | {m['sharpe_ratio']:.2f} | "
                    f"{_fmt_ratio(m['calmar_ratio'])} | {m['win_rate_pct']:.1f}% | "
                    f"{_fmt_pf(m['profit_factor'])} | {m['num_trades']} | "
                    f"{m['exposure_pct']:.1f}% | {m['avg_cash_ratio_pct']:.1f}% | "
                    f"{m['avg_bars_held']:.1f}일 | {m['max_consecutive_losses']}연패 | "
                    f"{_fmt_cost(m['total_cost_amount'], currency)} | {m['skipped_buys']} |"
                )

            if any(
                any(k != "offensive" for k in sc.get("mode_summary", {}))
                for sc in p_block["scenarios"]
            ):
                lines.extend(
                    [
                        "",
                        f"#### 모드별 거래수 · 손익 기여도 · 스킵 ({p['name']})",
                        "",
                        "| 전략 | 공격 거래(승/패) | 공격 손익(기여%) | 공격 스킵 | "
                        "방어/공포 모드 | 방어/공포 거래(승/패) | 방어/공포 손익(기여%) | "
                        "방어/공포 스킵 |",
                        "|---|---|---:|---:|---|---|---:|---:|",
                    ]
                )
                for sc in p_block["scenarios"]:
                    ms = sc.get("mode_summary", {})
                    off = ms.get("offensive", {})
                    off_trd = (
                        f"{off.get('trades', 0)}건"
                        f"({off.get('winning_trades', 0)}/{off.get('losing_trades', 0)})"
                    )
                    off_pnl = (
                        f"{_fmt_pnl(float(off.get('pnl', 0.0)), currency)} "
                        f"({float(off.get('pnl_pct_of_capital', 0.0)):+.2f}%)"
                    )
                    off_skip = f"{off.get('skipped', 0)}"

                    if "defensive" in ms:
                        aux_key = "defensive"
                    elif "fear" in ms:
                        aux_key = "fear"
                    else:
                        aux_key = ""

                    if aux_key:
                        aux = ms[aux_key]
                        aux_label = "방어로테이션" if aux_key == "defensive" else "공포과매도"
                        aux_trd = (
                            f"{aux.get('trades', 0)}건"
                            f"({aux.get('winning_trades', 0)}/{aux.get('losing_trades', 0)})"
                        )
                        aux_pnl = (
                            f"{_fmt_pnl(float(aux.get('pnl', 0.0)), currency)} "
                            f"({float(aux.get('pnl_pct_of_capital', 0.0)):+.2f}%)"
                        )
                        aux_skip = f"{aux.get('skipped', 0)}"
                    else:
                        aux_label, aux_trd, aux_pnl, aux_skip = "-", "-", "-", "-"

                    lines.append(
                        f"| `{sc['name']}` | {off_trd} | {off_pnl} | {off_skip} | "
                        f"{aux_label} | {aux_trd} | {aux_pnl} | {aux_skip} |"
                    )

            lines.extend(
                [
                    "",
                    f"#### 종목별 손익 상위 5 / 하위 5 & 스킵 요약 ({p['name']})",
                    "",
                    "| 전략 | 상위 손익 5종목 | 하위 손익 5종목 | 총 스킵 (주요 티커) |",
                    "|---|---|---|---|",
                ]
            )
            for sc in p_block["scenarios"]:
                m = sc["metrics"]
                active_items = [
                    (
                        t,
                        float(sc["pnl_by_ticker"].get(t, 0.0)),
                        int(sc["trades_by_ticker"].get(t, 0)),
                    )
                    for t in sc["trades_by_ticker"]
                    if int(sc["trades_by_ticker"].get(t, 0)) > 0
                    or abs(float(sc["pnl_by_ticker"].get(t, 0.0))) > 1e-9
                ]
                top5 = sorted(active_items, key=lambda x: (-x[1], x[0]))[:5]
                bot5 = sorted(active_items, key=lambda x: (x[1], x[0]))[:5]
                top5_txt = (
                    ", ".join(f"{t}({_fmt_pnl(pnl, currency)}, {cnt}건)" for t, pnl, cnt in top5)
                    if top5
                    else "체결 없음"
                )
                bot5_txt = (
                    ", ".join(f"{t}({_fmt_pnl(pnl, currency)}, {cnt}건)" for t, pnl, cnt in bot5)
                    if bot5
                    else "체결 없음"
                )
                skip_items = sorted(
                    (
                        (t, int(cnt))
                        for t, cnt in sc["skipped_by_ticker"].items()
                        if int(cnt) > 0
                    ),
                    key=lambda x: (-x[1], x[0]),
                )
                total_skips = int(m["skipped_buys"])
                if skip_items:
                    shown = ", ".join(f"{t}:{cnt}" for t, cnt in skip_items[:6])
                    extra = len(skip_items) - 6
                    extra_txt = f" 외 {extra}종목" if extra > 0 else ""
                    skip_summary = f"{total_skips}회 ({shown}{extra_txt})"
                else:
                    skip_summary = f"{total_skips}회 (없음)"
                lines.append(f"| `{sc['name']}` | {top5_txt} | {bot5_txt} | {skip_summary} |")

            lines.extend(
                [
                    "",
                    "<details>",
                    f"<summary>종목별 0주 스킵 & 거래/손익 상세 "
                    f"({grp['name']} · {p['name']})</summary>",
                    "",
                    "| 전략 | 스킵 발생 티커 (횟수) | 거래수 상위/손익 요약 |",
                    "|---|---|---|",
                ]
            )
            for sc in p_block["scenarios"]:
                skips = sorted(
                    (
                        (t, int(cnt))
                        for t, cnt in sc["skipped_by_ticker"].items()
                        if int(cnt) > 0
                    ),
                    key=lambda x: (-x[1], x[0]),
                )
                skip_txt = ", ".join(f"{t}:{cnt}" for t, cnt in skips) if skips else "없음"
                active_sorted = sorted(
                    (
                        (t, int(sc["trades_by_ticker"][t]), float(sc["pnl_by_ticker"][t]))
                        for t in sc["trades_by_ticker"]
                        if sc["trades_by_ticker"].get(t, 0) > 0
                    ),
                    key=lambda x: (-x[2], x[0]),
                )
                active_tickers = [
                    f"{t}({cnt}건, {pnl:+.1f})" for t, cnt, pnl in active_sorted
                ]
                act_txt = ", ".join(active_tickers) if active_tickers else "체결 없음"
                lines.append(f"| `{sc['name']}` | {skip_txt} | {act_txt} |")
            lines.extend(["", "</details>", ""])

    lines.extend(
        [
            "## 한계 고지",
            "- 현재 생존해 있는 대표 종목군 기준이므로 생존자·사후 선택 편향이 존재할 수 있습니다.",
            "- 소액 정수 주수 구조상 주가가 1슬롯 예산을 초과하면 매수가 스킵되며, "
            "물타기 ON 전략은 진입 시 슬롯 잔여 예산을 예약(`reserved_cash`)합니다.",
            "- 동일가중 B&H는 소액(예: `$1,500 / 15 = $100`) 정수 매수가 불가능하므로 "
            "이론적 소수점 기준으로 계산되었습니다.",
            "- 갭 하락 시 손절·트레일링·물타기 모두 시가(`Open`) 체결을 적용했고, "
            "같은 봉 내 손절 우선 보수 가정을 따릅니다.",
            "",
            "## AI 분석 안내 (자동매매 컨텍스트용)",
            *(
                [f"- {note}" for note in suite_result.get("ai_notes", [])]
                if suite_result.get("ai_notes")
                else []
            ),
            "```text",
            HANDOFF_PROMPT,
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def format_portfolio_console_summary(suite_result: dict[str, Any]) -> str:
    """Format concise terminal tables for portfolio rotation experiments."""
    s_info = suite_result["suite"]
    ex = suite_result["execution"]
    currency = str(ex["currency"])
    lines = [
        f"=== backtest-lab Portfolio: {s_info['name']} ===",
        f"Market: {s_info['market'].upper()} | Universe: {len(s_info['tickers'])} tickers | "
        f"Capital: {_fmt_currency(ex['initial_capital'], currency)} | "
        f"Default slots: {ex['max_slots']}",
    ]
    for grp in suite_result["groups"]:
        lines.append("")
        lines.append(f"[{grp['name']}] {grp['description']}")
        for p_block in grp["periods"]:
            p = p_block["period"]
            bm_bits = [
                f"{bm['label']} {bm['metrics']['total_return_pct']:+.1f}% "
                f"(MDD -{bm['metrics']['mdd_pct']:.1f}%)"
                for bm in p_block["benchmarks"]
            ]
            lines.append(f"  -- {p['name']} ({p['start']}~{p['end']}) | " + " | ".join(bm_bits))
            lines.append(
                f"     {'Strategy':<24} {'Sl':>2} {'Ret':>8} {'CAGR':>7} {'MDD':>8} "
                f"{'Shrp':>5} {'Calm':>5} {'Win%':>6} {'Trd':>4} {'Exp%':>6} "
                f"{'Hold':>5} {'MaxL':>4} {'Skip':>4}"
            )
            for sc in p_block["scenarios"]:
                m = sc["metrics"]
                lines.append(
                    f"     {sc['name']:<24} {sc['max_slots']:>2} "
                    f"{m['total_return_pct']:>+7.2f}% {m['cagr_pct']:>+6.2f}% "
                    f"{-m['mdd_pct']:>7.2f}% {m['sharpe_ratio']:>5.2f} "
                    f"{_fmt_ratio(m['calmar_ratio']):>5} {m['win_rate_pct']:>5.1f}% "
                    f"{m['num_trades']:>4} {m['exposure_pct']:>5.1f}% "
                    f"{m['avg_bars_held']:>4.1f}d {m['max_consecutive_losses']:>4} "
                    f"{m['skipped_buys']:>4}"
                )
    return "\n".join(lines)
