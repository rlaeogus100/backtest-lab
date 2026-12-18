"""CLI entry point and parameter grid expansion."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from backtest_lab.data import (
    MARKET_PRESETS,
    MarketDataProvider,
    YFinanceProvider,
    infer_market,
)
from backtest_lab.engine import ExecutionConfig, grid_search
from backtest_lab.experiment import (
    format_experiment_console_summary,
    load_experiment_suite,
    run_experiment_suite,
    write_experiment_reports,
)
from backtest_lab.portfolio_experiment import (
    format_portfolio_console_summary,
    load_portfolio_suite,
    run_portfolio_suite,
    write_portfolio_reports,
)
from backtest_lab.report import (
    format_console_table,
    generate_html_report,
    generate_summary_files,
)
from backtest_lab.strategy import StrategyConfig

_GRID_DEFAULTS: dict[str, Any] = {
    "use_rsi": True,
    "rsi_period": 14,
    "rsi_oversold": 35.0,
    "rsi_overbought": 70.0,
    "use_macd": True,
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,
    "macd_mode": "cross",
    "use_bb": False,
    "bb_period": 20,
    "bb_std": 2.0,
    "entry_mode": "all",
    "exit_mode": "any",
    "stop_loss_pct": 0.05,
    "take_profit_pct": 0.10,
    "trailing_stop_pct": None,
}


def _parse_optional_float_token(raw: str) -> float | None:
    cleaned = raw.strip().lower()
    if cleaned in {"none", "null", "off", "-"}:
        return None
    return float(cleaned)


def _as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        if not value:
            raise ValueError("Grid parameter lists must not be empty.")
        return value
    return [value]


def estimate_grid_size(grid: dict[str, Any]) -> int:
    """Compute raw Cartesian product size before instantiating StrategyConfigs."""
    unknown = set(grid) - set(_GRID_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown grid parameter(s): {sorted(unknown)}")
    sizes = [len(_as_list(grid.get(key, default))) for key, default in _GRID_DEFAULTS.items()]
    return math.prod(sizes)


def expand_strategy_configs(grid: dict[str, Any]) -> tuple[list[StrategyConfig], int]:
    """Expand a parameter grid into valid StrategyConfig instances and count invalid skips."""
    unknown = set(grid) - set(_GRID_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown grid parameter(s): {sorted(unknown)}")

    keys = list(_GRID_DEFAULTS.keys())
    value_lists = [_as_list(grid.get(key, _GRID_DEFAULTS[key])) for key in keys]

    valid: list[StrategyConfig] = []
    invalid_skipped = 0
    for combo in itertools.product(*value_lists):
        kwargs = dict(zip(keys, combo, strict=True))
        try:
            valid.append(StrategyConfig(**kwargs))
        except ValueError:
            invalid_skipped += 1

    if not valid:
        raise ValueError("No valid StrategyConfig combinations could be generated from the grid.")
    return valid, invalid_skipped


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="backtest-lab",
        description="Stateless public market data backtester & strategy lab (KR/US).",
    )
    parser.add_argument("--config", type=Path, help="Path to JSON configuration file.")
    parser.add_argument(
        "--experiment",
        type=Path,
        help="Path to multi-ticker / multi-period experiment suite JSON file.",
    )
    parser.add_argument(
        "--portfolio",
        type=Path,
        help="Path to shared-pool portfolio rotation suite JSON file.",
    )
    parser.add_argument("--ticker", type=str, help="Ticker symbol (e.g. 069500.KS, QQQM).")
    parser.add_argument("--market", choices=["kr", "us"], help="Market preset (kr or us).")
    parser.add_argument("--start", type=str, help="Start date (YYYY-MM-DD).")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD).")
    parser.add_argument("--interval", type=str, help="Bar interval (default: 1d).")

    parser.add_argument("--capital", type=float, help="Initial capital.")
    parser.add_argument("--currency", type=str, help="Currency label (e.g. KRW, USD).")
    parser.add_argument("--commission-pct", type=float, help="Per-side commission rate.")
    parser.add_argument("--sell-tax-pct", type=float, help="Sell-side tax rate.")
    parser.add_argument("--slippage-pct", type=float, help="One-way slippage rate.")
    parser.add_argument(
        "--allow-fractional",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow fractional share sizing (default: false / whole shares).",
    )
    parser.add_argument("--risk-free-rate", type=float, help="Annualized risk-free rate.")

    parser.add_argument("--use-rsi", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use-macd", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--use-bb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rsi-period", nargs="+", type=int)
    parser.add_argument("--rsi-oversold", nargs="+", type=float)
    parser.add_argument("--rsi-overbought", nargs="+", type=float)
    parser.add_argument("--macd-mode", nargs="+", choices=["cross", "trend"])
    parser.add_argument("--bb-period", nargs="+", type=int)
    parser.add_argument("--bb-std", nargs="+", type=float)
    parser.add_argument("--entry-mode", nargs="+", choices=["all", "any"])
    parser.add_argument("--exit-mode", nargs="+", choices=["all", "any"])
    parser.add_argument("--stop-loss", nargs="+", type=str, help="Float (e.g. 0.05) or 'none'.")
    parser.add_argument("--take-profit", nargs="+", type=str, help="Float (e.g. 0.10) or 'none'.")
    parser.add_argument(
        "--trailing-stop", nargs="+", type=str, help="Float (e.g. 0.04) or 'none'."
    )

    parser.add_argument(
        "--sort-by",
        choices=[
            "sharpe_ratio",
            "total_return_pct",
            "cagr_pct",
            "mdd_pct",
            "win_rate_pct",
            "profit_factor",
        ],
        help="Metric used to rank combinations.",
    )
    parser.add_argument("--max-combinations", type=int, default=500)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Output HTML path.")
    parser.add_argument("--inline-js", action="store_true", help="Embed Plotly JS offline.")
    return parser


def _default_output_path(ticker: str) -> Path:
    safe_ticker = re.sub(r"[^A-Za-z0-9._-]+", "_", ticker).strip("_") or "backtest"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("reports") / f"{safe_ticker}_{stamp}.html"


def _resolve_run_settings(args: argparse.Namespace) -> tuple[
    str, str, str, str, ExecutionConfig, dict[str, Any], str, Path
]:
    file_cfg: dict[str, Any] = {}
    if args.config is not None:
        if not args.config.exists():
            raise ValueError(f"Config file not found: {args.config}")
        file_cfg = json.loads(args.config.read_text(encoding="utf-8"))

    ticker = args.ticker or file_cfg.get("ticker")
    if not ticker:
        raise ValueError("--ticker is required (either via CLI or --config JSON).")

    market = args.market or file_cfg.get("market") or infer_market(ticker)
    preset = MARKET_PRESETS[market]

    start = args.start or file_cfg.get("start")
    end = args.end or file_cfg.get("end")
    if not start or not end:
        raise ValueError("--start and --end (YYYY-MM-DD) are required.")
    interval = args.interval or file_cfg.get("interval", "1d")

    capital = (
        args.capital
        if args.capital is not None
        else float(file_cfg.get("capital", preset["default_capital"]))
    )
    currency = args.currency or file_cfg.get("currency", preset["currency"])
    commission_pct = (
        args.commission_pct
        if args.commission_pct is not None
        else float(file_cfg.get("commission_pct", preset["commission_pct"]))
    )
    sell_tax_pct = (
        args.sell_tax_pct
        if args.sell_tax_pct is not None
        else float(file_cfg.get("sell_tax_pct", preset["sell_tax_pct"]))
    )
    slippage_pct = (
        args.slippage_pct
        if args.slippage_pct is not None
        else float(file_cfg.get("slippage_pct", preset["slippage_pct"]))
    )
    allow_fractional = (
        args.allow_fractional
        if args.allow_fractional is not None
        else bool(file_cfg.get("allow_fractional", False))
    )
    risk_free_rate = (
        args.risk_free_rate
        if args.risk_free_rate is not None
        else float(file_cfg.get("risk_free_rate", 0.0))
    )

    execution = ExecutionConfig(
        initial_capital=capital,
        currency=currency,
        commission_pct=commission_pct,
        sell_tax_pct=sell_tax_pct,
        slippage_pct=slippage_pct,
        allow_fractional=allow_fractional,
        risk_free_rate=risk_free_rate,
    )

    grid: dict[str, Any] = dict(file_cfg.get("grid", {}))
    cli_overrides: dict[str, Any] = {
        "use_rsi": args.use_rsi,
        "use_macd": args.use_macd,
        "use_bb": args.use_bb,
        "rsi_period": args.rsi_period,
        "rsi_oversold": args.rsi_oversold,
        "rsi_overbought": args.rsi_overbought,
        "macd_mode": args.macd_mode,
        "bb_period": args.bb_period,
        "bb_std": args.bb_std,
        "entry_mode": args.entry_mode,
        "exit_mode": args.exit_mode,
    }
    for key, val in cli_overrides.items():
        if val is not None:
            grid[key] = val

    if args.stop_loss is not None:
        grid["stop_loss_pct"] = [_parse_optional_float_token(x) for x in args.stop_loss]
    if args.take_profit is not None:
        grid["take_profit_pct"] = [_parse_optional_float_token(x) for x in args.take_profit]
    if args.trailing_stop is not None:
        grid["trailing_stop_pct"] = [_parse_optional_float_token(x) for x in args.trailing_stop]

    sort_by = args.sort_by or file_cfg.get("sort_by", "sharpe_ratio")
    output_path = args.output or (
        Path(file_cfg["output"]) if "output" in file_cfg else _default_output_path(ticker)
    )
    return ticker, start, end, interval, execution, grid, sort_by, output_path


def main(argv: list[str] | None = None, provider: MarketDataProvider | None = None) -> int:
    """Run the backtest-lab CLI workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.experiment is not None:
        try:
            suite = load_experiment_suite(args.experiment)
            suite_result = run_experiment_suite(suite, provider=provider)
            if args.output is not None:
                out_dir = args.output.parent
                stem = args.output.stem
            else:
                out_dir = Path("reports")
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_stem = suite.output_stem or f"exp_{suite.market}"
                stem = f"{base_stem}_{stamp}"
            md_path, json_path = write_experiment_reports(suite_result, out_dir, stem)
        except (ValueError, RuntimeError, json.JSONDecodeError, KeyError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(format_experiment_console_summary(suite_result))
        print(f"\nAI summary  : {md_path} (includes ready-to-paste handoff prompt)")
        print(f"JSON summary: {json_path}")
        return 0

    if args.portfolio is not None:
        try:
            suite = load_portfolio_suite(args.portfolio)
            suite_result = run_portfolio_suite(suite, provider=provider)
            if args.output is not None:
                out_dir = args.output.parent
                stem = args.output.stem
            else:
                out_dir = Path("reports")
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_stem = suite.output_stem or f"portfolio_{suite.market}"
                stem = f"{base_stem}_{stamp}"
            md_path, json_path = write_portfolio_reports(suite_result, out_dir, stem)
        except (ValueError, RuntimeError, json.JSONDecodeError, KeyError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        print(format_portfolio_console_summary(suite_result))
        print(f"\nAI summary  : {md_path} (includes ready-to-paste handoff prompt)")
        print(f"JSON summary: {json_path}")
        return 0

    try:
        ticker, start, end, interval, execution, grid, sort_by, output_path = _resolve_run_settings(
            args
        )
        raw_grid_size = estimate_grid_size(grid)
        if raw_grid_size > args.max_combinations:
            raise ValueError(
                f"Grid size ({raw_grid_size}) exceeds --max-combinations "
                f"({args.max_combinations}). "
                "Narrow the parameter grid or raise --max-combinations explicitly."
            )

        configs, invalid_skipped = expand_strategy_configs(grid)
        active_provider = provider or YFinanceProvider()
        market_data = active_provider.fetch(ticker=ticker, start=start, end=end, interval=interval)

        results, bh_equity, bh_metrics = grid_search(
            df=market_data.df,
            configs=configs,
            execution=execution,
            sort_by=sort_by,
            top_n_series=min(5, args.top_n),
            max_combinations=args.max_combinations,
        )

        html_path = generate_html_report(
            market_data=market_data,
            results=results,
            bh_equity=bh_equity,
            bh_metrics=bh_metrics,
            execution=execution,
            output_path=output_path,
            top_n=min(5, args.top_n),
            inline_js=args.inline_js,
        )
        md_path, json_path = generate_summary_files(
            market_data=market_data,
            results=results,
            bh_metrics=bh_metrics,
            execution=execution,
            html_path=html_path,
            top_n=args.top_n,
        )
    except (ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if invalid_skipped > 0:
        print(f"Note: skipped {invalid_skipped} invalid parameter combination(s).")
    print(format_console_table(results, bh_metrics, market_data, execution, top_n=args.top_n))
    print(f"HTML report : {html_path}")
    print(f"AI summary  : {md_path} (includes ready-to-paste handoff prompt)")
    print(f"JSON summary: {json_path}")
    return 0
