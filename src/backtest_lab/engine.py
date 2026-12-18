"""Core backtest simulator and grid search engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from backtest_lab.metrics import (
    PerformanceMetrics,
    compute_buy_and_hold,
    compute_metrics,
)
from backtest_lab.strategy import StrategyConfig, generate_signals

_SORT_METRICS = {
    "sharpe_ratio",
    "total_return_pct",
    "cagr_pct",
    "mdd_pct",
    "win_rate_pct",
    "profit_factor",
}


@dataclass(frozen=True)
class ExecutionConfig:
    """Portfolio, fee, and execution rules for simulation."""

    initial_capital: float = 1_000_000.0
    currency: str = "KRW"
    commission_pct: float = 0.00015
    sell_tax_pct: float = 0.0
    slippage_pct: float = 0.0005
    allow_fractional: bool = False
    risk_free_rate: float = 0.0
    periods_per_year: int = 252
    min_trades_warning: int = 5

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0.")
        if self.commission_pct < 0 or self.sell_tax_pct < 0 or self.slippage_pct < 0:
            raise ValueError("Fee and slippage rates must be >= 0.")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution configuration to a plain dict."""
        return asdict(self)


@dataclass(frozen=True)
class Trade:
    """Completed round-trip trade record."""

    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: float
    pnl: float
    return_pct: float
    exit_reason: str
    bars_held: int


@dataclass
class BacktestResult:
    """Result of simulating a single StrategyConfig."""

    strategy: StrategyConfig
    metrics: PerformanceMetrics
    trades: list[Trade]
    equity_curve: pd.Series | None = None
    signals_df: pd.DataFrame | None = None
    warnings: list[str] = field(default_factory=list)


def _format_ts(ts: Any) -> str:
    if hasattr(ts, "strftime"):
        return str(ts.strftime("%Y-%m-%d"))
    return str(ts)


def run_backtest(
    df: pd.DataFrame,
    strategy: StrategyConfig,
    execution: ExecutionConfig | None = None,
    keep_series: bool = True,
    keep_signals: bool | None = None,
) -> BacktestResult:
    """Run a single long-only Next-Open backtest with conservative intraday stops."""
    if df.empty:
        raise ValueError("Input OHLCV DataFrame must not be empty.")

    cfg = execution or ExecutionConfig()
    signals = generate_signals(df, strategy)

    opens = signals["Open"].to_numpy(dtype=float)
    highs = signals["High"].to_numpy(dtype=float)
    lows = signals["Low"].to_numpy(dtype=float)
    closes = signals["Close"].to_numpy(dtype=float)
    entry_sigs = signals["entry_signal"].to_numpy(dtype=bool)
    exit_sigs = signals["exit_signal"].to_numpy(dtype=bool)
    dates = signals.index

    n_bars = len(signals)
    cash = float(cfg.initial_capital)
    shares = 0.0
    entry_price = 0.0
    entry_date = ""
    entry_cost = 0.0
    entry_bar_idx = 0
    peak_price = 0.0
    pending_action: str | None = None

    skipped_buys = 0
    trades: list[Trade] = []
    equity_values: list[float] = []
    cash_ratios: list[float] = []

    def close_position(bar_idx: int, raw_exit_price: float, reason: str) -> None:
        nonlocal cash, shares, entry_price, entry_date, entry_cost, entry_bar_idx, peak_price
        exec_exit_price = raw_exit_price * (1.0 - cfg.slippage_pct)
        gross_proceeds = shares * exec_exit_price
        exit_fees = gross_proceeds * (cfg.commission_pct + cfg.sell_tax_pct)
        net_proceeds = gross_proceeds - exit_fees
        cash += net_proceeds

        pnl = net_proceeds - entry_cost
        ret_pct = ((net_proceeds / entry_cost) - 1.0) * 100.0 if entry_cost > 0 else 0.0
        trades.append(
            Trade(
                entry_date=entry_date,
                exit_date=_format_ts(dates[bar_idx]),
                entry_price=entry_price,
                exit_price=exec_exit_price,
                shares=shares,
                pnl=pnl,
                return_pct=ret_pct,
                exit_reason=reason,
                bars_held=max(1, bar_idx - entry_bar_idx + 1),
            )
        )
        shares = 0.0
        entry_price = 0.0
        entry_date = ""
        entry_cost = 0.0
        entry_bar_idx = 0
        peak_price = 0.0

    for i in range(n_bars):
        if pending_action == "BUY" and shares == 0.0:
            exec_buy_price = opens[i] * (1.0 + cfg.slippage_pct)
            unit_cost = exec_buy_price * (1.0 + cfg.commission_pct)
            if unit_cost > 0.0 and cash > 0.0:
                if cfg.allow_fractional:
                    qty = cash / unit_cost
                else:
                    qty = float(int(cash // unit_cost))
            else:
                qty = 0.0

            if qty > 0.0:
                gross_cost = qty * exec_buy_price
                fee = gross_cost * cfg.commission_pct
                total_cost = gross_cost + fee
                cash = max(0.0, cash - total_cost)
                shares = qty
                entry_price = exec_buy_price
                entry_date = _format_ts(dates[i])
                entry_cost = total_cost
                entry_bar_idx = i
                peak_price = exec_buy_price
            else:
                skipped_buys += 1
        elif pending_action == "SELL" and shares > 0.0:
            close_position(i, opens[i], "signal")

        pending_action = None

        if shares > 0.0:
            # Evaluate stops before updating peak_price with highs[i] so we never assume
            # today's intraday high occurred before today's low.
            stop_candidates: list[tuple[float, str]] = []
            if strategy.stop_loss_pct is not None:
                stop_candidates.append((entry_price * (1.0 - strategy.stop_loss_pct), "stop_loss"))
            if strategy.trailing_stop_pct is not None:
                stop_candidates.append(
                    (peak_price * (1.0 - strategy.trailing_stop_pct), "trailing_stop")
                )

            hit_stops = [(lvl, reason) for lvl, reason in stop_candidates if lows[i] <= lvl]
            if hit_stops:
                trigger, reason = max(
                    hit_stops,
                    key=lambda item: (item[0], 1 if item[1] == "stop_loss" else 0),
                )
                fill_base = min(opens[i], trigger)
                close_position(i, fill_base, reason)
            elif strategy.take_profit_pct is not None:
                tp_level = entry_price * (1.0 + strategy.take_profit_pct)
                if highs[i] >= tp_level:
                    fill_base = max(opens[i], tp_level)
                    close_position(i, fill_base, "take_profit")

            if shares > 0.0:
                peak_price = max(peak_price, highs[i])

        if i == n_bars - 1 and shares > 0.0:
            close_position(i, closes[i], "end_of_data")

        equity = cash + shares * closes[i]
        equity_values.append(equity)
        cash_ratios.append((cash / equity * 100.0) if equity > 0.0 else 100.0)

        if i < n_bars - 1:
            if shares == 0.0 and entry_sigs[i]:
                pending_action = "BUY"
            elif shares > 0.0 and exit_sigs[i]:
                pending_action = "SELL"

    equity_curve = pd.Series(equity_values, index=dates, name="Equity", dtype=float)
    avg_cash_ratio = sum(cash_ratios) / len(cash_ratios) if cash_ratios else 100.0

    metrics = compute_metrics(
        equity_curve=equity_curve,
        trades=trades,
        initial_capital=cfg.initial_capital,
        risk_free_rate=cfg.risk_free_rate,
        periods_per_year=cfg.periods_per_year,
        skipped_buys=skipped_buys,
        avg_cash_ratio_pct=avg_cash_ratio,
    )

    warnings: list[str] = []
    if metrics.num_trades == 0:
        warnings.append("No trades executed under this configuration.")
    elif metrics.num_trades < cfg.min_trades_warning:
        warnings.append(
            f"Low sample size: {metrics.num_trades} trades (< {cfg.min_trades_warning}); "
            "high risk of statistical noise."
        )
    if skipped_buys > 0:
        warnings.append(
            f"{skipped_buys} buy signal(s) skipped due to insufficient capital for 1 whole share."
        )

    store_signals = keep_series if keep_signals is None else keep_signals
    return BacktestResult(
        strategy=strategy,
        metrics=metrics,
        trades=trades,
        equity_curve=equity_curve if keep_series else None,
        signals_df=signals if store_signals else None,
        warnings=warnings,
    )


def _sort_key(result: BacktestResult, sort_by: str) -> tuple[float, float, float]:
    metrics = result.metrics
    raw_val = getattr(metrics, sort_by)
    if sort_by == "profit_factor":
        primary = float("inf") if raw_val is None else float(raw_val)
    elif sort_by == "mdd_pct":
        primary = -float(raw_val)
    else:
        primary = float(raw_val)
    return (primary, float(metrics.total_return_pct), -float(metrics.mdd_pct))


def grid_search(
    df: pd.DataFrame,
    configs: list[StrategyConfig],
    execution: ExecutionConfig | None = None,
    sort_by: str = "sharpe_ratio",
    top_n_series: int = 5,
    max_combinations: int = 500,
) -> tuple[list[BacktestResult], pd.Series, PerformanceMetrics]:
    """Run grid search over StrategyConfigs while keeping memory bounded."""
    if not configs:
        raise ValueError("configs must contain at least 1 StrategyConfig.")
    if len(configs) > max_combinations:
        raise ValueError(
            f"Combination count ({len(configs)}) exceeds max_combinations ({max_combinations}). "
            "Reduce the grid or increase --max-combinations explicitly."
        )
    if sort_by not in _SORT_METRICS:
        valid = ", ".join(sorted(_SORT_METRICS))
        raise ValueError(f"Unsupported sort_by '{sort_by}'. Choose from: {valid}")

    cfg = execution or ExecutionConfig()
    light_results = [
        run_backtest(df, strat, execution=cfg, keep_series=False, keep_signals=False)
        for strat in configs
    ]
    light_results.sort(key=lambda r: _sort_key(r, sort_by), reverse=True)

    keep_count = max(0, min(top_n_series, len(light_results)))
    final_results: list[BacktestResult] = []
    for idx, res in enumerate(light_results):
        if idx < keep_count:
            final_results.append(
                run_backtest(
                    df,
                    res.strategy,
                    execution=cfg,
                    keep_series=True,
                    keep_signals=(idx == 0),
                )
            )
        else:
            final_results.append(res)

    bh_equity, bh_metrics = compute_buy_and_hold(
        df=df,
        initial_capital=cfg.initial_capital,
        commission_pct=cfg.commission_pct,
        slippage_pct=cfg.slippage_pct,
        allow_fractional=cfg.allow_fractional,
        risk_free_rate=cfg.risk_free_rate,
        periods_per_year=cfg.periods_per_year,
    )
    return final_results, bh_equity, bh_metrics
