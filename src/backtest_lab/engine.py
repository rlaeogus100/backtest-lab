"""Core backtest simulator and grid search engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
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
    """Completed trade leg (partial or full exit) record."""

    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: float
    pnl: float
    return_pct: float
    exit_reason: str
    bars_held: int
    position_id: int = 0
    is_partial: bool = False
    cost_basis: float = 0.0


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


def _slice_eval_window(
    signals: pd.DataFrame,
    eval_start: str | None,
    eval_end: str | None,
) -> pd.DataFrame:
    if eval_start is None and eval_end is None:
        return signals
    mask = pd.Series(True, index=signals.index, dtype=bool)
    if eval_start is not None:
        mask &= signals.index >= pd.Timestamp(eval_start)
    if eval_end is not None:
        mask &= signals.index <= pd.Timestamp(eval_end)
    sliced = signals.loc[mask]
    if sliced.empty:
        raise ValueError(
            f"No bars available in evaluation window ({eval_start} ~ {eval_end})."
        )
    return sliced


def run_backtest(
    df: pd.DataFrame,
    strategy: StrategyConfig,
    execution: ExecutionConfig | None = None,
    keep_series: bool = True,
    keep_signals: bool | None = None,
    benchmark_df: pd.DataFrame | None = None,
    eval_start: str | None = None,
    eval_end: str | None = None,
) -> BacktestResult:
    """Run a single long-only Next-Open backtest with conservative intraday exits."""
    if df.empty:
        raise ValueError("Input OHLCV DataFrame must not be empty.")

    cfg = execution or ExecutionConfig()
    full_signals = (
        generate_signals(df, strategy, benchmark_df=benchmark_df)
        if benchmark_df is not None
        else generate_signals(df, strategy)
    )
    if "ATR" in full_signals.columns:
        full_signals["Prev_ATR"] = full_signals["ATR"].shift(1)
    signals = _slice_eval_window(full_signals, eval_start, eval_end)

    opens = signals["Open"].to_numpy(dtype=float)
    highs = signals["High"].to_numpy(dtype=float)
    lows = signals["Low"].to_numpy(dtype=float)
    closes = signals["Close"].to_numpy(dtype=float)
    entry_sigs = signals["entry_signal"].to_numpy(dtype=bool)
    exit_sigs = signals["exit_signal"].to_numpy(dtype=bool)
    prev_atrs = (
        signals["Prev_ATR"].to_numpy(dtype=float)
        if "Prev_ATR" in signals.columns
        else np.zeros(len(signals), dtype=float)
    )
    dates = signals.index

    has_trailing = (strategy.trailing_stop_pct is not None) or (strategy.ts_atr_mult is not None)

    n_bars = len(signals)
    cash = float(cfg.initial_capital)
    shares = 0.0
    avg_entry_price = 0.0
    first_entry_price = 0.0
    entry_date = ""
    remaining_cost_basis = 0.0
    entry_bar_idx = 0
    peak_price = 0.0
    entry_atr = 0.0
    position_id = 0
    scaled_in = False
    partial_tp_done = False
    trailing_active = False
    pending_action: str | None = None

    skipped_buys = 0
    partial_tp_count = 0
    scale_in_count = 0
    trades: list[Trade] = []
    equity_values: list[float] = []
    cash_ratios: list[float] = []

    def size_qty(budget: float, unit_cost: float) -> float:
        if unit_cost <= 0.0 or budget <= 0.0:
            return 0.0
        if cfg.allow_fractional:
            return budget / unit_cost
        return float(int(budget // unit_cost))

    def close_shares(
        bar_idx: int,
        raw_exit_price: float,
        reason: str,
        sell_qty: float,
        is_partial: bool,
    ) -> None:
        nonlocal cash, shares, avg_entry_price, first_entry_price, entry_date
        nonlocal remaining_cost_basis, entry_bar_idx, peak_price, entry_atr
        nonlocal scaled_in, partial_tp_done, trailing_active

        exec_exit_price = raw_exit_price * (1.0 - cfg.slippage_pct)
        gross_proceeds = sell_qty * exec_exit_price
        exit_fees = gross_proceeds * (cfg.commission_pct + cfg.sell_tax_pct)
        net_proceeds = gross_proceeds - exit_fees
        cash += net_proceeds

        portion_ratio = (sell_qty / shares) if (is_partial and shares > 0.0) else 1.0
        cost_slice = remaining_cost_basis * portion_ratio
        remaining_cost_basis = max(0.0, remaining_cost_basis - cost_slice)
        pnl = net_proceeds - cost_slice
        ret_pct = ((net_proceeds / cost_slice) - 1.0) * 100.0 if cost_slice > 0.0 else 0.0

        trades.append(
            Trade(
                entry_date=entry_date,
                exit_date=_format_ts(dates[bar_idx]),
                entry_price=avg_entry_price,
                exit_price=exec_exit_price,
                shares=sell_qty,
                pnl=pnl,
                return_pct=ret_pct,
                exit_reason=reason,
                bars_held=max(1, bar_idx - entry_bar_idx + 1),
                position_id=position_id,
                is_partial=is_partial,
                cost_basis=cost_slice,
            )
        )
        shares -= sell_qty
        if not is_partial or shares <= 1e-12:
            shares = 0.0
            avg_entry_price = 0.0
            first_entry_price = 0.0
            entry_date = ""
            remaining_cost_basis = 0.0
            entry_bar_idx = 0
            peak_price = 0.0
            entry_atr = 0.0
            scaled_in = False
            partial_tp_done = False
            trailing_active = False

    for i in range(n_bars):
        if pending_action == "BUY" and shares == 0.0:
            exec_buy_price = opens[i] * (1.0 + cfg.slippage_pct)
            unit_cost = exec_buy_price * (1.0 + cfg.commission_pct)
            entry_budget = (
                cash * strategy.initial_entry_ratio if strategy.scale_in_enabled else cash
            )
            qty = size_qty(entry_budget, unit_cost)

            if qty > 0.0:
                total_cost = qty * unit_cost
                cash = max(0.0, cash - total_cost)
                position_id += 1
                shares = qty
                avg_entry_price = exec_buy_price
                first_entry_price = exec_buy_price
                entry_date = _format_ts(dates[i])
                remaining_cost_basis = total_cost
                entry_bar_idx = i
                peak_price = exec_buy_price
                atr_val = prev_atrs[i]
                entry_atr = float(atr_val) if np.isfinite(atr_val) and atr_val > 0.0 else 0.0
                scaled_in = False
                partial_tp_done = False
                trailing_active = has_trailing and not strategy.trailing_activate_on_partial
            else:
                skipped_buys += 1
        elif pending_action == "SELL" and shares > 0.0:
            close_shares(i, opens[i], "signal", shares, is_partial=False)

        pending_action = None

        if shares > 0.0:
            # Evaluate stops before updating peak_price with highs[i] so we never assume
            # today's intraday high occurred before today's low.
            stop_candidates: list[tuple[float, str]] = []
            if strategy.sl_atr_mult is not None and entry_atr > 0.0:
                sl_lvl = avg_entry_price - entry_atr * strategy.sl_atr_mult
                if strategy.sl_max_loss_pct is not None:
                    sl_lvl = max(sl_lvl, avg_entry_price * (1.0 - strategy.sl_max_loss_pct))
                if sl_lvl > 0.0:
                    stop_candidates.append((sl_lvl, "stop_loss"))
            elif strategy.stop_loss_pct is not None:
                stop_candidates.append(
                    (avg_entry_price * (1.0 - strategy.stop_loss_pct), "stop_loss")
                )

            if trailing_active:
                ts_peak_lvl: float | None = None
                if strategy.ts_atr_mult is not None and entry_atr > 0.0:
                    ts_peak_lvl = peak_price - entry_atr * strategy.ts_atr_mult
                elif strategy.trailing_stop_pct is not None:
                    ts_peak_lvl = peak_price * (1.0 - strategy.trailing_stop_pct)

                ts_floor_lvl = (
                    avg_entry_price * (1.0 + strategy.trailing_floor_pct)
                    if strategy.trailing_floor_pct is not None
                    else None
                )
                if ts_peak_lvl is not None and ts_floor_lvl is not None:
                    if ts_floor_lvl > ts_peak_lvl:
                        stop_candidates.append((ts_floor_lvl, "trailing_floor"))
                    else:
                        stop_candidates.append((ts_peak_lvl, "trailing_stop"))
                elif ts_peak_lvl is not None:
                    stop_candidates.append((ts_peak_lvl, "trailing_stop"))
                elif ts_floor_lvl is not None:
                    stop_candidates.append((ts_floor_lvl, "trailing_floor"))

            hit_stops = [(lvl, reason) for lvl, reason in stop_candidates if lows[i] <= lvl]
            if hit_stops:
                trigger, reason = max(
                    hit_stops,
                    key=lambda item: (item[0], 1 if item[1] == "stop_loss" else 0),
                )
                close_shares(i, min(opens[i], trigger), reason, shares, is_partial=False)
            else:
                if (
                    strategy.scale_in_enabled
                    and not scaled_in
                    and not partial_tp_done
                    and i > entry_bar_idx
                ):
                    si_trigger = first_entry_price * (1.0 - strategy.scale_in_drop_pct)
                    if lows[i] <= si_trigger:
                        fill_base = min(opens[i], si_trigger)
                        exec_add_price = fill_base * (1.0 + cfg.slippage_pct)
                        unit_add_cost = exec_add_price * (1.0 + cfg.commission_pct)
                        add_qty = size_qty(cash, unit_add_cost)
                        if add_qty > 0.0:
                            add_total_cost = add_qty * unit_add_cost
                            cash = max(0.0, cash - add_total_cost)
                            new_shares = shares + add_qty
                            avg_entry_price = (
                                shares * avg_entry_price + add_qty * exec_add_price
                            ) / new_shares
                            shares = new_shares
                            remaining_cost_basis += add_total_cost
                            scale_in_count += 1
                        scaled_in = True

                if (
                    shares > 0.0
                    and not partial_tp_done
                    and (
                        strategy.partial_tp_pct is not None
                        or strategy.partial_tp_atr_mult is not None
                    )
                ):
                    ptp_lvl: float | None = None
                    if strategy.partial_tp_atr_mult is not None and entry_atr > 0.0:
                        ptp_lvl = avg_entry_price + entry_atr * strategy.partial_tp_atr_mult
                    elif strategy.partial_tp_pct is not None:
                        ptp_lvl = avg_entry_price * (1.0 + strategy.partial_tp_pct)

                    if ptp_lvl is not None and highs[i] >= ptp_lvl:
                        fill_base = max(opens[i], ptp_lvl)
                        sell_qty = (
                            shares * strategy.partial_tp_ratio
                            if cfg.allow_fractional
                            else float(int(shares * strategy.partial_tp_ratio))
                        )
                        if 0.0 < sell_qty < shares:
                            close_shares(i, fill_base, "partial_tp", sell_qty, is_partial=True)
                            partial_tp_count += 1
                        partial_tp_done = True
                        if strategy.trailing_activate_on_partial and has_trailing:
                            trailing_active = True
                            peak_price = max(peak_price, fill_base)

                if (
                    shares > 0.0
                    and strategy.partial_tp_pct is None
                    and strategy.partial_tp_atr_mult is None
                ):
                    tp_lvl: float | None = None
                    if strategy.tp_atr_mult is not None and entry_atr > 0.0:
                        tp_lvl = avg_entry_price + entry_atr * strategy.tp_atr_mult
                    elif strategy.take_profit_pct is not None:
                        tp_lvl = avg_entry_price * (1.0 + strategy.take_profit_pct)
                    if tp_lvl is not None and highs[i] >= tp_lvl:
                        close_shares(
                            i,
                            max(opens[i], tp_lvl),
                            "take_profit",
                            shares,
                            is_partial=False,
                        )

                if shares > 0.0:
                    peak_price = max(peak_price, highs[i])

        if shares > 0.0 and strategy.max_hold_days is not None:
            bars_held = i - entry_bar_idx + 1
            if bars_held >= strategy.max_hold_days and not (
                trailing_active and strategy.pause_max_hold_on_trailing
            ):
                close_shares(i, closes[i], "max_hold", shares, is_partial=False)

        if i == n_bars - 1 and shares > 0.0:
            close_shares(i, closes[i], "end_of_data", shares, is_partial=False)

        equity = cash + shares * closes[i]
        equity_values.append(equity)
        cash_ratios.append((cash / equity * 100.0) if equity > 0.0 else 100.0)

        if i < n_bars - 1:
            if shares == 0.0 and entry_sigs[i]:
                pending_action = "BUY"
            elif (
                shares > 0.0
                and exit_sigs[i]
                and not (strategy.indicator_exit_only_before_partial and partial_tp_done)
            ):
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
        partial_tp_count=partial_tp_count,
        scale_in_count=scale_in_count,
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
    benchmark_df: pd.DataFrame | None = None,
    eval_start: str | None = None,
    eval_end: str | None = None,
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
        run_backtest(
            df,
            strat,
            execution=cfg,
            keep_series=False,
            keep_signals=False,
            benchmark_df=benchmark_df,
            eval_start=eval_start,
            eval_end=eval_end,
        )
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
                    benchmark_df=benchmark_df,
                    eval_start=eval_start,
                    eval_end=eval_end,
                )
            )
        else:
            final_results.append(res)

    bh_df = _slice_eval_window(df, eval_start, eval_end)
    bh_equity, bh_metrics = compute_buy_and_hold(
        df=bh_df,
        initial_capital=cfg.initial_capital,
        commission_pct=cfg.commission_pct,
        slippage_pct=cfg.slippage_pct,
        allow_fractional=cfg.allow_fractional,
        risk_free_rate=cfg.risk_free_rate,
        periods_per_year=cfg.periods_per_year,
    )
    return final_results, bh_equity, bh_metrics
