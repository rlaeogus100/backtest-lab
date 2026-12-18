"""Performance metrics and Buy & Hold benchmark calculations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd


class TradeLike(Protocol):
    """Minimal duck-typed trade record consumed by metrics."""

    pnl: float
    return_pct: float


@dataclass(frozen=True)
class PerformanceMetrics:
    """Summary performance metrics for a backtest run."""

    total_return_pct: float
    cagr_pct: float
    mdd_pct: float
    sharpe_ratio: float
    win_rate_pct: float
    num_trades: int
    winning_trades: int
    losing_trades: int
    profit_factor: float | None
    avg_trade_return_pct: float
    final_equity: float
    skipped_buys: int
    avg_cash_ratio_pct: float
    exposure_pct: float = 0.0
    avg_bars_held: float = 0.0
    partial_tp_count: int = 0
    scale_in_count: int = 0
    calmar_ratio: float | None = None
    max_consecutive_losses: int = 0
    total_cost_amount: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a plain dict."""
        return asdict(self)


def compute_drawdown_series(equity_curve: pd.Series) -> pd.Series:
    """Return drawdown series in percentage terms (<= 0.0, e.g. -12.5 for -12.5%)."""
    if equity_curve.empty:
        return pd.Series(dtype=float)
    equity = equity_curve.astype(float)
    running_peak = equity.cummax().replace(0.0, np.nan)
    drawdown = ((equity / running_peak) - 1.0) * 100.0
    return drawdown.fillna(0.0)


def _aggregate_positions(
    trades: Sequence[TradeLike],
) -> list[tuple[float, float, int, str, int]]:
    """Group trade legs by position_id (when > 0) so partial exits count as 1 position."""
    grouped: dict[int, tuple[int, list[TradeLike]]] = {}
    standalone: list[tuple[float, float, int, str, int]] = []

    for idx, trade in enumerate(trades):
        pos_id = int(getattr(trade, "position_id", 0) or 0)
        if pos_id > 0:
            if pos_id not in grouped:
                grouped[pos_id] = (idx, [])
            grouped[pos_id][1].append(trade)
        else:
            bars = int(getattr(trade, "bars_held", 0) or 0)
            exit_dt = str(getattr(trade, "exit_date", "") or "")
            standalone.append((float(trade.pnl), float(trade.return_pct), bars, exit_dt, idx))

    positions: list[tuple[float, float, int, str, int]] = []
    for first_idx, legs in grouped.values():
        pos_pnl = sum(float(leg.pnl) for leg in legs)
        total_cost_basis = sum(float(getattr(leg, "cost_basis", 0.0) or 0.0) for leg in legs)
        if total_cost_basis > 0.0:
            pos_ret = (pos_pnl / total_cost_basis) * 100.0
        else:
            pos_ret = sum(float(leg.return_pct) for leg in legs) / len(legs)
        pos_bars = max(int(getattr(leg, "bars_held", 0) or 0) for leg in legs)
        exit_dt = max(str(getattr(leg, "exit_date", "") or "") for leg in legs)
        positions.append((pos_pnl, pos_ret, pos_bars, exit_dt, first_idx))

    positions.extend(standalone)
    positions.sort(key=lambda item: (item[3], item[4]))
    return positions


def compute_metrics(
    equity_curve: pd.Series,
    trades: Sequence[TradeLike],
    initial_capital: float,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    skipped_buys: int = 0,
    avg_cash_ratio_pct: float = 0.0,
    partial_tp_count: int = 0,
    scale_in_count: int = 0,
    total_cost_amount: float = 0.0,
) -> PerformanceMetrics:
    """Compute return, drawdown, Sharpe, Calmar, exposure, and trade statistics."""
    exposure_pct = max(0.0, 100.0 - float(avg_cash_ratio_pct))
    if equity_curve.empty or initial_capital <= 0:
        return PerformanceMetrics(
            total_return_pct=0.0,
            cagr_pct=0.0,
            mdd_pct=0.0,
            sharpe_ratio=0.0,
            win_rate_pct=0.0,
            num_trades=0,
            winning_trades=0,
            losing_trades=0,
            profit_factor=0.0,
            avg_trade_return_pct=0.0,
            final_equity=float(initial_capital),
            skipped_buys=skipped_buys,
            avg_cash_ratio_pct=float(avg_cash_ratio_pct),
            exposure_pct=exposure_pct,
            avg_bars_held=0.0,
            partial_tp_count=partial_tp_count,
            scale_in_count=scale_in_count,
            calmar_ratio=0.0,
            max_consecutive_losses=0,
            total_cost_amount=float(total_cost_amount),
        )

    final_equity = float(equity_curve.iloc[-1])
    total_return_pct = ((final_equity / initial_capital) - 1.0) * 100.0

    if isinstance(equity_curve.index, pd.DatetimeIndex) and len(equity_curve) > 1:
        days = (equity_curve.index[-1] - equity_curve.index[0]).days
        years = max(days / 365.25, len(equity_curve) / max(periods_per_year, 1))
    else:
        years = max(len(equity_curve) / max(periods_per_year, 1), 1.0 / 252.0)

    if final_equity <= 0:
        cagr_pct = -100.0
    elif len(equity_curve) <= 1 or years <= 0:
        cagr_pct = total_return_pct
    else:
        cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    dd_series = compute_drawdown_series(equity_curve)
    mdd_pct = abs(float(dd_series.min())) if not dd_series.empty else 0.0

    if mdd_pct > 1e-12:
        calmar_ratio: float | None = float(cagr_pct / mdd_pct)
    elif cagr_pct > 0.0:
        calmar_ratio = None
    else:
        calmar_ratio = 0.0

    returns = equity_curve.astype(float).pct_change().dropna()
    if len(returns) < 2:
        sharpe_ratio = 0.0
    else:
        std = float(returns.std(ddof=1))
        if np.isnan(std) or std <= 1e-12:
            sharpe_ratio = 0.0
        else:
            daily_rf = risk_free_rate / max(periods_per_year, 1)
            excess = float(returns.mean()) - daily_rf
            sharpe_ratio = (excess / std) * float(np.sqrt(periods_per_year))

    positions = _aggregate_positions(trades)
    num_trades = len(positions)
    if num_trades == 0:
        winning_trades = 0
        losing_trades = 0
        win_rate_pct = 0.0
        profit_factor: float | None = 0.0
        avg_trade_return_pct = 0.0
        avg_bars_held = 0.0
        max_consecutive_losses = 0
    else:
        pnls = [p[0] for p in positions]
        rets = [p[1] for p in positions]
        bars_list = [p[2] for p in positions]
        winning_trades = sum(1 for p in pnls if p > 0.0)
        losing_trades = sum(1 for p in pnls if p < 0.0)
        win_rate_pct = (winning_trades / num_trades) * 100.0
        gross_profit = sum(p for p in pnls if p > 0.0)
        gross_loss = abs(sum(p for p in pnls if p < 0.0))
        if gross_profit > 0.0 and gross_loss == 0.0:
            profit_factor = None
        elif gross_profit == 0.0:
            profit_factor = 0.0
        else:
            profit_factor = gross_profit / gross_loss
        avg_trade_return_pct = sum(rets) / num_trades
        avg_bars_held = sum(bars_list) / num_trades

        max_consecutive_losses = 0
        cur_streak = 0
        for p in pnls:
            if p < 0.0:
                cur_streak += 1
                if cur_streak > max_consecutive_losses:
                    max_consecutive_losses = cur_streak
            else:
                cur_streak = 0

    return PerformanceMetrics(
        total_return_pct=float(total_return_pct),
        cagr_pct=float(cagr_pct),
        mdd_pct=float(mdd_pct),
        sharpe_ratio=float(sharpe_ratio),
        win_rate_pct=float(win_rate_pct),
        num_trades=num_trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        profit_factor=profit_factor,
        avg_trade_return_pct=float(avg_trade_return_pct),
        final_equity=final_equity,
        skipped_buys=skipped_buys,
        avg_cash_ratio_pct=float(avg_cash_ratio_pct),
        exposure_pct=exposure_pct,
        avg_bars_held=float(avg_bars_held),
        partial_tp_count=partial_tp_count,
        scale_in_count=scale_in_count,
        calmar_ratio=calmar_ratio,
        max_consecutive_losses=max_consecutive_losses,
        total_cost_amount=float(total_cost_amount),
    )


def compute_buy_and_hold(
    df: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    commission_pct: float = 0.0,
    slippage_pct: float = 0.0,
    allow_fractional: bool = False,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    invest_ratio: float = 1.0,
) -> tuple[pd.Series, PerformanceMetrics]:
    """Compute a passive Buy & Hold benchmark entering at the first bar's Open."""
    if df.empty:
        raise ValueError("Cannot compute Buy & Hold on empty DataFrame.")
    if not (0.0 < invest_ratio <= 1.0):
        raise ValueError("invest_ratio must be in (0, 1].")

    invest_budget = initial_capital * invest_ratio
    idle_cash = max(0.0, initial_capital - invest_budget)
    first_open = float(df["Open"].iloc[0])
    exec_price = first_open * (1.0 + slippage_pct)
    unit_cost = exec_price * (1.0 + commission_pct)

    if unit_cost <= 0 or invest_budget <= 0:
        shares = 0.0
    elif allow_fractional:
        shares = invest_budget / unit_cost
    else:
        shares = float(int(invest_budget // unit_cost))

    buy_cost = shares * (exec_price - first_open) + shares * exec_price * commission_pct
    cash = idle_cash + max(0.0, invest_budget - shares * unit_cost)
    skipped_buys = 1 if shares == 0.0 else 0

    equity_curve = cash + shares * df["Close"].astype(float)
    cash_pct_series = ((cash / equity_curve.replace(0.0, np.nan)) * 100.0).fillna(100.0)
    avg_cash_ratio = float(cash_pct_series.mean())

    metrics = compute_metrics(
        equity_curve=equity_curve,
        trades=[],
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        skipped_buys=skipped_buys,
        avg_cash_ratio_pct=avg_cash_ratio,
        total_cost_amount=float(buy_cost),
    )
    return equity_curve, metrics
