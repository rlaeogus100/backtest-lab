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


def compute_metrics(
    equity_curve: pd.Series,
    trades: Sequence[TradeLike],
    initial_capital: float,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    skipped_buys: int = 0,
    avg_cash_ratio_pct: float = 0.0,
) -> PerformanceMetrics:
    """Compute return, drawdown, Sharpe ratio, and trade statistics."""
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
            avg_cash_ratio_pct=avg_cash_ratio_pct,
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

    num_trades = len(trades)
    if num_trades == 0:
        winning_trades = 0
        losing_trades = 0
        win_rate_pct = 0.0
        profit_factor: float | None = 0.0
        avg_trade_return_pct = 0.0
    else:
        pnls = [float(t.pnl) for t in trades]
        rets = [float(t.return_pct) for t in trades]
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
    )


def compute_buy_and_hold(
    df: pd.DataFrame,
    initial_capital: float = 1_000_000.0,
    commission_pct: float = 0.0,
    slippage_pct: float = 0.0,
    allow_fractional: bool = False,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> tuple[pd.Series, PerformanceMetrics]:
    """Compute a passive Buy & Hold benchmark entering at the first bar's Open."""
    if df.empty:
        raise ValueError("Cannot compute Buy & Hold on empty DataFrame.")

    first_open = float(df["Open"].iloc[0])
    exec_price = first_open * (1.0 + slippage_pct)
    unit_cost = exec_price * (1.0 + commission_pct)

    if unit_cost <= 0 or initial_capital <= 0:
        shares = 0.0
    elif allow_fractional:
        shares = initial_capital / unit_cost
    else:
        shares = float(int(initial_capital // unit_cost))

    cash = max(0.0, initial_capital - shares * unit_cost)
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
    )
    return equity_curve, metrics
