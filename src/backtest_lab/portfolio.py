"""Shared-pool multi-ticker portfolio rotation backtest engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backtest_lab.engine import _slice_eval_window
from backtest_lab.indicators import compute_rsi, compute_sma
from backtest_lab.metrics import PerformanceMetrics, compute_metrics
from backtest_lab.strategy import StrategyConfig, generate_signals

_VALID_OVERLAY_MODES = (
    "none",
    "three_gear",
    "defensive_rotation",
    "fear_dip",
    "three_gear_fear",
)


@dataclass(frozen=True)
class PortfolioExecutionConfig:
    """Shared-pool portfolio sizing, slot, momentum, and fee rules."""

    initial_capital: float = 1_500.0
    currency: str = "USD"
    max_slots: int = 3
    momentum_period: int = 20
    commission_pct: float = 0.0009
    sell_tax_pct: float = 0.0
    slippage_pct: float = 0.0005
    allow_fractional: bool = False
    risk_free_rate: float = 0.0
    periods_per_year: int = 252
    min_trades_warning: int = 5

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0.")
        if self.max_slots < 1:
            raise ValueError("max_slots must be >= 1.")
        if self.momentum_period < 1:
            raise ValueError("momentum_period must be >= 1.")
        if self.commission_pct < 0 or self.sell_tax_pct < 0 or self.slippage_pct < 0:
            raise ValueError("Fee and slippage rates must be >= 0.")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year must be >= 1.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize execution configuration to a plain dict."""
        return asdict(self)


@dataclass(frozen=True)
class RegimeOverlayConfig:
    """Optional regime-aware slot scaling, defensive rotation, or fear-dip overlay."""

    mode: str = "none"
    regime_long_ma: int = 50
    regime_short_ma: int = 20
    mid_gear_slots: int = 1
    defensive_tickers: tuple[str, ...] = ()
    defensive_fallback_ticker: str | None = None
    defensive_max_slots: int = 2
    defensive_ma_period: int = 50
    fear_ticker: str | None = None
    fear_rsi_period: int = 14
    fear_rsi_entry: float = 30.0
    fear_rsi_exit: float = 50.0
    fear_exit_ma_period: int = 20
    fear_cash_ratio: float = 0.5
    fear_stop_loss_pct: float = 0.08

    def __post_init__(self) -> None:
        if self.mode not in _VALID_OVERLAY_MODES:
            raise ValueError(f"overlay mode must be one of {_VALID_OVERLAY_MODES}.")
        if self.regime_long_ma < 1 or self.regime_short_ma < 1:
            raise ValueError("regime_long_ma and regime_short_ma must be >= 1.")
        if self.mode in ("three_gear", "three_gear_fear"):
            if self.regime_short_ma >= self.regime_long_ma:
                raise ValueError("regime_short_ma must be < regime_long_ma for three_gear.")
            if self.mid_gear_slots < 0:
                raise ValueError("mid_gear_slots must be >= 0.")
        if self.mode == "defensive_rotation":
            if self.defensive_max_slots < 1 or self.defensive_ma_period < 1:
                raise ValueError("defensive_max_slots and defensive_ma_period must be >= 1.")
            if len(self.defensive_tickers) < 1:
                raise ValueError("defensive_tickers must contain at least one ticker.")
        if self.mode in ("fear_dip", "three_gear_fear"):
            if not self.fear_ticker or not self.fear_ticker.strip():
                raise ValueError("fear_ticker must be a non-empty ticker string.")
            if self.fear_rsi_period < 1 or self.fear_exit_ma_period < 1:
                raise ValueError("fear_rsi_period and fear_exit_ma_period must be >= 1.")
            if not (0.0 < self.fear_rsi_entry < self.fear_rsi_exit < 100.0):
                raise ValueError("Require 0 < fear_rsi_entry < fear_rsi_exit < 100.")
            if not (0.0 < self.fear_cash_ratio <= 1.0):
                raise ValueError("fear_cash_ratio must be in (0, 1].")
            if not (0.0 < self.fear_stop_loss_pct < 1.0):
                raise ValueError("fear_stop_loss_pct must be in (0, 1).")

    def to_dict(self) -> dict[str, Any]:
        """Serialize overlay configuration to a JSON-friendly dict."""
        data = asdict(self)
        data["defensive_tickers"] = list(self.defensive_tickers)
        return data

    def required_tickers(self) -> list[str]:
        """Return deduplicated auxiliary tickers required by this overlay mode."""
        tickers: list[str] = []
        if self.mode == "defensive_rotation":
            tickers.extend(self.defensive_tickers)
            if self.defensive_fallback_ticker:
                tickers.append(self.defensive_fallback_ticker)
        elif self.mode in ("fear_dip", "three_gear_fear") and self.fear_ticker:
            tickers.append(self.fear_ticker)
        return list(dict.fromkeys(tickers))


@dataclass
class OpenPosition:
    """Active single-ticker position inside the shared portfolio."""

    ticker: str
    position_id: int
    shares: float
    avg_entry_price: float
    first_entry_price: float
    entry_date: str
    entry_bar_idx: int
    remaining_cost_basis: float
    peak_price: float
    entry_atr: float
    scaled_in: bool = False
    partial_tp_done: bool = False
    trailing_active: bool = False
    reserved_cash: float = 0.0
    mode: str = "offensive"


@dataclass(frozen=True)
class PortfolioTrade:
    """Completed trade leg (partial or full exit) in a portfolio backtest."""

    ticker: str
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
    cost_amount: float = 0.0
    mode: str = "offensive"


@dataclass
class PortfolioResult:
    """Result of simulating a shared-pool portfolio rotation backtest."""

    strategy: StrategyConfig
    execution: PortfolioExecutionConfig
    metrics: PerformanceMetrics
    trades: list[PortfolioTrade]
    skipped_by_ticker: dict[str, int]
    trades_by_ticker: dict[str, int]
    pnl_by_ticker: dict[str, float]
    warnings: list[str] = field(default_factory=list)
    equity_curve: pd.Series | None = None
    mode_summary: dict[str, dict[str, Any]] = field(default_factory=dict)


def _format_ts(ts: Any) -> str:
    if hasattr(ts, "strftime"):
        return str(ts.strftime("%Y-%m-%d"))
    return str(ts)


def _build_master_dates(
    data_map: dict[str, pd.DataFrame],
    eval_start: str | None,
    eval_end: str | None,
) -> pd.DatetimeIndex:
    union_idx: pd.Index | None = None
    for df in data_map.values():
        union_idx = df.index if union_idx is None else union_idx.union(df.index)
    if union_idx is None or len(union_idx) == 0:
        raise ValueError("Universe data_map must contain non-empty DataFrames.")

    dates = pd.DatetimeIndex(union_idx).sort_values()
    if eval_start is not None:
        dates = dates[dates >= pd.Timestamp(eval_start)]
    if eval_end is not None:
        dates = dates[dates <= pd.Timestamp(eval_end)]
    if len(dates) == 0:
        raise ValueError(f"No bars available in evaluation window ({eval_start} ~ {eval_end}).")
    return dates


def run_portfolio_backtest(
    data_map: dict[str, pd.DataFrame],
    strategy: StrategyConfig,
    execution: PortfolioExecutionConfig | None = None,
    benchmark_df: pd.DataFrame | None = None,
    eval_start: str | None = None,
    eval_end: str | None = None,
    keep_series: bool = False,
    overlay: RegimeOverlayConfig | None = None,
    overlay_data_map: dict[str, pd.DataFrame] | None = None,
) -> PortfolioResult:
    """Run shared-pool portfolio rotation with momentum ranking and gap-realistic fills."""
    if not data_map:
        raise ValueError("data_map must contain at least one ticker DataFrame.")

    cfg = execution or PortfolioExecutionConfig()
    active_overlay = overlay if (overlay is not None and overlay.mode != "none") else None
    uses_three_gear = active_overlay is not None and active_overlay.mode in (
        "three_gear",
        "three_gear_fear",
    )
    uses_fear = active_overlay is not None and active_overlay.mode in (
        "fear_dip",
        "three_gear_fear",
    )
    ticker_list = list(data_map.keys())
    master_dates = _build_master_dates(data_map, eval_start, eval_end)
    n_bars = len(master_dates)

    overlay_tickers = active_overlay.required_tickers() if active_overlay is not None else []
    if set(overlay_tickers) & set(ticker_list):
        overlap = sorted(set(overlay_tickers) & set(ticker_list))
        raise ValueError(f"Overlay tickers cannot overlap with offensive universe: {overlap}")

    is_risk_on = np.ones(n_bars, dtype=bool)
    is_above_short = np.ones(n_bars, dtype=bool)
    if active_overlay is not None:
        if benchmark_df is None or benchmark_df.empty:
            raise ValueError("benchmark_df is required when overlay is active.")
        if uses_three_gear and strategy.use_benchmark_filter:
            raise ValueError(
                "Set strategy.use_benchmark_filter=False when using three_gear overlay."
            )
        if active_overlay.mid_gear_slots > cfg.max_slots:
            raise ValueError("mid_gear_slots cannot exceed execution.max_slots.")

        bm_close = benchmark_df["Close"].astype(float)
        bm_ma_long = compute_sma(bm_close, active_overlay.regime_long_ma)
        bm_ma_short = compute_sma(bm_close, active_overlay.regime_short_ma)
        bm_close_al = bm_close.reindex(master_dates).ffill()
        bm_ma_long_al = bm_ma_long.reindex(master_dates).ffill()
        bm_ma_short_al = bm_ma_short.reindex(master_dates).ffill()
        is_risk_on = (bm_close_al > bm_ma_long_al).fillna(False).to_numpy(dtype=bool)
        is_above_short = (bm_close_al > bm_ma_short_al).fillna(False).to_numpy(dtype=bool)

    has_bar: dict[str, np.ndarray] = {}
    opens: dict[str, np.ndarray] = {}
    highs: dict[str, np.ndarray] = {}
    lows: dict[str, np.ndarray] = {}
    closes: dict[str, np.ndarray] = {}
    mtm_close: dict[str, np.ndarray] = {}
    entry_sigs: dict[str, np.ndarray] = {}
    exit_sigs: dict[str, np.ndarray] = {}
    prev_atrs: dict[str, np.ndarray] = {}
    moms: dict[str, np.ndarray] = {}
    def_mas: dict[str, np.ndarray] = {}
    fear_rsi = np.full(n_bars, np.nan, dtype=float)
    fear_ma = np.full(n_bars, np.nan, dtype=float)

    for ticker, raw_df in data_map.items():
        if raw_df.empty:
            raise ValueError(f"OHLCV DataFrame for '{ticker}' must not be empty.")
        sig_df = (
            generate_signals(raw_df, strategy, benchmark_df=benchmark_df)
            if benchmark_df is not None
            else generate_signals(raw_df, strategy)
        )
        if "ATR" in sig_df.columns:
            sig_df["Prev_ATR"] = sig_df["ATR"].shift(1)
        sig_df["Mom"] = sig_df["Close"].astype(float).pct_change(cfg.momentum_period)

        aligned = sig_df.reindex(master_dates)
        has_bar[ticker] = aligned["Close"].notna().to_numpy(dtype=bool)
        opens[ticker] = aligned["Open"].to_numpy(dtype=float)
        highs[ticker] = aligned["High"].to_numpy(dtype=float)
        lows[ticker] = aligned["Low"].to_numpy(dtype=float)
        closes[ticker] = aligned["Close"].to_numpy(dtype=float)
        mtm_close[ticker] = (
            sig_df["Close"]
            .astype(float)
            .reindex(master_dates)
            .ffill()
            .bfill()
            .to_numpy(dtype=float)
        )
        entry_sigs[ticker] = aligned["entry_signal"].fillna(False).astype(bool).to_numpy(dtype=bool)
        exit_sigs[ticker] = aligned["exit_signal"].fillna(False).astype(bool).to_numpy(dtype=bool)
        prev_atrs[ticker] = (
            aligned["Prev_ATR"].to_numpy(dtype=float)
            if "Prev_ATR" in aligned.columns
            else np.zeros(n_bars, dtype=float)
        )
        moms[ticker] = aligned["Mom"].to_numpy(dtype=float)

    for ticker in overlay_tickers:
        if overlay_data_map is None or ticker not in overlay_data_map:
            raise ValueError(f"Missing overlay market data for '{ticker}'.")
        raw_df = overlay_data_map[ticker]
        if raw_df.empty:
            raise ValueError(f"OHLCV DataFrame for overlay ticker '{ticker}' must not be empty.")
        ov_df = raw_df.copy()
        ov_close = ov_df["Close"].astype(float)
        ov_df["Mom"] = ov_close.pct_change(cfg.momentum_period)
        aligned = ov_df.reindex(master_dates)
        has_bar[ticker] = aligned["Close"].notna().to_numpy(dtype=bool)
        opens[ticker] = aligned["Open"].to_numpy(dtype=float)
        highs[ticker] = aligned["High"].to_numpy(dtype=float)
        lows[ticker] = aligned["Low"].to_numpy(dtype=float)
        closes[ticker] = aligned["Close"].to_numpy(dtype=float)
        mtm_close[ticker] = ov_close.reindex(master_dates).ffill().bfill().to_numpy(dtype=float)
        moms[ticker] = aligned["Mom"].to_numpy(dtype=float)
        if active_overlay is not None and active_overlay.mode == "defensive_rotation":
            def_mas[ticker] = (
                compute_sma(ov_close, active_overlay.defensive_ma_period)
                .reindex(master_dates)
                .to_numpy(dtype=float)
            )
        if (
            uses_fear
            and active_overlay is not None
            and ticker == active_overlay.fear_ticker
        ):
            fear_rsi = (
                compute_rsi(ov_close, active_overlay.fear_rsi_period)
                .reindex(master_dates)
                .to_numpy(dtype=float)
            )
            fear_ma = (
                compute_sma(ov_close, active_overlay.fear_exit_ma_period)
                .reindex(master_dates)
                .to_numpy(dtype=float)
            )

    has_trailing = (strategy.trailing_stop_pct is not None) or (strategy.ts_atr_mult is not None)

    free_cash = float(cfg.initial_capital)
    positions: dict[str, OpenPosition] = {}
    next_position_id = 0
    pending_sells: list[tuple[str, str]] = []
    pending_buys: list[tuple[float, str]] = []
    pending_def_buys: list[str] = []
    pending_def_target_slots = 0
    pending_fear_buy = False
    pending_off_max_slots = cfg.max_slots

    all_tickers = list(dict.fromkeys([*ticker_list, *overlay_tickers]))
    skipped_buys = 0
    skipped_by_ticker = dict.fromkeys(all_tickers, 0)
    trades_by_ticker = dict.fromkeys(all_tickers, 0)
    pnl_by_ticker = dict.fromkeys(all_tickers, 0.0)
    skipped_by_mode: dict[str, int] = {"offensive": 0}
    if active_overlay is not None and active_overlay.mode == "defensive_rotation":
        skipped_by_mode["defensive"] = 0
    elif uses_fear:
        skipped_by_mode["fear"] = 0
    partial_tp_count = 0
    scale_in_count = 0
    total_cost_amount = 0.0

    trades: list[PortfolioTrade] = []
    equity_values: list[float] = []
    cash_ratios: list[float] = []

    def size_qty(budget: float, unit_cost: float) -> float:
        if unit_cost <= 0.0 or budget <= 0.0:
            return 0.0
        if cfg.allow_fractional:
            return budget / unit_cost
        return float(int(budget // unit_cost))

    def close_shares(
        ticker: str,
        bar_idx: int,
        raw_exit_price: float,
        reason: str,
        sell_qty: float,
        is_partial: bool,
    ) -> None:
        nonlocal free_cash, total_cost_amount
        pos = positions[ticker]
        exec_exit_price = raw_exit_price * (1.0 - cfg.slippage_pct)
        gross_proceeds = sell_qty * exec_exit_price
        exit_fees = gross_proceeds * (cfg.commission_pct + cfg.sell_tax_pct)
        slippage_cost = sell_qty * max(0.0, raw_exit_price - exec_exit_price)
        leg_cost_amount = slippage_cost + exit_fees
        total_cost_amount += leg_cost_amount

        net_proceeds = gross_proceeds - exit_fees
        free_cash += net_proceeds

        portion_ratio = (sell_qty / pos.shares) if (is_partial and pos.shares > 0.0) else 1.0
        cost_slice = pos.remaining_cost_basis * portion_ratio
        pos.remaining_cost_basis = max(0.0, pos.remaining_cost_basis - cost_slice)
        pnl = net_proceeds - cost_slice
        ret_pct = ((net_proceeds / cost_slice) - 1.0) * 100.0 if cost_slice > 0.0 else 0.0

        trades.append(
            PortfolioTrade(
                ticker=ticker,
                entry_date=pos.entry_date,
                exit_date=_format_ts(master_dates[bar_idx]),
                entry_price=pos.avg_entry_price,
                exit_price=exec_exit_price,
                shares=sell_qty,
                pnl=pnl,
                return_pct=ret_pct,
                exit_reason=reason,
                bars_held=max(1, bar_idx - pos.entry_bar_idx + 1),
                position_id=pos.position_id,
                is_partial=is_partial,
                cost_basis=cost_slice,
                cost_amount=leg_cost_amount,
                mode=pos.mode,
            )
        )
        pnl_by_ticker[ticker] += pnl
        pos.shares -= sell_qty
        if not is_partial or pos.shares <= 1e-12:
            if pos.reserved_cash > 0.0:
                free_cash += pos.reserved_cash
                pos.reserved_cash = 0.0
            del positions[ticker]

    for i in range(n_bars):
        # 1. Open executions: pending sells first to free slots and cash
        for ticker, sell_reason in pending_sells:
            if ticker in positions and has_bar[ticker][i]:
                close_shares(
                    ticker,
                    i,
                    opens[ticker][i],
                    sell_reason,
                    positions[ticker].shares,
                    is_partial=False,
                )

        for _, ticker in pending_buys:
            n_off = sum(1 for p in positions.values() if p.mode == "offensive")
            if n_off >= pending_off_max_slots:
                break
            if ticker in positions or not has_bar[ticker][i]:
                continue

            remaining_empty = max(1, cfg.max_slots - n_off)
            slot_budget = free_cash / remaining_empty
            entry_budget = (
                slot_budget * strategy.initial_entry_ratio
                if strategy.scale_in_enabled
                else slot_budget
            )

            raw_open = opens[ticker][i]
            exec_buy = raw_open * (1.0 + cfg.slippage_pct)
            unit_cost = exec_buy * (1.0 + cfg.commission_pct)
            qty = size_qty(entry_budget, unit_cost)
            if qty <= 0.0:
                skipped_buys += 1
                skipped_by_ticker[ticker] += 1
                skipped_by_mode["offensive"] += 1
                continue

            buy_cost = qty * unit_cost
            buy_slip = qty * (exec_buy - raw_open)
            buy_comm = qty * exec_buy * cfg.commission_pct
            total_cost_amount += buy_slip + buy_comm
            free_cash = max(0.0, free_cash - buy_cost)

            reserved = 0.0
            if strategy.scale_in_enabled:
                desired_reserve = max(0.0, slot_budget - buy_cost)
                reserved = min(free_cash, desired_reserve)
                free_cash = max(0.0, free_cash - reserved)

            next_position_id += 1
            atr_val = prev_atrs[ticker][i]
            entry_atr = float(atr_val) if np.isfinite(atr_val) and atr_val > 0.0 else 0.0
            positions[ticker] = OpenPosition(
                ticker=ticker,
                position_id=next_position_id,
                shares=qty,
                avg_entry_price=exec_buy,
                first_entry_price=exec_buy,
                entry_date=_format_ts(master_dates[i]),
                entry_bar_idx=i,
                remaining_cost_basis=buy_cost,
                peak_price=exec_buy,
                entry_atr=entry_atr,
                scaled_in=False,
                partial_tp_done=False,
                trailing_active=has_trailing and not strategy.trailing_activate_on_partial,
                reserved_cash=reserved,
                mode="offensive",
            )
            trades_by_ticker[ticker] += 1

        if (
            active_overlay is not None
            and active_overlay.mode == "defensive_rotation"
            and pending_def_buys
        ):
            n_def = sum(1 for p in positions.values() if p.mode == "defensive")
            for ticker in pending_def_buys:
                if n_def >= pending_def_target_slots:
                    break
                if ticker in positions or not has_bar[ticker][i]:
                    continue

                remaining_def = max(1, pending_def_target_slots - n_def)
                entry_budget = free_cash / remaining_def
                raw_open = opens[ticker][i]
                exec_buy = raw_open * (1.0 + cfg.slippage_pct)
                unit_cost = exec_buy * (1.0 + cfg.commission_pct)
                qty = size_qty(entry_budget, unit_cost)
                if qty <= 0.0:
                    skipped_buys += 1
                    skipped_by_ticker[ticker] += 1
                    skipped_by_mode["defensive"] += 1
                    continue

                buy_cost = qty * unit_cost
                buy_slip = qty * (exec_buy - raw_open)
                buy_comm = qty * exec_buy * cfg.commission_pct
                total_cost_amount += buy_slip + buy_comm
                free_cash = max(0.0, free_cash - buy_cost)

                next_position_id += 1
                positions[ticker] = OpenPosition(
                    ticker=ticker,
                    position_id=next_position_id,
                    shares=qty,
                    avg_entry_price=exec_buy,
                    first_entry_price=exec_buy,
                    entry_date=_format_ts(master_dates[i]),
                    entry_bar_idx=i,
                    remaining_cost_basis=buy_cost,
                    peak_price=exec_buy,
                    entry_atr=0.0,
                    trailing_active=False,
                    mode="defensive",
                )
                trades_by_ticker[ticker] += 1
                n_def += 1

        if uses_fear and active_overlay is not None and pending_fear_buy:
            ft = active_overlay.fear_ticker
            if ft is not None and ft not in positions and has_bar[ft][i]:
                entry_budget = free_cash * active_overlay.fear_cash_ratio
                raw_open = opens[ft][i]
                exec_buy = raw_open * (1.0 + cfg.slippage_pct)
                unit_cost = exec_buy * (1.0 + cfg.commission_pct)
                qty = size_qty(entry_budget, unit_cost)
                if qty <= 0.0:
                    skipped_buys += 1
                    skipped_by_ticker[ft] += 1
                    skipped_by_mode["fear"] += 1
                else:
                    buy_cost = qty * unit_cost
                    buy_slip = qty * (exec_buy - raw_open)
                    buy_comm = qty * exec_buy * cfg.commission_pct
                    total_cost_amount += buy_slip + buy_comm
                    free_cash = max(0.0, free_cash - buy_cost)

                    next_position_id += 1
                    positions[ft] = OpenPosition(
                        ticker=ft,
                        position_id=next_position_id,
                        shares=qty,
                        avg_entry_price=exec_buy,
                        first_entry_price=exec_buy,
                        entry_date=_format_ts(master_dates[i]),
                        entry_bar_idx=i,
                        remaining_cost_basis=buy_cost,
                        peak_price=exec_buy,
                        entry_atr=0.0,
                        trailing_active=False,
                        mode="fear",
                    )
                    trades_by_ticker[ft] += 1

        pending_sells = []
        pending_buys = []
        pending_def_buys = []
        pending_def_target_slots = 0
        pending_fear_buy = False

        # 2. Intraday risk, scale-in, and profit exits (conservative stop-first order)
        for ticker in list(positions.keys()):
            if not has_bar[ticker][i]:
                continue
            pos = positions[ticker]
            bar_open = opens[ticker][i]
            bar_high = highs[ticker][i]
            bar_low = lows[ticker][i]

            if pos.mode == "defensive":
                continue
            if pos.mode == "fear":
                assert active_overlay is not None
                sl_lvl = pos.avg_entry_price * (1.0 - active_overlay.fear_stop_loss_pct)
                if bar_low <= sl_lvl:
                    close_shares(
                        ticker,
                        i,
                        min(bar_open, sl_lvl),
                        "fear_stop_loss",
                        pos.shares,
                        is_partial=False,
                    )
                continue

            stop_candidates: list[tuple[float, str]] = []
            if strategy.sl_atr_mult is not None and pos.entry_atr > 0.0:
                sl_lvl = pos.avg_entry_price - pos.entry_atr * strategy.sl_atr_mult
                if strategy.sl_max_loss_pct is not None:
                    sl_lvl = max(sl_lvl, pos.avg_entry_price * (1.0 - strategy.sl_max_loss_pct))
                if sl_lvl > 0.0:
                    stop_candidates.append((sl_lvl, "stop_loss"))
            elif strategy.stop_loss_pct is not None:
                stop_candidates.append(
                    (pos.avg_entry_price * (1.0 - strategy.stop_loss_pct), "stop_loss")
                )

            if pos.trailing_active:
                ts_peak_lvl: float | None = None
                if strategy.ts_atr_mult is not None and pos.entry_atr > 0.0:
                    ts_peak_lvl = pos.peak_price - pos.entry_atr * strategy.ts_atr_mult
                elif strategy.trailing_stop_pct is not None:
                    ts_peak_lvl = pos.peak_price * (1.0 - strategy.trailing_stop_pct)

                ts_floor_lvl = (
                    pos.avg_entry_price * (1.0 + strategy.trailing_floor_pct)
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

            hit_stops = [(lvl, reason) for lvl, reason in stop_candidates if bar_low <= lvl]
            if hit_stops:
                trigger, reason = max(
                    hit_stops,
                    key=lambda item: (item[0], 1 if item[1] == "stop_loss" else 0),
                )
                close_shares(
                    ticker,
                    i,
                    min(bar_open, trigger),
                    reason,
                    pos.shares,
                    is_partial=False,
                )
                continue

            if (
                strategy.scale_in_enabled
                and not pos.scaled_in
                and not pos.partial_tp_done
                and i > pos.entry_bar_idx
            ):
                si_trigger = pos.first_entry_price * (1.0 - strategy.scale_in_drop_pct)
                if bar_low <= si_trigger:
                    fill_base = min(bar_open, si_trigger)
                    exec_add = fill_base * (1.0 + cfg.slippage_pct)
                    unit_add = exec_add * (1.0 + cfg.commission_pct)
                    add_qty = size_qty(pos.reserved_cash, unit_add)
                    if add_qty > 0.0:
                        add_total = add_qty * unit_add
                        add_slip = add_qty * (exec_add - fill_base)
                        add_comm = add_qty * exec_add * cfg.commission_pct
                        total_cost_amount += add_slip + add_comm
                        pos.reserved_cash = max(0.0, pos.reserved_cash - add_total)
                        new_shares = pos.shares + add_qty
                        pos.avg_entry_price = (
                            pos.shares * pos.avg_entry_price + add_qty * exec_add
                        ) / new_shares
                        pos.shares = new_shares
                        pos.remaining_cost_basis += add_total
                        scale_in_count += 1
                    if pos.reserved_cash > 0.0:
                        free_cash += pos.reserved_cash
                        pos.reserved_cash = 0.0
                    pos.scaled_in = True

            if (
                ticker in positions
                and not pos.partial_tp_done
                and (
                    strategy.partial_tp_pct is not None
                    or strategy.partial_tp_atr_mult is not None
                )
            ):
                ptp_lvl: float | None = None
                if strategy.partial_tp_atr_mult is not None and pos.entry_atr > 0.0:
                    ptp_lvl = pos.avg_entry_price + pos.entry_atr * strategy.partial_tp_atr_mult
                elif strategy.partial_tp_pct is not None:
                    ptp_lvl = pos.avg_entry_price * (1.0 + strategy.partial_tp_pct)

                if ptp_lvl is not None and bar_high >= ptp_lvl:
                    fill_base = max(bar_open, ptp_lvl)
                    sell_qty = (
                        pos.shares * strategy.partial_tp_ratio
                        if cfg.allow_fractional
                        else float(int(pos.shares * strategy.partial_tp_ratio))
                    )
                    if 0.0 < sell_qty < pos.shares:
                        close_shares(
                            ticker,
                            i,
                            fill_base,
                            "partial_tp",
                            sell_qty,
                            is_partial=True,
                        )
                        partial_tp_count += 1
                    pos.partial_tp_done = True
                    if pos.reserved_cash > 0.0:
                        free_cash += pos.reserved_cash
                        pos.reserved_cash = 0.0
                    if strategy.trailing_activate_on_partial and has_trailing:
                        pos.trailing_active = True
                        pos.peak_price = max(pos.peak_price, fill_base)

            if (
                ticker in positions
                and strategy.partial_tp_pct is None
                and strategy.partial_tp_atr_mult is None
            ):
                tp_lvl: float | None = None
                if strategy.tp_atr_mult is not None and pos.entry_atr > 0.0:
                    tp_lvl = pos.avg_entry_price + pos.entry_atr * strategy.tp_atr_mult
                elif strategy.take_profit_pct is not None:
                    tp_lvl = pos.avg_entry_price * (1.0 + strategy.take_profit_pct)
                if tp_lvl is not None and bar_high >= tp_lvl:
                    close_shares(
                        ticker,
                        i,
                        max(bar_open, tp_lvl),
                        "take_profit",
                        pos.shares,
                        is_partial=False,
                    )

            if ticker in positions:
                pos.peak_price = max(pos.peak_price, bar_high)

        # 3. Close checks (max_hold_days & end_of_data)
        if strategy.max_hold_days is not None:
            for ticker in list(positions.keys()):
                if not has_bar[ticker][i]:
                    continue
                pos = positions[ticker]
                if pos.mode != "offensive":
                    continue
                bars_held = i - pos.entry_bar_idx + 1
                if bars_held >= strategy.max_hold_days and not (
                    pos.trailing_active and strategy.pause_max_hold_on_trailing
                ):
                    close_shares(
                        ticker,
                        i,
                        closes[ticker][i],
                        "max_hold",
                        pos.shares,
                        is_partial=False,
                    )

        if i == n_bars - 1:
            for ticker in list(positions.keys()):
                close_shares(
                    ticker,
                    i,
                    mtm_close[ticker][i],
                    "end_of_data",
                    positions[ticker].shares,
                    is_partial=False,
                )

        reserved_total = sum(p.reserved_cash for p in positions.values())
        total_cash = free_cash + reserved_total
        market_val = sum(p.shares * mtm_close[t][i] for t, p in positions.items())
        equity = total_cash + market_val
        equity_values.append(equity)
        cash_ratios.append((total_cash / equity * 100.0) if equity > 0.0 else 100.0)

        if i < n_bars - 1:
            for ticker, pos in positions.items():
                if pos.mode != "offensive" or not has_bar[ticker][i] or not exit_sigs[ticker][i]:
                    continue
                if strategy.indicator_exit_only_before_partial and pos.partial_tp_done:
                    continue
                pending_sells.append((ticker, "signal"))

            if active_overlay is None:
                off_max_slots = cfg.max_slots
                allow_off_buy = True
            elif uses_three_gear and active_overlay is not None:
                if is_risk_on[i]:
                    off_max_slots = cfg.max_slots
                elif is_above_short[i]:
                    off_max_slots = active_overlay.mid_gear_slots
                else:
                    off_max_slots = 0
                allow_off_buy = off_max_slots > 0
            else:
                off_max_slots = cfg.max_slots if is_risk_on[i] else 0
                allow_off_buy = bool(is_risk_on[i])

            pending_off_max_slots = off_max_slots
            if allow_off_buy:
                buy_candidates: list[tuple[float, str]] = []
                for ticker in ticker_list:
                    if ticker in positions or not has_bar[ticker][i]:
                        continue
                    if entry_sigs[ticker][i]:
                        m_val = moms[ticker][i]
                        score = float(m_val) if np.isfinite(m_val) else float("-inf")
                        buy_candidates.append((-score, ticker))
                buy_candidates.sort()
                pending_buys = buy_candidates

            if active_overlay is not None and active_overlay.mode == "defensive_rotation":
                held_def = [t for t, p in positions.items() if p.mode == "defensive"]
                if is_risk_on[i]:
                    for t in held_def:
                        pending_sells.append((t, "regime_exit"))
                else:
                    eligible: list[tuple[float, str]] = []
                    for t in active_overlay.defensive_tickers:
                        if (
                            has_bar[t][i]
                            and np.isfinite(def_mas[t][i])
                            and closes[t][i] > def_mas[t][i]
                        ):
                            m_val = moms[t][i]
                            score = float(m_val) if np.isfinite(m_val) else float("-inf")
                            eligible.append((-score, t))
                    eligible.sort()
                    target_list = [t for _, t in eligible[: active_overlay.defensive_max_slots]]
                    fb = active_overlay.defensive_fallback_ticker
                    if not target_list and fb is not None and has_bar[fb][i]:
                        target_list = [fb]
                        pending_def_target_slots = 1
                    else:
                        pending_def_target_slots = active_overlay.defensive_max_slots

                    target_set = set(target_list)
                    for t in held_def:
                        if t not in target_set:
                            pending_sells.append((t, "defensive_rotate"))
                    pending_def_buys = [t for t in target_list if t not in positions]

            if uses_fear and active_overlay is not None:
                ft = active_overlay.fear_ticker
                fear_gate = (
                    not is_above_short[i]
                    if active_overlay.mode == "three_gear_fear"
                    else not is_risk_on[i]
                )
                if ft is not None and ft in positions and positions[ft].mode == "fear":
                    if has_bar[ft][i]:
                        rsi_val = fear_rsi[i]
                        ma_val = fear_ma[i]
                        if (np.isfinite(rsi_val) and rsi_val > active_overlay.fear_rsi_exit) or (
                            np.isfinite(ma_val) and closes[ft][i] > ma_val
                        ):
                            pending_sells.append((ft, "fear_signal"))
                elif (
                    fear_gate
                    and ft is not None
                    and ft not in positions
                    and has_bar[ft][i]
                ):
                    rsi_val = fear_rsi[i]
                    if np.isfinite(rsi_val) and rsi_val < active_overlay.fear_rsi_entry:
                        pending_fear_buy = True

    equity_curve = pd.Series(equity_values, index=master_dates, name="Equity", dtype=float)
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
        total_cost_amount=total_cost_amount,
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
            f"{skipped_buys} buy signal(s) skipped due to insufficient slot budget for 1 share."
        )

    grouped_modes: dict[int, tuple[str, float]] = {}
    for t in trades:
        if t.position_id not in grouped_modes:
            grouped_modes[t.position_id] = (t.mode, float(t.pnl))
        else:
            prev_mode, prev_pnl = grouped_modes[t.position_id]
            grouped_modes[t.position_id] = (prev_mode, prev_pnl + float(t.pnl))

    mode_summary: dict[str, dict[str, Any]] = {}
    for m_name, skip_cnt in skipped_by_mode.items():
        mode_pnls = [pos_pnl for _, (m, pos_pnl) in grouped_modes.items() if m == m_name]
        pnl_total = float(sum(mode_pnls))
        mode_summary[m_name] = {
            "trades": len(mode_pnls),
            "winning_trades": sum(1 for x in mode_pnls if x > 0.0),
            "losing_trades": sum(1 for x in mode_pnls if x <= 0.0),
            "pnl": pnl_total,
            "pnl_pct_of_capital": (pnl_total / cfg.initial_capital) * 100.0,
            "skipped": int(skip_cnt),
        }

    return PortfolioResult(
        strategy=strategy,
        execution=cfg,
        metrics=metrics,
        trades=trades,
        skipped_by_ticker=skipped_by_ticker,
        trades_by_ticker=trades_by_ticker,
        pnl_by_ticker=pnl_by_ticker,
        warnings=warnings,
        equity_curve=equity_curve if keep_series else None,
        mode_summary=mode_summary,
    )


def compute_equal_weight_buy_and_hold(
    data_map: dict[str, pd.DataFrame],
    initial_capital: float = 1_500.0,
    commission_pct: float = 0.0,
    slippage_pct: float = 0.0,
    eval_start: str | None = None,
    eval_end: str | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> tuple[pd.Series, PerformanceMetrics]:
    """Compute a theoretical fractional equal-weight Buy & Hold across all universe tickers."""
    if not data_map:
        raise ValueError("data_map must not be empty.")

    master_dates = _build_master_dates(data_map, eval_start, eval_end)
    per_ticker_cap = initial_capital / len(data_map)
    total_equity = pd.Series(0.0, index=master_dates, dtype=float)
    total_cost_amount = 0.0
    total_cash = 0.0

    for df in data_map.values():
        sliced = _slice_eval_window(df, eval_start, eval_end)
        first_open = float(sliced["Open"].iloc[0])
        exec_price = first_open * (1.0 + slippage_pct)
        unit_cost = exec_price * (1.0 + commission_pct)
        shares = per_ticker_cap / unit_cost if unit_cost > 0.0 else 0.0
        total_cost_amount += (
            shares * (exec_price - first_open) + shares * exec_price * commission_pct
        )
        cash_rem = max(0.0, per_ticker_cap - shares * unit_cost)
        total_cash += cash_rem
        close_aligned = sliced["Close"].astype(float).reindex(master_dates).ffill().bfill()
        total_equity = total_equity + cash_rem + shares * close_aligned

    cash_pct_series = ((total_cash / total_equity.replace(0.0, np.nan)) * 100.0).fillna(100.0)
    cash_pct = float(cash_pct_series.mean())
    metrics = compute_metrics(
        equity_curve=total_equity,
        trades=[],
        initial_capital=initial_capital,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        skipped_buys=0,
        avg_cash_ratio_pct=cash_pct,
        total_cost_amount=total_cost_amount,
    )
    return total_equity, metrics
