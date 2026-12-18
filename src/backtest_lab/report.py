"""HTML chart reports and AI-friendly summary file generators."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from backtest_lab.data import MarketData
from backtest_lab.engine import BacktestResult, ExecutionConfig
from backtest_lab.metrics import PerformanceMetrics, compute_drawdown_series

HANDOFF_PROMPT = (
    "아래는 공개 일봉 시세 기반 백테스트 실험실(backtest-lab)의 요약 리포트입니다.\n"
    "주의:\n"
    "1. 바로 실전 코드나 설정을 수정하지 말고, 일봉 백테스트 특성"
    "(장중 체결/호가/뉴스·AI 판단/환율·세금 차이 등)을 감안해 해석해 주세요.\n"
    "2. 현재 자동매매 전략과 비교했을 때 Buy & Hold 대비 성과, MDD, 거래 수"
    "(과최적화 여부) 관점에서 참고할 만한 점과 한계를 짚어 주세요.\n"
    "3. 실전에 검토해 볼 만한 개선 가설이 있다면 한 번에 검증할 수 있는 "
    "변수 1가지만 먼저 제안해 주세요."
)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(v) for v in value]
    return value


def _fmt_currency(amount: float, currency: str) -> str:
    if currency.upper() == "KRW":
        return f"{amount:,.0f} KRW"
    return f"{amount:,.2f} {currency.upper()}"


def _fmt_pf(pf: float | None) -> str:
    if pf is None:
        return "∞"
    return f"{pf:.2f}"


def _build_equity_figure(
    results: list[BacktestResult],
    bh_equity: pd.Series,
    currency: str,
    top_n: int,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bh_equity.index,
            y=bh_equity.values,
            mode="lines",
            name="Buy & Hold (Benchmark)",
            line={"color": "#64748b", "width": 2, "dash": "dash"},
        )
    )

    palette = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2"]
    plotted = 0
    for idx, res in enumerate(results):
        if res.equity_curve is None or plotted >= top_n:
            continue
        fig.add_trace(
            go.Scatter(
                x=res.equity_curve.index,
                y=res.equity_curve.values,
                mode="lines",
                name=f"#{idx + 1} {res.strategy.label}",
                line={"color": palette[plotted % len(palette)], "width": 2.2 if idx == 0 else 1.5},
            )
        )
        plotted += 1

    fig.update_layout(
        title="자산곡선 비교 (상위 전략 vs Buy & Hold)",
        xaxis_title="Date",
        yaxis_title=f"Equity ({currency})",
        template="plotly_white",
        hovermode="x unified",
        height=420,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
    )
    return fig


def _build_drawdown_figure(best: BacktestResult, bh_equity: pd.Series) -> go.Figure:
    fig = go.Figure()
    bh_dd = compute_drawdown_series(bh_equity)
    fig.add_trace(
        go.Scatter(
            x=bh_dd.index,
            y=bh_dd.values,
            mode="lines",
            name="Buy & Hold DD",
            line={"color": "#94a3b8", "width": 1.8, "dash": "dash"},
        )
    )

    if best.equity_curve is not None:
        best_dd = compute_drawdown_series(best.equity_curve)
        fig.add_trace(
            go.Scatter(
                x=best_dd.index,
                y=best_dd.values,
                mode="lines",
                name="#1 Best Strategy DD",
                fill="tozeroy",
                line={"color": "#dc2626", "width": 2},
                fillcolor="rgba(220, 38, 38, 0.15)",
            )
        )

    fig.update_layout(
        title="Drawdown 비교 (#1 전략 vs Buy & Hold)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        hovermode="x unified",
        height=320,
    )
    return fig


def _build_best_detail_figure(best: BacktestResult) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.54, 0.23, 0.23],
        subplot_titles=("가격 · 볼린저밴드 · 매매 시점", "RSI", "MACD"),
    )

    sig_df = best.signals_df
    if sig_df is not None and not sig_df.empty:
        fig.add_trace(
            go.Scatter(
                x=sig_df.index,
                y=sig_df["Close"],
                mode="lines",
                name="Close",
                line={"color": "#0f172a", "width": 1.6},
            ),
            row=1,
            col=1,
        )
        if {"BB_Upper", "BB_Mid", "BB_Lower"}.issubset(sig_df.columns):
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["BB_Upper"],
                    mode="lines",
                    name="BB Upper",
                    line={"color": "#94a3b8", "width": 1, "dash": "dot"},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["BB_Mid"],
                    mode="lines",
                    name="BB Mid",
                    line={"color": "#cbd5e1", "width": 1},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["BB_Lower"],
                    mode="lines",
                    name="BB Lower",
                    line={"color": "#94a3b8", "width": 1, "dash": "dot"},
                ),
                row=1,
                col=1,
            )

        if best.trades:
            fig.add_trace(
                go.Scatter(
                    x=[t.entry_date for t in best.trades],
                    y=[t.entry_price for t in best.trades],
                    mode="markers",
                    name="Buy",
                    marker={"symbol": "triangle-up", "size": 10, "color": "#16a34a"},
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[t.exit_date for t in best.trades],
                    y=[t.exit_price for t in best.trades],
                    mode="markers",
                    name="Sell",
                    marker={"symbol": "triangle-down", "size": 10, "color": "#dc2626"},
                    text=[t.exit_reason for t in best.trades],
                    hovertemplate="%{x}<br>Exit: %{y:.2f}<br>Reason: %{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        if "RSI" in sig_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["RSI"],
                    mode="lines",
                    name="RSI",
                    line={"color": "#7c3aed", "width": 1.5},
                ),
                row=2,
                col=1,
            )
            fig.add_hline(
                y=best.strategy.rsi_oversold,
                line_dash="dash",
                line_color="#16a34a",
                row=2,
                col=1,
            )
            fig.add_hline(
                y=best.strategy.rsi_overbought,
                line_dash="dash",
                line_color="#dc2626",
                row=2,
                col=1,
            )

        if {"MACD", "MACD_Signal", "MACD_Hist"}.issubset(sig_df.columns):
            fig.add_trace(
                go.Bar(
                    x=sig_df.index,
                    y=sig_df["MACD_Hist"],
                    name="MACD Hist",
                    marker_color="#cbd5e1",
                ),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["MACD"],
                    mode="lines",
                    name="MACD",
                    line={"color": "#2563eb", "width": 1.4},
                ),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sig_df.index,
                    y=sig_df["MACD_Signal"],
                    mode="lines",
                    name="Signal",
                    line={"color": "#ea580c", "width": 1.4},
                ),
                row=3,
                col=1,
            )

    fig.update_layout(
        title=f"#1 전략 상세 차트 — {best.strategy.label}",
        template="plotly_white",
        hovermode="x unified",
        height=720,
    )
    return fig


def _build_grid_analysis_figure(
    results: list[BacktestResult],
    bh_metrics: PerformanceMetrics,
) -> go.Figure:
    sl_vals = sorted(
        {r.strategy.stop_loss_pct for r in results if r.strategy.stop_loss_pct is not None}
    )
    tp_vals = sorted(
        {r.strategy.take_profit_pct for r in results if r.strategy.take_profit_pct is not None}
    )
    ts_vals = sorted(
        {r.strategy.trailing_stop_pct for r in results if r.strategy.trailing_stop_pct is not None}
    )

    y_axis_field: str | None = None
    y_vals: list[float] = []
    y_title = ""
    if len(sl_vals) >= 2 and len(tp_vals) >= 2:
        y_axis_field = "take_profit_pct"
        y_vals = tp_vals
        y_title = "Take Profit (%)"
    elif len(sl_vals) >= 2 and len(ts_vals) >= 2:
        y_axis_field = "trailing_stop_pct"
        y_vals = ts_vals
        y_title = "Trailing Stop (%)"

    if y_axis_field is not None:
        z_matrix: list[list[float | None]] = []
        for y_val in y_vals:
            row_vals: list[float | None] = []
            for sl_val in sl_vals:
                matched = [
                    r.metrics.sharpe_ratio
                    for r in results
                    if r.strategy.stop_loss_pct == sl_val
                    and getattr(r.strategy, y_axis_field) == y_val
                ]
                row_vals.append(sum(matched) / len(matched) if matched else None)
            z_matrix.append(row_vals)

        fig = go.Figure(
            data=go.Heatmap(
                z=z_matrix,
                x=[f"{v * 100:.1f}%" for v in sl_vals],
                y=[f"{v * 100:.1f}%" for v in y_vals],
                colorscale="RdYlGn",
                colorbar={"title": "Avg Sharpe"},
                hovertemplate="SL: %{x}<br>Target: %{y}<br>Avg Sharpe: %{z:.2f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"손절 vs {y_title.split(' ')[0]} 평균 샤프비율 히트맵 (과최적화 여부 확인용)",
            xaxis_title="Stop Loss (%)",
            yaxis_title=y_title,
            template="plotly_white",
            height=380,
        )
        return fig

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[r.metrics.mdd_pct for r in results],
            y=[r.metrics.total_return_pct for r in results],
            mode="markers",
            name="Parameter Sets",
            text=[r.strategy.label for r in results],
            marker={
                "size": 10,
                "color": [r.metrics.sharpe_ratio for r in results],
                "colorscale": "Viridis",
                "showscale": True,
                "colorbar": {"title": "Sharpe"},
            },
            hovertemplate="%{text}<br>MDD: %{x:.2f}%<br>Return: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[bh_metrics.mdd_pct],
            y=[bh_metrics.total_return_pct],
            mode="markers+text",
            name="Buy & Hold",
            text=["Buy & Hold"],
            textposition="top center",
            marker={"symbol": "star", "size": 14, "color": "#dc2626"},
        )
    )
    fig.update_layout(
        title="파라미터 조합별 수익률 vs MDD 분포",
        xaxis_title="MDD (%)",
        yaxis_title="Total Return (%)",
        template="plotly_white",
        height=380,
    )
    return fig


def generate_html_report(
    market_data: MarketData,
    results: list[BacktestResult],
    bh_equity: pd.Series,
    bh_metrics: PerformanceMetrics,
    execution: ExecutionConfig,
    output_path: Path,
    top_n: int = 5,
    inline_js: bool = False,
) -> Path:
    """Render an interactive Plotly HTML comparison report."""
    if not results:
        raise ValueError("Cannot generate HTML report with empty results.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    best = results[0]

    fig_eq = _build_equity_figure(results, bh_equity, execution.currency, top_n=top_n)
    fig_dd = _build_drawdown_figure(best, bh_equity)
    fig_detail = _build_best_detail_figure(best)
    fig_grid = _build_grid_analysis_figure(results, bh_metrics)

    js_mode: str | bool = "inline" if inline_js else "cdn"
    eq_html = fig_eq.to_html(full_html=False, include_plotlyjs=js_mode)
    dd_html = fig_dd.to_html(full_html=False, include_plotlyjs=False)
    detail_html = fig_detail.to_html(full_html=False, include_plotlyjs=False)
    grid_html = fig_grid.to_html(full_html=False, include_plotlyjs=False)

    table_rows: list[str] = []
    for idx, res in enumerate(results[:20]):
        m = res.metrics
        row_cls = "best-row" if idx == 0 else ""
        warn_txt = "; ".join(res.warnings) if res.warnings else "-"
        table_rows.append(
            f"<tr class='{row_cls}'>"
            f"<td>{idx + 1}</td>"
            f"<td class='mono'>{html.escape(res.strategy.label)}</td>"
            f"<td>{m.total_return_pct:+.2f}%</td>"
            f"<td>{m.cagr_pct:+.2f}%</td>"
            f"<td>-{m.mdd_pct:.2f}%</td>"
            f"<td>{m.sharpe_ratio:.2f}</td>"
            f"<td>{m.win_rate_pct:.1f}%</td>"
            f"<td>{m.num_trades}</td>"
            f"<td>{html.escape(_fmt_pf(m.profit_factor))}</td>"
            f"<td>{m.exposure_pct:.1f}%</td>"
            f"<td>{m.avg_cash_ratio_pct:.1f}%</td>"
            f"<td>{m.avg_bars_held:.1f}일</td>"
            f"<td>{m.skipped_buys}</td>"
            f"<td class='warn-cell'>{html.escape(warn_txt)}</td>"
            "</tr>"
        )

    bm = best.metrics
    escaped_ticker = html.escape(market_data.ticker)
    escaped_label = html.escape(best.strategy.label)
    escaped_period = html.escape(f"{market_data.start_date} ~ {market_data.end_date}")
    escaped_interval = html.escape(market_data.interval)

    html_doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>backtest-lab Report — {escaped_ticker}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; line-height: 1.5;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.6rem; }}
    .meta {{ color: #475569; font-size: 0.92rem; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 12px; margin: 18px 0 24px 0;
    }}
    .card {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
      padding: 14px 16px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .card .label {{ font-size: 0.8rem; color: #64748b; margin-bottom: 4px; }}
    .card .value {{ font-size: 1.25rem; font-weight: 700; }}
    .card .sub {{ font-size: 0.8rem; color: #475569; margin-top: 2px; }}
    .panel {{
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
      padding: 16px; margin-bottom: 20px; overflow-x: auto;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
    th:nth-child(1), td:nth-child(1),
    th:nth-child(2), td:nth-child(2),
    th:nth-child(14), td:nth-child(14) {{ text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; white-space: nowrap; }}
    .best-row {{ background: #eff6ff; font-weight: 600; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }}
    .warn-cell {{ color: #b45309; font-size: 0.8rem; }}
    footer {{
      margin-top: 24px; padding: 14px 16px; background: #fffbeb;
      border: 1px solid #fde68a; border-radius: 10px; font-size: 0.86rem; color: #78350f;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>backtest-lab 전략 비교 리포트 — {escaped_ticker}</h1>
      <div class="meta">
        기간: {escaped_period} ({escaped_interval}, {market_data.total_bars}봉) ·
        초기자본: {html.escape(_fmt_currency(execution.initial_capital, execution.currency))} ·
        정수 주수: {"아니오(소수점 허용)" if execution.allow_fractional else "예(정수 주수)"} ·
        수수료/세금/슬리피지:
        {execution.commission_pct * 100:.3f}% / {execution.sell_tax_pct * 100:.3f}% /
        {execution.slippage_pct * 100:.3f}% ·
        결측 제거 {market_data.missing_rows_dropped}건 / 거래량0 {market_data.zero_volume_rows}건
      </div>
    </header>

    <section class="kpi-grid">
      <div class="card">
        <div class="label">#1 전략 총수익률</div>
        <div class="value">{bm.total_return_pct:+.2f}%</div>
        <div class="sub">{escaped_label}</div>
      </div>
      <div class="card">
        <div class="label">#1 전략 MDD / 샤프</div>
        <div class="value">-{bm.mdd_pct:.2f}% / {bm.sharpe_ratio:.2f}</div>
        <div class="sub">CAGR {bm.cagr_pct:+.2f}%</div>
      </div>
      <div class="card">
        <div class="label">#1 전략 승률 / 거래수</div>
        <div class="value">{bm.win_rate_pct:.1f}% ({bm.num_trades}회)</div>
        <div class="sub">Profit Factor {_fmt_pf(bm.profit_factor)} · 스킵 {bm.skipped_buys}회</div>
      </div>
      <div class="card">
        <div class="label">Buy & Hold (기준)</div>
        <div class="value">{bh_metrics.total_return_pct:+.2f}%</div>
        <div class="sub">MDD -{bh_metrics.mdd_pct:.2f}% · 샤프 {bh_metrics.sharpe_ratio:.2f}</div>
      </div>
    </section>

    <section class="panel">{eq_html}</section>
    <section class="panel">{dd_html}</section>
    <section class="panel">{detail_html}</section>
    <section class="panel">{grid_html}</section>

    <section class="panel">
      <h3>파라미터 조합 비교표 (총 {len(results)}개 중 상위 {min(20, len(results))}개)</h3>
      <table>
        <thead>
          <tr>
            <th>#</th><th>전략 / 파라미터</th><th>총수익률</th><th>CAGR</th>
            <th>MDD</th><th>샤프</th><th>승률</th><th>거래수</th>
            <th>PF</th><th>노출%</th><th>현금%</th><th>보유일</th>
            <th>자본스킵</th><th>경고</th>
          </tr>
        </thead>
        <tbody>
          {''.join(table_rows)}
        </tbody>
      </table>
    </section>

    <footer>
      <strong>해석 및 한계 고지:</strong>
      본 리포트는 <code>yfinance</code> 공개 시세(생존자 편향 존재 가능) 기반의
      1차 전략 비교용 시뮬레이션입니다.
      종가 시그널은 다음 거래일 시가(Next Open)로 체결되며,
      일중 손절·트레일링 스탑과 익절이 같은 봉에서 동시 충족되면 보수적으로 손절을 우선합니다.
      장중 호가·분봉 체결·환율 변동·세법 세부사항 및 AI/뉴스 필터는 반영되지 않으므로,
      실전 자동매매에 결과를 그대로 복사하지 마세요.
    </footer>
  </div>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def generate_summary_files(
    market_data: MarketData,
    results: list[BacktestResult],
    bh_metrics: PerformanceMetrics,
    execution: ExecutionConfig,
    html_path: Path,
    top_n: int = 10,
) -> tuple[Path, Path]:
    """Write lightweight JSON and Markdown summaries (with handoff prompt) alongside HTML."""
    if not results:
        raise ValueError("Cannot generate summary files with empty results.")

    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = html_path.with_name(f"{html_path.stem}_summary.json")
    md_path = html_path.with_name(f"{html_path.stem}_summary.md")

    best = results[0]
    payload: dict[str, Any] = {
        "metadata": {
            "ticker": market_data.ticker,
            "interval": market_data.interval,
            "start_date": market_data.start_date,
            "end_date": market_data.end_date,
            "total_bars": market_data.total_bars,
            "missing_rows_dropped": market_data.missing_rows_dropped,
            "zero_volume_rows": market_data.zero_volume_rows,
            "total_combinations": len(results),
            "html_report": html_path.name,
        },
        "execution": execution.to_dict(),
        "benchmark_buy_and_hold": bh_metrics.to_dict(),
        "best_strategy": {
            "label": best.strategy.label,
            "config": best.strategy.to_dict(),
            "metrics": best.metrics.to_dict(),
            "warnings": best.warnings,
        },
        "top_results": [
            {
                "rank": idx + 1,
                "label": res.strategy.label,
                "config": res.strategy.to_dict(),
                "metrics": res.metrics.to_dict(),
                "warnings": res.warnings,
            }
            for idx, res in enumerate(results[:top_n])
        ],
        "handoff_prompt": HANDOFF_PROMPT,
    }
    json_text = json.dumps(
        _sanitize_json_value(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    json_path.write_text(json_text, encoding="utf-8")

    md_lines = [
        f"# backtest-lab 요약 리포트 — {market_data.ticker}",
        "",
        "## 1. 실행 정보 & 데이터 품질",
        f"- **티커 / 주기**: `{market_data.ticker}` "
        f"(`{market_data.interval}`, {market_data.total_bars}봉)",
        f"- **기간**: {market_data.start_date} ~ {market_data.end_date}",
        f"- **자본 / 체결**: {_fmt_currency(execution.initial_capital, execution.currency)} "
        f"(정수 주수: {'아니오' if execution.allow_fractional else '예'})",
        f"- **비용 가정**: 수수료 {execution.commission_pct*100:.3f}%, "
        f"매도세 {execution.sell_tax_pct*100:.3f}%, 슬리피지 {execution.slippage_pct*100:.3f}%",
        f"- **데이터 품질**: 결측/비정상 행 제거 {market_data.missing_rows_dropped}건, "
        f"거래량 0 행 {market_data.zero_volume_rows}건",
        "",
        "## 2. 기준선 (Buy & Hold)",
        f"- 총수익률: **{bh_metrics.total_return_pct:+.2f}%** | "
        f"CAGR: {bh_metrics.cagr_pct:+.2f}% | "
        f"MDD: -{bh_metrics.mdd_pct:.2f}% | 샤프: {bh_metrics.sharpe_ratio:.2f} | "
        f"자본부족 스킵: {bh_metrics.skipped_buys}회",
        "",
        f"## 3. 상위 전략 비교 (총 {len(results)}개 중 상위 {min(top_n, len(results))}개)",
        "",
        "| 순위 | 전략 / 파라미터 | 총수익률 | MDD | 샤프 | 승률 | 거래수 | PF | "
        "Exposure % | 현금유휴% | 평균보유일 | 스킵 | 경고 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx, res in enumerate(results[:top_n]):
        m = res.metrics
        warn_str = "; ".join(res.warnings) if res.warnings else "-"
        md_lines.append(
            f"| {idx + 1} | `{res.strategy.label}` | {m.total_return_pct:+.2f}% | "
            f"-{m.mdd_pct:.2f}% | {m.sharpe_ratio:.2f} | {m.win_rate_pct:.1f}% | "
            f"{m.num_trades} | {_fmt_pf(m.profit_factor)} | {m.exposure_pct:.1f}% | "
            f"{m.avg_cash_ratio_pct:.1f}% | {m.avg_bars_held:.1f}일 | "
            f"{m.skipped_buys} | {warn_str} |"
        )

    md_lines.extend(
        [
            "",
            "## 4. #1 전략 상세 설정",
            "```json",
            json.dumps(_sanitize_json_value(best.strategy.to_dict()), ensure_ascii=False, indent=2),
            "```",
            "",
            "## 5. 한계 고지",
            "- 공개 `yfinance` 일봉 기반(생존자 편향 가능), "
            "다음 거래일 시가 체결, 동시 도달 시 손절 우선 가정.",
            "- 장중 분봉·호가·환율·세법 세부사항·AI/뉴스 필터는 미반영이므로 "
            "실전 파라미터를 그대로 복사하지 마세요.",
            "",
            "## 6. 다른 대화창 전달용 프롬프트",
            "```text",
            HANDOFF_PROMPT,
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return md_path, json_path


def format_console_table(
    results: list[BacktestResult],
    bh_metrics: PerformanceMetrics,
    market_data: MarketData,
    execution: ExecutionConfig,
    top_n: int = 10,
) -> str:
    """Format a compact terminal comparison table."""
    lines = [
        f"=== backtest-lab: {market_data.ticker} "
        f"({market_data.start_date} ~ {market_data.end_date}, {market_data.total_bars} bars) ===",
        f"Capital: {_fmt_currency(execution.initial_capital, execution.currency)} | "
        f"Whole shares: {not execution.allow_fractional} | "
        f"Buy&Hold: {bh_metrics.total_return_pct:+.2f}% "
        f"(MDD -{bh_metrics.mdd_pct:.2f}%, Sharpe {bh_metrics.sharpe_ratio:.2f})",
        "-" * 100,
        f"{'Rank':<4} {'Return':>9} {'MDD':>8} {'Sharpe':>7} {'WinRate':>8} "
        f"{'Trades':>6} {'Exp%':>6} {'Hold':>5} {'Skip':>5}  Strategy",
        "-" * 114,
    ]
    for idx, res in enumerate(results[:top_n]):
        m = res.metrics
        warn_mark = " [!]" if res.warnings else ""
        lines.append(
            f"{idx + 1:<4} {m.total_return_pct:>+8.2f}% {-m.mdd_pct:>7.2f}% "
            f"{m.sharpe_ratio:>7.2f} {m.win_rate_pct:>7.1f}% "
            f"{m.num_trades:>6} {m.exposure_pct:>5.1f}% {m.avg_bars_held:>4.1f}d "
            f"{m.skipped_buys:>5}  {res.strategy.label}{warn_mark}"
        )
    lines.append("-" * 114)
    return "\n".join(lines)
