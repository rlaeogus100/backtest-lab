# AGENTS.md — backtest-lab 작업 가이드

이 프로젝트는 OCI Ubuntu(`/server_data/backtest-lab`)에서 동작하는 **공개 시세 기반 백테스터 & 전략 실험실**입니다. (포트폴리오·학습용, Stateless·공개 데이터 전용)  
새 대화창에서는 대화 전체 히스토리 대신 이 문서(규칙·모듈 맵·표준 명령어)를 기준으로 작업하세요.

## 1. 실행 환경
- 경로: `/server_data/backtest-lab` (현재 버전 `v0.5.2`)
- 원격 저장소: `origin` = `git@github-backtest-lab:rlaeogus100/backtest-lab.git` (비공개 저장소, 전용 Deploy Key `~/.ssh/id_ed25519_backtest_lab` 및 `~/.ssh/config` 별칭 `github-backtest-lab` 사용)
- 로컬 Git 작성자: `user.name=rlaeogus100`, `user.email=local@backtest-lab.local` (임의 변경 금지)
- 호스트: OCI Ubuntu ARM64 (`aarch64`, 4코어 / 24GB RAM, Swap `0B`)
- 런타임: Python `3.10.12` (`.venv`, `requires-python = ">=3.10"`) / Docker (`python:3.11-slim`, `linux/arm64`, `mem_limit: 512m`)
- 표준 검증 · 실행 명령어:
  - `.venv/bin/ruff check src tests`
  - `.venv/bin/pytest -v`
  - `.venv/bin/python -m backtest_lab --config configs/us_sample.json`
  - `.venv/bin/python -m backtest_lab --config configs/kr_sample.json`
  - `.venv/bin/python -m backtest_lab --experiment configs/us_v02_experiment.json`
  - `.venv/bin/python -m backtest_lab --experiment configs/kr_v02_experiment.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/us_v03_portfolio.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/kr_v03_portfolio.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/us_v04_portfolio.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/kr_v04_portfolio.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/us_v05_allweather.json`
  - `.venv/bin/python -m backtest_lab --portfolio configs/us_v052_stress44.json`
  - `docker compose run --rm backtest-lab --config configs/us_sample.json`

## 2. 절대 분리 및 안전 원칙
1. **실전 자동매매 봇과 완전 분리**: 같은 서버의 `/server_data/nhplug-auto-trader` (코드, `nhplug-bot.service`, `.env`, `data/trading_history.db`, `venv`)를 **절대 읽거나 수정·연동·참조하지 않는다.**
2. **공개 데이터 전용**: 실전 계좌·증권사 API 키·개인 데이터를 저장하지 않는다.
3. **보안**: `.env` 등 민감 파일은 절대 커밋 및 응답/로그에 노출하지 않는다.
4. **리소스 격리**: Docker 컨테이너 실행 시 실전 봇 보호를 위해 반드시 메모리 제한(`mem_limit` 등)을 설정한다.

## 3. 모듈 맵 (`v0.5.2`)
| 경로 | 역할 |
|---|---|
| `src/backtest_lab/data.py` | `yfinance` 공개 시세 조회, `MarketDataProvider` 프로토콜, 지수 백오프 재시도, MultiIndex/타임존/결측치·거래량0 정규화, 분봉 기간 제한 검증, KR/US 비용 프리셋 |
| `src/backtest_lab/indicators.py` | 순수 `pandas`/`numpy` 지표 (`SMA`, `ATR(14)`, `RSI`, `MACD`, `Bollinger Bands`, `TA-Lib` 미사용) |
| `src/backtest_lab/strategy.py` | `StrategyConfig` 및 시그널 생성 (`MA` 추세/교차, `RSI` 임계/구간밴드, `MACD` `cross`/`trend`/`hist_pos`, `BB`, `Close>MA50 & MA20>MA50` 장기추세 필터, `ATR14%` 상한 필터 `max_atr_pct`, ATR 손절 하한 캡 `sl_max_loss_pct`, 지표매도 ON/OFF·부분익절 전 청산 제한, 지수 필터, 부분익절·트레일링·만기·물타기·ATR 배수) |
| `src/backtest_lab/engine.py` | 단일 티커 Next-Open 체결 시뮬레이터, 정수 주수 기본, 부분익절(50%)+트레일링·바닥선, 만기(`max_hold_days`), 2차 물타기, ATR 동적 손절/익절(+ `sl_max_loss_pct` 하한 캡), 구간 슬라이스(`eval_start`/`eval_end`), `grid_search` |
| `src/backtest_lab/portfolio.py` | 다종목 공유 풀 포트폴리오 순환 엔진 (`max_slots`, 20일 모멘텀 우선순위, 갭 하락 `Open` 체결, 물타기 슬롯 예산 예약, `sl_max_loss_pct` 하한 캡, `RegimeOverlayConfig`: `three_gear`·`defensive_rotation`·`fear_dip`·`three_gear_fear` 및 모드별 손익·스킵 집계) |
| `src/backtest_lab/metrics.py` | 수익률, CAGR, MDD, 샤프비율, 칼마비율, 최대 연속 손실, 총 거래비용, 승률, PF, `position_id` 단위 포지션 집계, `Exposure %`, 평균 현금 유휴비율, 평균 보유일수, `Buy & Hold` 및 부분 비중(`invest_ratio`) 벤치마크 |
| `src/backtest_lab/report.py` | Plotly HTML 차트 리포트, 단일 티커 `_summary.md`/`_summary.json`, 콘솔 요약표, `HANDOFF_PROMPT` |
| `src/backtest_lab/experiment.py` | 단일 티커 멀티구간(`--experiment`) 배치 실행기 |
| `src/backtest_lab/portfolio_experiment.py` | 공유 풀 포트폴리오(`--portfolio`) 배치 실행기, 시나리오별 `initial_capital`/`max_slots` 오버라이드, 가중 벤치마크·모드별 손익 기여도·종목별 손익 상위/하위 5 비교표·`auto_adjust` 표기 및 통합 `_summary.md`(`ai_notes` + `HANDOFF_PROMPT`)/`_summary.json` 생성 |
| `src/backtest_lab/cli.py` / `__main__.py` | `python -m backtest_lab` CLI (`--config`, `--experiment`, `--portfolio`, CLI 인자 오버라이드) |
| `configs/` | `kr_sample.json`, `us_sample.json`, `kr_v02_experiment.json`, `us_v02_experiment.json`, `kr_v03_portfolio.json`, `us_v03_portfolio.json`, `kr_v04_portfolio.json`, `us_v04_portfolio.json`, `us_v05_allweather.json`, `us_v052_stress44.json` |
| `tests/` | 오프라인 단위 테스트 (`conftest.py` 외 9개 파일 — `yfinance` 미호출·결정론적 검증) |
| `Dockerfile` / `docker-compose.yml` | ARM64(`linux/arm64`) non-root 컨테이너 및 `mem_limit: 512m` / `cpus: 1.0` 격리 |
| `.github/workflows/ci.yml` | GitHub Actions CI (`main` push/PR마다 Python 3.10·3.11에서 `ruff` + `pytest` 실행) |

## 4. 핵심 시뮬레이션 규칙 & 주의사항 (Known Quirks)
- **Next-Open & 정수 주수**: 종가 시그널은 다음 거래일 시가(`Next Open`)로 체결하며, 기본 `allow_fractional=False`(1주 매수 자금 부족 시 `skipped_buys` 증가).
- **보수적 일중 청산 우선순위**: 같은 봉에서 손절/트레일링과 물타기/익절이 동시에 닿으면 **항상 손절 우선**이며, 트레일링 스탑은 당일 고점(`High`) 갱신 전에 판정함.
- **ATR 룩어헤드 방지**: `ATR(14)`은 진입 전봉(`shift(1)`) 값을 진입 시점 고정해 손절/익절/트레일링 배수에 사용.
- **부분익절 & 트레일링**: `partial_tp_pct`(예: `+6%`) 도달 시 50% 부분 매도 후 잔량 트레일링 활성화(1주만 보유 시 매도 없이 트레일링만 전환). 트레일링 활성화 중에는 `max_hold_days` 만기를 보류하며 평단 바닥선(`trailing_floor_pct`)을 병행 가능.
- **2차 물타기 & 포지션 집계**: 물타기 체결 후 SL/TP/바닥선은 **평균단가(평단)** 기준 적용. `metrics.py`는 `position_id` 단위로 부분익절+잔량청산을 **1건**의 왕복 포지션으로 집계함.
- **구간 분리(`eval_start`/`eval_end`)**: `fetch_start`(워밍업) 포함 전체 시계열에서 지표를 먼저 계산한 뒤 평가 구간만 슬라이스함(구간 간 포지션 이월 없음).
- **기존 테스트 호환성**: `tests/test_engine.py`의 2인자 `generate_signals` monkeypatch 호환을 위해 `engine.py`에서 `benchmark_df is None`일 때 2인자 호출을 유지함.
- **Python 3.10 호환**: 호스트는 3.10, Docker/CI는 3.10·3.11이므로 3.11 전용 문법(`datetime.UTC`, `StrEnum`, `Self` 등) 사용 금지.
- **실행 환경 참고**: 표준 샌드박스에서는 `~/.ssh`와 `/var/run/docker.sock`가 숨겨지고 외부 네트워크가 차단됨(`pip install`, `git push`, `yfinance` 조회 시에만 단일 명령으로 네트워크 허용 필요). `/tmp`는 호스트 `/dev/sda1`과 공유됨.
- **`RegimeOverlayConfig` 제약 (`v0.5`)**: `three_gear` / `three_gear_fear`는 `use_benchmark_filter=False` 필수이며, `overlay` 티커는 공격 유니버스와 중복 불가(`ValueError`). `V2`/`V5` 정찰병 1슬롯은 전액이 아닌 3슬롯 기준 1슬롯 예산(`free_cash / (3 - 보유공격수)`)을 사용하며, `V3`는 일별 종가 판정 로테이션(잦은 교체 가능).
- **`yfinance` 재조회 미세 오차 & 경로 의존성 (`v0.5.1` 규명)**: `auto_adjust=True` 재조회 시 배당 수정계수의 `~1e-7~1e-6` 미세 변동이 `2024-04-04` `QQQM Close` vs `MA50` 경계(`7.08e-8`)를 뒤집어 `V1_현금대기`가 `+54.80%`(v0.4) vs `+74.86%`(v0.5)로 갈라짐(`d577ed2`와 `HEAD` 엔진은 동일 데이터 기준 100% 일치). A/B 및 자본 민감도 비교 시 단일 시세 조회(고정 데이터셋) 사용 필수.

## 5. 현재 상태 & 최근 실험 (2026-12-19 기준)
- `v0.1.0` MVP(`b8c1178`) → `v0.2.0` 엔진 확장(`8154d61`) → `v0.3.0` 다종목 공유 풀 포트폴리오 순환 → `v0.4.0` 소규모 최종 검증(`a774632`, `d577ed2`) → `v0.5.0` US 사계절 봇(`51eabe7`, `440eaf2`) → `v0.5.1` 원인 규명·`V5`·민감도(`68a8a7d`) → `v0.5.2` `sl_max_loss_pct`·시나리오별 `initial_capital`·종목별 상/하위 5 요약 및 실전 44종목 스트레스 테스트(`ruff` 통과·`pytest` `44 passed`).
- **`yfinance` `SGOV` 배당 검증 (`auto_adjust`)**: `2022-01-03~2026-11-30` 실측 `True` `82.8593→100.3870 (+21.15%)` vs `False` `100.0200→100.7100 (+0.69%)`로 분배금 반영 확인(`XLE/XLP/XLV/IAUM/SGOV` 5종 모두 `2021-09-01~2026-11-30` 1,317봉, 결측·거래량0 없음).
- **최근 완료 실험 (`v0.5.2`, 44종목 단일 시세 고정 데이터셋, 전 종목 1,317봉 결측·거래량0 없음)**:
  - `전체(2022~2026)` (`SPY B&H` +56.86%, `QQQM B&H` +66.88%, 44종목 EW B&H +107.87%):
    - `V2_P4_SL무캡_1500_3슬롯`: +94.82%(CAGR +14.56%/MDD -36.82%/샤프 0.66/칼마 0.40/432건/비용 \$710.65/스킵 5)
    - `V2_P4_SL캡7%_1500_3슬롯`: +76.02%(MDD -36.06%/샤프 0.58/436건/비용 \$706.92/스킵 2)
    - `V2_P4_SL캡5%_1500_3슬롯`: +77.26%(MDD -36.98%/샤프 0.60/454건/비용 \$674.12/스킵 2)
    - `V2_P4_SL무캡_800_2슬롯`: +38.14%(MDD -42.26%/샤프 0.37/302건/비용 \$353.93/스킵 9)
  - `2022(하락장)`: 44종목 확장 시 `SL무캡 $1,500` -21.79%(MDD -22.39%)로 15종목 `V2`(-2.72%, MDD -11.56%) 대비 크게 악화.
  - `2024~2026`: `SL무캡 $1,500` +169.91%(MDD -23.13%/샤프 1.34) > `SL캡7%` +147.11% > `SL캡5%` +134.04% > `$800/2슬롯` +73.92%.
- 생성된 최신 요약: `reports/us_v052_stress44_20261219_085156_summary.md` (`## AI 분석 안내 (자동매매 컨텍스트용)` 내장, `/tmp/bt_inbox/` 복사 완료).
- **이전 주요 실험 (`v0.5.1`, 15종목)**: `전체(2022~2026)` `$1,500` 기준 `V5` +97.59%(MDD -24.71%/샤프 0.77), `V2` +94.45%(MDD -22.51%/샤프 0.75), `V4` +94.19%(MDD -23.01%/샤프 0.75), `V1` +74.86% (`reports/us_v051_check_20261218_125323_summary.md`).
- **다음 과제 후보 (`v0.6`)**: 실전 봇 컨텍스트에서 `/tmp/bt_inbox/` 분석 후 전달된 후속 가설(예: 44→정예 유니버스 축소, `V5` 결합 재검증), Walk-Forward 검증, `USDKRW=X` 환율 반영 원화 환산 성과.

## 6. 사용자 협업 원칙
- **무조건 긍정 금지**: 요청을 그대로 따르기 전에 리스크·비용·대안·트레이드오프를 먼저 판단해 솔직하게 설명하고 진행할 것.
- **최소 테스트 후 보고**: 코드 수정 시 반드시 `pytest` 등 테스트 통과 확인 후 결과를 사실대로 보고할 것.
- **로컬 Git 커밋 및 원격 푸시**: 작업 단위가 완료되고 테스트가 확인되면 별도 지시 없이도 로컬 `git commit` 후 `git push origin main`까지 정리한다(커밋 메시지는 한국어로 작성, 커밋·푸시 전 `.env` 등 민감 파일 미포함 확인).
- **AI 협업 커밋 표기**: AI가 작성·수정에 참여한 커밋은 메시지 하단에 빈 줄을 두고 `Co-authored-by: Antigravity <noreply@antigravity.local>` 트레일러를 추가한다.
- **AI 분석 안내는 리포트 내부에 임베딩**: 다른 대화창이 `/tmp/bt_inbox/`의 `*_summary.md`만 직접 읽으므로, 주의사항·전제·분석 요청 프롬프트는 채팅 답변에 붙여넣지 말고 `*_summary.md` 하단(`## AI 분석 안내 (자동매매 컨텍스트용)`, 설정 파일 `ai_notes` 활용)에 직접 포함시킨다.
- **임시 공유 폴더 자동 복사**: 백테스트 실험을 완료해 `*_summary.md` 리포트를 생성할 때마다 별도 지시가 없어도 생성된 최신 `*_summary.md` 파일만 `/tmp/bt_inbox/`(`mkdir -p /tmp/bt_inbox`)로 복사한다. (`.json` 원본이나 민감 정보는 복사하지 않으며, 원본은 기존 `reports/`에 그대로 유지. `nhplug-auto-trader` 프로젝트 폴더는 기존 원칙대로 절대 직접 읽거나 쓰지 않는다.)
