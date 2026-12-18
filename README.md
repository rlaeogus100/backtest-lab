# backtest-lab

API 키나 데이터베이스 없이 공개 시세(`yfinance`)만으로 KR/US 주식·ETF 스윙 전략 아이디어를 빠르게 비교·필터링하고, 수익률과 리스크(MDD·샤프비율·과최적화 징후)를 검증하는 **Stateless 경량 백테스터 & 전략 실험실**입니다. (`v0.3.0`)

---

## 주요 기능

- **완전 Stateless & 무키**: `.env`, API 키, DB, 브로커 연동 없이 공개 시세만 인메모리로 조회·분석
- **KR / US 독립 프리셋 & 정수 주수**: 한국(`.KS`/`.KQ`, KRW)과 미국(USD) 케이스 분리 테스트 및 **정수 주수(Whole Shares)** 기본 체결(0주 매수 스킵 횟수 및 `Exposure %` / 현금 유휴비율 추적)
- **기술적 지표 (`pandas`/`numpy` 순수 구현)**: **SMA**, **ATR(14)**, **RSI**(임계/구간밴드), **MACD(`cross`/`trend`/`hist_pos`)**, **볼린저밴드**의 AND(`all`)/OR(`any`) 조합 및 시장 지수 필터(`^KS11 > MA20`)
- **보수적 리스크 & 스윙 청산 모델**:
  - 종가 시그널 → **다음 거래일 시가(Next Open)** 체결, 동시 도달 시 **손절 우선**
  - 고정/ATR 동적 손절·익절·트레일링, **부분익절(50%) 후 잔량 트레일링 전환**(1주 보유 시 트레일링만 활성화) + 평단 바닥선, **최대 보유일(`max_hold_days`, 트레일링 중 만기 보류)**, **2차 분할매수(물타기)** 지원
- **다종목 공유 풀 포트폴리오 순환 (`--portfolio`, v0.3)**: 단일 자본 풀에서 최대 `N`슬롯을 운용하며 20일 모멘텀 상위 순으로 자금 배분(갭 하락 시가 체결, 물타기 슬롯 예산 예약, 0주 스킵 집계, 칼마비율·최대 연속손실·총비용 산출)
- **멀티티커 · 구간 분리 실험 (`--experiment`)**: 여러 종목과 평가 구간(`2022~2026`, `2022~2023`, `2024~2026`)을 한 번에 비교해 종목 평균 및 상세 내역 산출
- **성과 및 리포트**: Buy & Hold 기준선 병렬 비교, 총수익률·CAGR·MDD·승률·PF·샤프비율·`Exposure %`·평균 현금 유휴비율·평균 보유일수 산출
  - 사람용 인터랙티브 Plotly **HTML 차트 리포트** (자산곡선, Drawdown, 가격·지표·매매 마커, SL/TP 히트맵)
  - AI 컨텍스트 전달용 경량 **`_summary.md` / `_summary.json`** (전달 프롬프트 포함)
- **ARM64 Docker & CI**: `linux/arm64` 대응, 메모리 제한(`512m`) Compose, GitHub Actions(`ruff` + `pytest`)

---

## 빠른 시작 (로컬 `.venv`)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 테스트 및 린트
.venv/bin/ruff check src tests
.venv/bin/pytest -v

# US 샘플 프리셋 실행 (QQQM, $700)
.venv/bin/python -m backtest_lab --config configs/us_sample.json

# KR 샘플 프리셋 실행 (069500.KS, 100만원)
.venv/bin/python -m backtest_lab --config configs/kr_sample.json

# v0.2 멀티티커·구간분리 실험 실행 (US / KR)
.venv/bin/python -m backtest_lab --experiment configs/us_v02_experiment.json
.venv/bin/python -m backtest_lab --experiment configs/kr_v02_experiment.json

# v0.3 공유 풀 포트폴리오 순환 실험 실행 (US / KR)
.venv/bin/python -m backtest_lab --portfolio configs/us_v03_portfolio.json
.venv/bin/python -m backtest_lab --portfolio configs/kr_v03_portfolio.json
```

### CLI 직접 인자 예시

```bash
.venv/bin/python -m backtest_lab \
  --ticker SPY --start 2023-01-01 --end 2026-12-01 \
  --capital 700 --use-rsi --use-macd --no-use-bb \
  --rsi-oversold 30 35 --stop-loss 0.04 0.06 --take-profit 0.08 0.12 \
  --trailing-stop none 0.05
```

---

## Docker 실행 (OCI ARM64 · 메모리 512MB 제한)

```bash
# 이미지 빌드 및 실행
docker compose run --rm backtest-lab --config configs/us_sample.json
docker compose run --rm backtest-lab --config configs/kr_sample.json
docker compose run --rm backtest-lab --experiment configs/us_v02_experiment.json
```

- `docker-compose.yml`은 실전 서비스 보호를 위해 `mem_limit: 512m`, `memswap_limit: 512m`, `cpus: "1.0"`으로 리소스를 격리합니다.
- 생성된 리포트는 호스트의 `./reports/`에 저장됩니다(`.gitignore` 제외 대상).

---

## 결과 확인 및 다른 대화창 전달 방법

1. **터미널 요약표**: 실행 직후 Buy & Hold 대비 수익률·MDD·샤프·승률·거래수·`Exposure %`·현금 유휴비율·평균 보유일·자본부족 스킵 횟수가 출력됩니다.
2. **HTML 차트(`reports/*.html`)**: 단일 티커 `--config`/CLI 실행 시 생성됩니다. IDE 파일 다운로드, `scp`, 또는 SSH 포트포워딩(`python3 -m http.server`)으로 로컬 브라우저에서 확인하세요. (완전 오프라인 열람 시 `--inline-js` 옵션 사용)
3. **AI 전달용 요약(`reports/*_summary.md` / `*_summary.json`)**: HTML 대신 경량 `_summary.md` 내용(하단 전달 프롬프트 포함)을 복사해 전달하면 토큰 낭비 없이 핵심만 공유할 수 있습니다.
4. **임시 공유 폴더(`/tmp/bt_inbox/`)**: 실험 완료 시 생성된 최신 `*_summary.md` 파일만 `/tmp/bt_inbox/`로 자동 복사됩니다. (`.json` 원본 및 민감 정보는 복사하지 않으며, 원본은 `reports/`에 유지됩니다.)

---

## 한계 고지 및 실전 분리 원칙

- **일봉 & 공개 데이터 한계**: 기본 `1d` 일봉 기준이며, `yfinance` 데이터 특성상 상장폐지 종목 누락(생존자 편향)이 있을 수 있습니다. 장중 분봉·호가·체결강도·환율 변동·AI/뉴스 필터는 반영되지 않습니다.
- **KR 세율 안내**: `configs/kr_sample.json`은 ETF(`069500.KS`) 예시이므로 `sell_tax_pct: 0.0`입니다. 국내 개별주식 테스트 시 `--sell-tax-pct 0.0018`(또는 `kr_v02_experiment.json`의 `0.002`)를 사용하세요.
- **과최적화 주의**: 백테스트 1위 파라미터를 실전에 그대로 복사하지 마세요. 최소 거래 횟수, 인접 파라미터 안정성(히트맵), 구간 분리(`2022~2023` vs `2024~2026`), Buy & Hold 대비 방어력을 먼저 확인해야 합니다.
- **실전 자동매매 봇과 완전 분리**: 본 프로젝트는 실전 매매 봇의 코드·서비스·`.env`·거래 DB와 일절 연동·접근하지 않습니다.

---

## 향후 확장 계획 (v0.3)

- **Walk-Forward 롤링 검증** (다중 구간 out-of-sample 자동 검증)
- **`USDKRW=X` 환율 반영 원화 환산 성과** 및 지수 벤치마크(`SPY`, `^KS11`) 비교
- **시세 소스 폴백 Provider** (예: KR `pykrx` / US 공식 API 선택형) 및 **멀티티커 HTML 대시보드**
