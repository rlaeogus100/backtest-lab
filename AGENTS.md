# AGENTS.md — backtest-lab 작업 가이드

이 프로젝트는 OCI Ubuntu(`/server_data/backtest-lab`)에서 동작하는 **공개 시세 기반 백테스터 & 전략 실험실**입니다. (포트폴리오·학습용, Stateless·공개 데이터 전용)

## 1. 실행 환경
- 경로: `/server_data/backtest-lab`
- 원격 저장소: `git@github.com:rlaeogus100/backtest-lab.git`
- 호스트: OCI Ubuntu ARM64 (`aarch64`, 4코어 / 24GB RAM, Swap `0B`)
- 런타임: Python 3.10+ (`.venv`) / Docker (`linux/arm64`, `mem_limit: 512m`)
- 표준 검증 · 실행 명령어:
  - `.venv/bin/ruff check src tests`
  - `.venv/bin/pytest -v`
  - `.venv/bin/python -m backtest_lab --config configs/us_sample.json`

## 2. 절대 분리 및 안전 원칙
1. **실전 자동매매 봇과 완전 분리**: 같은 서버의 `/server_data/nhplug-auto-trader` (코드, `nhplug-bot.service`, `.env`, `data/trading_history.db`, `venv`)를 **절대 읽거나 수정·연동·참조하지 않는다.**
2. **공개 데이터 전용**: 실전 계좌·증권사 API 키·개인 데이터를 저장하지 않는다.
3. **보안**: `.env` 등 민감 파일은 절대 커밋 및 응답/로그에 노출하지 않는다.
4. **리소스 격리**: Docker 컨테이너 실행 시 실전 봇 보호를 위해 반드시 메모리 제한(`mem_limit` 등)을 설정한다.

## 3. 사용자 협업 원칙
- **무조건 긍정 금지**: 요청을 그대로 따르기 전에 리스크·비용·대안·트레이드오프를 먼저 판단해 솔직하게 설명하고 진행할 것.
- **최소 테스트 후 보고**: 코드 수정 시 반드시 `pytest` 등 테스트 통과 확인 후 결과를 사실대로 보고할 것.
- **로컬 Git 커밋 및 원격 푸시**: 작업 단위가 완료되고 테스트가 확인되면 별도 지시 없이도 로컬 `git commit` 후 `git push origin main`까지 정리한다(커밋 메시지는 한국어로 작성, 커밋·푸시 전 `.env` 등 민감 파일 미포함 확인).
- **AI 협업 커밋 표기**: AI가 작성·수정에 참여한 커밋은 메시지 하단에 빈 줄을 두고 `Co-authored-by: Antigravity <noreply@antigravity.local>` 트레일러를 추가한다.
- **결과 파일 전달 시 프롬프트 함께 제공**: 사용자가 백테스트 요약 파일(`_summary.md` 등)을 요청하면, 다른 대화창에 바로 붙여넣을 수 있는 참고용 전달 프롬프트(`_summary.md` 하단 포함)를 함께 안내한다.
- **임시 공유 폴더 자동 복사**: 백테스트 실험을 완료해 `*_summary.md` 리포트를 생성할 때마다 별도 지시가 없어도 생성된 최신 `*_summary.md` 파일만 `/tmp/bt_inbox/`(`mkdir -p /tmp/bt_inbox`)로 복사한다. (`.json` 원본이나 민감 정보는 복사하지 않으며, 원본은 기존 `reports/`에 그대로 유지. `nhplug-auto-trader` 프로젝트 폴더는 기존 원칙대로 절대 직접 읽거나 쓰지 않는다.)
