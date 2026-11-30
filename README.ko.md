# onboarding-with-gcloud-tpu — Antigravity와 gcloud CLI로 시작하는 TorchTPU 스타터 킷 & 코드랩

> **언어:** [English](README.md) | 한국어

클라우드 인프라가 낯선 PyTorch 개발자와 Google TPU Builder 프로그램 참여자를 위한 통합 온보딩 프로젝트입니다. **과금 사고 없이 AI 코딩 에이전트(Antigravity, `agy`) 또는 터미널(`gcloud`)로 TPU를 할당받고, TorchTPU로 언어·이미지 모델을 로드·서빙·대량 처리한 뒤, 잔여 과금 자원 0건까지 안전하게 정리**할 수 있습니다.

이 저장소는 두 가지를 함께 담고 있습니다:
1. **바로 실행 가능한 Antigravity 제어 환경 & 운영 스크립트** (`AGENTS.md`, `.agents/skills/`, `.agents/hooks.json`, `bin/*`, `bootstrap/*`, `bench/*`)
2. **단계별 실습 코드랩** ([codelab/ko/README.md](codelab/ko/README.md) — `gcloud` 원본 명령 + 저장소 스크립트 + Antigravity 요청 예시 3단 구성)

---

## 핵심 운영 3원칙

| 원칙 | 내용 |
|---|---|
| **1. TPU는 일회용 연산기** | 줄을 서는 동안(`WAITING_FOR_RESOURCES` / `PENDING`)은 $0이지만 켜지는 순간(`ACTIVE` / `RUNNING`)부터 초당 과금됩니다. 계산이 끝나면 즉시 삭제하고 `bin/check-clean`으로 0건을 확인합니다. |
| **2. 데이터는 동일 리전 비공개 버킷에** | 수십 GB 모델 가중치, 컴파일 캐시, 실험 원본 결과는 TPU와 같은 리전의 GCS 버킷에 영구 보관하고 로컬 PC로는 내려받지 않습니다(로컬 디스크 10GB 이하 유지). |
| **3. 에이전트 이중 안전장치** | `AGENTS.md` 규칙과 `.agents/skills/` 런북에 더해, `.agents/hooks.json`이 유료 자원 생성 명령을 가로채 사용자 승인(`force_ask`)을 강제하고 위험한 원격 종료 패턴(`deny`)을 원천 차단합니다. |

---

## 5분 빠른 시작 (비용 $0 사전 점검까지)

이 저장소는 **① 터미널(`gcloud` + `bin/*`) 단독 실행**과 **② Antigravity 에이전트 병행 실행**을 모두 지원합니다. Antigravity(`agy`, 로컬 AI 코딩 에이전트 CLI/IDE)가 설치되어 있지 않아도 모든 코드랩과 스크립트를 터미널에서 그대로 실습할 수 있습니다.

> **사전 준비**: 웹에서 GCP 프로젝트 1개 생성([공식 가이드](https://cloud.google.com/resource-manager/docs/creating-managing-projects))·[결제 연결](https://console.cloud.google.com/billing) 및 `gcloud auth login`만 끝내면 아래 `bin/init-env`가 `.env`를 자동으로 생성합니다.

```bash
# 0. 저장소 복제 및 이동
git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu
cd onboarding-with-gcloud-tpu

# 1. 로컬 환경 파일 자동 생성 (gcloud 로그인·프로젝트·동일 리전 버킷 조회, 비용 $0 / Git 미추적)
bin/init-env
# 필요하면 .env를 열어 값을 직접 수정하세요 (수동 작성 시: cp .env.example .env)

# 2. 무과금($0) 온보딩 환경 점검 (버킷 생성 전에는 '[미생성]' 표시가 정상이니 01장에서 생성)
bin/check-env

# 3. 현재 과금 중인 잔여 TPU/VM/디스크/IP가 0건인지 확인
#    (신규 프로젝트는 01장에서 API 활성화 후 실행; 미활성 시 CHECK_FAILED 정상)
bin/check-clean

# 4. (선택) Antigravity를 함께 쓸 경우 이 폴더에서 실행
agy
```

> **코드랩 브라우저 미리보기 (선택)**: 저장소 루트에서 `python3 -m http.server 8080` 실행 후 `http://localhost:8080/site/`를 열면 단계별 목차와 복사 버튼이 붙은 웹 화면으로 코드랩을 읽을 수 있습니다. *(GitHub Pages 배포 시에도 저장소 루트(`/`) 기준 `/site/` 경로로 동일하게 동작합니다.)*

Antigravity를 켠 경우 다음처럼 첫 대화를 시작해 보세요:
> `"내 환경과 us-east5 존별 실제 TPU 쿼터를 점검해 줘. 유료 자원은 아무것도 만들지 마."`

---

## 디렉터리 구조

```text
onboarding-with-gcloud-tpu/
├── AGENTS.md                  # Antigravity 상시 운영 규칙 (비용 사전 점검·한국어·0원 정리)
├── .agents/
│   ├── hooks.json             # 수명주기 제어 훅 설정 (SessionStart · PreToolUse · Stop)
│   ├── hooks/                 # 과금 강제 확인(force_ask)·위험 명령 차단(deny) 스크립트
│   └── skills/                # 4종 온디맨드 런북 (온보딩·수명주기·서빙벤치·이미지생성)
├── .env.example               # 로컬 환경 설정 템플릿 (.env로 복사해 사용)
├── config/env.sh              # 공통 설정 로더 및 환경 검증기 (bash · zsh 호환)
├── bin/                       # TPU 할당·접속·모델캐싱·배치·정리·점검 CLI 도구
├── bootstrap/setup.sh         # TPU VM 부트스트랩 (TorchTPU · vLLM · Diffusers · JAX)
├── bench/                     # 실전 검증된 TorchTPU 모델 로드·벤치·이미지·배치 스크립트
├── codelab/                   # 00~07장 + 부록(08장) 단계별 코드랩 가이드
├── site/                      # 로컬 웹 브라우저용 코드랩 미리보기 뷰어
└── runs/                      # 실험 요약 보고서 템플릿 및 실행 기록 보관 폴더
```

---

## 주요 명령어 요약

| 명령 | 과금 여부 | 설명 |
|---|---|---|
| `bin/init-env` | $0 | `gcloud` 로그인·프로젝트·동일 리전 버킷을 조회해 `.env` 자동 생성 (필요 시 수정) |
| `bin/check-env` | $0 | `.env`, `gcloud`, 프로젝트, 비공개 버킷 설정 및 로컬 10GB 상한 일괄 점검 |
| `bin/check-clean` | $0 | 전 zone TPU·대기열·Flex-start VM·디스크·예약 IP 잔여 0건 확인 |
| `bin/tpu-status` | $0 | 현재 대기 중이거나 켜져 있는 TPU 목록 조회 |
| `bin/tpu-up <이름> [v6e-1] [--spot] [--vllm\|--diffusers]` | **켜지면 과금** | 단일 zone TPU 대기열 요청 → 기동 대기 → 초기 설치 |
| `bin/tpu-race <접두어> [v6e-1] [--vllm\|--diffusers]` | **켜지면 과금** | 다중 zone × 일반·Spot 동시 요청 → 선착순 1대만 남기고 나머지 취소 |
| `bin/tpu-ssh <TPU이름> "<명령>"` | TPU 실행 중 | 켜진 TPU VM의 모든 워커(`--worker=all`)에 명령 실행 |
| `bin/model-pull <TPU이름> <HF모델ID>` | TPU 실행 중 | 버킷에 있으면 버킷에서, 없으면 HF에서 받아 버킷과 VM에 준비 |
| `bin/vllm-cache pull\|push <TPU이름> \| ls` | 버킷 보관료 | vLLM XLA 컴파일 캐시 버킷 동기화 (재기동 시간 ~75% 단축) |
| `bin/tpu-batch <작업> <HF모델ID> [v6e-4]` | **켜지면 과금** | Spot 회수 시 자동 재할당·이어하기 대량 배치 처리 |
| `bin/tpu-down <TPU이름>` | 과금 종료 | `~/out` 및 컴파일 캐시를 버킷에 올린 뒤 TPU 즉시 삭제 |
| `bin/results-pull <TPU이름> <실행이름>` | $0 | 버킷 `results/`에서 1MB 이하 요약·미리보기만 `runs/`로 수집 |
| `bin/model-gc [--delete <ID>...]` | 버킷 절감 | 버킷 내 모델별 용량·마지막 사용일·월 비용 조회 및 정리 |
| `bin/check-public-ready` | $0 | 커밋·외부 공유 전 개인 식별값·시크릿 하드코딩 여부 스캔 |

단계별 상세 안내는 **[코드랩 목차 (codelab/ko/README.md)](codelab/ko/README.md)** 에서 이어집니다.

---

## 검증 기준 및 요금 유의사항

- **검증 기준**: 이 코드랩의 패키지 버전(`diffusers==0.42.1`, `vllm-torchtpu>=0.29`, `torchax==0.0.13`)과 시간당 단가(`v6e-1` 약 $2.7/h, `v6e-4` 약 $10.8/h)는 **2026년 11월 `us-east5` 리전** 기준으로 검증되었으며, 실제 청구 단가는 리전·할인(Spot)·GCP 정책에 따라 달라질 수 있습니다. 최신 공식 단가는 [Google Cloud TPU 가격 책정](https://cloud.google.com/tpu/pricing)에서 확인하세요.
- **과금 책임**: 모든 클라우드 자원(TPU, Compute Engine VM, 디스크, GCS 스토리지, 네트워크)의 생성·유지·삭제와 그에 따른 요금 책임은 사용자 계정에 귀속됩니다. 작업 종료 후 반드시 `bin/check-clean`으로 잔여 자원이 `CLEAN`인지 확인하세요.

---

## 라이선스

이 프로젝트는 [Apache License 2.0](LICENSE)으로 배포됩니다.
