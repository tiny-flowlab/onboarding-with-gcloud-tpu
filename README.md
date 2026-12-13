# onboarding-with-gcloud-tpu — TorchTPU Starter Kit & Hands-On Codelab for Antigravity and gcloud CLI

![TorchTPU Starter Kit](assets/banner.jpg)

[![#TorchTPUSprint](https://img.shields.io/badge/%23TorchTPUSprint-4285F4?style=flat&logo=google&logoColor=white)](#english)

> This project was built as part of **#TorchTPUSprint**. We are grateful to Google for supporting us throughout the project.
>
> 이 프로젝트는 **#TorchTPUSprint**의 일환으로 진행되었습니다. 프로젝트를 진행하는 과정에서 지원해 주신 Google에 감사드립니다.

**Language / 언어:** [English](#english) · [한국어](#korean) — click a language bar below to expand or collapse it. / 아래 언어 막대를 눌러 펼치거나 접을 수 있습니다.

<a name="english"></a>
<details open>
<summary><b>🇺🇸 English</b></summary>

An end-to-end onboarding toolkit for PyTorch developers and Google TPU Builder participants getting started with Cloud TPU. **Use an AI coding agent (Antigravity, `agy`) or standard terminal commands (`gcloud`) to provision TPUs with zero billing surprises; load, accelerate, serve, and batch-process language and image models on TorchTPU; and tear down all resources cleanly to $0.**

This repository provides two things side by side:
1. **Production-ready Antigravity guardrails & operational scripts** (`AGENTS.md`, `.agents/skills/`, `.agents/hooks.json`, `bin/*`, `bootstrap/*`, `bench/*`)
2. **Step-by-step hands-on codelab** ([codelab/README.md](codelab/README.md) — raw `gcloud` commands + wrapper scripts + Antigravity prompts in every chapter)

---

## What's New in v1.1.0 (Dec 2026)

Upgraded and re-verified on `v6e-1` and `v6e-4` against the November 2026 baseline (`v1.0.0`) — see [CHANGELOG.md](CHANGELOG.md) for full release notes:

| Stack / Layer | Key Changes & Verified Improvements vs. `v1.0.0` |
|---|---|
| **`torch-tpu 0.3.0`** (`libtpu 0.0.54`, `torch 2.15.0+cpu`) | • **Transformers (`Qwen3-0.6B`, `v6e-1`)**: `strict eager` steady speed **+42.6%** (`1.91s → 1.34s`); `DEFER_AND_FUSE=1` compile **-28.3%** (`17.93s → 12.86s`), steady **+8.2%** (`40.82 tok/s`).<br>• **Diffusers (`Qwen-Image-2.1`, 1024×1536, `v6e-1`)**: text encode **-38.6%** (`11.74s → 7.21s`); `float32` VAE first-image decode **3.34× faster** (`11.50s → 3.44s`, `0.54s/img` steady); `compile` steady `14.67s/img`.<br>• **New Diffusers Model — `OpenMOSS-Team/MOSS-Image-SFT` (`Apache 2.0`, 1024×1024, `v6e-1`)**: `Qwen3_5Model` text encoder runs natively on TPU (`2.09s`); `compile` across 42 DiT blocks achieves **`14.19s/img` (`254 img/hr`)**; `fuse` cold compile **-40.5%** (`316s → 188.07s`). |
| **`vllm-torchtpu 0.34.0`** *(pins `torch-tpu==0.2.0` / `libtpu==0.0.50`)* | • **`Qwen3-0.6B` (`v6e-1`, `c=32`)**: **2.02× (+102.3%)** output throughput (`2,146 → 4,341 tok/s`); P99 TTFT **-94.9% ~ -96.7%**.<br>• **`Gemma 4 31B` (`v6e-4`, `fp8` KV, `c=64`)**: **+49.7%** throughput (`1,055 → 1,579 tok/s`, **-33.2%** cost/1M tok); `c=1` P99 TTFT **-90.4%**.<br>• **`Qwen3.8-27B` (`v6e-4`, `auto` KV, `c=32/64`)**: **+25.1% / +10.7%** (`2,035 tok/s` at `c=64`); `c=1` P99 TTFT **-93.5%**. |
| **Bootstrap & Race Fixes** | • `bootstrap/setup.sh`: added `--index-strategy unsafe-best-match` (fixes PyTorch CPU index `requests==2.28.1` shadowing) and raised minimum to `vllm-torchtpu>=0.34`.<br>• `bin/tpu-race`: fixed Bash array index iteration across submission & abort cleanup loops. |

---

## Three Core Operating Principles

| Principle | How It Works |
|---|---|
| **1. Treat TPUs as ephemeral compute** | Queued requests (`WAITING_FOR_RESOURCES` / `PENDING`) cost $0, but billing starts by the second the moment a TPU turns `ACTIVE` / `RUNNING`. Delete TPUs immediately when a run finishes and verify zero remaining resources with `bin/check-clean`. |
| **2. Keep data in a same-region private GCS bucket** | Store multi-gigabyte model weights, XLA compilation caches, and raw outputs in a private GCS bucket in the same region as your TPUs. Never download large weights to your local machine (keep local disk usage under 10 GB). |
| **3. Enforce agent guardrails in two layers** | Alongside `AGENTS.md` rules and `.agents/skills/` runbooks, `.agents/hooks.json` intercepts billable creation commands (`force_ask`) and blocks dangerous remote kill patterns (`deny`) before execution. |

---

## 5-Minute Quick Start ($0 Pre-Flight Check)

This toolkit works both **standalone in any terminal (`gcloud` + `bin/*`)** and **with Antigravity (`agy`)**. You can complete every chapter and script in the codelab without installing Antigravity.

> **Prerequisites**: Create a GCP project ([official guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects)), link a billing account or credits ([Billing console](https://console.cloud.google.com/billing)), and run `gcloud auth login`. Once authenticated, `bin/init-env` below populates `.env` automatically.

```bash
# 0. Clone the repository
git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu
cd onboarding-with-gcloud-tpu

# 1. Auto-generate local .env from your gcloud config & existing bucket ($0, gitignored)
bin/init-env
# Edit .env only if you want to override defaults (or create manually: cp .env.example .env)

# 2. Run the $0 environment check (a missing bucket warning is expected before Chapter 01)
bin/check-env

# 3. Verify zero active or queued billable resources
#    (On a brand-new project, run after enabling APIs in Chapter 01; CHECK_FAILED is expected beforehand)
bin/check-clean

# 4. (Optional) Launch Antigravity in this directory
agy
```

> **Interactive Browser Reader (Optional)**: Run `python3 -m http.server 8080` from the repository root and open `http://localhost:8080/site/` for a chapter sidebar, progress tracking, EN/KO switcher, and one-click code copy. *(The same `/site/` path works directly on GitHub Pages.)*

If you launched Antigravity, start with a zero-cost inspection prompt like:
> `"Check my .env setup and verify actual per-zone TPU quotas in us-east5. Do not create any billable resources."`

---

## Repository Structure

```text
onboarding-with-gcloud-tpu/
├── AGENTS.md                  # Always-on Antigravity rules (cost gates, 10GB cap, $0 cleanup)
├── assets/banner.jpg          # README header banner
├── .agents/
│   ├── hooks.json             # Lifecycle hooks (SessionStart · PreToolUse · Stop)
│   ├── hooks/                 # Cost-confirmation (force_ask) & hazard-blocking (deny) scripts
│   └── skills/                # 4 on-demand runbooks (onboarding, lifecycle, serving, image gen)
├── .env.example               # Local environment template (used by bin/init-env or manual copy)
├── config/env.sh              # Shared env loader & validator (bash / zsh compatible)
├── bin/                       # CLI tools for provisioning, SSH, model caching, batching & cleanup
├── bootstrap/setup.sh         # TPU VM bootstrapper (TorchTPU, vLLM, Diffusers, JAX)
├── bench/                     # Verified TorchTPU model loading, benchmarking, image & batch scripts
├── codelab/                   # English codelab (Chapters 00–07 + Appendix 08)
│   └── ko/                    # Korean codelab (Chapters 00–07 + Appendix 08)
├── site/                      # Browser-based EN/KO codelab reader
└── runs/                      # Experiment report template & local run logs
```

---

## Command Reference

| Command | Billing | Description |
|---|---|---|
| `bin/init-env` | $0 | Auto-generate `.env` from active `gcloud` account, project, and same-region bucket |
| `bin/check-env` | $0 | Validate `.env`, `gcloud` auth, enabled APIs, bucket settings, and 10 GB local disk cap |
| `bin/check-clean` | $0 | Confirm 0 queued TPU requests, TPU VMs, Flex-start VMs, disks, and reserved IPs across all zones |
| `bin/tpu-status` | $0 | List all queued and active TPU resources |
| `bin/tpu-up <name> [v6e-1] [--spot] [--vllm\|--diffusers]` | **Bills once ACTIVE** | Queue a single-zone TPU, wait until `ACTIVE`, and run bootstrap |
| `bin/tpu-race <prefix> [v6e-1] [--vllm\|--diffusers]` | **Bills once ACTIVE** | Race on-demand + Spot across zones, keep the first `ACTIVE` TPU, and cancel the rest |
| `bin/tpu-ssh <tpu> "<cmd>"` | While TPU is running | Run a command across all TPU VM workers (`--worker=all`) |
| `bin/model-pull <tpu> <hf-model-id>` | While TPU is running | Sync weights from `$BUCKET` if cached, or download on VM from HF and back up to `$BUCKET` |
| `bin/vllm-cache pull\|push <tpu> \| ls` | Bucket storage | Sync vLLM XLA compilation cache with `$BUCKET` (~75% faster cold starts) |
| `bin/tpu-batch <job> <hf-model-id> [v6e-4]` | **Bills once ACTIVE** | Run preemption-resilient batch inference with automatic resume |
| `bin/tpu-down <tpu>` | Stops billing | Sync `~/out` and compile caches to `$BUCKET`, then delete the TPU immediately |
| `bin/results-pull <tpu> <run-name>` | $0 | Pull summaries and previews (≤ 1 MB) from `$BUCKET/results/` into `runs/` |
| `bin/model-gc [--delete <id>...]` | Reduces storage cost | Audit cached model sizes, last-used dates, and monthly storage cost; delete stale models |
| `bin/check-public-ready` | $0 | Scan files for hardcoded project IDs, accounts, or secrets before committing |

Continue to the **[Codelab Table of Contents (codelab/README.md)](codelab/README.md)**.

---

## Verification Baseline & Billing Notice

- **Verification baseline**: Package versions (`torch-tpu==0.3.0`, `libtpu==0.0.54`, `diffusers==0.42.1`, `vllm-torchtpu>=0.34`, `torchax==0.0.13`) and reference hourly rates (`v6e-1` ~$2.7/hr, `v6e-4` ~$10.8/hr) were verified in **`us-east5` as of December 2026**. Actual pricing varies by region, Spot availability, and GCP billing terms—check [Google Cloud TPU Pricing](https://cloud.google.com/tpu/pricing) for current rates.
- **Billing responsibility**: You are solely responsible for creating, maintaining, and deleting all cloud resources (TPUs, Compute Engine VMs, disks, GCS storage, and networking) under your GCP account. Always verify `CLEAN` with `bin/check-clean` when finished.

---

## License

Licensed under the [Apache License 2.0](LICENSE).

</details>

<a name="korean"></a>
<details>
<summary><b>🇰🇷 한국어 (클릭하여 펼치기)</b></summary>

클라우드 인프라가 낯선 PyTorch 개발자와 Google TPU Builder 프로그램 참여자를 위한 통합 온보딩 프로젝트입니다. **과금 사고 없이 AI 코딩 에이전트(Antigravity, `agy`) 또는 터미널(`gcloud`)로 TPU를 할당받고, TorchTPU로 언어·이미지 모델을 로드·서빙·대량 처리한 뒤, 잔여 과금 자원 0건까지 안전하게 정리**할 수 있습니다.

이 저장소는 두 가지를 함께 담고 있습니다:
1. **바로 실행 가능한 Antigravity 제어 환경 & 운영 스크립트** (`AGENTS.md`, `.agents/skills/`, `.agents/hooks.json`, `bin/*`, `bootstrap/*`, `bench/*`)
2. **단계별 실습 코드랩** ([codelab/ko/README.md](codelab/ko/README.md) — `gcloud` 원본 명령 + 저장소 스크립트 + Antigravity 요청 예시 3단 구성)

---

## v1.1.0 주요 업데이트 (2026-12)

2026년 11월 기준선(`v1.0.0`) 대비 최신 버전을 `v6e-1` · `v6e-4`에서 재검증해 반영했습니다(상세 내역: [CHANGELOG.md](CHANGELOG.md)):

| 레이어 / 항목 | 주요 변경 및 `v1.0.0` 대비 실측 개선 |
|---|---|
| **`torch-tpu 0.3.0`** (`libtpu 0.0.54`, `torch 2.15.0+cpu`) | • **Transformers (`Qwen3-0.6B`, `v6e-1`)**: `strict eager` 안정 속도 **+42.6%** (`1.91초 → 1.34초`); `DEFER_AND_FUSE=1` 1회차 컴파일 **-28.3%** (`17.93초 → 12.86초`), 안정 **+8.2%** (`40.82 tok/s`).<br>• **Diffusers (`Qwen-Image-2.1`, 1024×1536, `v6e-1`)**: 인코딩 **-38.6%** (`11.74초 → 7.21초`); `float32` VAE 첫 장 디코드 **3.34배 단축** (`11.50초 → 3.44초`, 이후 `0.54초/장`); `compile` 안정 `14.67초/장`.<br>• **신규 Diffusers 모델 — `OpenMOSS-Team/MOSS-Image-SFT` (`Apache 2.0`, 1024×1024, `v6e-1`)**: `Qwen3_5Model` 텍스트 인코더 TPU 무수정 동작(`2.09초`); 42블록 `compile` **`14.19초/장` (`254장/h`)**; `fuse` 콜드 컴파일 **-40.5%** (`316초 → 188.07초`). |
| **`vllm-torchtpu 0.34.0`** *(현재 `torch-tpu==0.2.0` / `libtpu==0.0.50` 핀)* | • **`Qwen3-0.6B` (`v6e-1`, `c=32`)**: 출력 처리량 **2.02배 (+102.3%)** (`2,146 → 4,341 tok/s`); P99 TTFT **-94.9% ~ -96.7%**.<br>• **`Gemma 4 31B` (`v6e-4`, `fp8` KV, `c=64`)**: 처리량 **+49.7%** (`1,055 → 1,579 tok/s`, 100만 토큰 원가 **-33.2%**); `c=1` P99 TTFT **-90.4%**.<br>• **`Qwen3.8-27B` (`v6e-4`, `auto` KV, `c=32/64`)**: 처리량 **+25.1% / +10.7%** (`c=64` `2,035 tok/s`); `c=1` P99 TTFT **-93.5%**. |
| **부트스트랩 · 안정성 수정** | • `bootstrap/setup.sh`: PyPI 의존성 가림을 막는 `--index-strategy unsafe-best-match` 추가 및 `vllm-torchtpu>=0.34` 하한 상향.<br>• `bin/tpu-race`: 경쟁 제출 및 중단 정리 구간의 Bash 배열 인덱스 루프 수정. |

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
├── assets/banner.jpg          # README 상단 대표 이미지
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

- **검증 기준**: 이 코드랩의 패키지 버전(`torch-tpu==0.3.0`, `libtpu==0.0.54`, `diffusers==0.42.1`, `vllm-torchtpu>=0.34`, `torchax==0.0.13`)과 시간당 단가(`v6e-1` 약 $2.7/h, `v6e-4` 약 $10.8/h)는 **2026년 12월 `us-east5` 리전** 기준으로 검증되었으며, 실제 청구 단가는 리전·할인(Spot)·GCP 정책에 따라 달라질 수 있습니다. 최신 공식 단가는 [Google Cloud TPU 가격 책정](https://cloud.google.com/tpu/pricing)에서 확인하세요.
- **과금 책임**: 모든 클라우드 자원(TPU, Compute Engine VM, 디스크, GCS 스토리지, 네트워크)의 생성·유지·삭제와 그에 따른 요금 책임은 사용자 계정에 귀속됩니다. 작업 종료 후 반드시 `bin/check-clean`으로 잔여 자원이 `CLEAN`인지 확인하세요.

---

## 라이선스

이 프로젝트는 [Apache License 2.0](LICENSE)으로 배포됩니다.

</details>
