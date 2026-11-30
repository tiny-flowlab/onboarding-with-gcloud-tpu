# TorchTPU Hands-On Codelab with Antigravity and gcloud CLI

<!-- viewer:hide:start -->

**Language / 언어:** [English](#english) · [한국어](#korean) — click a language bar below to expand or collapse it. / 아래 언어 막대를 눌러 펼치거나 접을 수 있습니다.

<a name="english"></a>
<details open>
<summary><b>🇺🇸 English</b></summary>

<!-- viewer:hide:end -->

A practical onboarding codelab for **PyTorch / local GPU (CUDA) developers** who are new to Google Cloud and Cloud TPUs. **Work alongside an AI coding agent (Antigravity) to provision TPUs with zero billing surprises; load, accelerate, serve, and batch-process language and image models on TorchTPU; and tear down all resources cleanly to 0 billable resources.**

---

## Moving from Local CUDA to Cloud TPU

If you are used to running models on an NVIDIA GPU (`cuda`) in your workstation or lab server, your PyTorch model code stays nearly identical on Cloud TPU—only **where the hardware runs and how storage is persisted** change.

| Area | Local GPU (CUDA) | Cloud TPU (`onboarding-with-gcloud-tpu`) |
|---|---|---|
| **Compute device** | Dedicated GPU in your machine (`device="cuda"`) | Ephemeral remote TPU VM (`device="tpu"`) |
| **Billing model** | Owned hardware (electricity only) | Billed by the second while `ACTIVE` → **delete immediately when done** |
| **Model storage** | Local SSD / `~/.cache/huggingface` | **Same-region private GCS bucket** (weights & caches persist after TPU deletion) |
| **Core stack** | PyTorch, Transformers, Diffusers, vLLM | TorchTPU + the same Transformers / Diffusers / vLLM-TorchTPU APIs |

### 30-Second TPU Cheat Sheet (for CUDA Developers)

| Term | What It Means |
|---|---|
| **`v6e-1` / `v6e-4`** | 1 `v6e` chip (**32 GB HBM**, ~$2.7/hr on-demand) / 4 chips (**128 GB HBM**, ~$10.8/hr on-demand) |
| **HBM (High Bandwidth Memory)** | TPU's equivalent of GPU **VRAM** (models exceeding 32 GB require staged loading on `v6e-1` or `TP=4` on `v6e-4`) |
| **XLA compilation** | Static-graph compiler for TPU. The first run (or a new tensor shape) incurs compile time; subsequent runs run much faster |
| **`Spot` (preemptible)** | Deeply discounted capacity that GCP can reclaim with short notice when demand spikes |
| **`TP=4` (Tensor Parallelism)** | Splits large models (e.g., 27B–31B) across 4 TPU chips for combined HBM and parallel inference |

---

## Prerequisites

Prepare the following on your local machine before Chapter 00 (Chapters 00 and 01 verify everything at $0):

1. **Clone the repository and choose your track**
   - Clone and enter the project directory:
     ```bash
     git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu && cd onboarding-with-gcloud-tpu
     ```
   - **Terminal-only track**: Complete 100% of the codelab using raw `gcloud` commands and `bin/*` scripts—Antigravity (`agy`) is optional (check Section 0-0, then jump to Chapter 01).
   - **Antigravity track**: Launch `agy` in this directory to activate `AGENTS.md` rules, on-demand skills, and billing safety hooks automatically.
2. **Google Cloud (GCP) project & billing**
   - Create a GCP project ([official guide](https://cloud.google.com/resource-manager/docs/creating-managing-projects)) and link a billing account or TPU Builder credits ([Billing console](https://console.cloud.google.com/billing)).
3. **`gcloud CLI` (Google Cloud SDK) installed & authenticated**
   - Every provisioning, SSH, bucket, and cleanup step runs through `gcloud`.
   - Verify install: `gcloud --version` (or `~/.local/google-cloud-sdk/bin/gcloud`)
   - Authenticate: `gcloud auth login`
4. **Local baseline tools**
   - Linux / WSL2 / macOS shell (`bash` or `zsh`), `git`, `python3`, `curl`
   - Optional $0 CPU smoke tests (`--tiny --device cpu` in Chapters 03–04) require `torch` and `transformers` via `uv` (or `python3 -m venv` + `pip`).
5. **Hugging Face account/token (optional)**
   - The default models in this codelab (`Qwen3-0.6B`, `Qwen-Image-2.1`, `gemma-4-31B-it`) are public (`gated=false`) and need no token. Set `HF_TOKEN` only when using gated models.

> **Interactive Browser Reader (Optional)**: Run `python3 -m http.server 8080` from the repository root and open `http://localhost:8080/site/` for a sidebar, progress tracker, EN/KO switcher, and copy buttons.

---

## How Each Chapter Is Structured

Chapters 00–07 present **three perspectives side by side**:
1. **Raw Commands (`gcloud` / Console)**: See the exact underlying APIs and flags.
2. **Repository Scripts (`bin/*`, `bench/*`)**: Run hardened one-liners that prevent common mistakes.
3. **Antigravity Control (Prompts · Skills · Hooks)**: Learn how to delegate tasks to the agent safely under `AGENTS.md`, `.agents/skills/`, and `.agents/hooks.json`.

---

## Three Data & Billing Rules to Remember

- **Rule 1 (Ephemeral compute)**: Queued TPUs (`WAITING_FOR_RESOURCES` / `PENDING`) cost **$0**, but billing starts by the second once `ACTIVE` / `RUNNING`. Delete TPUs as soon as your job finishes.
- **Rule 2 (Same-region bucket persistence)**: Store multi-gigabyte weights, XLA caches, and raw logs in a private GCS bucket in the **same region** as your TPU ($0 intra-region transfer, ~$0.02/GB-month). Keep local disk usage under 10 GB.
- **Rule 3 ($0 validation first)**: Finish quota lookups, model size/license checks, and CPU `--tiny` smoke tests before provisioning any TPU.

---

## Table of Contents & Estimated Cost

| Chapter | Topic | Est. Time | Est. GCP Cost |
|---|---|---|---|
| [00. Pre-Flight Setup & Antigravity Guardrails](00-antigravity-control.md) | Inspect GCP/`gcloud`/local tools, `AGENTS.md` rules, `.agents/skills/` runbooks, `.agents/hooks.json` gates, `/plan` workflow | 10 min | **$0** |
| [01. Environment Check, Quotas & Private Bucket](01-env-and-bucket.md) | Auto-generate `.env` (`bin/init-env`), discover existing `gcloud`, avoid regional quota illusions (`view=FULL`), create same-region bucket | 10 min | **$0** (empty bucket) |
| [02. Provisioning TPUs (Queue · Flex-start · Race)](02-tpu-allocation.md) | Cloud TPU queued resources vs. GCE Flex-start, racing zones & Spot with `bin/tpu-race`, synchronous cleanup of losers | 10 min (excl. wait) | Bills once `ACTIVE` (`v6e-1` ~$2.7/hr) |
| [03. First Transformers Load on TorchTPU](03-torchtpu-transformers.md) | `bootstrap/setup.sh`, `device="tpu"` & `device_map="tpu"`, `Qwen/Qwen3-0.6B` cold compile vs. steady-state latency | 15 min | `v6e-1` **~$0.5–$0.7** |
| [04. Diffusers Image Generation & 2× Speedup](04-torchtpu-diffusers.md) | Staged loading `Qwen/Qwen-Image-2.1` (33 GB on 32 GB HBM), `eager` vs. `DEFER_AND_FUSE` vs. `torch.compile`, JAX comparison | 25–35 min | `v6e-1` **~$1.2–$1.8** |
| [05. vLLM-TorchTPU Serving & Compile Caching](05-vllm-torchtpu-serving.md) | `v6e-4` `TP=4` serving, architecture-dependent FP8 KV gains, 99% KV pinning + GCS cache cutting cold-start time by ~75% | 30–45 min | `v6e-4` **~$5–$8** (Spot discounts) |
| [06. Spot Batch Inference & TPU Economics](06-spot-batch-and-economics.md) | Preemption-resilient `bin/tpu-batch`, immediate cache push, real-world cost math for 10k+ docs & 100 images | Workload-dependent | Deep Spot savings |
| [07. Safe Teardown & Zero-Billing Verification](07-cleanup-and-zero-billing.md) | `bin/tpu-down`, five-point resource audit (`bin/check-clean`), `bin/model-gc`, logging experiments in `runs/` | 5 min | **Back to $0** |
| [Appendix. Kaggle TPU & Troubleshooting](08-alternative-runtimes-and-troubleshooting.md) | Running `v5litepod-8` via Kaggle CLI, fixes for `stockout`, disk exhaustion, hook schemas & missing packages | 10 min | **$0** |

> Tip: You can complete Chapters 00–01 and the `--tiny --device cpu` smoke tests in Chapters 03–04 entirely on your local machine for **$0**.

<!-- viewer:hide:start -->

</details>

<a name="korean"></a>
<details>
<summary><b>🇰🇷 한국어 (클릭하여 펼치기)</b></summary>

클라우드 인프라와 GCP, TPU가 처음인 **로컬 GPU(CUDA) / PyTorch 개발자**를 위한 실전 온보딩 코드랩입니다. **과금 사고 없이 에이전트(Antigravity)와 함께 TPU를 할당받고, TorchTPU로 언어·이미지 모델을 로드·고속화·서빙·대량 처리한 뒤, 잔여 과금 자원 0건까지 안전하게 정리**하는 전 과정을 안내합니다.

---

## 이 코드랩이 다루는 환경 전환 (로컬 CUDA → Cloud TPU)

기존에 내 PC나 사내 서버의 NVIDIA GPU(`cuda`)로 모델을 돌려보셨다면, Cloud TPU는 **하드웨어 소유 방식과 저장소 구조**만 다르게 이해하면 PyTorch 코드 흐름은 거의 같습니다.

| 구분 | 로컬 GPU (CUDA) 경험 | Cloud TPU (`onboarding-with-gcloud-tpu`) 방식 |
|---|---|---|
| **연산 장치** | 내 PC/서버에 꽂힌 GPU (`device="cuda"`) | 필요할 때만 잠시 빌려 쓰는 원격 TPU VM (`device="tpu"`) |
| **비용 구조** | 이미 산 하드웨어 (전기세만 부담) | 켜져 있는 동안(`ACTIVE`) 초 단위 과금 → **쓰고 나면 즉시 삭제 필수** |
| **모델 저장 위치** | 로컬 SSD / `~/.cache/huggingface` | TPU와 **같은 리전의 비공개 GCS 버킷** (TPU 삭제 후에도 모델·캐시 보존) |
| **주요 프레임워크** | PyTorch, Transformers, Diffusers, vLLM | TorchTPU + 동일한 Transformers / Diffusers / vLLM-TorchTPU |

### 30초 TPU 스펙·용어 치트시트 (CUDA 개발자용)

| 용어 | 한 줄 설명 |
|---|---|
| **`v6e-1` / `v6e-4`** | `v6e` 세대 Cloud TPU 1칩(**32GB HBM**, 일반 약 **$2.7/h**) / 4칩(**128GB HBM**, 일반 약 **$10.8/h**) |
| **HBM (High Bandwidth Memory)** | GPU의 **VRAM**에 해당하는 TPU 고속 메모리 (`32GB` 단일 칩 초과 모델은 단계별 로드나 4칩 분산 필요) |
| **XLA 컴파일** | TPU용 정적 그래프 컴파일러. 첫 실행(또는 텐서 크기 변경) 시 컴파일이 걸리지만 이후 연산이 매우 빠름 |
| **`Spot` (선점형)** | 일반(On-demand)보다 저렴하지만 클라우드 여유 회수 시 예고 없이 종료될 수 있는 할인 인스턴스 |
| **`TP=4` (Tensor Parallelism)** | 큰 모델(예: 27B~31B)을 4개 TPU 칩에 나누어 동시에 추론하는 병렬화 설정 |

---

## 시작 전 필수 준비물 (Prerequisites)

코드랩 `00`장을 시작하기 전에 로컬 PC에 아래 항목을 준비해 두세요. (`00`·`01`장에서 실제 연결 여부를 비용 $0으로 함께 확인합니다.)

1. **저장소 복제 및 실행 방식 선택**
   - 먼저 이 저장소를 로컬로 받아 작업 폴더로 이동합니다:
     ```bash
     git clone https://github.com/tiny-flowlab/onboarding-with-gcloud-tpu.git onboarding-with-gcloud-tpu && cd onboarding-with-gcloud-tpu
     ```
   - **터미널 단독 트랙**: Antigravity(`agy`) 없이도 모든 장의 `gcloud` 원본 명령과 `bin/*` 스크립트만으로 100% 완주할 수 있습니다(`0-0` 절만 확인한 뒤 `01`장으로 바로 이동하세요).
   - **Antigravity 병행 트랙**: 이 폴더에서 `agy`를 실행하면 `AGENTS.md` 규칙·스킬·과금 안전 훅이 자동으로 활성화됩니다.
2. **Google Cloud(GCP) 계정 · 프로젝트 · 결제(크레딧) 연결**
   - GCP 프로젝트 1개와 결제 계정(또는 TPU Builder 크레딧)이 연결되어 있어야 합니다. *(프로젝트 생성 및 결제 연결이 처음이라면 GCP 콘솔에서 프로젝트를 만든 뒤 `결제` 메뉴에서 크레딧/결제 계정을 연결해 두세요.)*
3. **`gcloud CLI` (Google Cloud SDK) 설치 및 로그인**
   - 이 코드랩의 모든 TPU 생성·SSH 접속·버킷 관리·자원 정리는 `gcloud` 명령을 통해 동작합니다.
   - 설치 확인: `gcloud --version` (또는 `~/.local/google-cloud-sdk/bin/gcloud`)
   - 로그인 확인: `gcloud auth login`
4. **로컬 기본 개발 도구**
   - Linux / WSL2 / macOS 셸(`bash` 또는 `zsh`), `git`, `python3`, `curl`
   - 로컬에서 비용 $0 CPU 스모크 테스트(`--tiny --device cpu`, 선택)까지 돌려보려면 `uv`(또는 `python3 -m venv` + `pip`)로 `torch`·`transformers`를 설치합니다(03장 안내 참고).
5. **Hugging Face 계정/토큰 (선택)**
   - 이 코드랩의 기본 실습 모델(`Qwen3-0.6B`, `Qwen-Image-2.1`, `gemma-4-31B-it`)은 모두 공개 모델(`gated=false`)이라 토큰 없이 바로 받을 수 있습니다. 추후 승인형(`gated`) 모델을 쓸 때만 `HF_TOKEN`이 필요합니다.

> **로컬 브라우저로 코드랩 읽기 (선택)**: 저장소 루트에서 `python3 -m http.server 8080`을 실행하고 브라우저에서 `http://localhost:8080/site/`를 열면 목차·진행률·복사 버튼이 포함된 화면으로 편하게 볼 수 있습니다.

---

## 각 장의 3단 구성 방식

모든 장(00~07장 본문)은 다음 **세 가지 관점을 나란히** 보여 줍니다:
1. **원본 명령 (`gcloud` / 콘솔)**: 내부에서 실제로 어떤 API와 옵션이 실행되는지 이해합니다.
2. **저장소 스크립트 (`bin/*`, `bench/*`)**: 반복 실수를 막도록 검증된 한 줄 스크립트로 실행합니다.
3. **Antigravity 제어법 (프롬프트 · 스킬 · 훅)**: 에이전트에게 어떻게 일을 맡기고, 어떤 안전장치(`AGENTS.md`, `.agents/skills/`, `.agents/hooks.json`)가 비용과 실수를 통제하는지 확인합니다.

---

## 시작 전 기억할 데이터·비용 3원칙

- **원칙 1 (일회용 연산기)**: TPU는 대기열(`WAITING_FOR_RESOURCES` / `PENDING`)에 있는 동안은 **$0**이지만, 켜지는 순간(`ACTIVE` / `RUNNING`)부터 초 단위로 과금됩니다. 작업이 끝나면 즉시 삭제합니다.
- **원칙 2 (동일 리전 버킷 영구 보관)**: 수십 GB 모델 가중치, 컴파일 캐시, 원본 결과는 TPU와 **같은 리전**의 비공개 GCS 버킷에 두고 TPU VM이 직접 주고받습니다(리전 내 전송 $0, 보관료 월 약 $0.02/GB). 로컬 PC 디스크는 10GB 이하로 유지합니다.
- **원칙 3 (켜기 전 $0 검증 우선)**: 쿼터 조회, 모델 크기·라이선스 확인, 로컬 CPU `--tiny` 스모크 테스트는 모두 TPU를 켜기 전에 끝내 유휴 과금을 없앱니다.

---

## 코드랩 전체 목차 및 예상 비용

| 장 | 주제 | 예상 소요 | 예상 GCP 비용 |
|---|---|---|---|
| [00. 출발선 점검과 Antigravity 안전 제어](ko/00-antigravity-control.md) | GCP·`gcloud CLI`·로컬 도구 점검, `AGENTS.md` 규칙, `.agents/skills/` 런북, `.agents/hooks.json` 가드레일, `/plan` 조작법 | 10분 | **$0** |
| [01. 환경 점검·쿼터·비공개 버킷 준비](ko/01-env-and-bucket.md) | `.env` 자동 생성(`bin/init-env`), 기존 `gcloud` 탐색, zone별 실제 쿼터(`view=FULL`) 착시 피하기, 동일 리전 버킷 생성 | 10분 | **$0** (빈 버킷) |
| [02. TPU 할당받기 (대기열 · Flex-start · 동시 요청)](ko/02-tpu-allocation.md) | Cloud TPU 대기열 vs GCE Flex-start 비교, `bin/tpu-race` 다중 존 선착순 확보 및 승자 외 동기 삭제 | 대기 제외 10분 | 켜진 뒤 과금 (`v6e-1` 일반 ≈ $2.7/h) |
| [03. TorchTPU로 Transformers 모델 첫 로드](ko/03-torchtpu-transformers.md) | `bootstrap/setup.sh`, `device="tpu"` & `device_map="tpu"`, `Qwen/Qwen3-0.6B` 첫 생성과 컴파일 시간 확인 | 15분 | `v6e-1` 약 **$0.5~$0.7** |
| [04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속](ko/04-torchtpu-diffusers.md) | `Qwen/Qwen-Image-2.1` 단계별 로드(32GB 한계 극복), `eager` vs `DEFER_AND_FUSE` vs `torch.compile`, JAX 경로 비교 | 25~35분 | `v6e-1` 약 **$1.2~$1.8** |
| [05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시](ko/05-vllm-torchtpu-serving.md) | `v6e-4` TP=4 서빙, 아키텍처별 FP8 KV 효과, KV 메모리 99% 고정 + 버킷 캐시로 기동 시간 75% 단축 | 30~45분 | `v6e-4` 약 **$5~$8** (Spot 할인 가능) |
| [06. Spot 대량 처리와 TPU 경제성](ko/06-spot-batch-and-economics.md) | 회수되어도 남은 건만 이어가는 `bin/tpu-batch`, 캐시 즉시 백업, 1만 건·100장 실전 원가 계산 | 작업량 비례 | Spot 활용 시 대폭 절감 |
| [07. 안전 종료와 과금 자원 0건 검증](ko/07-cleanup-and-zero-billing.md) | `bin/tpu-down`, 놓치기 쉬운 고아 자원 통합 점검(`bin/check-clean`), `bin/model-gc`, `runs/` 기록법 | 5분 | **과금 $0 복귀** |
| [부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅](ko/08-alternative-runtimes-and-troubleshooting.md) | Kaggle CLI `v5litepod-8` 배치 실행, 실전 장애(`stockout`·훅 스키마·패키지 누락) 해결 사례 | 10분 | **$0** |

> 팁: 00장과 01장, 그리고 03·04장의 `--tiny --device cpu` 스모크 테스트까지는 **클라우드 비용 0원**으로 로컬에서 먼저 전부 실습해 볼 수 있습니다.

</details>

<!-- viewer:hide:end -->
