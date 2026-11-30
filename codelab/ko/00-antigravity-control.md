# 00. 출발선 점검과 Antigravity 안전 제어

> **언어:** [English](../00-antigravity-control.md) | 한국어

로컬 GPU(CUDA) 환경에서는 코드가 무한 루프에 빠져도 내 PC 전기세 정도만 들지만, 클라우드 TPU는 **원격 서버를 초 단위로 빌려 쓰는 구조**이기 때문에 실수 한 번이 그대로 요금으로 이어집니다.

이 장에서는 두 가지를 먼저 잡습니다:
1. **초보자 출발선 ($0)**: 내 PC에 `gcloud CLI`, GCP 프로젝트, 결제 연결이 제대로 준비되어 있는지 먼저 확인합니다.
2. **에이전트 3단 가드레일**: AI 에이전트(Antigravity)에게 TPU 작업을 맡겨도 과금 사고가 나지 않도록 막아 주는 규칙·스킬·훅 구조를 이해합니다.

---

## 0-0. 시작 전 준비물 확인 (GCP · `gcloud CLI` · 로컬 도구)

코드랩을 본격적으로 따라 하기 전에, 먼저 터미널에서 내 PC가 GCP와 통신할 수 있는 상태인지 확인합니다(비용 $0).

```bash
# 1) 이미 설치된 gcloud 경로 먼저 확인 (중복 설치 방지)
command -v gcloud || ls ~/.local/google-cloud-sdk/bin/gcloud ~/google-cloud-sdk/bin/gcloud 2>/dev/null

# 2) 버전 및 로그인된 구글 계정 확인
gcloud --version
gcloud auth list

# 3) 내가 접근 가능한 GCP 프로젝트 ID 확인
gcloud projects list
```

- **`gcloud`가 아예 없다면**: [Google Cloud CLI 공식 설치 가이드](https://cloud.google.com/sdk/docs/install)를 따라 OS에 맞게 설치한 뒤 `gcloud auth login`으로 로그인합니다.
- **프로젝트가 비어 있거나 결제가 안 붙어 있다면**: 웹 콘솔에서 [Google Cloud 프로젝트 생성 공식 가이드](https://cloud.google.com/resource-manager/docs/creating-managing-projects)를 따라 프로젝트를 1개 만들고, [Google Cloud 결제 콘솔](https://console.cloud.google.com/billing)에서 크레딧 또는 결제 계정을 연결해 두면 됩니다. 여기까지만 웹에서 끝내고 `gcloud auth login`을 해 두면 다음 장의 `bin/init-env`가 `.env`를 자동으로 채워 줍니다. *(같은 프로젝트 안에 만든 GCS 버킷은 TPU VM의 기본 서비스 계정이 `--scopes=cloud-platform`으로 바로 접근할 수 있습니다.)*
- **로컬 기본 도구 확인**: `git --version`, `python3 --version`, `curl --version`이 모두 동작하고, 이 저장소를 `git clone`해 `onboarding-with-gcloud-tpu` 폴더 안에 들어와 있으면 준비 완료입니다.

> **Antigravity(`agy`) 없이 터미널로만 진행하시나요?**
> 아래 0-1 ~ 0-5절은 Antigravity 에이전트용 안전장치를 설명합니다. 터미널에서 `gcloud`와 `bin/*` 스크립트만 직접 실행할 계획이라면 0-0절을 확인한 뒤 바로 **[01. 환경 점검·쿼터·비공개 버킷 준비 →](01-env-and-bucket.md)** 로 넘어가셔도 됩니다.

---

## 0-1. 왜 TPU 작업에 안전장치가 필요한가?

실제 초기 실험에서는 로컬 GPU 습관대로 클라우드 TPU를 다루다가 다음과 같은 사고가 발생했습니다:

- **유휴 대기 과금**: 모델 다운로드가 끝났는지 확인하려고 걸어 둔 `pgrep -f` 대기 루프가 자기 자신의 명령줄과 일치해 끝나지 않고, 시간당 $10가 넘는 `v6e-4`가 10분 동안 놀고 있었습니다.
- **자기 셸 종료 사고**: 원격 SSH 한 줄에 `pkill -f bench.sh && bash bench.sh`를 함께 보냈다가 실행 중이던 SSH 셸 자체가 죽고 `gcloud`가 명령을 자동 재시도했습니다.
- **쿼터 착시와 중복 설치**: `PATH`에 없다고 이미 깔린 `gcloud`를 또 설치하거나, 리전 기본 쿼터(512코어)만 보고 실제 zone 한도가 `0`인 기종을 요청해 시간을 허비했습니다.

`onboarding-with-gcloud-tpu`는 이 문제들을 사람의 주의력이 아니라 **Antigravity의 3단 커스터마이징 체계**로 방어하도록 구성되어 있습니다.

---

## 0-2. `onboarding-with-gcloud-tpu`에 탑재된 3단 제어 구조

Antigravity는 프로젝트 루트의 `AGENTS.md`와 `.agents/` 디렉터리를 자동으로 인식합니다(별도 플러그인 설치 불필요).

| 계층 | 위치 | 작동 시점 | 역할 |
|---|---|---|---|
| **1. 상시 규칙 (Rules)** | [`AGENTS.md`](../../AGENTS.md) | 모든 대화 턴에 상시 주입 | 한국어 응답, 비용 사전 산출·객관식 승인, 로컬 10GB 상한, 종료 시 0원 확인 등 절대 원칙 강제 |
| **2. 온디맨드 스킬 (Skills)** | [`.agents/skills/*/SKILL.md`](../../.agents/skills/) | 평소에는 이름·설명만 보이다가 관련 작업 시에만 본문 로드 | 컨텍스트 낭비 없이 온보딩·할당·vLLM 캐시·Diffusers 가속의 세부 절차서(런북) 제공 |
| **3. 수명주기 훅 (Hooks)** | [`.agents/hooks.json`](../../.agents/hooks.json) | 세션 시작 / 명령 실행 직전 / 턴 종료 시 셸 스크립트 실행 | 모델의 판단과 무관하게 과금 명령은 **강제 승인(`force_ask`)**, 위험 패턴은 **즉시 차단(`deny`)** |

---

## 0-3. 4종 내장 스킬 둘러보기

에이전트에게 자연어로 목표만 말하면, 요청 내용에 맞는 스킬을 스스로 골라 `SKILL.md`를 읽고 검증된 순서대로 움직입니다.

1. **`tpu-onboard-check`**: 과금 $0 상태에서 `.env`, 기존 `gcloud`, zone별 실제 쿼터, 비공개 버킷 설정을 진단합니다.
2. **`tpu-lifecycle`**: 비용 추산·객관식 승인 → `tpu-race` / Flex-start 할당 → 승자 외 동기 삭제 확인 → `model-pull` → `tpu-down` → `check-clean` 0건 검증까지 책임집니다.
3. **`torchtpu-serving-bench`**: Transformers 직접 로드, `vllm-torchtpu` TP=4 서빙, KV 메모리 99% 고정 컴파일 캐시 재사용, Spot 대량 배치(`tpu-batch`)를 수행합니다.
4. **`torchtpu-image-gen`**: Diffusers 이미지 모델(`Qwen-Image 2.1` 등)의 단계별 메모리 분할 로드와 `eager` / `DEFER_AND_FUSE` / `torch.compile` 비교·대량 생성을 수행합니다.

---

## 0-4. 하드 가드레일: `hooks.json`이 막아 주는 것들

프롬프트 규칙만으로는 실수를 100% 막을 수 없기 때문에 `.agents/hooks/pre-command-guard.sh`와 `stop-check.sh`가 도구 실행 앞뒤를 지킵니다.

1. **과금 및 영구 삭제 명령 강제 확인 (`"decision": "force_ask"`)**
   - `bin/tpu-up`, `bin/tpu-race`, `bin/tpu-batch`, `gcloud` / `gc` 기반 생성 명령(`compute tpus ... create`, `compute instances create`, `compute disks create`, `storage buckets create`), `bin/model-gc --delete`, `gcloud` / `gc` 기반 영구 삭제(`storage rm -r`, `storage buckets delete`) 실행 시 "항상 허용" 권한이 저장되어 있더라도 무조건 사용자에게 승인을 묻습니다.
2. **위험 명령 및 미설정 실행 즉시 차단 (`"decision": "deny"`)**
   - `pkill -f ... && ...` 같은 자기 종료 유발 복합 명령이나, `.env`를 아직 채우지 않은 상태에서의 TPU/버킷 생성 시도를 실행 전에 차단하고 올바른 방법을 알려 줍니다.
3. **턴 종료 전 잔여 과금 자원 리마인더 (`Stop` 훅)**
   - 이번 세션에서 TPU/VM 생성 명령을 실행한 기록(`.agents/.state/tpu_touched`)이 있는데 아직 `bin/check-clean` 확인을 하지 않고 대화를 끝내려 하면, 에이전트에게 남은 과금 자원 점검을 1회 자동으로 환기합니다.
   - *(참고)* Antigravity의 `Stop` 훅은 `{"hooks": [...]}` 래퍼 없이 **평면 배열(`[{"type": "command", ...}]`)** 로 작성해야 정상 파싱됩니다.
4. **TPU 대기 최대 1시간(60분) 상한 (`AGENTS.md`, `tpu-up`, `tpu-race`)**
   - `WAITING_FOR_RESOURCES` / `PENDING` 대기는 최대 60분을 상한으로 두며, 60분 초과 시 즉시 대기 요청을 취소·삭제하고 `bin/check-clean`으로 0원 정리합니다.

로컬에서 이 훅이 잘 동작하는지 비용 $0으로 직접 시험해 볼 수 있습니다:

```bash
# 1) 과금 명령 테스트: .env 설정 전에는 "deny", .env 설정 후에는 "force_ask" 반환 확인
echo '{"toolCall":{"name":"run_command","args":{"CommandLine":"bin/tpu-up demo v6e-1"}},"hookEventName":"PreToolUse"}' \
  | (cd .agents && ./hooks/pre-command-guard.sh)

# 2) 위험한 pkill 복합 명령을 넣었을 때 항상 "deny"가 반환되는지 확인
echo '{"toolCall":{"name":"run_command","args":{"CommandLine":"pkill -f test.sh && bash test.sh"}},"hookEventName":"PreToolUse"}' \
  | (cd .agents && ./hooks/pre-command-guard.sh)

# 3) (.env 설정 후 테스트했다면) 테스트용으로 기록된 임시 마커 정리
rm -f .agents/.state/tpu_touched
```

---

## 0-5. Antigravity 실전 조작 팁 (슬래시 커맨드 & 비동기 제어)

이 폴더에서 `agy`(Antigravity CLI) 또는 Antigravity IDE를 열고 작업할 때 알아 두면 좋은 제어 방식입니다.

- **`/plan` 먼저 쓰기**: 새 모델이나 대량 배치를 돌리기 전에 `/plan`으로 시작하면, 에이전트가 아무 자원도 만들지 않고 모델 크기·지원 여부·예상 비용을 조사해 계획서 아티팩트부터 제출합니다.
- **객관식 질문에 답하기**: 에이전트는 기종(`v6e-1` vs `v6e-4`)이나 요청 방식(일반+Spot 동시 vs Spot 전용)을 결정할 때 각 선택지의 예상 금액을 붙여 객관식으로 묻습니다.
- **긴 작업은 백그라운드 태스크 + `/goal` 활용**: TPU 대기열 확보(`tpu-race`)나 수만 건 배치(`tpu-batch`)처럼 수십 분 걸리는 작업은 Antigravity가 백그라운드 태스크로 띄우고 완료 알림을 받아 이어갑니다. 끝까지 완주해야 하는 장시간 배치에는 `/goal` 커맨드를 함께 쓰면 중간에 멈추지 않고 정리 확인까지 마무리합니다.
- **대화가 길어지면 `/compact`**: 여러 번의 벤치마크 로그로 컨텍스트가 길어졌을 때 `/compact`로 핵심 맥락만 압축해 다음 실험을 쾌적하게 이어갈 수 있습니다.

> **Antigravity에게 첫 요청 보내기**:
> `"이 저장소에 설정된 규칙·스킬·훅이 잘 준비되어 있는지 확인해 주고, 비용 0원 범위에서 다음 단계로 뭘 하면 될지 안내해 줘."`

다음 장에서는 `.env`를 채우고 내 GCP 프로젝트의 실제 TPU 쿼터와 비공개 버킷을 준비합니다:

← [목차 (codelab/README.md)](README.md) | **[다음: 01. 환경 점검·쿼터·비공개 버킷 준비 →](01-env-and-bucket.md)**
