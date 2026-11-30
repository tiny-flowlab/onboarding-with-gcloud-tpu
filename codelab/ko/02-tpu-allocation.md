# 02. TPU 할당받기 (대기열 · Flex-start · 동시 요청)

> **언어:** [English](../02-tpu-allocation.md) | 한국어

TPU는 일반 소형 VM처럼 "만들기"를 누른다고 즉시 켜지지 않는 날이 많습니다. 데이터센터에 빈자리(capacity)가 날 때까지 줄을 서야 하며, 실전 기록에서도 같은 `v6e`가 3분 만에 켜진 날도 있고 3~6시간이 걸린 날도 있었습니다.

이 장에서는 줄을 서는 **두 가지 독립된 경로**와, 여러 zone·과금 모델을 동시에 요청해 **가장 먼저 켜진 1대만 남기는 방법**을 다룹니다.

> **비용 원칙**: 줄을 서 있는 동안(`WAITING_FOR_RESOURCES` / `PENDING`)은 **$0**입니다. 자리가 배정되어 `ACTIVE` / `RUNNING`이 되는 순간부터 과금되며, 다 쓰면 반드시 삭제해야 멈춥니다.

---

## 2-1. 두 가지 할당 경로 한눈에 비교하기

두 경로는 사용하는 쿼터 풀도, 배정 시스템도 다릅니다. 그래서 한쪽이 막혀 있어도 다른 쪽에서 먼저 자리가 날 수 있습니다.

| 항목 | 경로 A. Cloud TPU 대기열 (Queued Resources) | 경로 B. Compute Engine Flex-start |
|---|---|---|
| 콘솔 메뉴 | Compute Engine → TPU → 대기열에 추가된 리소스 | Compute Engine → VM 인스턴스 → 인스턴스 만들기 → TPUs 탭 |
| `gcloud` 명령 | `gcloud compute tpus queued-resources create` | `gcloud compute instances create --provisioning-model=FLEX_START` |
| 1칩 / 4칩 이름 예 | `v6e-1` / `v6e-4` | `ct6e-standard-1t` / `ct6e-standard-4t` |
| 적용 쿼터 | Cloud TPU API 쿼터 | Compute Engine API(선점형) 쿼터 |
| 과금 모델 | 일반(On-demand, 칩당 약 $2.7/h) 또는 **Spot**(저렴하나 여유 회수 시 예고 없이 종료) | Flex-start 할인 요금 |
| 최대 대기 시간 | `--valid-until-duration` (기본 `60m`, `WAIT_TIMEOUT_MIN`) | `--request-valid-for-duration` (**90초 ~ 최대 2시간**) |
| 켜진 뒤 자동 종료 | 직접 삭제할 때까지 계속 과금 | `--max-run-duration`(최대 7일) 도달 시 **자동 삭제(비용 상한선)** |
| 대기 → 과금 상태 | `WAITING_FOR_RESOURCES` → `ACTIVE` | `PENDING` → `RUNNING` |
| SSH 접속 명령 | `gcloud compute tpus tpu-vm ssh` | `gcloud compute ssh` |

---

## 2-2. 경로 A — Cloud TPU 대기열 요청하기

`onboarding-with-gcloud-tpu`의 모든 자동화 스크립트(`bin/tpu-*`)가 기본으로 사용하는 표준 경로입니다.

### ① `gcloud` 원본 명령

```bash
source config/env.sh
RUNTIME=$(runtime_for v6e-1)   # v2-alpha-tpuv6e

# 대기열에 등록 (60분 안에 자리가 안 나면 자동 만료, Spot을 원하면 --spot 추가)
gc compute tpus queued-resources create my-tpu \
  --node-id=my-tpu --zone="$ZONE" \
  --accelerator-type=v6e-1 --runtime-version="$RUNTIME" \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --valid-until-duration=60m

# 상태 확인: WAITING_FOR_RESOURCES($0) -> PROVISIONING -> ACTIVE(과금 시작)
gc compute tpus queued-resources describe my-tpu --zone="$ZONE" --format='value(state.state)'
```

> **주의**: `--async`를 붙이면 큐 제출 권한 오류로 거절되어도 조용히 사라질 수 있습니다. 처음 쓰는 기종·zone 조합은 `--async` 없이 한 번 넣어 오류 문구를 확인하거나, 요청 직후 `bin/tpu-status`에 실제로 나타났는지 확인하세요.

### ② 저장소 스크립트 (`bin/tpu-up`)

대기열 등록부터 `ACTIVE` 대기, 그리고 켜진 직후 Python·TorchTPU 초기 설치(`bootstrap/setup.sh`)까지 한 번에 수행합니다:

```bash
# 기본 TorchTPU + Transformers 환경 설치까지 자동 수행
bin/tpu-up my-tpu v6e-1

# Spot으로 요청하거나 추가 환경(--vllm / --diffusers)을 함께 설치할 때
bin/tpu-up my-tpu v6e-1 --spot --diffusers
```

---

## 2-3. 경로 B — Compute Engine Flex-start로 요청하기

깜빡 잊고 안 끄는 사고가 걱정될 때 `--max-run-duration=1h`처럼 **강제 자동 삭제 상한**을 걸 수 있어 입문 테스트에 특히 유용합니다.

### ① 콘솔에서 만들기
1. **Compute Engine → VM 인스턴스 → 인스턴스 만들기**로 이동합니다.
2. 이름과 리전·zone(예: `us-east5-a` 또는 `us-east5-b`)을 고릅니다.
3. **머신 구성(Machine configuration)** 에서 **TPUs** 탭을 선택하고 세대 **CT6E**, 머신 타입 `ct6e-standard-1t`(1칩)를 고릅니다.
4. **VM 프로비저닝 모델**을 **Flex-start**로 바꾸고 최대 실행 시간을 짧게(예: 1시간) 지정합니다.
5. **부팅 디스크 이미지**는 `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e` (프로젝트 `ubuntu-os-accelerator-images`)를 선택하고, **크기를 최소 120GB 이상**으로 늘립니다. *(주의: 이 이미지의 기본 부트 디스크 크기는 **10GB**뿐이라 그대로 두면 패키지·모델 설치 중 디스크가 가득 찹니다. 또한 옛 문서의 `ubuntu-accelerator-2204-amd64-with-tpu-v6e` 이름은 현재 존재하지 않습니다.)*
6. **만들기**를 누르면 `PENDING` 상태로 줄을 서고, 배정되면 `RUNNING`으로 바뀝니다.

### ② `gcloud` 원본 명령

```bash
source config/env.sh

gc compute instances create my-flex-tpu \
  --zone="$ZONE" --machine-type=ct6e-standard-1t \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --image-project=ubuntu-os-accelerator-images \
  --boot-disk-size=120GB \
  --provisioning-model=FLEX_START \
  --max-run-duration=1h \
  --request-valid-for-duration=2h \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --scopes=cloud-platform

# 상태 확인 및 사용 후 즉시 삭제(Flex-start VM은 정지·재개 불가, 삭제로만 과금 중단)
gc compute instances list --filter="name=my-flex-tpu"
# 다 썼을 때: gc compute instances delete my-flex-tpu --zone="$ZONE" --quiet
```

- `--request-valid-for-duration`은 최대 `2h`(7,200초)까지만 허용됩니다(`3h`를 주면 API 오류 발생).
- **혼잡 리전 참고**: `us-east5` 등 수요가 높은 리전에서는 Flex-start가 재고 부족(`stockout`)이나 15~20분 이상 `PENDING`으로 멈출 수 있습니다. 15~20분 내 배정되지 않으면 과금 $0 상태에서 취소·삭제하고 아래 `bin/tpu-race`로 전환하는 편이 빠릅니다.
- **자동화 스크립트 호환 안내**: 이어지는 03~06장의 `bin/tpu-setup`, `bin/tpu-ssh`, `bin/model-pull`, `bin/tpu-down`은 **경로 A(Cloud TPU 대기열)** 전용입니다. 코드랩 전 과정을 그대로 따라 하려면 `2-2` 또는 `2-4`를 사용하세요. 만약 Flex-start VM(`my-flex-tpu`) 위에서 직접 환경을 깔아야 한다면 아래 `gcloud compute` 명령으로 `bootstrap/setup.sh`를 전송·실행할 수 있습니다:
  ```bash
  gc compute scp bootstrap/setup.sh my-flex-tpu:~/ --zone="$ZONE"
  gc compute ssh my-flex-tpu --zone="$ZONE" --command="bash ~/setup.sh"
  ```

---

## 2-4. 다중 존 × 일반·Spot 동시 요청으로 대기 시간 줄이기 (`bin/tpu-race`)

하나의 zone에만 줄을 서면 6시간 내내 안 잡히던 날도, `us-east5-a`·`us-east5-b` × 일반·Spot 4건을 동시에 걸어 두면 몇 분 만에 빈 곳에서 먼저 켜지는 경우가 많았습니다.

### ① 저장소 스크립트 (`bin/tpu-race`)

```bash
# RACE_ZONES(기본 a,b) × 일반·Spot 4건 동시 요청 -> 선착순 1대만 남기고 나머지 동기 삭제 -> 초기 설치
bin/tpu-race demo v6e-1
```

로그 마지막에 `WIN=demo-ob ZONE=us-east5-b`와 `exit 0`이 출력됩니다. 이어지는 장에서 명령을 복사할 때 실수하지 않도록 터미널에 승자 이름과 존을 변수로 잡아 두면 편합니다(단일 `bin/tpu-up my-tpu`로 켰다면 `TPU=my-tpu ZONE=$ZONE` 사용):

```bash
export TPU=demo-ob ZONE=us-east5-b
```

> **이중 과금 및 중단 주의**: 자리가 한꺼번에 풀리는 순간 두 대가 몇 초 차이로 함께 프로비저닝될 수 있습니다. `bin/tpu-race`는 승자가 나오는 즉시 나머지를 **동기(`--force --quiet`) 재시도 삭제**하고 마지막에 `bin/tpu-status`를 출력합니다. 또한 대기 중 `Ctrl+C`로 중단하면 제출한 대기 요청을 자동으로 정리하려 시도하지만, 네트워크가 끊겼다면 반드시 `bin/check-clean`으로 잔여 요청이 0건인지 확인하세요. 여러 기종(`v6e-1` + `v6e-4` 등)을 섞어 요청할 때는 저렴한 기종이 30분 이상 안 잡힐 때만 추가하세요.

### ② Antigravity에게 맡기기 (`tpu-lifecycle` 스킬 + `PreToolUse` 과금 훅 작동)

> **Antigravity에게**:
> `"실습용으로 v6e-1 1대를 약 20분 동안 쓰고 싶어. 예상 비용을 먼저 계산해서 요청 방식을 객관식으로 물어봐 주고, 내가 승인하면 가장 빨리 잡히는 방식으로 켜서 초기 설치까지 해 줘. 승자가 정해지면 나머지 요청이 0건인지도 바로 확인해 줘."`

에이전트가 `bin/tpu-race`를 실행하려는 순간 `.agents/hooks.json`의 `PreToolUse` 훅이 작동해 사용자에게 최종 과금 승인 창(`force_ask`)을 한 번 더 띄워 안전하게 보호합니다.

켜진 TPU 위에서 첫 PyTorch 모델을 바로 올려 보겠습니다:

← [이전: 01. 환경 점검·쿼터·비공개 버킷 준비](01-env-and-bucket.md) | [목차](README.md) | **[다음: 03. TorchTPU로 Transformers 모델 첫 로드 →](03-torchtpu-transformers.md)**
