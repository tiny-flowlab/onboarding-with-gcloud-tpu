# 01. 환경 점검·쿼터·비공개 버킷 준비

> **언어:** [English](../01-env-and-bucket.md) | 한국어

TPU를 켜기 전에 로컬 `.env` 설정, `gcloud` 경로·로그인 상태, zone별 진짜 쿼터, 그리고 모델과 결과를 담아 둘 동일 리전 비공개 버킷을 먼저 준비합니다. 이 장의 모든 과정은 **클라우드 과금 $0**(빈 버킷 기준)입니다.

> **사전 조건**: 로컬에 `gcloud CLI`가 설치되어 있고 `gcloud auth login`으로 로그인된 상태여야 합니다. 아직 웹에서 GCP 프로젝트를 만들지 않았다면 [Google Cloud 프로젝트 생성 공식 가이드](https://cloud.google.com/resource-manager/docs/creating-managing-projects)를 따라 프로젝트를 1개 만들고 [결제 콘솔](https://console.cloud.google.com/billing)에서 결제를 연결해 두세요. 프로젝트 생성과 로그인만 되어 있으면 아래 `bin/init-env`가 나머지를 자동으로 잡아 줍니다(`0-0` 절의 `gcloud --version` / `gcloud auth list` / `gcloud projects list`로 확인 가능).

---

## 1-1. 로컬 `.env` 파일 만들기 (자동 생성 후 필요 시 수정)

공개 저장소에 내 프로젝트 ID나 버킷 이름을 실수로 커밋하지 않도록 모든 개인 설정은 `.env` 파일에만 적어 둡니다(`.gitignore`에 의해 Git 추적에서 자동 제외됨).

`gcloud`가 이미 로그인되어 있다면 아래 한 줄로 현재 계정·프로젝트·동일 리전 버킷을 조회해 `.env`를 자동으로 채울 수 있습니다(이미 `.env`가 있으면 덮어쓰지 않으며, 비용은 **$0**입니다):

```bash
bin/init-env
```

자동 생성된 `.env`의 핵심 항목은 다음과 같으며, **다른 프로젝트·리전·버킷을 쓰고 싶을 때만 `.env`를 열어 해당 값을 수정**하면 됩니다(`ZONE`과 `RACE_ZONES`는 `REGION`에 맞춰 자동 연동됩니다):

```bash
PROJECT_ID="my-tpu-project"           # gcloud 기본 프로젝트에서 자동 감지
REGION="us-east5"                     # TPU 권장 리전 (v6e 추천: us-east5)
ZONE="${REGION}-b"                    # 단일 요청 기본 zone (REGION 변경 시 자동 연동)
RACE_ZONES="${REGION}-a,${REGION}-b"  # 동시 요청(tpu-race)에 사용할 zone 목록
BUCKET="gs://my-tpu-project-us-east5" # 동일 리전 기존 버킷 감지 또는 기본 이름 제안
```

> **수동으로 직접 만들거나 옵션을 넘기려면**: `bin/init-env --project <ID> --region <리전> --bucket gs://<버킷>`처럼 옵션으로 지정하거나 `cp .env.example .env` 후 직접 편집할 수 있습니다.
>
> **주의 — `gcloud` 중복 설치 피하기**: 터미널에서 `which gcloud`가 비어 있다고 바로 SDK를 새로 깔지 마세요. `~/.local/google-cloud-sdk/bin/gcloud`, `~/google-cloud-sdk/bin/gcloud`, `/opt/google-cloud-sdk/bin/gcloud` 등에 이미 설치·로그인되어 있는 경우가 많습니다. `config/env.sh`는 이 경로들을 자동으로 찾아 연결합니다.

---

## 1-2. 동일 리전 비공개 GCS 버킷 만들기

왜 버킷이 꼭 **TPU와 같은 리전**이어야 할까요?
- TPU VM 디스크는 보통 약 97GB뿐이고 TPU를 지우면 함께 사라집니다.
- 같은 리전(예: `us-east5` TPU ↔ `us-east5` 버킷) 사이에는 데이터 전송 요금이 **$0**이고 속도도 초당 수백 MB가 나옵니다(33GB 이미지 모델을 약 2~3분 만에 복사).
- 반면 다른 리전에 버킷을 두면 모델 한 번 읽을 때마다 리전 간 네트워크 전송 요금이 붙습니다.

### ① 버킷 생성 `gcloud` 원본 명령

> **잠깐 — `gc` 명령이란?** 아래 `source config/env.sh`를 실행하면 `.env` 값을 읽어 `gcloud --project "$PROJECT"`를 짧게 부르는 `gc` 함수가 현재 터미널 세션에 등록됩니다. 새 터미널을 열었다면 반드시 `source config/env.sh`를 먼저 실행하거나, `gc` 대신 `gcloud --project "$PROJECT"`를 직접 입력하세요.

```bash
source config/env.sh

# 필수 API 활성화 (최초 1회)
gc services enable tpu.googleapis.com compute.googleapis.com storage.googleapis.com

# 동일 리전 비공개 버킷 생성
# - uniform-bucket-level-access: 객체별 ACL 대신 IAM으로 일관된 권한 관리
# - public-access-prevention: 외부 공개 URL 노출 원천 차단
# - soft-delete-duration=0: 모델 삭제 후 7일 유예 과금 방지
# (버킷 이름은 전 세계 GCP에서 고유해야 하므로 이미 존재 오류 시 고유 접미사를 붙이세요)
gc storage buckets create "$BUCKET" \
  --location="$REGION" \
  --uniform-bucket-level-access \
  --public-access-prevention \
  --soft-delete-duration=0
```

> **제한된 IAM 계정 / 조직 프로젝트 체크리스트**:
> 프로젝트 소유자(`Owner`)가 아닌 계정이라면 TPU·VM·버킷 조작을 위해 `roles/tpu.admin`, `roles/compute.instanceAdmin.v1`, `roles/storage.admin`, `roles/serviceusage.serviceUsageAdmin`, `roles/iam.serviceAccountUser` 권한이 필요합니다. 또한 TPU VM이 버킷에 접근하려면 기본 GCE 서비스 계정에 버킷 `roles/storage.objectAdmin` 권한이 있어야 합니다.

버킷 내부는 작업 중 스크립트들이 자동으로 아래 폴더 구조로 나누어 씁니다:
- `$BUCKET/models/<HF모델ID>/` — 한 번 받은 Hugging Face 가중치 영구 캐시 (GB당 월 약 $0.02)
- `$BUCKET/cache/vllm/` — vLLM XLA 컴파일 캐시 및 KV 메모리 고정값
- `$BUCKET/results/<TPU이름>/` — 실험 원본 결과물 및 서버 로그
- `$BUCKET/jobs/<작업이름>/` — Spot 대량 배치 입력(`input.jsonl`)과 출력(`out/`)

### ② 저장소 스크립트로 환경 일괄 진단

```bash
bin/check-env
```

`bin/check-env`는 `.env` 값, `gcloud` 로그인 계정, API 활성 상태, 버킷 리전·공개 차단 상태, 로컬 폴더 용량이 10GB 이내인지를 한 번에 검사합니다.

---

## 1-3. Zone별 실제 쿼터 확인 (가장 흔한 착시 피하기)

콘솔 쿼터 페이지에서 리전 기본 한도(default limit)만 보면 `512`코어로 적혀 있어도, 실제로는 특정 zone 한도가 `0`이라 요청이 즉시 거절되는 일이 흔합니다(실제 사례: `us-east5`에서 `v5e`는 기본값이 512로 보였지만 a·b·c 모든 zone의 실제 할당량이 0이었습니다).

반드시 **사용하려는 각 zone에서 어떤 TPU 타입과 머신 타입이 열리는지** 두 경로를 모두 확인합니다.

### ① 쿼터 조회 `gcloud` 원본 명령

```bash
source config/env.sh

# 경로 A: Cloud TPU API 기준 각 zone에서 지원하는 가속기 타입 확인 (bash / zsh 공통)
printf '%s\n' "$RACE_ZONES" | tr ',' '\n' | while read -r z; do
  [ -n "$z" ] || continue
  echo "=== Cloud TPU ($z) ==="
  gc compute tpus accelerator-types list --zone="$z" --format="value(type)" \
    | grep -E '^(v6e|v5p|v5litepod)-(1|4|8)$' || true
done

# 경로 B: Compute Engine Flex-start 기준 사용 가능한 ct6e 머신 타입 확인
gc compute machine-types list --zones="$RACE_ZONES" --filter="name~ct6e" \
  --format="table(name,zone.basename(),guestCpus,memoryMb)"

# 프로젝트의 TPU 서비스 실제 쿼터 상세 조회 (Service Usage API view=FULL)
TOKEN=$(gc auth print-access-token)
curl -sf -H "Authorization: Bearer $TOKEN" \
  "https://serviceusage.googleapis.com/v1beta1/projects/$PROJECT/services/tpu.googleapis.com/consumerQuotaMetrics?view=FULL" \
  | REGION="$REGION" python3 -c 'import json,os,sys; reg=os.environ.get("REGION",""); d=json.load(sys.stdin); [print(m.get("metric"), "->", [(b.get("effectiveLimit"), b.get("dimensions")) for lim in m.get("consumerQuotaLimits",[]) for b in lim.get("quotaBuckets",[]) if not b.get("dimensions") or not reg or reg in str(b.get("dimensions"))]) for m in d.get("metrics",[]) if "tpu" in m.get("metric","").lower()]'
```

> **실전 팁**: 쿼터 표에 코어 숫자가 보여도 특정 기종의 일반(On-demand) 대기열 제출 권한이 프로젝트에서 막혀 있고 Spot 요청만 허용되는 경우가 있습니다(예: `v5p-8` 일반 요청 시 `does not have permission to submit requests into this queue` 거절). 다음 장에서 처음 요청을 넣을 때 꼭 생성 여부를 확인하는 이유입니다.

### ② Antigravity에게 맡기기 (`tpu-onboard-check` 스킬 자동 활용)

> **Antigravity에게**:
> `"내 .env 설정과 버킷 리전이 맞는지 bin/check-env로 확인하고, RACE_ZONES에서 v6e와 v5p를 Cloud TPU 대기열·Spot·Flex-start로 각각 쓸 수 있는지 zone별로 조사해서 표로 알려 줘. 유료 자원은 아무것도 만들지 마."`

모든 항목이 `[통과]`로 나왔다면 이제 실제 TPU 자리를 잡으러 갑니다:

← [이전: 00. 출발선 점검과 Antigravity 안전 제어](00-antigravity-control.md) | [목차](README.md) | **[다음: 02. TPU 할당받기 →](02-tpu-allocation.md)**
