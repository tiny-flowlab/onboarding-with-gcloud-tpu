---
name: tpu-onboard-check
description: >-
  GCP TPU 사용을 시작하기 전에 과금 0원 상태에서 로컬 환경(.env, gcloud 경로·인증),
  zone별 실제 TPU 쿼터(Cloud TPU 및 GCE Flex-start), 동일 리전 비공개 GCS 버킷,
  예산/크레딧 상태를 일괄 점검하고 초기 세팅을 안내할 때 사용한다.
  예: "온보딩 상태 점검해줘", "내 프로젝트에서 쓸 수 있는 TPU 쿼터 확인해줘", "버킷이랑 환경 준비됐는지 봐줘".
---

# TPU 초기 온보딩 점검 (tpu-onboard-check)

유료 자원을 하나도 만들지 않고(비용 $0) TPU를 안전하게 켤 준비가 되었는지 확인하는 절차다. 모든 설명과 결과는 한국어로 보고한다.

## 1. 기존 `gcloud` 설치 탐색 (중복 설치 금지)
1. `PATH`에 `gcloud`가 없더라도 바로 새로 설치하지 않는다.
2. 아래 경로를 먼저 확인한다:
   - `command -v gcloud`
   - `$HOME/.local/google-cloud-sdk/bin/gcloud`
   - `$HOME/google-cloud-sdk/bin/gcloud`
   - `/opt/google-cloud-sdk/bin/gcloud` 및 `~/.config/gcloud`
3. 설치가 전혀 없을 때만 설치 경로·출처 URL·셸 설정 변경 여부를 사용자에게 먼저 제시하고 `ask_question`으로 승인받은 뒤 설치한다.

## 2. `.env` 구성 및 기본 환경 진단
1. 저장소 루트에 `.env`가 없으면 먼저 `bin/init-env`(비용 $0)를 실행해 `gcloud` 정보(활성 계정·프로젝트·동일 리전 버킷)로 `.env`를 자동 생성한 뒤, 생성된 `PROJECT_ID`, `REGION`, `ZONE`, `RACE_ZONES`, `BUCKET` 값을 사용자에게 보여주고 수정이 필요한 항목이 있는지 확인받는다(`gcloud` 조회가 불가능한 환경일 때만 `.env.example` 수동 복사를 안내한다).
2. `bin/check-env`를 실행해 다음 항목이 모두 통과하는지 확인한다:
   - `gcloud` 실행 가능 여부 및 활성 계정
   - 대상 프로젝트 접근 가능 여부 및 필수 API(`tpu.googleapis.com`, `compute.googleapis.com`, `storage.googleapis.com`) 활성 여부
   - `$BUCKET` 존재 여부, 리전 일치 여부(TPU와 다른 리전이면 네트워크 전송 요금 발생 경고), 공개 차단(`pap=enforced`) 및 `softDeletePolicy` 설정 상태

## 3. Zone별 실제 TPU 쿼터 조회 (착시 주의)
리전 기본값(default limit)만 보면 512코어로 보여도 실제 zone별 한도가 0인 경우가 흔하다. 반드시 **zone별 실제 값**과 두 가지 할당 경로를 함께 확인한다.

1. **경로 A — Cloud TPU API 쿼터 (`view=FULL`)**:
   ```bash
   source config/env.sh
   TOKEN=$(gc auth print-access-token)
   curl -sf -H "Authorization: Bearer $TOKEN" \
     "https://serviceusage.googleapis.com/v1beta1/projects/$PROJECT/services/tpu.googleapis.com/consumerQuotaMetrics?view=FULL" \
     | REGION="$REGION" python3 -c 'import json,os,sys; reg=os.environ.get("REGION",""); d=json.load(sys.stdin); [print(m.get("metric"), "->", [(b.get("effectiveLimit"), b.get("dimensions")) for lim in m.get("consumerQuotaLimits",[]) for b in lim.get("quotaBuckets",[]) if not b.get("dimensions") or not reg or reg in str(b.get("dimensions"))]) for m in d.get("metrics",[]) if "tpu" in m.get("metric","").lower()]'
   ```
   또는 Compute/TPU 리전 쿼터 및 사용 가능 가속기 타입을 zone별로 조회한다:
   ```bash
   printf '%s\n' "$RACE_ZONES" | tr ',' '\n' | while read -r z; do
     [ -n "$z" ] || continue
     echo "=== $z ==="
     gc compute tpus accelerator-types list --zone="$z" --format="value(type)" | grep -E '^(v6e|v5p|v5litepod)-(1|4|8)$' || true
   done
   ```
2. **경로 B — Compute Engine Flex-start 머신 타입 (`ct6e` 등)**:
   ```bash
   source config/env.sh
   gc compute machine-types list --zones="$RACE_ZONES" --filter="name~ct6e" \
     --format="table(name,zone.basename(),guestCpus,memoryMb)"
   ```
3. 주의 사항 안내:
   - 쿼터 숫자가 있어도 특정 기종의 일반(on-demand) 큐 제출 권한이 막혀 있을 수 있다(예: Spot만 허용). 첫 요청 시 `--async` 없이 시험하거나 생성 직후 `queued-resources list`로 `NONE` 여부를 확인해야 함을 함께 안내한다.

## 4. 동일 리전 비공개 버킷 생성 (버킷이 아직 없을 때만)
버킷 생성 자체는 월 보관료(GB당 약 $0.02, 빈 버킷 $0)만 들지만 설정 변경이므로 `ask_question`으로 확인 후 실행한다:
```bash
source config/env.sh
gc storage buckets create "$BUCKET" \
  --location="$REGION" \
  --uniform-bucket-level-access \
  --public-access-prevention \
  --soft-delete-duration=0
```
- `soft-delete-duration=0`을 권장하는 이유: 수십 GB 모델 가중치를 지웠을 때 7일간 숨은 보관 요금이 부과되는 것을 막기 위함이다(단, 삭제 시 복구 불가).

## 5. 점검 결과 보고 양식
- 환경 요약표(`PROJECT_ID`, `REGION`, `RACE_ZONES`, `BUCKET`, 리전 일치 여부)
- Zone별 사용 가능 TPU 요약(Cloud TPU / Flex-start)
- 현재 과금 중인 자원 유무(`bin/check-clean` 결과)
- 다음 권장 단계(코드랩 02장 TPU 할당 또는 03장 로컬 CPU `--tiny` 연기 시험)
