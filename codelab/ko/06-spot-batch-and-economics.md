# 06. Spot 대량 처리와 TPU 경제성

> **언어:** [English](../06-spot-batch-and-economics.md) | 한국어

질문 몇 개를 단발성으로 물어볼 때는 TPU를 켜고 컴파일을 기다리는 준비 시간(6~8분)이 아깝게 느껴질 수 있습니다. **TPU의 압도적인 비용 대비 가치는 수천~수만 건의 텍스트 분석이나 수십~수백 장의 이미지를 한 번에 생성하는 '대량 배치 작업'에서 나옵니다.**

이 장에서는 중간에 선점(회수)되더라도 **중복 없이 남은 작업만 자동으로 이어가는 Spot 배치(`bin/tpu-batch`)** 사용법과 실전 원가 계산법을 다룹니다.

---

## 6-1. Spot 회수에도 안전한 배치 설계 (`bin/tpu-batch`)

Spot TPU는 일반 요금보다 훨씬 저렴하지만 클라우드 사정에 따라 언제든 예고 없이 꺼질 수 있습니다. [`bin/tpu-batch`](../../bin/tpu-batch)와 [`bench/vllm-batch.sh`](../../bench/vllm-batch.sh)는 세 가지 장치로 회수에 대비합니다:

1. **서버 준비 직후 컴파일 캐시 즉시 백업**: `tpu-down`까지 기다렸다가는 중간에 Spot이 회수될 때 막 만든 컴파일 캐시와 KV 고정값이 유실됩니다. 그래서 서버 헬스체크가 통과하자마자 캐시를 먼저 `$BUCKET/cache/vllm/`에 올립니다.
2. **60초 주기 결과 동기화 & 중복 제거 재개**: 워커는 결과를 60초마다 `$BUCKET/jobs/<작업명>/out/out-*.jsonl`에 올립니다. TPU가 회수되어 드라이버가 새 TPU를 다시 받아 오면, 이미 버킷 `out/`에 성공(`"output"` 키 존재)으로 기록된 `id`는 건너뛰고 **남은 요청만** 이어서 처리합니다.
3. **유연한 할당 모드 (`--any` / `--spot-only`)**: 기본은 `--any`(일반+Spot 동시 경쟁)이며, 비용 절감이 최우선일 때는 `--spot-only`를 지정할 수 있습니다.

---

## 6-2. 대량 배치 준비 및 실행 절차

### ① 입력 JSONL 준비 및 버킷 업로드

한 줄에 하나의 요청을 담는 `input.jsonl`을 만듭니다(`id` 필수, `messages` 또는 `prompt` 지원):

```json
{"id": "doc-0001", "messages": [{"role": "user", "content": "다음 글을 세 문장으로 요약해 줘: ..."}], "max_tokens": 512}
{"id": "doc-0002", "messages": [{"role": "user", "content": "다음 글을 세 문장으로 요약해 줘: ..."}], "max_tokens": 512}
```

버킷의 `jobs/<작업이름>/input.jsonl` 경로에 올립니다:

```bash
source config/env.sh
gc storage cp my-input.jsonl "$BUCKET/jobs/my-summary-job/input.jsonl"
```

### ② `bin/tpu-batch` 실행 (포그라운드 드라이버)

```bash
# 기본은 --any(일반+Spot 동시 경쟁). 비용 절감이 최우선일 때만 --spot-only 지정. 서빙 추가 인자는 '--' 뒤에 전달
MAXLEN=16384 CONCURRENCY=64 \
  bin/tpu-batch my-summary-job google/gemma-4-31B-it v6e-4 \
  -- --language-model-only --kv-cache-dtype=fp8

# Spot 전용으로만 시도하려면 --spot-only 추가 (단, 혼잡 리전에서는 60분 내 미할당될 수 있음)
# MAXLEN=16384 CONCURRENCY=64 bin/tpu-batch my-summary-job google/gemma-4-31B-it v6e-4 --spot-only -- --language-model-only --kv-cache-dtype=fp8
```

- 로컬 로그(`logs/batch-my-summary-job/driver.log`)에 60초마다 진행 건수가 찍힙니다.
- 전체 처리가 끝나면 자동으로 `bin/tpu-down`을 호출해 TPU를 삭제하고 마지막 줄에 `__BATCH_OK__`를 남깁니다.
- 단일 TPU 실행이 `TIMEOUT_MIN`(기본 180분)을 넘기면 과금 방지를 위해 기본적으로 `bin/tpu-down`으로 자동 종료한 뒤 `__BATCH_TIMEOUT__`을 출력합니다(이어 돌리려면 같은 명령을 다시 실행, 유지가 꼭 필요할 때만 `KEEP_ON_TIMEOUT=1`).
- 중간에 `Ctrl+C`로 중지하면 활성 TPU 정리를 시도하며, 종료 직후 `bin/check-clean`으로 0건을 확인하세요.

### ③ 완료 후 결과 내려받기

```bash
mkdir -p logs/out-my-summary-job
gc storage cp "$BUCKET/jobs/my-summary-job/out/out-*.jsonl" logs/out-my-summary-job/
```

---

## 6-3. 실전 사례로 보는 TPU 경제성 계산

벤치마크의 짧은 랜덤 입출력 속도만 보고 전체 시간을 어림잡으면 오차가 큽니다. **작업 시작 후 첫 5분간의 실제 처리 속도(건/초 또는 장/초)로 예상 시간과 비용을 다시 계산**하는 것이 정확합니다.

### 사례 1: 31B 모델로 긴 문서 13,709건 구조화 분석 (`v6e-4`, 약 $10.8/h)
- **작업 규모**: 입력 약 2,456만 토큰 + 출력 약 728만 토큰 (`Gemma 4 31B`, FP8 KV, 동시성 64~96)
- **실측 속도**: 초당 약 **1.9건** 처리 (중간에 강제로 TPU를 한 번 삭제해 회수 상황을 재현했으나 남은 6,785건만 정확히 이어받아 **중복 0건, 실패 0건** 완주)
- **총 비용**: Spot 자리가 없어 일반(On-demand) `v6e-4`로 2회 총 161분 실행 기준 약 **$29** → **1,000건당 약 $2.1 (건당 약 0.2센트)**, Spot 배정 시 이보다 절반 이하로 절감 가능.
- **추가 최적화 팁**: 모든 요청의 앞부분 시스템 지시문을 통일하면 vLLM **접두사 캐시(Prefix Caching)** 적중률이 약 50%에 달해 긴 지시문을 써도 연산 비용이 거의 늘지 않습니다.

### 사례 2: 고해상도(1024×1536) 이미지 대량 생성 (`v6e-1` TorchTPU `compile`)
- **실측 속도**: 첫 장 준비 26.5초 이후 안정 **14.62초/장** (시간당 약 **240장**)
- **단가 환산**:
  - `v6e-1` 일반(약 $2.7/h) 기준: 부팅·모델 복사(약 4분)를 포함해 30분 동안 약 100장 생성 시 총 $1.35 → **장당 약 $0.013 (약 18원)**
  - Spot 배정 시 **장당 $0.01 미만**으로 대량 에셋 제작 가능.

---

## 6-4. Antigravity에게 대량 배치 맡기기 (`/goal` 추천)

수십 분~수 시간 걸리는 배치 작업은 Antigravity의 **`/goal`** 슬래시 커맨드와 함께 요청하면 끝날 때까지 모니터링하고 정리 확인까지 완수합니다.

> **Antigravity에게**:
> `"/goal 버킷 jobs/my-summary-job/input.jsonl에 올린 5,000건을 Gemma 4 31B FP8 KV로 처리하고 싶어. 먼저 입력 건수와 예상 비용 범위를 계산해 내 승인을 받은 뒤 Spot으로 bin/tpu-batch를 실행해 줘. 시작 5분 뒤 실측 건/초 속도로 예상 완료 시각과 비용이 예산을 넘지 않는지 한 번 중간 보고하고, 끝나면 TPU와 잔여 자원이 0건인지 확인해 줘."`

마지막 장에서는 모든 작업 뒤에 과금이 $0으로 돌아왔는지 빈틈없이 검증하고 버킷 보관료까지 관리하는 마무리 절차를 정리합니다:

← [이전: 05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시](05-vllm-torchtpu-serving.md) | [목차](README.md) | **[다음: 07. 안전 종료와 과금 자원 0건 검증 →](07-cleanup-and-zero-billing.md)**
