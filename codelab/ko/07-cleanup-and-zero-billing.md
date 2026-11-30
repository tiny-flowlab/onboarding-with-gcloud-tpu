# 07. 안전 종료와 과금 자원 0건 검증

> **언어:** [English](../07-cleanup-and-zero-billing.md) | 한국어

TPU 사용에서 가장 중요한 마지막 단계입니다. **"작업을 마쳤다"는 것은 모델 출력이 나왔다는 뜻이 아니라, 남아 있는 과금 자원이 0건임을 눈으로 확인하고 버킷 보관 비용까지 파악했다는 뜻**입니다. *(이 장은 02~06장 어디서든 작업이 끝날 때 공통으로 참조하는 표준 종료 절차입니다.)*

---

## 7-1. 결과·캐시 백업 후 즉시 삭제 (`bin/tpu-down`)

TPU VM의 로컬 디스크는 삭제와 동시에 영구 소멸합니다. [`bin/tpu-down`](../../bin/tpu-down)은 다음 3단계로 안전하게 정리합니다:
1. VM의 `~/out` 폴더 전체를 `$BUCKET/results/<TPU이름>/`으로 동기화합니다.
2. vLLM 캐시(`~/.cache/vllm`)가 있으면 `$BUCKET/cache/vllm/`에 추가 백업합니다.
3. 그 직후 `queued-resources delete --force --quiet`로 TPU와 연결된 요청을 함께 삭제합니다(`~/out` 백업에 실패하더라도 삭제는 멈추지 않고 강행합니다).

### ① `gcloud` 원본 명령

```bash
source config/env.sh

# 결과 백업 (필요 시)
gc compute tpus tpu-vm ssh my-tpu --zone="$ZONE" --worker=0 \
  --command="[ -d ~/out ] && gcloud storage rsync -r ~/out $BUCKET/results/my-tpu"

# 대기열 리소스 및 TPU VM 일괄 강제 삭제
gc compute tpus queued-resources delete my-tpu --zone="$ZONE" --force --quiet
```

### ② 저장소 스크립트

```bash
# 앞서 설정한 $TPU / $ZONE 변수 사용 (또는 실제 TPU 이름과 zone 직접 입력)
ZONE="$ZONE" bin/tpu-down "$TPU"
# 결과를 버킷에 올릴 필요 없이 즉시 지우기만 할 때는 --no-sync 추가
```

---

## 7-2. 놓치기 쉬운 5대 과금·대기 자원 통합 점검 (`bin/check-clean`)

Cloud TPU만 지웠다고 안심하면 안 됩니다. 여러 경로를 시험하다 보면 아래 다섯 곳 중 하나에 자원이 남아 의도치 않은 요금이 발생할 수 있습니다:

1. **Cloud TPU 대기열 요청 (`queued-resources`)**: 지금 당장은 대기 중($0)이라도 새벽에 자리가 나면 자동으로 켜져 과금이 시작됩니다!
2. **Cloud TPU VM (`tpu-vm`)**: 대기열 없이 직접 만든 TPU VM이 남아 있는 경우.
3. **Compute Engine VM (`instances`)**: 02장의 **Flex-start (`ct6e-*`)** 경로로 요청해 둔 `PENDING` 또는 `RUNNING` 인스턴스(`tpu-status`에는 보이지 않음!).
4. **고아 영구 디스크 (`disks`)**: VM 삭제 옵션에 따라 따로 남을 수 있는 부팅/추가 디스크.
5. **예약된 외부/내부 IP 주소 (`addresses`)**: 연결되지 않은 채 남아 시간당 요금이 붙는 고정 IP.

### 한 줄 통합 검증

```bash
bin/check-clean
```

출력 예시:
```text
== 과금·대기 자원 통합 점검 (프로젝트: ...) ==
[0건 확인] Cloud TPU 대기열 요청 (queued-resources)
[0건 확인] Cloud TPU VM (tpu-vm)
[0건 확인] Compute Engine VM 인스턴스 (Flex-start 포함)
[0건 확인] Compute Engine 영구 디스크 (disks)
[0건 확인] 예약된 외부/내부 IP 주소 (addresses)

결과: CLEAN (남아 있는 TPU·VM·디스크·IP 과금 자원이 0건입니다)
```

모든 항목을 정상 조회해 `결과: CLEAN`이 뜨면 `.agents/.state/tpu_touched` 활성 마커도 함께 정리되어 Antigravity의 `Stop` 훅 점검을 통과합니다. *(만약 네트워크/인증 오류로 1건이라도 조회에 실패하면 `CHECK_FAILED`로 종료하며 마커를 지우지 않습니다.)*

---

## 7-3. 요약 결과 가져오기와 버킷 모델 정리 (`results-pull` & `model-gc`)

### ① 로컬 10GB 규칙을 지키는 결과 수집 (`bin/results-pull`)
수백 MB짜리 `serve.log`나 원본 PNG는 버킷에 그대로 두고, 1MB 이하의 요약 텍스트·JSON·JPEG 미리보기만 로컬 `runs/<실행이름>/raw/`로 가져옵니다:

```bash
bin/results-pull "$TPU" "$(date +%F)-v6e1-qwen3-smoke"
```

가져온 지표를 바탕으로 [`runs/README.md`](../../runs/README.md) 템플릿에 맞춰 목적·켜진 시간·추정 비용·결과표를 남겨 두면 다음 실험의 확실한 기준선이 됩니다.

### ② 버킷 보관 비용 점검 및 미사용 모델 정리 (`bin/model-gc`)
대형 모델을 여러 개 시험하다 보면 버킷 `models/` 용량이 금방 150~200GB(월 약 $3~$4)까지 늘어납니다. `bin/model-pull`은 실행할 때마다 `.last-used` 날짜를 갱신하며, `bin/model-gc`로 모델별 용량과 미사용 기간(기본 30일)을 한눈에 볼 수 있습니다:

```bash
# 모델별 GB, 마지막 사용일, 월 예상 비용 조회 (삭제하지 않음)
bin/model-gc

# 확인 후 더 이상 쓰지 않는 모델만 지정해 영구 삭제 (PreToolUse 훅이 최종 승인 요청)
bin/model-gc --delete Qwen/Qwen3-0.6B
```

### ③ 선택: 이중 안전망 크론 및 크레딧 추적
- `bin/tpu-watch`: 매시 정각 cron에 등록해 두면 `ALERT_HOURS`(기본 4시간) 넘게 켜진 TPU VM이나 GCE VM이 있을 때 알림을 보냅니다.
- `bin/credit`: GCP 결제 예산 알림을 Pub/Sub(`BUDGET_SUB`)로 연결해 두면 남은 크레딧(근사 USD)을 터미널에서 조회할 수 있습니다.
- `bin/check-public-ready`: 작업 내용을 Git에 커밋하거나 외부에 공유하기 전에 개인 프로젝트 ID나 이메일이 섞이지 않았는지 스캔합니다.

---

## 7-4. Antigravity 마무리 요청 예시

> **Antigravity에게**:
> `"방금 테스트한 TPU 결과를 버킷에 백업하고 삭제한 뒤, bin/check-clean으로 TPU·대기열·Flex-start VM·디스크·IP가 전부 0건인지 확인해 줘. 그리고 bin/model-gc로 현재 버킷 월 보관 비용을 확인해서 이번 실험 총 소요 시간·추정 비용과 함께 runs/ 보고서로 정리해 줘."`

축하합니다! 이제 `onboarding-with-gcloud-tpu` 폴더에서 Antigravity의 규칙·스킬·안전 훅의 보호를 받으며 원하는 모델과 대규모 TPU 워크로드를 자유롭게 실험할 준비가 모두 끝났습니다.

무료 보조 경로(Kaggle TPU)와 실전 장애 해결 모음이 필요할 때는 부록을 참고하세요:

← [이전: 06. Spot 대량 처리와 TPU 경제성](06-spot-batch-and-economics.md) | [목차](README.md) | **[다음: 부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅 →](08-alternative-runtimes-and-troubleshooting.md)**
