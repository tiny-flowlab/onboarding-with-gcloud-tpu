---
name: tpu-lifecycle
description: >-
  GCP TPU를 할당받아 켜고(단일 대기열 tpu-up, 다중 존·Spot 동시 경쟁 tpu-race, GCE Flex-start),
  초기 환경을 설치하고, 모델을 준비한 뒤, 작업 종료 후 결과·캐시를 버킷에 올리고 TPU를 삭제해
  과금 자원 0건(check-clean)까지 확인하는 표준 수명주기 절차에 사용한다.
  예: "v6e-1 하나 켜줘", "제일 빨리 잡히는 TPU로 받아줘", "TPU 다 썼으니 정리해줘".
---

# TPU 표준 수명주기 런북 (tpu-lifecycle)

`AGENTS.md`의 비용 사전 점검·로컬 10GB·0원 정리 원칙을 엄격히 따르는 TPU 할당·운영·해제 절차다.

## 0. 켜기 전 필수 확인 (비용 $0 단계)
1. `bin/check-clean`으로 이미 켜져 있거나 대기 중인 이전 요청이 없는지 확인한다.
2. 작업에 필요한 TPU 크기를 정한다:
   - `v6e-1` (칩 1개, HBM 32GB): 소형 LLM(~8B), Diffusers 단계별 생성(`Qwen-Image 2.1`), `FLUX.2-klein 4B`
   - `v6e-4` (칩 4개, HBM 128GB): 27B~32B bf16 모델 vLLM TP=4 서빙·배치
3. **비용 산출 및 객관식 승인 (`ask_question`)**:
   - 일반(On-demand) 근사 단가(v6e 칩당 시간당 약 $2.7 기준: `v6e-1` ≈ $2.7/h, `v6e-4` ≈ $10.8/h)와 Spot/Flex-start 할인 특성을 함께 적고 예상 소요 시간 기준 총액을 제시한다.
   - 요청 방식 선택지 예시:
     1. `(Recommended) 다중 존 일반+Spot 동시 요청 후 선착순 1대만 유지 (bin/tpu-race)`
     2. `Spot 전용 동시 요청 (가장 저렴하나 자리 부족·중간 회수 가능)`
     3. `GCE Flex-start VM 요청 (--max-run-duration 상한 자동 삭제 지원)`
   - 사용자 승인 전에는 절대 생성 명령을 실행하지 않는다.

## 1. 할당 및 부트스트랩
### 방법 A: `bin/tpu-race` (권장)
1. 백그라운드로 실행하고 완료 알림을 기다린다:
   `bin/tpu-race <접두어> <타입> [--spot-only|--ondemand-only] [--vllm|--diffusers|--maxdiffusion|--torchax]`
2. 로그에 `WIN=<이름> ZONE=<zone>`이 찍히면 **즉시 `bin/tpu-status`로 나머지 경쟁 요청들이 실제로 삭제되었는지 확인**한다.
   - 특히 `v6e-4`, `v5p-8` 등 고가 기종을 함께 넣었을 때 비동기 삭제가 지연되면 프로비저닝이 겹칠 수 있으므로, 남아 있는 요청이 보이면 동기 명령(`gcloud compute tpus queued-resources delete <이름> --zone <존> --force --quiet`)으로 확실히 지운다.
3. 설치 출력 마지막 줄에서 주요 패키지 버전이 정상인지(`vllm` 등이 `0.0.0` 자리표시 버전으로 깔리지 않았는지) 확인한다.
4. 이후 모든 명령에는 `ZONE=<승자 zone>`을 명시한다.

### 방법 B: Compute Engine Flex-start (대안 경로)
Cloud TPU 대기열이 막혀 있을 때 다른 쿼터 풀을 쓰는 방법이다(`--request-valid-for-duration`은 90초~최대 2시간, 부팅 이미지는 `ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`, **기본 부트 디스크가 10GB이므로 `--boot-disk-size=120GB` 이상 필수**):
```bash
source config/env.sh
gc compute instances create <이름> \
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
```
- 대기열이 30분 이상 진전이 없으면 혼자 기종을 올리지 말고 `ask_question`으로 계속 대기 / Flex-start 병행 / 취소 여부를 묻는다. 어떠한 경우에도 TPU 대기는 **최대 1시간(60분)** 을 넘기지 않으며, 60분 초과 시 즉시 대기 요청을 취소·삭제하고 `bin/check-clean`으로 정리한다.

## 2. 모델 준비 (`bin/model-pull`)
- `ZONE=<승자zone> bin/model-pull <TPU이름> <HF모델ID>`
- 버킷(`$BUCKET/models/<ID>`)에 이미 있으면 고속 복사하고, 없으면 TPU VM이 HF에서 직접 받아 버킷에도 캐싱한다(로컬 디스크 미사용).
- Diffusers 저장소에 중복 단일 파일(ComfyUI용 통파일 등)이 있으면 `HF_EXCLUDE='<패턴>'`으로 제외해 시간과 버킷 비용을 아낀다.

## 3. 작업 중 프로세스 제어 주의사항
- 대기 루프에 `pgrep -f <패턴>`을 쓰지 않는다(자기 셸 명령줄과 일치해 유휴 과금 유발). PID(`kill -0 $pid`)나 고유 완료 문자열을 확인한다.
- 원격 프로세스를 멈출 때 `pkill -f ... && ...` 복합 명령을 절대 쓰지 않는다(`PreToolUse` 훅이 차단함). `pgrep -f '[패]턴'`으로 PID 확인 후 단독 `kill <PID>`만 보낸다.
- 오류가 났을 때 혼자 판단해 TPU를 바로 끄거나 방치하지 말고, 먼저 로그를 버킷이나 로컬에 백업한 뒤 현재 켜진 시간·누적 비용과 함께(켜 둔 채 수정 재시도 / 끄고 로컬 수정 후 재할당) 선택지를 묻는다.

## 4. 종료 및 과금 0건 검증 (필수 마무리)
1. `ZONE=<승자zone> bin/tpu-down <TPU이름>` 실행 (`~/out` → `$BUCKET/results/<TPU이름>/`, vLLM 캐시 동기화 후 삭제).
   - Flex-start VM을 썼다면 `gc compute instances delete <이름> --zone="$ZONE" --quiet`로 삭제.
2. **`bin/check-clean` 실행**:
   - Cloud TPU 요청(`queued-resources`), TPU VM(`tpu-vm`), GCE 인스턴스(`instances`), 디스크(`disks`), 공인 IP(`addresses`) 모두 0건인지 확인한다.
3. `bin/model-gc`로 현재 버킷 모델 총 용량과 월 예상 보관료를 확인해 함께 보고한다.
