# 부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅

Cloud TPU(`$PROJECT_ID`) 외에 무료·보조 경로로 쓸 수 있는 **Kaggle TPU 배치 실행**과, `onboarding-with-gcloud-tpu` 전 구간 실전 검증 중 실제로 부딪힌 문제·해결 방법을 정리한 부록입니다.

---

## A-1. Kaggle CLI로 TPU 배치 커널 실행하기 (`v5litepod-8`)

GCP 쿼터 대기열이 막혀 있거나 간단한 8칩 단위(`v5litepod-8`) 모델 검증을 비용 $0으로 먼저 확인하고 싶을 때 Kaggle 배치 커널을 활용할 수 있습니다.

1. **커널 상태 조회 및 출력 수령**:
   ```bash
   kaggle kernels status <사용자>/<커널-슬러그>
   kaggle kernels output <사용자>/<커널-슬러그> -p logs/kaggle-probe
   ```
2. **실전 확인 결과 (`v5litepod-8` 프로브 커널)**:
   - 장치 인식: `TPU_ACCELERATOR_TYPE=v5litepod-8` (`/dev/vfio/0..7`), `jax.devices()` → `TpuDevice(id=0..7)` 8칩 정상 인식
   - TorchTPU 동작: 가상환경에 `torch_tpu` 설치 후 `torch.ones((1024, 1024), device='tpu')` 행렬 곱 정상 통과 (`TorchTPU OK: tpu:0 1073741824.0`)

---

## A-2. 실전 검증 중 겪은 트러블슈팅 모음

| 증상 / 오류 | 원인 | 해결 방법 |
|---|---|---|
| `device_map="tpu"` 실행 시 `ValueError` | `bootstrap/setup.sh` 기본 환경에 `accelerate`가 빠져 있거나 버전이 맞지 않음 | `uv pip install accelerate` 추가 또는 단일 칩(`v6e-1`)에서는 `.to("tpu")` 직접 사용 |
| GCE `Flex-start` VM 설치 중 디스크 부족 | TPU Ubuntu 이미지(`ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`)의 기본 부트 디스크 크기가 **10GB** | 생성 시 반드시 `--boot-disk-size=120GB` 이상 지정 |
| `v6e-4` vLLM 컴파일 중 `[Errno 28] No space left on device` | 97GB 부트 디스크에 대형 모델(50~60GB) + 이전 모델용 `~/.cache/vllm`(20GB+)이 누적 | `df -h ~`로 확인 후 이전 모델의 `~/.cache/vllm/torch_compile_cache`를 정리하고 재실행 |
| GCE `Flex-start` (`ct6e-standard-1t` / `4t`) `stockout` 또는 장시간 `PENDING` | 해당 zone의 Flex-start 선점형 풀 재고 소진 | 15~20분 내 미할당 시 즉시 취소(`$0`)하고 `bin/tpu-race`(기본 일반+Spot 동시 경쟁)로 전환 |
| `--spot-only` 대기가 1시간 가까이 진전 없음 | 리전 내 Spot 여유 부족 | `AGENTS.md` 대기 상한(60분) 룰에 따라 취소 후 `bin/tpu-race` / `bin/tpu-batch` 기본값(`--any`) 사용 |
| Antigravity `Stop` 훅 또는 종료 알림 미작동 | `hooks.json`의 `Stop` 이벤트가 `{"hooks": [...]}` 래퍼로 감싸져 파싱 실패 | `Stop`은 `[{"type": "command", ...}]` **평면 배열**로 작성하고 `cli.log`에서 파싱 에러 여부 확인 |
| 원격 프로세스 종료 시 SSH까지 같이 끊김 | `pkill -f <패턴>; ...` 형태가 자기 셸 명령줄까지 매칭 | `pgrep -f '[패]턴'`으로 PID만 먼저 확인한 뒤 단독 `kill <PID>` 실행 |

---

## A-3. 온보딩 완료 체크리스트

새로운 프로젝트나 팀원이 온보딩을 마칠 때 아래 5가지를 모두 확인하면 완료입니다:

- [ ] `bin/check-env` & `bin/credit`: `.env`, `gcloud`, 비공개 버킷, 예산/크레딧 보고 정상
- [ ] `bin/tpu-race`: TPU 할당 후 승자 외 경쟁 요청 0건 확인
- [ ] 최소 1개 워크로드(`03` Transformers / `04` Diffusers / `05` vLLM / `06` `tpu-batch`) 실측 및 `runs/` 기록
- [ ] `bin/tpu-down` → **`bin/check-clean` 0건(`CLEAN`)** 확인
- [ ] `bin/check-public-ready` 통과 (개인 프로젝트·계정·시크릿 누출 0건)
