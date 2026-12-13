# 부록. 대안 런타임(Kaggle TPU) 및 실전 트러블슈팅

> **언어:** [English](../08-alternative-runtimes-and-troubleshooting.md) | 한국어

Cloud TPU(GCP) 외에 무료·보조 경로로 쓸 수 있는 **Kaggle TPU 배치 실행**과, `onboarding-with-gcloud-tpu` 검증 중 자주 마주치는 실전 오류·해결 방법을 정리한 부록입니다.

---

## A-1. Kaggle CLI로 TPU 배치 커널 실행하기 (`v5litepod-8`)

GCP 쿼터 대기열이 막혀 있거나 간단한 8칩 단위(`v5litepod-8`) 모델 검증을 비용 $0으로 먼저 확인하고 싶을 때 Kaggle 배치 커널을 활용할 수 있습니다.

1. **Kaggle CLI 설치 및 API 토큰 준비**:
   ```bash
   uv pip install kaggle   # 또는 pip install kaggle
   # Kaggle 계정 설정(API -> Create New Token)에서 받은 kaggle.json을 ~/.kaggle/kaggle.json (chmod 600)에 배치
   ```
2. **커널 메타데이터 작성 및 제출 / 상태·출력 수령**:
   ```json
   // ./my-kaggle-kernel/kernel-metadata.json 예시
   {
     "id": "<사용자>/<커널-슬러그>",
     "title": "tpu-probe",
     "code_file": "probe.py",
     "language": "python",
     "kernel_type": "script",
     "accelerator": "tpuVmV5litepod8"
   }
   ```
   ```bash
   # kernel-metadata.json이 있는 폴더에서 TPU 가속기("tpuVmV5litepod8")로 제출
   kaggle kernels push -p ./my-kaggle-kernel
   kaggle kernels status <사용자>/<커널-슬러그>
   kaggle kernels output <사용자>/<커널-슬러그> -p logs/kaggle-probe
   ```
3. **실전 확인 결과 (`v5litepod-8` 프로브 커널)**:
   - 장치 인식: `TPU_ACCELERATOR_TYPE=v5litepod-8` (`/dev/vfio/0..7`), `jax.devices()` → `TpuDevice(id=0..7)` 8칩 정상 인식
   - TorchTPU 동작: 가상환경에 `torch_tpu` 설치 후 `torch.ones((1024, 1024), device='tpu')` 행렬 곱 정상 통과 (`TorchTPU OK: tpu:0 1073741824.0`)

---

## A-2. 실전 트러블슈팅 모음

| 증상 / 오류 | 원인 | 해결 방법 |
|---|---|---|
| `device_map="tpu"` 실행 시 `ValueError` / `ImportError` | 구버전 또는 수동 설치 환경에 `accelerate`가 빠져 있거나 버전이 맞지 않음 | `uv pip install accelerate` 추가 또는 단일 칩(`v6e-1`)에서는 `.to("tpu")` 직접 사용 |
| `vllm-torchtpu>=0.34` 의존성 해결 실패 또는 `0.0.0` 설치 | PyTorch CPU 인덱스의 구버전 `requests==2.28.1`이 최신 PyPI `requests`를 가림 | `uv pip install`에 `--index-strategy unsafe-best-match` 전달 (`bootstrap/setup.sh` 반영됨) |
| `vllm-torchtpu 0.34.0` 설치 시 `torch-tpu==0.2.0`이 깔리는 현상 | `vllm-torchtpu-core==0.34.0`의 PyPI 의존성이 `torch==2.13.0`, `torch_tpu==0.2.0`, `libtpu==0.0.50`으로 고정됨 | 정상 동작이며, 순수 `torch-tpu 0.3.0` (`--diffusers`/기본)과 `--vllm`은 별도 venv/VM으로 분리 사용 |
| `403 Permission Denied` 또는 Cloud TPU Service Agent 오류 | 프로젝트 내 사용자 IAM 권한(`roles/tpu.admin`, `roles/storage.admin`) 또는 TPU 서비스 에이전트 미생성 | `01`장 IAM 체크리스트 확인 및 `gcloud beta services identity create --service=tpu.googleapis.com --project="$PROJECT"` 1회 실행 |
| GCE `Flex-start` VM 설치 중 디스크 부족 | TPU Ubuntu 이미지(`ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e`)의 기본 부트 디스크 크기가 **10GB** | 생성 시 반드시 `--boot-disk-size=120GB` 이상 지정 |
| `v6e-4` vLLM 컴파일 중 `[Errno 28] No space left on device` | 97GB 부트 디스크에 대형 모델(50~60GB) + 이전 모델용 `~/.cache/vllm`(20GB+)이 누적 | `df -h ~`로 확인 후 이전 모델의 `~/.cache/vllm/torch_compile_cache`를 정리하고 재실행 |
| GCE `Flex-start` (`ct6e-standard-1t` / `4t`) `stockout` 또는 장시간 `PENDING` | 해당 zone의 Flex-start 선점형 풀 재고 소진 | 15~20분 내 미할당 시 즉시 취소(`$0`)하고 `bin/tpu-race`(기본 일반+Spot 동시 경쟁)로 전환 |
| `--spot-only` 대기가 1시간 가까이 진전 없음 | 리전 내 Spot 여유 부족 | `AGENTS.md` 대기 상한(60분) 룰에 따라 취소 후 `bin/tpu-race` / `bin/tpu-batch` 기본값(`--any`) 사용 |
| Antigravity `Stop` 훅 또는 종료 알림 미작동 | `hooks.json`의 `Stop` 이벤트가 `{"hooks": [...]}` 래퍼로 감싸져 파싱 실패 | `Stop`은 `[{"type": "command", ...}]` **평면 배열**로 작성하고 Antigravity 로그(`cli.log`)에서 파싱 에러 여부 확인 |
| 원격 프로세스 종료 시 SSH까지 같이 끊김 | `pkill -f <패턴>; ...` 형태가 자기 셸 명령줄까지 매칭 | `pgrep -f '[패]턴'`으로 PID만 먼저 확인한 뒤 단독 `kill <PID>` 실행 |

---

## A-3. 온보딩 완료 체크리스트

새로운 프로젝트나 팀원이 온보딩을 마칠 때 아래 항목을 확인하면 완료입니다:

- [ ] `bin/check-env` (필수): `.env`, `gcloud`, 필수 API, 동일 리전 비공개 버킷, 로컬 10GB 상한 통과 *(예산 Pub/Sub을 연결했다면 `(선택) bin/credit` 확인)*
- [ ] `bin/tpu-race`: TPU 할당 후 승자 외 경쟁 요청 0건 확인
- [ ] 최소 1개 워크로드(`03` Transformers / `04` Diffusers / `05` vLLM / `06` `tpu-batch`) 실측 및 `runs/` 기록
- [ ] `bin/tpu-down` → **`bin/check-clean` 0건(`CLEAN`)** 확인
- [ ] `bin/check-public-ready` 통과 (개인 프로젝트·계정·시크릿 누출 0건)

---

← [이전: 07. 안전 종료와 과금 자원 0건 검증](07-cleanup-and-zero-billing.md) | [목차 (codelab/ko/README.md)](README.md) | [프로젝트 홈 (README.md)](../../README.md#korean)
