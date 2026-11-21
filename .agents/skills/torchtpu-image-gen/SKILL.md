---
name: torchtpu-image-gen
description: >-
  Diffusers 이미지 생성 모델(Qwen-Image 2.1 등)을 TorchTPU(device="tpu")에서 단계별 로드·실행하고,
  실행 모드(eager / TORCH_TPU_DEFER_AND_FUSE=1 / 반복 블록 torch.compile) 속도를 비교하거나 대량 생성하며,
  필요 시 대안 경로(MaxDiffusion JAX, torchax)와 비교해 runs/에 보고할 때 사용한다.
  예: "TorchTPU로 Qwen-Image 돌려줘", "fuse랑 compile 이미지 생성 속도 비교해줘", "이미지 20장 대량 생성해줘".
---

# TorchTPU 이미지 생성 및 고속화 런북 (torchtpu-image-gen)

TPU 할당·종료 및 안전 수칙은 `tpu-lifecycle` 스킬을 따르며, 이 문서는 Diffusers 모델을 **순수 PyTorch + TorchTPU(`torch_tpu`)** 중심으로 구동하고 최적화하는 절차를 다룬다.

## 1. 실행 경로 선택 기준
| 경로 | 환경 (`tpu-up` 옵션) | 적합한 상황 | 참고 속도 (`v6e-1`, 1024px급) |
|---|---|---|---|
| **주력: TorchTPU + Diffusers** | `--diffusers` (`~/venv`) | PyTorch/Diffusers 코드 그대로 TPU에 올리고 대량 생성할 때 | `Qwen-Image 2.1` (1024×1536): eager 31.0초 → **fuse 15.5초 / compile 14.6초** |
| 대안 A: MaxDiffusion (JAX) | `--maxdiffusion` (`~/venv-md`) | `FLUX.2-klein` 등 MaxDiffusion 공식 지원 모델을 최고 속도로 돌릴 때 | `FLUX.2-klein 4B` (1024×1024): **0.55초/장** (한글 텍스트 렌더링 약함) |
| 대안 B: torchax (PyTorch→JAX) | `--torchax` (`~/venv-tx`) | MaxDiffusion 미지원 모델을 JAX JIT으로 최대한 빠르게 돌릴 때 | `Qwen-Image 2.1` (1024×1024): **7.95초/장** (버전 고정·패치 필요) |

## 2. 켜기 전 로컬 사전 검증 (비용 $0)
1. **HBM 메모리 계산**:
   - `v6e-1`은 칩 HBM이 32GB다. `Qwen/Qwen-Image-2.1`(총 약 33GB + VAE 디코딩 피크 ~31GB)처럼 전체 파이프라인이 32GB를 넘으면 한 번에 올리지 않고 **단계별(staged: 문장 인코딩 → 잠재값 생성 → 새 프로세스 VAE 복원)** 모드를 사용한다(`enable_model_cpu_offload()`도 동작하나 장당 52~69초로 느림).
2. **CPU `--tiny` 연기 시험 (코드·컴파일 변경 시 필수)**:
   - `torch.compile` 경로를 수정했을 때는 TPU를 켜기 전에 CPU에서 `COMPILE_BACKEND=eager`와 `--tiny` 옵션으로 추적 오류(`tolist()`, 시간 측정 훅 간섭 등)가 없는지 먼저 확인한다.
3. **중복 가중치 제외 확인**:
   - HF API(`?blobs=true`)로 저장소 파일 목록을 확인해 `assets/*`나 중복 단일 safetensors 파일이 있으면 `HF_EXCLUDE`로 제외한다.

## 3. TorchTPU 실행 및 모드 비교·대량 생성 (`--diffusers`)
1. 할당 및 설치:
   - `bin/tpu-race <접두어> v6e-1 --diffusers`
2. 모델 준비(설치 중 `~/venv/bin/hf`가 준비되면 병렬 가능):
   - `ZONE="$ZONE" HF_EXCLUDE='assets/*' bin/model-pull "$TPU" Qwen/Qwen-Image-2.1`
3. 프롬프트 및 스크립트 전송:
   - 프롬프트 파일 형식: `<이름><TAB><프롬프트>`
   - 프롬프트 토큰 길이가 바뀌면 재컴파일이 일어나므로, 대량 생성 시 같은 프롬프트(여러 seed) 또는 고정 패딩 길이를 활용한다.
   ```bash
   source config/env.sh
   gc compute tpus tpu-vm scp bench/qwen-image-torchtpu.py bench/image-torchtpu-modes.sh bench/prompt-winter-forest.txt "$TPU:~/" --zone="$ZONE"
   ```
4. 실행 모드 비교 + 최고 속도 모드로 대량 생성 (`image-torchtpu-modes.sh`):
   - `eager`(기본), `fuse`(`TORCH_TPU_DEFER_AND_FUSE=1`), `compile`(반복 블록 `torch.compile`)을 각각 `CMP_SEEDS`장씩 재서 안정 속도(첫 장 제외 평균)가 가장 빠른 모드를 자동 선택한 뒤 `SEEDS`장을 연속 생성하고 복원한다(`SEEDS=0`이면 모드 비교만 수행).
   ```bash
   ZONE="$ZONE" bin/tpu-ssh "$TPU" \
     "(W=1024 H=1536 CMP_SEEDS=3 SEEDS=20 MODES='eager fuse compile' setsid nohup bash ~/image-torchtpu-modes.sh ~/models/Qwen/Qwen-Image-2.1 ~/prompt-winter-forest.txt > ~/out/torchtpu-modes.log 2>&1 < /dev/null &)"
   ```
5. 주의 사항:
   - TorchTPU 메모리 조회는 `torch.accelerator.max_memory_allocated()`를 사용한다.
   - 고해상도(1024×1536 등) VAE float32 복원이 OOM으로 실패하면 `image-torchtpu-modes.sh`가 자동으로 bfloat16 복원으로 재시도한다.
   - 로컬로 결과를 가져올 때는 원본 대용량 PNG는 버킷(`$BUCKET/results/<TPU>/`)에 두고 로컬 `runs/`에는 JPEG 미리보기와 `timing.jsonl`·`summary.txt`만 남긴다(로컬 10GB 규칙).

## 4. 종료 및 결과 보고
1. `__TORCHTPU_MODES_DONE__` 확인 즉시 `ZONE="$ZONE" bin/tpu-down "$TPU"` 및 `bin/check-clean`으로 과금 자원 0건을 확인한다.
2. `runs/<YYYY-MM-DD>-<요약>/README.md`에 모드별 첫 장 시간(컴파일 포함)·안정 장당 시간·시간당 생산 장수·장당 추정 원가·시각적 품질 관찰(에이전트 관찰임을 명시)을 기록한다.
