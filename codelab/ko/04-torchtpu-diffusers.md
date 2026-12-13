# 04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속

> **언어:** [English](../04-torchtpu-diffusers.md) | 한국어

PyTorch 개발자가 많이 쓰는 Hugging Face `diffusers` 파이프라인도 **TorchTPU(`torch_tpu`)** 위에서 그대로 돌릴 수 있습니다. 이 장에서는 총 가중치 크기가 약 33GB인 **`Qwen/Qwen-Image-2.1`**(영문·한글 텍스트 렌더링을 지원하는 최신 이미지 모델)을 HBM이 32GB뿐인 **`v6e-1` 단일 칩**에 올려 실행합니다. 나아가 기본 모드 대비 속도를 **2배 이상 끌어올리는 실행 모드(`DEFER_AND_FUSE`, `torch.compile`)** 와 대안 프레임워크(`MaxDiffusion`, `torchax`) 비교까지 다룹니다.

---

## 4-1. 32GB 단일 칩에 33GB 파이프라인 올리기: Offload vs 단계별(Staged) 로드

`Qwen-Image 2.1`은 크게 세 모듈(텍스트 인코더 + 이미지 생성 Transformer + 이미지 복원 VAE)로 구성되어 있어 한꺼번에 `pipe.to("tpu")`를 부르면 32GB HBM이 넘칩니다. 두 가지 해법이 있습니다:

| 방식 | 동작 원리 | `v6e-1` 장당 속도 (실측) | 특징 |
|---|---|---|---|
| **1. `pipe.enable_model_cpu_offload()`** | Diffusers 내장 기능(TorchTPU의 `"tpu"` 가속기를 자동 감지해 모듈을 매번 CPU↔TPU로 왕복) | 52 ~ 69초/장 | 코드 한 줄로 동작 확인 가능하나 매 장 전송 오버헤드 큼 |
| **2. 단계별 실행 (`--mode staged`)** | ① 프롬프트 인코딩(`embeds.pt` 저장 후 프로세스 종료) → ② Transformer만 올려 잠재값 대량 생성 → ③ 새 프로세스에서 VAE로 일괄 PNG 복원 | eager 27~31초 → **fuse 15.5초 / compile 14.6초** | 메모리를 깨끗하게 비우며 같은 프롬프트 대량 생성 시 최고 효율 |

> **실전 팁 (고해상도 VAE 메모리)**: 1024×1536 해상도를 float32 VAE로 복원할 때 피크 HBM이 **32.1~32.4GB**에 달해 아슬아슬하게 성공하거나 OOM이 날 수 있습니다. [`bench/image-torchtpu-modes.sh`](../../bench/image-torchtpu-modes.sh)는 float32 복원이 실패하면 자동으로 `bfloat16` 복원으로 폴백하도록 안전장치가 들어 있습니다. 참고로 TorchTPU에서 피크 메모리 조회는 `torch.accelerator.max_memory_allocated()`를 씁니다.

---

## 4-2. TorchTPU 실행 모드 3종 비교로 2배 가속하기

TorchTPU 기본 실행(`strict eager`)은 연산마다 즉시 동기화되어 안전하지만 느립니다. 두 가지 가속 옵션을 적용하면 코드 구조를 바꾸지 않고도 속도가 2배 빨라집니다(`v6e-1`, `Qwen/Qwen-Image-2.1`, 1024×1536, 40 steps 실측):

| 실행 모드 | 설정 방법 | `0.2.0` (첫 장 / 안정 속도) | **`0.3.0`** (첫 장 / 안정 속도) | 비고 |
|---|---|---|---|---|
| **`eager`** (기본) | 기본값 | `45.1초` / `31.02초/장` | `47.4초` / **`30.10초/장`** | 디버깅에 유리하나 연산별 대기 발생 |
| **`fuse`** | 환경변수 `TORCH_TPU_DEFER_AND_FUSE=1` | `43.7초` / `15.44초/장` | `46.6초` / `16.59초/장` | 코드 수정 0줄, 다른 VM에서도 비트 단위로 동일한 잠재값 재현 |
| **`compile`** | Transformer 반복 블록 `compile_repeated_blocks()` (`backend="tpu"`) | `26.5초` / `14.61초/장` | `31.7초` / **`14.67초/장` (2.1배)** | 첫 장 준비도 빠르고 장당 속도 최고 (시간당 약 245장) |

> **`torch-tpu 0.3.0` (`libtpu 0.0.54`) 개선 포인트 (`Qwen-Image 2.1`)**:
> `compile` 모드 DiT 안정 속도는 약 `14.67초/장`으로 동등했지만, **텍스트 인코딩(`encode`)이 `-38.6%` (`11.74초 → 7.21초`)** 빨라졌고 **`float32` VAE 첫 장 디코드가 `3.34배` 단축 (`11.50초 → 3.44초`, 이후 `0.54초/장`)** 되었습니다.

> **왜 모델 전체가 아니라 '반복 블록'만 `torch.compile` 하나요?**
> Diffusers 모델 전체에 `torch.compile(fullgraph=True)`을 걸면 내부 `pos_embed`의 `Tensor.tolist()` 호출이나 시간 측정 훅(`time.time()`) 때문에 그래프 추적이 깨집니다. 반복 실행되는 핵심 Transformer 블록만 컴파일(`compile_repeated_blocks`)하면 그래프 끊김 경고 없이 깔끔하게 가속됩니다.

### 켜기 전 로컬 CPU `--tiny` 스모크 테스트 (비용 $0, 선택)

컴파일 코드를 고쳤을 때는 TPU를 켜기 전에 로컬 CPU에서 가중치(`.safetensors`) 없는 설정 파일만 받아 `--tiny`로 3단계가 정상 통과하는지 먼저 검증할 수 있습니다:

```bash
# 로컬 CPU 가상환경에 diffusers·torchvision·accelerate·huggingface_hub 설치 후 실행
uv pip install "diffusers==0.42.1" torchvision transformers accelerate huggingface_hub \
  --extra-index-url https://download.pytorch.org/whl/cpu

# 1) 가중치 제외 설정 파일만 다운로드 (< 50MB)
hf download Qwen/Qwen-Image-2.1 --exclude '*.safetensors' '*.bin' 'assets/*' --local-dir /tmp/qi-cfg

# 2) 단계별 CPU 스모크 테스트 (encode -> COMPILE_BACKEND=eager latent -> decode)
python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase encode --device cpu --tiny --steps 2 --width 64 --height 64
COMPILE_BACKEND=eager python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase latent --device cpu --tiny --compile --steps 2 --width 64 --height 64 --seeds 1 --rounds 1
python3 bench/qwen-image-torchtpu.py /tmp/qi-cfg bench/prompt-winter-forest.txt /tmp/qi-smoke \
  --mode staged --phase decode --device cpu --tiny --width 64 --height 64 --vae-dtype bfloat16
```

---

## 4-3. 스크립트로 모드 비교부터 대량 생성까지 실행하기

> **이중 과금 주의**: 03장에서 켠 `demo-ob`가 아직 살아 있다면 `bin/tpu-down demo-ob`로 먼저 끄거나, 새로 `tpu-race`를 돌리지 말고 `bin/tpu-setup "$TPU" diffusers`만 실행해 재사용하세요.

### ① 환경 준비 (`--diffusers` 모드)

```bash
# ~/venv 에 torch_tpu + diffusers==0.42.1 + accelerate + torchvision 설치
bin/tpu-race img v6e-1 --diffusers

# 승자 이름·존을 변수로 지정 (출력된 WIN= / ZONE= 값에 맞게 교체)
export TPU=img-ob ZONE=us-east5-b

# 모델 준비 (불필요한 assets/* 제외)
ZONE="$ZONE" HF_EXCLUDE='assets/*' bin/model-pull "$TPU" Qwen/Qwen-Image-2.1
```

### ② 스크립트 전송 및 실행 (`bench/image-torchtpu-modes.sh`)

프롬프트 파일은 `<이름><TAB><프롬프트>` 한 줄 형식입니다(예: [`bench/prompt-winter-forest.txt`](../../bench/prompt-winter-forest.txt)). 프롬프트 토큰 길이가 달라지면 재컴파일이 일어나므로 같은 프롬프트로 여러 seed를 생성할 때 가장 빠릅니다.

```bash
source config/env.sh

gc compute tpus tpu-vm scp \
  bench/qwen-image-torchtpu.py bench/image-torchtpu-modes.sh bench/prompt-winter-forest.txt \
  "$TPU:~/" --zone="$ZONE"

# eager / fuse / compile 을 각 3장씩 비교한 뒤, 가장 빠른 모드로 20장을 연속 생성·복원 (총 약 12~18분)
# (SSH 연결이 끊겨도 멈추지 않도록 setsid + nohup으로 원격 백그라운드 실행, 비교만 보려면 SEEDS=0 지정)
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "(W=1024 H=1536 CMP_SEEDS=3 SEEDS=20 MODES='eager fuse compile' setsid nohup bash ~/image-torchtpu-modes.sh ~/models/Qwen/Qwen-Image-2.1 ~/prompt-winter-forest.txt > ~/out/torchtpu-modes.log 2>&1 < /dev/null &)"
```

### ③ 진행 확인 및 완료 후 즉시 정리

```bash
# 진행 상황 확인 (끝 줄에 __TORCHTPU_MODES_DONE__ 이 보일 때까지 대기)
ZONE="$ZONE" bin/tpu-ssh "$TPU" "tail -n 20 ~/out/torchtpu-modes/summary.txt"

# 완료를 확인한 뒤에만 결과 백업 및 TPU 삭제 (이 장을 끝내고 다음 장으로 가기 전 필수)
ZONE="$ZONE" bin/tpu-down "$TPU"
```

---

## 4-4. `OpenMOSS-Team/MOSS-Image-SFT` 실행 (텍스트 렌더링·커스텀 파이프라인)

`OpenMOSS-Team/MOSS-Image-SFT` (`Apache 2.0`, 약 27.2GB, 5.08B DiT + `Qwen3_5Model` 텍스트 인코더 + `AutoencoderKLFlux2` VAE)는 장문 텍스트 렌더링에 강한 커스텀 Diffusers 파이프라인(`pipeline_moss_image.py`)입니다. [`bench/moss-image-torchtpu.py`](../../bench/moss-image-torchtpu.py)와 [`bench/moss-image-modes.sh`](../../bench/moss-image-modes.sh)로 `v6e-1`에서 단계별 실행·3모드 비교를 바로 돌릴 수 있습니다:

- **구현 포인트**:
  - `Qwen3_5Model` (Gated DeltaNet `linear_attention` 포함)이 `torch-tpu 0.3.0`에서 수정 없이 TPU로 동작합니다(`2.09초` 프롬프트 + `0.96초` 네거티브, 벽시계 `20초`).
  - `MOSSImageTransformer.forward()`에 샘플별 동적 마스크 인덱싱이 있어 `--compile`은 42개 `transformer.layers` 블록 각각에 `fullgraph=True`를 적용합니다.
  - `decode` 단계는 `AutoencoderKLFlux2`의 BatchNorm 역정규화와 2×2 unpatchify를 `float32`로 처리합니다.
- **`v6e-1` 실측 결과 (`torch-tpu 0.3.0`, 1024×1024, 50 steps, CFG 3.0)**:
  - `eager`: 첫 장 `54.94초` / 안정 **`35.11초/장`** (피크 `11.80GB`)
  - `fuse` (`TORCH_TPU_DEFER_AND_FUSE=1`): 첫 장 **`188.07초`** (`0.2.0` `316초` 대비 **-40.5% 단축**) / 안정 `16.74초/장`
  - `compile`: 첫 장 `35.21초` / 안정 **`14.24초/장`** (`mass` **`14.19초/장`**, 시간당 약 **254장**, 피크 `11.03GB`)
  - `decode` (`float32`): 첫 장 `5.02초` / 이후 **`0.38초/장`** (피크 `15.86GB`, OOM 없음)

```bash
ZONE="$ZONE" bin/model-pull "$TPU" OpenMOSS-Team/MOSS-Image-SFT
source config/env.sh
gc compute tpus tpu-vm scp \
  bench/moss-image-torchtpu.py bench/moss-image-modes.sh bench/prompt-moss-bench.txt \
  "$TPU:~/" --zone="$ZONE"
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "(W=1024 H=1024 STEPS=50 CMP_SEEDS=3 SEEDS=3 MODES='eager fuse compile' setsid nohup bash ~/moss-image-modes.sh ~/models/OpenMOSS-Team/MOSS-Image-SFT ~/prompt-moss-bench.txt > ~/out/moss-image-modes.log 2>&1 < /dev/null &)"
```

---

## 4-5. 참고: JAX 계열 대안 경로(`MaxDiffusion`, `torchax`)와의 비교

`onboarding-with-gcloud-tpu`의 `bootstrap/setup.sh`는 필요할 때 선택할 수 있도록 JAX 기반 두 경로도 함께 지원합니다 *(단, 아래 대안 수치는 1024×1024 해상도 기준이며 위 `4-2` 표는 1024×1536 기준입니다)*:

- **`--maxdiffusion` (`bench/image-bench.sh`)**: `black-forest-labs/FLUX.2-klein-4B` 등 공식 지원 모델에서 1024×1024 장당 **0.55초**라는 압도적 속도를 냅니다(단, 미지원 모델 추가가 어렵고 해당 모델은 한글 글자 렌더링이 되지 않음).
- **`--torchax` (`bench/qwen-image-torchax.py`)**: PyTorch `Qwen-Image 2.1`을 JAX 위에서 JIT 실행해 1024×1024 장당 **7.95초**까지 단축할 수 있습니다(단, `torch==2.10.*` 고정과 마스크 정적화 등 모델별 수동 패치가 필요).
- **결론**: 새 Diffusers 모델을 가장 적은 수정으로 안정적으로 올리고 싶을 때는 **TorchTPU + `fuse` / `compile`** 경로가 가장 생산적입니다(1024×1536 장당 ~14.6초 = 시간당 약 240장 생성 가능).

---

## 4-6. Antigravity에게 맡기기 (`torchtpu-image-gen` 스킬)

> **Antigravity에게**:
> `"v6e-1에 TorchTPU diffusers 환경을 켜서 Qwen/Qwen-Image-2.1로 내가 준 프롬프트를 1024×1536 해상도로 돌리고 싶어. 예상 시간과 비용을 먼저 알려 줘. 승인하면 eager·fuse·compile 3모드를 각 3장씩 비교하고 가장 빠른 모드로 20장을 생성한 뒤, 결과 요약과 미리보기만 로컬 runs/로 가져오고 TPU는 즉시 삭제해 줘."`

다음 장에서는 `v6e-4`(칩 4개)를 묶어 30B급 대형 언어 모델을 고속 서빙하고 컴파일 캐시로 기동 시간을 줄이는 방법을 다룹니다:

← [이전: 03. TorchTPU로 Transformers 모델 첫 로드](03-torchtpu-transformers.md) | [목차](README.md) | **[다음: 05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시 →](05-vllm-torchtpu-serving.md)**
