# 03. TorchTPU로 Transformers 모델 첫 로드

> **언어:** [English](../03-torchtpu-transformers.md) | 한국어

과거에는 TPU에서 PyTorch 모델을 돌리려면 복잡한 XLA 래퍼 코드를 직접 고쳐야 한다는 인식이 강했습니다. 하지만 **TorchTPU(`torch_tpu`)** 를 설치하면 익숙한 PyTorch 코드에서 장치 이름만 `"cuda"` 대신 **`"tpu"`** 로 바꾸어 Hugging Face Transformers 모델을 바로 실행할 수 있습니다.

이 장에서는 로컬 CPU에서 비용 $0으로 먼저 스크립트를 검증한 뒤, `v6e-1` TPU에 `Qwen/Qwen3-0.6B`를 올려 `device_map="tpu"` 동작과 첫 컴파일 전·후 속도를 직접 확인합니다.

---

## 3-1. 부트스트랩(`bootstrap/setup.sh`)이 해 주는 일

TPU VM이 켜졌을 때 `bin/tpu-up`이나 `bin/tpu-setup`은 모든 워커에서 [`bootstrap/setup.sh`](../../bootstrap/setup.sh)를 실행합니다. 핵심 설치 명령은 단 한 줄입니다:

```bash
# 중요: --extra-index-url 로 PyTorch CPU 휠 인덱스를 주지 않으면 수 GB짜리 CUDA용 torch가 설치됩니다.
# --index-strategy unsafe-best-match: CPU 인덱스의 구버전 requests(2.28.1)가 PyPI 최신 버전을 가리는 현상을 막습니다.
uv venv --python 3.12 ~/venv
source ~/venv/bin/activate
uv pip install --index-strategy unsafe-best-match torch_tpu huggingface_hub transformers accelerate \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

설치 직후 2×2 행렬 곱셈으로 TPU 장치가 정상 인식되었는지 검증합니다:

```python
import torch
x = torch.ones((2, 2), device="tpu")
print("TPU OK:", x.device, (x @ x).cpu().sum().item())  # TPU OK: tpu:0 8.0
```

---

## 3-2. 켜기 전 로컬 CPU 스모크 테스트 (비용 $0, 선택)

[`bench/hf-device-map-tpu.py`](../../bench/hf-device-map-tpu.py)는 두 가지를 자동으로 시험합니다:
1. `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, device_map="tpu")`가 바로 동작하는지 확인하고(실패 시 `.to("tpu")`로 자동 폴백),
2. 같은 20토큰 생성을 **연속 2회** 실행해 1회차(XLA 그래프 컴파일 포함)와 2회차(컴파일 재사용 순수 속도)를 각각 기록합니다.

TPU를 켜기 전에 로컬 PC의 CPU에서 `--tiny`(무작위 축소 Qwen3 모델) 옵션으로 스크립트가 끝까지 잘 도는지 5초 만에 확인할 수 있습니다. 로컬에 `torch`·`transformers`·`accelerate`가 없다면 선택 단계로 건너뛰고 바로 `3-3`절로 가거나, 아래처럼 가벼운 CPU 가상환경을 먼저 만드세요(첫 번째 인자 `-`는 `--tiny` 모드에서 실제 모델 폴더 대신 쓰는 더미 자리표시자입니다):

```bash
# 로컬에 torch/transformers/accelerate가 없을 때만 최초 1회 실행 (CPU 전용, CUDA 없음)
# uv가 없다면 `python3 -m venv .venv && source .venv/bin/activate && pip install ...` 사용
uv venv .venv && source .venv/bin/activate
uv pip install torch transformers accelerate --extra-index-url https://download.pytorch.org/whl/cpu

python3 bench/hf-device-map-tpu.py - /tmp/hf-smoke --tiny --device cpu
cat /tmp/hf-smoke/hf-device-map.json
```

`__HF_DEVICE_MAP_DONE__`이 찍히면 코드와 인자 처리에 이상이 없는 것입니다.

---

## 3-3. TPU에 모델 준비하고 실행하기 (`Qwen/Qwen3-0.6B`)

앞선 02장에서 켠 TPU 이름과 zone을 먼저 변수로 지정합니다(`bin/tpu-race`의 `WIN=` / `ZONE=` 출력값, 또는 `bin/tpu-up my-tpu`로 켠 경우 본인 이름·존으로 교체):

```bash
export TPU=demo-ob ZONE=us-east5-b
```

### ① 모델을 버킷과 TPU VM에 준비 (`bin/model-pull`)

로컬 PC로 모델을 받지 않고, TPU VM이 Hugging Face에서 내려받아 동일 리전 버킷(`$BUCKET/models/Qwen/Qwen3-0.6B`)에도 저장해 둡니다(약 1.5GB, 약 45초 소요, 다음번부터는 버킷에서 수 초 만에 복사):

```bash
# 원본 동작: 버킷에 config.json이 없으면 VM에서 hf download 실행 후 gcloud storage rsync로 버킷 백업
ZONE="$ZONE" bin/model-pull "$TPU" Qwen/Qwen3-0.6B
```

### ② 스크립트 복사 및 TPU 실행

```bash
source config/env.sh

# 검증 스크립트를 TPU VM으로 전송
gc compute tpus tpu-vm scp bench/hf-device-map-tpu.py "$TPU:~/" --zone="$ZONE"

# TPU에서 실행 (결과는 ~/out/hf-qwen3/ 에 저장되어 나중에 tpu-down이 버킷으로 자동 백업)
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "~/venv/bin/python ~/hf-device-map-tpu.py ~/models/Qwen/Qwen3-0.6B ~/out/hf-qwen3"
```

### ③ 실전 측정 결과 읽는 법

`v6e-1` 실측 결과(`Qwen/Qwen3-0.6B`, bf16, 20토큰 생성):
- **`method`: `"device_map"`**, **`param_device`: `"tpu:0"`** — `from_pretrained(..., device_map="tpu")`가 코드 수정 없이 그대로 동작합니다.
- **`torch-tpu 0.2.0` vs `0.3.0` (`libtpu 0.0.54`, `torch 2.15.0+cpu`, `transformers 5.27.1`)**:

| 실행 모드 (`device_map="tpu"`) | 버전 | 로드 | 1회차 (`run 1`, 컴파일 포함) | 2회차 (`run 2`, 안정 속도) | 안정 처리량 | 변화 (`run 2`) |
|---|---|---:|---:|---:|---:|---|
| **기본 (`strict eager`)** | `0.2.0` | `2.5초` | `4.43초` | `1.91초` | `10.47 tok/s` | 기준 |
| **기본 (`strict eager`)** | **`0.3.0`** | `3.4초` | **`3.30초`** (`-25.5%`) | **`1.34초`** (`-29.8%`) | **`14.93 tok/s`** | **`+42.6%`** |
| **융합 (`DEFER_AND_FUSE=1`)** | `0.2.0` | `2.2초` | `17.93초` | `0.53초` | `37.74 tok/s` | 기준 |
| **융합 (`DEFER_AND_FUSE=1`)** | **`0.3.0`** | `2.4초` | **`12.86초`** (`-28.3%`) | **`0.49초`** (`-7.5%`) | **`40.82 tok/s`** | **`+8.2%`** |

> **핵심 교훈**: TPU에서는 **첫 실행 시간만 보고 "느리다"고 판단하면 안 됩니다.** 첫 실행에는 항상 컴파일 비용이 들어 있으므로 반드시 워밍업 이후(2회차 이상)의 안정 속도를 따로 봐야 합니다. `torch-tpu 0.3.0` 업그레이드만으로 `strict eager` 안정 속도가 **+42.6%** 빨라지고 `DEFER_AND_FUSE=1` 1회차 컴파일 시간이 **28.3%** 단축되었습니다.

### ④ 다음 장으로 넘어가기 전 정리 또는 재사용

04장에서도 같은 `v6e-1`을 씁니다. **잠시 쉬거나 04장에서 새 TPU를 켤 계획이라면 지금 TPU를 반드시 먼저 삭제해 이중 과금을 막으세요.** 반대로 바로 이어서 04장을 진행한다면 기존 TPU에 `--diffusers` 패키지만 추가해 그대로 재사용할 수 있습니다:

```bash
# 선택 A) 03장 실습만 마치고 정리할 때 (권장)
ZONE="$ZONE" bin/tpu-down "$TPU"

# 선택 B) 지금 켜진 demo-ob를 끄지 않고 04장 Diffusers용으로 이어서 쓸 때
ZONE="$ZONE" bin/tpu-setup "$TPU" diffusers
```

---

## 3-4. Antigravity에게 한 번에 맡기기 (`torchtpu-serving-bench` 스킬)

> **Antigravity에게**:
> `"먼저 로컬 CPU --tiny 모드로 hf-device-map-tpu.py가 잘 도는지 비용 0원으로 확인해 줘. 통과하면 v6e-1 예상 비용을 알려 주고 내 승인을 받아 TPU를 켠 뒤, Qwen/Qwen3-0.6B를 올려서 device_map='tpu' 동작 여부와 1·2회차 생성 속도를 측정하고 바로 TPU를 꺼서 남은 자원이 0건인지까지 보고해 줘."`

이 한 문장으로 켜기 전 검증 → 과금 승인 → 할당 → 버킷 캐싱 → 측정 → 결과 수집 → 삭제 및 0건 확인까지 전체 루프(약 11~15분, 약 $0.5~$0.7)를 안전하게 완주할 수 있습니다.

이어서 33GB급 대형 이미지 생성 모델을 32GB 단일 칩에서 돌리고 2배 가속하는 방법을 살펴봅니다:

← [이전: 02. TPU 할당받기](02-tpu-allocation.md) | [목차](README.md) | **[다음: 04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속 →](04-torchtpu-diffusers.md)**
