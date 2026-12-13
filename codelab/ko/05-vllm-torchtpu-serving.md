# 05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시

> **언어:** [English](../05-vllm-torchtpu-serving.md) | 한국어

27B~32B급 대형 언어 모델(bf16 가중치 약 56~62GB)을 높은 동시 처리량으로 서빙할 때는 **`v6e-4`(칩 4개, 총 HBM 128GB, 일반 약 $10.8/h = 칩당 약 $2.7/h × 4)** 와 **`vllm-torchtpu`** 조합을 사용합니다.

이 장에서는 OpenAI 호환 API로 `vllm serve`를 띄워 **TP=4(4칩 텐서 병렬화)** 처리량과 **TTFT(첫 토큰 응답 시간)** 를 측정하는 방법, 그리고 **재시작할 때마다 7~8분씩 걸리던 XLA 컴파일 시간을 1분대(106초)로 줄이는 컴파일 캐시 + KV 메모리 고정 기법**을 다룹니다.

---

## 5-1. `vllm-torchtpu` 설치 시 꼭 알아야 할 함정 (`0.0.0` 및 의존성 핀 주의)

[`bootstrap/setup.sh`](../../bootstrap/setup.sh)에서 `--vllm` 모드는 `--index-strategy unsafe-best-match`와 하한 버전을 함께 명시해 설치합니다:

```bash
uv pip install --index-strategy unsafe-best-match \
  torch_tpu huggingface_hub transformers accelerate "vllm-torchtpu>=0.34" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

- **`0.0.0` 자리표시 함정**: PyPI의 `vllm-torchtpu`에는 의존성이 비어 있는 `0.0.0` 자리표시(placeholder) 버전이 존재합니다. 하한 없이 설치하면 `torch` 버전 충돌 시 리졸버가 조용히 `0.0.0`을 깔고 성공으로 끝납니다. `bootstrap/setup.sh`가 설치 직후 `vllm-torchtpu != "0.0.0"`을 검사하는 이유입니다.
- **`requests==2.28.1` 가림 함정**: PyTorch CPU 인덱스에 구버전 `requests==2.28.1`이 있어 `--index-strategy unsafe-best-match` 없이는 `vllm-torchtpu>=0.32`가 요구하는 최신 PyPI `requests`를 찾지 못해 탈락합니다.
- **런타임 레이어 구분 (`torch-tpu` 핀)**: `vllm-torchtpu-core==0.34.0`은 PyPI 메타데이터에서 `torch==2.13.0+cpu`, `torch-tpu==0.2.0`, `libtpu==0.0.50`을 고정(pin)하고 있습니다. 순수 `torch-tpu 0.3.0` (`--diffusers`/기본)과 `--vllm`은 별도 VM 또는 가상환경으로 분리해 사용하세요.

---

## 5-2. 왜 기본 컴파일 캐시는 재시작 시 재컴파일될까요? (KV 99% 고정의 비밀)

vLLM TPU 서버를 처음 띄우면 가중치 로드는 10초 안팎이지만 **그래프 컴파일에 약 450~500초(7~8분)** 가 걸립니다. TPU를 일회용으로 쓰고 지우면 `~/.cache/vllm`도 함께 삭제되므로 버킷(`$BUCKET/cache/vllm/`)에 백업해 두어야 합니다.

그런데 단순히 `~/.cache/vllm`만 버킷에서 복원하면 **두 번째 실행에서도 여전히 6분 넘게 재컴파일**되는 현상이 발생합니다:
1. vLLM은 기동 시 현재 남은 HBM을 실시간으로 측정해 할당 가능한 KV 캐시 블록 수를 계산합니다.
2. TPU XLA 컴파일 캐시 키(`compiler_hash`)에는 이 **KV 블록 수**가 포함됩니다.
3. 실행할 때마다 OS·런타임 여유 메모리가 수십 MB만 달라져도 KV 블록 수가 바뀌고, 캐시 키가 달라져 전체 재컴파일이 일어납니다!

### 해결책: 가용 HBM의 99%로 KV 메모리 고정 (`~/.cache/vllm/kv-pin/`)
[`bench/vllm-bench.sh`](../../bench/vllm-bench.sh)와 [`bench/vllm-batch.sh`](../../bench/vllm-batch.sh)는 자동으로 다음을 수행합니다:
- **첫 실행**: `serve.log`에 찍힌 `total_hbm_avail_gb`의 **99% 바이트 값**을 계산해 `~/.cache/vllm/kv-pin/<설정해시>` 파일로 저장하고, `bin/vllm-cache push`가 이 파일까지 버킷에 함께 올립니다.
- **두 번째 실행부터**: 저장된 고정값을 `--kv-cache-memory-bytes` 인자로 넣어 KV 블록 수를 흔들림 없이 고정합니다.
- **실측 효과** (`Qwen3.8-27B`, `v6e-4`, TP=4): 콜드 기동 **461초 → 캐시 재사용 기동 106초** (약 6분 단축 = 시작할 때마다 약 $1.1 절감, 재컴파일 구간 0개).
  *(참고: 고정값이 없던 '맨 첫 실행'이 만든 캐시는 해시가 달라, 고정값이 적용되는 두 번째 실행이 만든 캐시부터 세 번째 이후 실행에 계속 재사용됩니다.)*

---

## 5-3. 대형 모델 서빙 및 처리량 측정 실행하기

### ① `gcloud` / `vllm` 원본 서빙 명령 (TPU VM 내부)

```bash
source ~/venv/bin/activate
vllm serve ~/models/google/gemma-4-31B-it \
  --served-model-name gemma-4-31B-it \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --port 8000
```

- `--language-model-only`: Gemma 4 멀티모달 모델에서 텍스트 추론만 쓸 때 비전 타워를 끄고 메모리를 절약합니다.
- 서버가 뜬 뒤 다른 터미널(VM 내부)에서 `curl -s http://127.0.0.1:8000/health` 또는 `/v1/chat/completions` 요청으로 정상 응답을 확인할 수 있습니다.

### ② 저장소 스크립트로 캐시 연동 + 처리량 벤치마크 실행하기

아래 명령은 순서대로 실행하세요(**벤치마크가 백그라운드에서 진행되는 동안 `bin/tpu-down`을 먼저 실행하지 마세요**):

**1단계: `v6e-4` 할당 및 모델 준비**

```bash
# 1. v6e-4 할당 + vllm 설치 + 버킷에 있던 컴파일 캐시 자동 pull
bin/tpu-race srv v6e-4 --vllm

# 2. 승자 이름·존 지정 (출력된 WIN= / ZONE= 값에 맞게 교체) 후 모델 준비
export TPU=srv-ob ZONE=us-east5-b
ZONE="$ZONE" bin/model-pull "$TPU" google/gemma-4-31B-it
```

**2단계: 벤치 스크립트 전송 및 백그라운드 실행 (약 15~25분 소요)**

인자 의미: `vllm-bench.sh <HF모델ID> <TP=4> <최대컨텍스트=8192> [vllm serve 추가 인자...]`.

```bash
source config/env.sh
gc compute tpus tpu-vm scp bench/vllm-bench.sh "$TPU:~/" --zone="$ZONE"
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "CONCS='1 8 32 64' nohup bash ~/vllm-bench.sh google/gemma-4-31B-it 4 8192 --language-model-only --kv-cache-dtype=fp8 > ~/out/run-gemma4.log 2>&1 < /dev/null &"
```

**3단계: 완료 확인 후 결과·캐시 업로드 및 TPU 즉시 삭제**

```bash
# 1) 로그 끝에 '완료: .../out/gemma-4-31B-it' 가 찍혔는지 확인
ZONE="$ZONE" bin/tpu-ssh "$TPU" "tail -n 30 ~/out/run-gemma4.log"

# 2) 완료를 확인한 뒤에만 결과(~/out)와 새 컴파일 캐시(~/.cache/vllm)를 버킷에 올리고 삭제
ZONE="$ZONE" bin/tpu-down "$TPU"
```

> **주의 1 (실행 중 `vllm` 재실행 금지)**: 서버나 벤치가 돌고 있는 TPU VM 안에서 `vllm serve --help`처럼 `vllm`을 import하는 명령을 실행하지 마세요. 실행 중인 TPU 디바이스를 건드려 서빙 프로세스가 충돌할 수 있습니다.

> **주의 2 (97GB 부트 디스크 소진)**: Cloud TPU VM 기본 디스크는 약 97GB입니다. 50~60GB 대형 모델 가중치와 이전 모델용 `~/.cache/vllm` 캐시(20GB+)가 겹치면 `[Errno 28] No space left on device`가 날 수 있으므로, 다른 대형 모델로 전환할 때는 `df -h ~`로 여유 공간을 먼저 확인하고 이전 모델용 캐시 폴더를 정리하세요.

---

## 5-4. 모델 아키텍처에 따른 FP8 KV 캐시 효과 및 `v0.34.0` 성능 향상

공식 레시피나 옵션을 적용할 때는 **반드시 같은 VM에서 기본값(`base`)을 함께 측정해([`bench/vllm-recipe.sh`](../../bench/vllm-recipe.sh)) 비교**해야 합니다. 같은 `v6e-4`에서도 모델 구조에 따라 결과가 완전히 달랐습니다:

- **`google/gemma-4-31B-it`**: `--kv-cache-dtype=fp8` 적용 시 KV 수용 토큰이 **2배(56,221 → 112,484)** 로 늘어나고, 동시성 64 처리량이 기본값 대비 **+27% 향상**(`vllm-torchtpu 0.34.0`에서는 최대 **1,578.62 tok/s** 달성)되며 평균 TTFT도 절반 수준으로 줄어듭니다.
- **`Qwen/Qwen3.8-27B`**: 하이브리드 선형 어텐션(Gated DeltaNet) 구조라 캐시 슬롯 크기가 선형 상태 크기에 맞춰져 있어 FP8 KV를 켜도 이득이 없고 `auto`(`base`)가 가장 빠릅니다(`v0.34.0` 동시성 64 출력 **2,034.67 tok/s**).

### `vllm-torchtpu 0.29.0 → 0.34.0` 실측 처리량 · 꼬리 지연 안정화 비교 (`Failed requests: 0`)

| 모델 / 구성 | 핵심 지표 | `v0.29.0` | **`v0.34.0`** | 변화 |
|---|---|---:|---:|---|
| **`Qwen/Qwen3-0.6B`** (`v6e-1`, `TP=1`, `bf16`) | `c=32` 출력 처리량 | `2,146.09 tok/s` | **`4,341.38 tok/s`** | **`2.02배 (+102.3%)`** |
| | `c=1` / `c=32` P99 TTFT | `2,972 ms` / `7,151 ms` | **`98.6 ms`** / **`362.6 ms`** | **`-96.7%` / `-94.9%`** |
| **`google/gemma-4-31B-it`** (`v6e-4`, `TP=4`, `fp8` KV) | `c=32` / `c=64` 출력 처리량 | `805.76` / `1,054.56 tok/s` | **`1,159.61`** / **`1,578.62 tok/s`** | **`+43.9%` / `+49.7%`** |
| | `c=1` P99 TTFT / `c=64` P99 TPOT | `2,443 ms` / `66.14 ms` | **`234.4 ms`** / **`39.17 ms`** | **`-90.4%` / `-40.8%`** |
| **`Qwen/Qwen3.8-27B`** (`v6e-4`, `TP=4`, `auto` KV) | `c=32` / `c=64` 출력 처리량 | `1,135.56` / `1,838.80 tok/s` | **`1,420.12`** / **`2,034.67 tok/s`** | **`+25.1%` / `+10.7%`** |
| | `c=1` / `c=32` P99 TTFT | `2,415 ms` / `6,430 ms` | **`157.0 ms`** / **`1,620 ms`** | **`-93.5%` / `-74.8%`** |

---

## 5-5. Antigravity에게 맡기기 (`torchtpu-serving-bench` 스킬)

> **Antigravity에게**:
> `"v6e-4에서 google/gemma-4-31B-it의 기본 설정과 FP8 KV 캐시 설정 처리량을 비교하고 싶어. 예상 소요 시간과 비용을 먼저 계산해 승인받고, 같은 VM에서 bench/vllm-recipe.sh로 공정하게 비교한 뒤 컴파일 캐시까지 버킷에 저장하고 TPU를 꺼 줘. 결과는 runs/에 표로 정리해 줘."`

이제 이 서빙 구성을 활용해 TPU의 진짜 비용 효율이 나오는 수만 건 Spot 배치 처리로 넘어갑니다:

← [이전: 04. TorchTPU로 Diffusers 이미지 생성 및 2배 가속](04-torchtpu-diffusers.md) | [목차](README.md) | **[다음: 06. Spot 대량 처리와 TPU 경제성 →](06-spot-batch-and-economics.md)**
