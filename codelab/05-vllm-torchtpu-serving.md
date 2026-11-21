# 05. vLLM-TorchTPU 대형 모델 서빙과 컴파일 캐시

27B~32B급 대형 언어 모델(bf16 가중치 약 56~62GB)을 높은 동시 처리량으로 서빙할 때는 **`v6e-4`(칩 4개, 총 HBM 128GB)** 와 **`vllm-torchtpu`** 조합을 사용합니다.

이 장에서는 OpenAI 호환 API로 `vllm serve`를 띄워 처리량을 재는 방법과, **재시작할 때마다 7~8분씩 걸리던 XLA 컴파일 시간을 1분대(106초)로 줄이는 컴파일 캐시 + KV 메모리 고정 기법**을 다룹니다.

---

## 5-1. `vllm-torchtpu` 설치 시 꼭 알아야 할 함정 (`0.0.0` 버전 주의)

[`bootstrap/setup.sh`](../bootstrap/setup.sh)에서 `--vllm` 모드는 다음과 같이 하한 버전을 명시해 설치합니다:

```bash
uv pip install torch_tpu huggingface_hub transformers "vllm-torchtpu>=0.29" \
  --extra-index-url https://download.pytorch.org/whl/cpu
```

- **이유**: PyPI의 `vllm-torchtpu`에는 의존성이 비어 있는 `0.0.0` 자리표시(placeholder) 버전이 존재합니다. 버전 하한(`>=0.29`) 없이 설치하면 `torch` 버전 충돌이 났을 때 패키지 리졸버가 조용히 `0.0.0`을 깔아 버리고 설치 성공으로 끝납니다. `bin/tpu-race`가 설치 직후 `vllm.__version__`을 출력해 확인하는 이유입니다.

---

## 5-2. 왜 기본 컴파일 캐시는 재시작해도 다시 컴파일했을까? (KV 99% 고정의 비밀)

vLLM TPU 서버를 처음 띄우면 가중치 로드는 10초 안팎이지만 **그래프 컴파일에 약 450~500초(7~8분)** 가 걸립니다. TPU를 일회용으로 쓰고 지우면 `~/.cache/vllm`도 함께 날아가므로 버킷(`$BUCKET/cache/vllm/`)에 백업해 두어야 합니다.

그런데 단순히 `~/.cache/vllm`만 버킷에서 복원하면 **두 번째 실행에서도 여전히 6분 넘게 재컴파일**되는 현상이 발생합니다:
1. vLLM은 기동 시 현재 남은 HBM을 실시간으로 재서 할당 가능한 KV 캐시 블록 수를 계산합니다.
2. TPU XLA 컴파일 캐시 키(`compiler_hash`)에는 이 **KV 블록 수**가 포함됩니다.
3. 실행할 때마다 OS·런타임 여유 메모리가 수십 MB만 달라져도 KV 블록 수가 바뀌고, 캐시 키가 달라져 전체 재컴파일이 일어납니다!

### 해결책: 가용 HBM의 99%로 KV 메모리 고정 (`~/.cache/vllm/kv-pin/`)
[`bench/vllm-bench.sh`](../bench/vllm-bench.sh)와 [`bench/vllm-batch.sh`](../bench/vllm-batch.sh)는 자동으로 다음을 수행합니다:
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

### ② 저장소 스크립트로 캐시 연동 + 처리량 벤치마크 한 번에 돌리기

```bash
# 1. v6e-4 할당 + vllm 설치 + 버킷에 있던 컴파일 캐시 자동 pull
bin/tpu-race srv v6e-4 --vllm

# 2. 승자 이름·존 지정 (출력된 WIN= / ZONE= 값에 맞게 교체) 후 모델 준비
export TPU=srv-ob ZONE=us-east5-b
ZONE="$ZONE" bin/model-pull "$TPU" google/gemma-4-31B-it

# 3. 벤치 스크립트 전송 및 실행 (단건 생성 2회 + 동시성 1/8/32/64 처리량 측정)
source config/env.sh
gc compute tpus tpu-vm scp bench/vllm-bench.sh "$TPU:~/" --zone="$ZONE"
ZONE="$ZONE" bin/tpu-ssh "$TPU" \
  "CONCS='1 8 32 64' nohup bash ~/vllm-bench.sh google/gemma-4-31B-it 4 8192 --language-model-only --kv-cache-dtype=fp8 > ~/out/run-gemma4.log 2>&1 < /dev/null &"

# 4. 측정 완료 후 결과(~/out)와 새 컴파일 캐시(~/.cache/vllm)를 버킷에 올리고 삭제
ZONE="$ZONE" bin/tpu-down "$TPU"
```

> **주의 1 (실행 중 `vllm` 재실행 금지)**: 서버나 벤치가 돌고 있는 TPU VM 안에서 `vllm serve --help`처럼 `vllm`을 import하는 명령을 치지 마세요. 실행 중인 TPU 디바이스를 건드려 서빙 프로세스가 충돌할 수 있습니다.
> **주의 2 (97GB 부트 디스크 소진)**: Cloud TPU VM 기본 디스크는 약 97GB입니다. 50~60GB 대형 모델 가중치와 이전 모델용 `~/.cache/vllm` 캐시(20GB+)가 겹치면 `[Errno 28] No space left on device`가 날 수 있으므로, 다른 대형 모델로 전환할 때는 `df -h ~`로 여유 공간을 먼저 확인하고 이전 모델용 캐시 폴더를 정리하세요.

---

## 5-4. 모델 아키텍처에 따른 FP8 KV 캐시 효과 차이 (실측 교훈)

공식 레시피나 옵션을 적용할 때는 **반드시 같은 VM에서 기본값(`base`)을 함께 재서([`bench/vllm-recipe.sh`](../bench/vllm-recipe.sh)) 비교**해야 합니다. 같은 `v6e-4`에서도 모델 구조에 따라 결과가 완전히 달랐습니다:

- **`google/gemma-4-31B-it`**: `--kv-cache-dtype=fp8` 적용 시 KV 수용 토큰이 **2배(56,221 → 112,484)** 로 늘어나고, 동시성 64 처리량이 기본값 대비 **+27% 향상**, 평균 TTFT가 `4.0초 → 1.9초`로 절반 단축되었습니다.
- **`Qwen/Qwen3.8-27B`**: 하이브리드 선형 어텐션(Gated DeltaNet) 구조라 캐시 슬롯 크기가 선형 상태 크기에 맞춰져 있어 FP8 KV를 켜도 이득이 없었고 기본 설정(`base`, c=64 약 1,974 tok/s)이 가장 빨랐습니다.

---

## 5-5. Antigravity에게 맡기기 (`torchtpu-serving-bench` 스킬)

> **Antigravity에게**:
> `"v6e-4에서 google/gemma-4-31B-it의 기본 설정과 FP8 KV 캐시 설정 처리량을 비교하고 싶어. 예상 소요 시간과 비용을 먼저 계산해 승인받고, 같은 VM에서 bench/vllm-recipe.sh로 공정하게 비교한 뒤 컴파일 캐시까지 버킷에 저장하고 TPU를 꺼 줘. 결과는 runs/에 표로 정리해 줘."`

이제 이 서빙 구성을 활용해 TPU의 진짜 가성비가 나오는 수만 건 Spot 배치 처리로 넘어갑니다: **[06. Spot 대량 처리와 TPU 경제성 →](06-spot-batch-and-economics.md)**
