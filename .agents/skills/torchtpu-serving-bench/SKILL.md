---
name: torchtpu-serving-bench
description: >-
  TorchTPU 기반 언어 모델(Transformers 및 vLLM-TorchTPU) 로드, 컴파일 캐시 재사용,
  동시성별 처리량 측정(vllm-bench.sh), 추론 on/off 프롬프트 품질·속도 비교(vllm-prompt.sh),
  Spot 회수 복구형 대량 배치 처리(bin/tpu-batch)를 수행하고 runs/에 정리할 때 사용한다.
  예: "Qwen3-0.6B TorchTPU로 올려봐", "v6e-4에서 Gemma 4 vLLM 처리량 재줘", "1만 건 배치 돌려줘".
---

# TorchTPU 언어 모델 로드·vLLM 서빙·배치 런북 (torchtpu-serving-bench)

TPU 할당·종료 및 안전 수칙은 `tpu-lifecycle` 스킬과 동일하며, 이 문서는 TorchTPU 언어 모델 실행과 vLLM 최적화 절차를 다룬다.

## 1. 사전 검증 (TPU 켜기 전, 비용 $0)
1. **최신 공식 모델 및 크기 확인**:
   - `curl -s "https://huggingface.co/api/models/<조직>/<모델>"`로 `safetensors.total`(×2 ≈ bf16 바이트), `gated`, `config.architectures`를 확인한다.
   - v6e 칩당 HBM 32GB 기준 가중치 + KV 캐시 여유를 계산한다(예: 27B~31B bf16 약 56~62GB → `v6e-4` TP=4 적합).
2. **로컬 CPU 연기 시험 (스크립트 수정 시 필수)**:
   - `python3 bench/hf-device-map-tpu.py - /tmp/hf-smoke --tiny --device cpu`로 코드·인자 오류를 먼저 잡는다.
3. **추론 모드(Thinking) 템플릿 확인 (`vllm-prompt.sh` 사용 시)**:
   - HF 저장소의 `chat_template.jinja`에서 `enable_thinking`, `reasoning_effort` 지원 값과 vLLM `--reasoning-parser` 이름을 확인한다(예: Qwen3.8은 `low`/`medium`/`xhigh`만 있고 `high`를 넣으면 오류 발생).

## 2. 경로 A — Transformers 직접 로드 (`device="tpu"` / `device_map="tpu"`)
작은 모델 입문이나 단일 칩 추론 확인에 사용한다(`bootstrap/setup.sh` 기본 설치).
1. `ZONE=.. bin/tpu-up <이름> v6e-1` (또는 `tpu-race`)
2. `ZONE=.. bin/model-pull <이름> Qwen/Qwen3-0.6B`
3. `bench/hf-device-map-tpu.py`를 복사해 실행:
   ```bash
   source config/env.sh
   gc compute tpus tpu-vm scp bench/hf-device-map-tpu.py "$TPU:~/" --zone="$ZONE"
   ZONE="$ZONE" bin/tpu-ssh "$TPU" "~/venv/bin/python ~/hf-device-map-tpu.py ~/models/Qwen/Qwen3-0.6B ~/out/hf-check"
   ```
4. 첫 번째 생성(그래프 컴파일 포함)과 두 번째 생성(순수 실행 시간) 차이를 확인한다.

## 3. 경로 B — vLLM-TorchTPU 고성능 서빙 및 벤치마크 (`--vllm`)
1. `bin/tpu-race <접두어> v6e-4 --vllm`으로 기동(`tpu-setup`이 버킷의 기존 컴파일 캐시를 자동 pull).
2. **컴파일 캐시와 KV 메모리 고정 원리 숙지**:
   - vLLM TPU 서버 준비 시간(보통 6~8분)의 대부분은 XLA 컴파일이다.
   - TPU 캐시 키에는 **할당 가능한 KV 블록 수**가 포함되므로, 실행마다 여유 HBM 측정값이 조금만 흔들려도 전체 재컴파일이 일어난다.
   - `bench/vllm-bench.sh`와 `bench/vllm-batch.sh`는 첫 실행의 가용 HBM 99% 바이트 값을 `~/.cache/vllm/kv-pin/`에 기록해 두 번째 실행부터 `--kv-cache-memory-bytes`로 고정한다(재준비 시간 약 460초 → 106초로 단축).
   - 같은 모델은 `--max-model-len` 등 서빙 인자를 일관되게 유지해야 캐시가 재사용된다.
3. **처리량 측정 (`bench/vllm-bench.sh`)**:
   ```bash
   gc compute tpus tpu-vm scp bench/vllm-bench.sh "$TPU:~/" --zone="$ZONE"
   ZONE="$ZONE" bin/tpu-ssh "$TPU" "nohup bash ~/vllm-bench.sh <HF모델ID> 4 8192 --language-model-only > ~/out/run-bench.log 2>&1 < /dev/null &"
   ```
   - FP8 KV 캐시(`--kv-cache-dtype=fp8`) 비교 시 반드시 **같은 VM에서 기본값(base)을 함께 측정**해 비교한다(`bench/vllm-recipe.sh` 활용). 예: Gemma 4 31B는 FP8 KV로 동시성 64 처리량 +27% 향상, Qwen3.8-27B는 하이브리드 선형 어텐션 구조상 이득 없음.
   - 측정 중 같은 VM에서 `vllm serve --help` 등 `vllm`을 import하는 명령을 실행하지 않는다(실행 중 TPU 디바이스 충돌 위험).
4. **프롬프트 추론 비교 (`bench/vllm-prompt.sh`)**:
   - 사용자 프롬프트 원문을 수정하지 않고 `bench/<이름>-prompt.txt`로 올려 추론 끔/켬 본문·토큰 속도·TTFT를 수집한다.

## 4. 경로 C — Spot 회수 자동 복구 대량 처리 (`bin/tpu-batch`)
수천~수만 건 요약·분류처럼 TPU 가성비가 극대화되는 작업에 사용한다.
1. 입력 파일을 `{"id": "...", "messages": [...]}` 형식 JSONL로 만들어 `$BUCKET/jobs/<작업명>/input.jsonl`에 올린다.
2. 첫 5분 실측 건/초 속도로 전체 예상 시간과 비용을 재계산해 안내할 계획을 세운다.
3. 실행:
   ```bash
   MAXLEN=16384 CONCURRENCY=64 bin/tpu-batch <작업명> <HF모델ID> v6e-4 --any -- --language-model-only --kv-cache-dtype=fp8
   ```
   - 서버 준비 직후 컴파일 캐시를 즉시 버킷에 push하므로 중간에 Spot 회수가 발생해도 다음 VM이 빠르게 이어받으며, 이미 `$BUCKET/jobs/<작업명>/out/`에 기록된 ID는 건너뛰어 중복 없이 남은 건만 처리한다.

## 5. 정리 및 `runs/` 기록
1. `ZONE="$ZONE" bin/tpu-down "$TPU"` 및 `bin/check-clean` 0건 확인.
2. `bin/results-pull "$TPU" <YYYY-MM-DD>-<요약>`으로 요약 결과를 받고 `runs/<실행이름>/README.md`에 구성·켜진 시간·추정 비용·버전·처리량/품질 비교표를 남긴다.
