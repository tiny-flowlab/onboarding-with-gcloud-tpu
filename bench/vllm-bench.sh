#!/usr/bin/env bash
# TPU VM 안에서 실행한다. ~/models/<모델ID>를 vLLM으로 띄우고, 단건 생성 확인 후 동시성별 처리량을 잰다.
# 결과는 ~/out/<태그>/ 에 남는다(tpu-down이 버킷 results/<TPU이름>/ 으로 올린다).
# 사용: bash vllm-bench.sh <HF모델ID> [TP=칩 수] [최대 길이=8192] [추가 vllm serve 인자...]
#   OUT_TAG=<이름>이면 결과를 ~/out/<이름>/ 에 둔다(같은 모델을 설정별로 잴 때). CONCS="1 8 32 64"로 동시성 목록을 바꾼다.
set -uo pipefail
source ~/venv/bin/activate

model=${1:?HF 모델 ID}; tp=${2:-4}; maxlen=${3:-8192}; shift $(( $# < 3 ? $# : 3 ))
tag=$(basename "$model"); out=~/out/${OUT_TAG:-$tag}; mkdir -p "$out"
path=~/models/$model; port=8000; url=http://127.0.0.1:$port

# KV 메모리 고정(NO_KV_PIN=1이면 끔). TPU 컴파일 캐시 키에 KV 블록 수가 들어가서, 실행마다 HBM 측정이
# 조금만 달라도 전부 다시 컴파일한다(2026-11-02 확인). 같은 모델·인자의 첫 실행에서 잰 값의 99%를
# ~/.cache/vllm/kv-pin/에 남기고(bin/vllm-cache가 버킷에 함께 보관) 다음부터 --kv-cache-memory-bytes로 고정한다.
pin=~/.cache/vllm/kv-pin/$(echo "$model $tp $maxlen $*" | sha1sum | cut -c1-12); pinarg=()
[[ -z ${NO_KV_PIN:-} && $* != *kv-cache-memory-bytes* && -s $pin ]] && pinarg=(--kv-cache-memory-bytes "$(cat "$pin")")

t0=$(date +%s)
vllm serve "$path" --served-model-name "$tag" --tensor-parallel-size "$tp" \
  --max-model-len "$maxlen" --port $port "$@" "${pinarg[@]}" > "$out/serve.log" 2>&1 &
pid=$!
until curl -sf $url/health >/dev/null; do
  kill -0 $pid 2>/dev/null || { echo "serve 종료됨"; tail -40 "$out/serve.log"; exit 1; }
  sleep 5
done
echo "serve 준비: $(( $(date +%s) - t0 ))초" | tee "$out/summary.txt"
grep -m1 -o 'KV cache size: [0-9,]* tokens' "$out/serve.log" | tee -a "$out/summary.txt"
grep -m1 -o 'Maximum concurrency for [0-9,]* tokens per request: [0-9.]*x' "$out/serve.log" | tee -a "$out/summary.txt"
if (( ${#pinarg[@]} )); then echo "KV 고정: ${pinarg[1]} bytes" | tee -a "$out/summary.txt"
elif [[ -z ${NO_KV_PIN:-} && $* != *kv-cache-memory-bytes* ]]; then
  gb=$(grep -m1 -o 'total_hbm_avail_gb=[0-9.]*' "$out/serve.log" | cut -d= -f2)
  [[ -n $gb ]] && mkdir -p "$(dirname "$pin")" && python -c "print(int($gb * 0.99 * (1 << 30)))" > "$pin" \
    && echo "KV 측정 ${gb}GiB → 다음 실행부터 $(cat "$pin") bytes로 고정" | tee -a "$out/summary.txt"
fi

# 단건 생성(생각 모드 끔). 첫 회는 컴파일 포함, 두 번째가 실제 속도.
for i in 0 1; do
  s=$(date +%s.%N)
  curl -s $url/v1/chat/completions -H 'Content-Type: application/json' -d "{
    \"model\": \"$tag\", \"max_tokens\": 256, \"temperature\": 0,
    \"chat_template_kwargs\": {\"enable_thinking\": false},
    \"messages\": [{\"role\": \"user\", \"content\": \"TPU와 GPU의 차이를 한국어로 다섯 문장으로 설명해줘.\"}]}" > "$out/chat$i.json"
  e=$(date +%s.%N)
  n=$(python -c "import json;print(json.load(open('$out/chat$i.json'))['usage']['completion_tokens'])" 2>/dev/null || echo "?")
  echo "chat$i: $(python -c "print(f'{$e - $s:.1f}')")초, 출력 ${n}토큰" | tee -a "$out/summary.txt"
done
python -c "import json;print(json.load(open('$out/chat1.json'))['choices'][0]['message']['content'])" | tee "$out/chat1.txt"

# 처리량: 입력 1024 / 출력 256 무작위 프롬프트, 동시성 1·8·32
for c in ${CONCS:-1 8 32}; do
  vllm bench serve --backend openai-chat --base-url $url --endpoint /v1/chat/completions \
    --model "$tag" --tokenizer "$path" --dataset-name random --random-input-len 1024 --random-output-len 256 \
    --num-prompts $(( c * 4 > 16 ? c * 4 : 16 )) --max-concurrency $c --ignore-eos \
    --save-result --result-dir "$out" --result-filename "bench-c$c.json" > "$out/bench-c$c.log" 2>&1
  grep -E 'Output token throughput|Mean TTFT|Mean TPOT|Failed requests' "$out/bench-c$c.log" | sed "s/^/c=$c /" | tee -a "$out/summary.txt"
done

kill $pid; wait $pid 2>/dev/null
echo "완료: $out"
