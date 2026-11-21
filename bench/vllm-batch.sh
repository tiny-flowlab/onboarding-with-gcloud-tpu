#!/usr/bin/env bash
# TPU VM 안에서 실행한다. 버킷 jobs/<작업>/input.jsonl을 ~/models/<모델ID>로 처리하고,
# 결과를 jobs/<작업>/out/<이번 실행>.jsonl로 SYNC_SEC마다 올린다. 이미 버킷 out/에 있는 id는 건너뛴다.
# 끝나면 ~/jobs/<작업>/status에 "__BATCH_DONE__ rc=<코드>"를 쓴다(rc=0 전부 성공, 2 일부 실패, 그 외 서버 문제).
# 사용: bash vllm-batch.sh <작업이름> <HF모델ID> [TP=칩 수] [최대 길이=8192] [추가 vllm serve 인자...]
#   환경변수: BUCKET(필수, bin/tpu-batch가 넘김), CONCURRENCY(기본 64), SYNC_SEC(기본 60)
set -uo pipefail
source ~/venv/bin/activate

job=${1:?작업 이름}; model=${2:?HF 모델 ID}; tp=${3:-4}; maxlen=${4:-8192}; shift $(( $# < 4 ? $# : 4 ))
B=${BUCKET:?BUCKET}/jobs/$job; w=~/jobs/$job; mkdir -p "$w/done"; rm -f "$w/status"
tag=$(basename "$model"); port=8000; url=http://127.0.0.1:$port
shard=out-$(hostname)-$(date +%Y%m%d-%H%M%S).jsonl
finish() { echo "__BATCH_DONE__ rc=$1" | tee "$w/status"; exit "$1"; }

gcloud storage cp "$B/input.jsonl" "$w/input.jsonl" >/dev/null 2>&1 || { echo "입력 없음: $B/input.jsonl"; finish 3; }
gcloud storage rsync "$B/out" "$w/done" >/dev/null 2>&1 || true   # 처음이면 out/이 없다

# KV 메모리 고정: vllm-bench.sh와 같은 규칙·같은 파일(같은 모델·인자면 측정값을 함께 쓴다). 이유는 그쪽 주석 참고.
pin=~/.cache/vllm/kv-pin/$(echo "$model $tp $maxlen $*" | sha1sum | cut -c1-12); pinarg=()
[[ -z ${NO_KV_PIN:-} && $* != *kv-cache-memory-bytes* && -s $pin ]] && pinarg=(--kv-cache-memory-bytes "$(cat "$pin")")

t0=$(date +%s)
vllm serve ~/models/"$model" --served-model-name "$tag" --tensor-parallel-size "$tp" \
  --max-model-len "$maxlen" --port $port "$@" "${pinarg[@]}" > "$w/serve.log" 2>&1 &
spid=$!
until curl -sf $url/health >/dev/null; do
  kill -0 $spid 2>/dev/null || { echo "serve 종료됨"; tail -30 "$w/serve.log"; gcloud storage cp "$w/serve.log" "$B/logs/serve-$shard.log" >/dev/null 2>&1; finish 4; }
  sleep 5
done
echo "serve 준비: $(( $(date +%s) - t0 ))초 (KV 고정: ${pinarg[1]:-없음})"
if [[ ${#pinarg[@]} -eq 0 && -z ${NO_KV_PIN:-} && $* != *kv-cache-memory-bytes* ]]; then
  gb=$(grep -m1 -o 'total_hbm_avail_gb=[0-9.]*' "$w/serve.log" | cut -d= -f2)
  [[ -n $gb ]] && mkdir -p "$(dirname "$pin")" && python -c "print(int($gb * 0.99 * (1 << 30)))" > "$pin"
fi
# Spot이 회수되면 tpu-down의 캐시 올리기가 실행되지 않는다. 서버가 준비된 지금(컴파일·KV 고정값이 다 생김) 바로 올려
# 다시 요청한 TPU가 컴파일을 건너뛰게 한다. 경로 규칙은 bin/vllm-cache와 같다. ACCEL은 bin/tpu-batch가 넘긴다.
if [[ -n ${ACCEL:-} ]]; then
  cver=$(python -c 'import importlib.metadata as m; print(m.version("vllm-torchtpu"))' 2>/dev/null)
  [[ -n $cver ]] && ( gcloud storage rsync -r ~/.cache/vllm "${BUCKET}/cache/vllm/${ACCEL}-vllm${cver}" >/dev/null 2>&1 \
    && echo "컴파일 캐시 올림: cache/vllm/${ACCEL}-vllm${cver} ($(du -sh ~/.cache/vllm | cut -f1))" \
    || echo "경고: 컴파일 캐시 올리기 실패" ) &
fi

python ~/vllm-batch.py --input "$w/input.jsonl" --done "$w/done" --out "$w/done/$shard" \
  --url $url --model "$tag" --concurrency "${CONCURRENCY:-64}" &
rpid=$!
sync_out() {
  for f in "$w/done/$shard" "$w/done/${shard%.jsonl}.errors.jsonl"; do
    [ -f "$f" ] && gcloud storage cp "$f" "$B/out/$(basename "$f")" >/dev/null 2>&1
  done
}
n=0  # 처리기가 끝나면 5초 안에 알아채고, 그동안은 SYNC_SEC마다 올린다
while kill -0 $rpid 2>/dev/null; do
  sleep 5; n=$(( n + 5 ))
  (( n >= ${SYNC_SEC:-60} )) && { sync_out; n=0; }
done
wait $rpid; rc=$?
sync_out
kill $spid; wait $spid 2>/dev/null
gcloud storage cp "$w/serve.log" "$B/logs/serve-$shard.log" >/dev/null 2>&1
finish $rc
