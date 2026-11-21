#!/usr/bin/env bash
# TPU VM 안에서 실행한다. tpu-recipes(Trillium, vLLM-TorchTPU 0.29.0 레시피: Qwen3.5-35B-A3B·Gemma4-26B·Qwen3-32B)의
# 서빙 설정을 v6e-4(TP=4)에 맞춰 적용하고, 모델 × 설정마다 vllm-bench.sh를 차례로 돌린다.
#   설정 fp8  = 레시피 그대로(--kv-cache-dtype=fp8)
#   설정 auto = 레시피에서 KV 캐시만 기본값(bf16) → FP8 KV의 효과만 분리
#   설정 base = 지난 측정(2026-11-02 v6e-4)과 같은 기본값(--language-model-only만) → 같은 VM에서 기준 재측정
# 결과: ~/out/<모델>-<설정>/ (summary.txt, bench-c*.json, serve.log), 전체 진행은 ~/out/recipe-summary.txt
# 사용: bash vllm-recipe.sh "<HF모델ID> ..." "fp8 auto [base]"
set -uo pipefail
models=${1:?HF 모델 ID 목록}; configs=${2:-fp8 auto}
bench=${VLLM_BENCH:-$HOME/vllm-bench.sh}
sum=~/out/recipe-summary.txt; mkdir -p ~/out

# 레시피 공통(서버 yaml의 vllm serve 인자). --max-model-len은 지난 측정과 같게 8192로 둔다(레시피는 9216~16384).
recipe=(--attention-backend=CUSTOM --gpu-memory-utilization=0.90 --block-size=256
        --max-num-seqs=64 --max-num-batched-tokens=8192 --async-scheduling --no-enable-prefix-caching)
# 레시피 환경변수(base에서는 쓰지 않는다)
recipe_env=(TPU_EVICT_WEIGHTS_PAGE_CACHE=1 TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
            TORCHINDUCTOR_AUTOGRAD_CACHE=0 VLLM_PLUGINS=torchtpu VLLM_ENGINE_READY_TIMEOUT_S=3600)
export CONCS=${CONCS:-1 8 32 64}

for model in $models; do
  name=$(basename "$model")
  for cfg in $configs; do
    args=(--language-model-only); envs=()
    case $cfg in
      fp8)  args+=("${recipe[@]}" --kv-cache-dtype=fp8); envs=("${recipe_env[@]}") ;;
      auto) args+=("${recipe[@]}" --kv-cache-dtype=auto); envs=("${recipe_env[@]}") ;;
      base) ;;
      *) echo "알 수 없는 설정: $cfg" | tee -a "$sum"; continue ;;
    esac
    # Gemma4 레시피는 텍스트 전용 클래스로 띄운다. 실패하면 이 인자 없이 한 번 더 시도한다.
    gemma_override=()
    [[ $model == google/gemma-4* && $cfg != base && -z ${override_failed:-} ]] && gemma_override=(--hf-overrides '{"architectures": ["Gemma4ForCausalLM"]}')

    tag=$name-$cfg; s=$(date +%s)
    echo "== $tag 시작 $(date +%T)" | tee -a "$sum"
    env "${envs[@]}" OUT_TAG=$tag bash "$bench" "$model" 4 8192 "${args[@]}" "${gemma_override[@]}"
    rc=$?
    if (( rc != 0 )) && (( ${#gemma_override[@]} )); then
      echo "$tag: --hf-overrides로 실패(rc=$rc), 인자 없이 재시도" | tee -a "$sum"
      override_failed=1
      [[ -d ~/out/$tag ]] && mv ~/out/$tag ~/out/$tag-override-failed
      env "${envs[@]}" OUT_TAG=$tag bash "$bench" "$model" 4 8192 "${args[@]}"
      rc=$?
    fi
    echo "== $tag 끝 rc=$rc, $(( $(date +%s) - s ))초" | tee -a "$sum"
    [[ -f ~/out/$tag/summary.txt ]] && sed "s/^/  /" ~/out/$tag/summary.txt >> "$sum"
    sleep "${GAP:-15}"  # 서버 프로세스가 TPU를 놓을 시간
  done
done
echo "__RECIPE_DONE__" | tee -a "$sum"
