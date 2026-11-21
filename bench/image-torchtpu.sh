#!/usr/bin/env bash
# TPU VM 안에서 실행한다(bin/tpu-ssh로 호출, setup.sh diffusers 이후). TorchTPU로 Qwen-Image 2.1을 돌려 속도를 잰다.
# 단계(각각 새 프로세스, timeout으로 제한, 실패해도 다음 단계로 간다):
#   (a) hf-device-map-tpu.py : Qwen3-0.6B를 device_map="tpu" → 실패 시 .to("tpu")로 시험
#   (b) offload              : 공식 가이드 방식(enable_model_cpu_offload)으로 3장(OFFLOAD_SEC 이내)
#   (c) staged encode → latent → decode : 처리량 경로. latent는 남은 시간에서 정리 여유(RESERVE_SEC)를 뺀 만큼 돈다
# 전체 예산은 TOTAL_SEC(기본 1200초). 결과 ~/out/torchtpu-image/<단계>/, 로그 <단계>.log, 요약 summary.txt.
# 사용: [OUT_DIR=~/out/torchtpu-image] [PY=~/venv/bin/python] [TOTAL_SEC=1200] [SKIP_OFFLOAD=1] [DEFER_AND_FUSE=1] [COMPILE=1] [DEVICE=tpu] [TINY=1] \
#       bash image-torchtpu.sh [Qwen-Image 폴더=~/models/Qwen/Qwen-Image-2.1] [프롬프트=~/image-prompts.txt] [Qwen3 폴더=~/models/Qwen/Qwen3-0.6B]
#   DEFER_AND_FUSE=1 : latent 단계에만 TORCH_TPU_DEFER_AND_FUSE=1(optimized eager) 적용
#   COMPILE=1        : offload·latent 단계의 transformer 컴파일(backend="tpu")을 켠다(기본 끔)
#   DEVICE=cpu TINY=1 : 로컬 연기 시험(무작위 축소 모델, 실제 가중치 없이 흐름만 확인)
# 모델 파일은 bin/model-pull로 버킷에서 받아 두는 것을 전제로 한다(TPU VM 안에서만 받는다).
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
M=${1:-$HOME/models/Qwen/Qwen-Image-2.1}
PROMPTS=${2:-$HOME/image-prompts.txt}
QWEN3=${3:-$HOME/models/Qwen/Qwen3-0.6B}
TOTAL_SEC=${TOTAL_SEC:-1200}; OFFLOAD_SEC=${OFFLOAD_SEC:-480}; RESERVE_SEC=${RESERVE_SEC:-240}
DEV=${DEVICE:-tpu}; py=${PY:-$HOME/venv/bin/python}
OUT=${OUT_DIR:-$HOME/out/torchtpu-image}; mkdir -p "$OUT"; : > "$OUT/summary.txt"
start=$(date +%s)

# left: 남은 전체 예산(초). cap <상한>: 남은 시간과 상한 중 작은 값(0 이하면 단계를 건너뛴다).
left() { echo $(( TOTAL_SEC - ($(date +%s) - start) )); }
cap() { local l; l=$(left); echo $(( l < $1 ? l : $1 )); }

# step <이름> <제한초> <명령...>: 로그를 남기고 종료 코드·걸린 시간을 summary에 한 줄 남긴다.
step() {
  local name=$1 lim=$2; shift 2
  if [ "$lim" -le 30 ]; then echo "$name 건너뜀(남은 예산 ${lim}초)" | tee -a "$OUT/summary.txt"; return 0; fi
  local t0; t0=$(date +%s)
  timeout "$lim" "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "$name rc=$rc wall=$(( $(date +%s) - t0 ))s limit=${lim}s" | tee -a "$OUT/summary.txt"
  [ $rc -ne 0 ] && grep -v "Warning\|warn" "$OUT/$name.log" | tail -n 6 | sed 's/^/    /' | tee -a "$OUT/summary.txt"
  return 0
}

# (a) Qwen3-0.6B: device_map="tpu" 시험(공식 문서 없음). 결과 json에 방식과 오류가 남는다.
if [ "${TINY:-0}" = 1 ]; then
  step hf-device-map "$(cap 600)" "$py" "$D/hf-device-map-tpu.py" - "$OUT/hf-device-map" --tiny --device "$DEV"
else
  step hf-device-map "$(cap 600)" "$py" "$D/hf-device-map-tpu.py" "$QWEN3" "$OUT/hf-device-map" --device "$DEV"
fi

# 공통 옵션(단계마다 출력 폴더를 따로 준다). 로컬 시험(tiny)은 축소 모델이라 흐름만 본다.
common=("$M" "$PROMPTS" --device "$DEV" --res "${RES:-1024}" --steps "${STEPS:-40}")
[ "${TINY:-0}" = 1 ] && common+=(--tiny)
[ "${COMPILE:-0}" = 1 ] && common+=(--compile)

# (b) 공식 가이드(offload) 3장. 칩 메모리 한계 때문에 이미지마다 가중치를 옮기는 기준선이다.
if [ "${SKIP_OFFLOAD:-0}" != 1 ]; then
  step offload "$(cap "$OFFLOAD_SEC")" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$OUT/offload" \
    --mode offload --limit 3
fi

# (c) staged: encode → latent → decode. 각 단계는 새 프로세스로, 자기 구성요소만 칩에 올린다.
# 세 단계가 같은 폴더($OUT/staged)를 쓴다: encode가 embeds.pt를, latent가 *.latent.pt를 남기고 decode가 읽는다.
step staged-encode "$(cap 300)" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$OUT/staged" \
  --mode staged --phase encode

# latent: 프로세스 제한 = 남은 시간 - 정리 여유(RESERVE_SEC), 생성 예산 = 프로세스 제한 - 모델 적재 여유(300초).
lat_lim=$(( $(left) - RESERVE_SEC ))
lat_budget=$(( lat_lim - 300 ))
if [ "$lat_budget" -gt 60 ]; then
  if [ "${DEFER_AND_FUSE:-0}" = 1 ]; then export TORCH_TPU_DEFER_AND_FUSE=1; fi
  step staged-latent "$lat_lim" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$OUT/staged" \
    --mode staged --phase latent --budget-sec "$lat_budget" --rounds "${ROUNDS:-3}"
  unset TORCH_TPU_DEFER_AND_FUSE
else
  echo "staged-latent 건너뜀(생성 예산 ${lat_budget}초 부족)" | tee -a "$OUT/summary.txt"
fi

step staged-decode "$(cap 600)" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$OUT/staged" \
  --mode staged --phase decode

echo "__TORCHTPU_IMAGE_DONE__ 총 $(( $(date +%s) - start ))초" | tee -a "$OUT/summary.txt"
