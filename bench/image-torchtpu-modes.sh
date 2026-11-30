#!/usr/bin/env bash
# TPU VM 안에서 실행(setup.sh diffusers 이후). TorchTPU 실행 모드 3가지를 같은 프롬프트로 비교하고,
# 가장 빠른 모드로 seed N개를 대량 생성한 뒤 PNG로 복원한다. 각 단계는 새 프로세스, timeout으로 제한, 실패해도 다음으로 간다.
#   (1) encode 1회 → (2) 모드 비교: eager(기본) / fuse(TORCH_TPU_DEFER_AND_FUSE=1) / compile(torch.compile backend="tpu"),
#       각 CMP_SEEDS장(첫 장에 준비·컴파일 포함, 나머지가 안정 속도) → (3) 대량: 가장 빠른 모드로 seed 0..SEEDS-1
#   → (4) decode(float32, 실패하면 bfloat16으로 다시). SEEDS=0이면 비교만 하고 (3)(4)를 생략. fusecompile = fuse + compile
# 사용: [W=1024] [H=1536] [SEEDS=20] [CMP_SEEDS=3] [MODES="eager fuse compile fusecompile"] [CMP_SEC=900] [TOTAL_SEC=3000] \
#       [OUT_DIR=~/out/torchtpu-modes] [PY=~/venv/bin/python] [DEVICE=tpu] [TINY=1] \
#       bash image-torchtpu-modes.sh [Qwen-Image 폴더=~/models/Qwen/Qwen-Image-2.1] [프롬프트 파일=~/prompt.txt]
# 프롬프트 파일 형식은 qwen-image-torchtpu.py와 같다: "<이름><TAB><프롬프트>" 한 줄.
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
M=${1:-$HOME/models/Qwen/Qwen-Image-2.1}; P=${2:-$HOME/prompt.txt}
W=${W:-1024}; H=${H:-1536}; SEEDS=${SEEDS:-20}; CMP_SEEDS=${CMP_SEEDS:-3}; MODES=${MODES:-eager fuse compile}
CMP_SEC=${CMP_SEC:-900}; TOTAL_SEC=${TOTAL_SEC:-3000}; DEV=${DEVICE:-tpu}; py=${PY:-$HOME/venv/bin/python}
OUT=${OUT_DIR:-$HOME/out/torchtpu-modes}; mkdir -p "$OUT"; : > "$OUT/summary.txt"
start=$(date +%s)
left() { echo $(( TOTAL_SEC - ($(date +%s) - start) )); }
cap() { local l; l=$(left); echo $(( l < $1 ? l : $1 )); }
log() { echo "$*" | tee -a "$OUT/summary.txt"; }
step() {   # step <이름> <제한초> <명령...>
  local name=$1 lim=$2; shift 2
  if [ "$lim" -le 30 ]; then log "$name 건너뜀(남은 예산 ${lim}초)"; return 1; fi
  local t0; t0=$(date +%s)
  timeout "$lim" "$@" > "$OUT/$name.log" 2>&1; local rc=$?
  log "$name rc=$rc wall=$(( $(date +%s) - t0 ))s limit=${lim}s"
  [ $rc -ne 0 ] && grep -v "Warning\|warn" "$OUT/$name.log" | tail -n 6 | sed 's/^/    /' | tee -a "$OUT/summary.txt"
  return $rc
}
common=("$M" "$P" --device "$DEV" --width "$W" --height "$H" --steps "${STEPS:-40}")
[ "${TINY:-0}" = 1 ] && common+=(--tiny)
log "시작 $(date +%T) W=$W H=$H SEEDS=$SEEDS CMP_SEEDS=$CMP_SEEDS MODES=$MODES"

# (1) 인코딩 1회. 모드별 폴더에 embeds.pt를 복사해 쓴다.
mkdir -p "$OUT/enc"
step encode "$(cap 600)" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$OUT/enc" --mode staged --phase encode \
  || { log "__TORCHTPU_MODES_DONE__ 인코딩 실패"; exit 1; }

# (2) 모드 비교: 모드마다 CMP_SEEDS장. 안정 속도 = 첫 장을 뺀 평균.
best=""; best_sec=999999
for m in $MODES; do
  d="$OUT/cmp-$m"; mkdir -p "$d"; cp "$OUT/enc/embeds.pt" "$d/"
  extra=(); envs=()
  [ "$m" = fuse ] && envs=(env TORCH_TPU_DEFER_AND_FUSE=1)
  [ "$m" = compile ] && extra=(--compile)
  [ "$m" = fusecompile ] && { envs=(env TORCH_TPU_DEFER_AND_FUSE=1); extra=(--compile); }
  step "cmp-$m" "$(cap "$CMP_SEC")" "${envs[@]}" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$d" \
    --mode staged --phase latent --seeds "$CMP_SEEDS" --rounds 1 --budget-sec 100000 "${extra[@]}"
  s=$("$py" - "$d/timing.jsonl" <<'EOF'
import json, os, sys
if not os.path.exists(sys.argv[1]):
    sys.exit(0)
xs = [json.loads(l) for l in open(sys.argv[1]) if '"event": "latent"' in l]
t = [x["total_sec"] for x in xs]
if len(t) >= 2: print(f"{sum(t[1:]) / len(t[1:]):.2f} {t[0]:.2f} {len(t)}")
elif t: print(f"{t[0]:.2f} {t[0]:.2f} 1")
EOF
  )
  if [ -n "$s" ]; then
    read -r steady first n <<<"$s"
    log "  모드 $m: 첫 장 ${first}초(준비 포함), 안정 ${steady}초/장, ${n}장"
    if awk "BEGIN{exit !($steady < $best_sec)}"; then best=$m; best_sec=$steady; fi
  else
    log "  모드 $m: 결과 없음"
  fi
done
[ -z "$best" ] && { log "__TORCHTPU_MODES_DONE__ 모든 모드 실패"; exit 1; }
log "가장 빠른 모드: $best (${best_sec}초/장)"
if [ "$SEEDS" -le 0 ]; then log "__TORCHTPU_MODES_DONE__ 총 $(( $(date +%s) - start ))초, 모드 $best (SEEDS=0: 대량·복원 생략)"; exit 0; fi

# (3) 대량: 가장 빠른 모드로 seed 0..SEEDS-1
d="$OUT/mass"; mkdir -p "$d"; cp "$OUT/enc/embeds.pt" "$d/"
extra=(); envs=()
[ "$best" = fuse ] && envs=(env TORCH_TPU_DEFER_AND_FUSE=1)
[ "$best" = compile ] && extra=(--compile)
[ "$best" = fusecompile ] && { envs=(env TORCH_TPU_DEFER_AND_FUSE=1); extra=(--compile); }
lim=$(( $(left) - 420 ))   # 복원·업로드 여유 7분
step mass "$lim" "${envs[@]}" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$d" \
  --mode staged --phase latent --seeds "$SEEDS" --rounds 1 --budget-sec $(( lim - 240 )) "${extra[@]}"
"$py" - "$d/timing.jsonl" <<'EOF' | tee -a "$OUT/summary.txt"
import json, os, sys
if not os.path.exists(sys.argv[1]):
    sys.exit(0)
xs = [json.loads(l) for l in open(sys.argv[1]) if '"event": "latent"' in l]
t = [x["total_sec"] for x in xs]
if t:
    st = t[1:] or t
    m = sum(st) / len(st)
    print(f"  대량: {len(t)}장, 첫 장 {t[0]:.2f}초, 이후 평균 {m:.2f}초/장, 시간당 약 {3600 / m:.0f}장, 생성 합계 {sum(t):.0f}초")
EOF

# (4) 복원: float32, 실패하면 bfloat16
if ! step decode "$(cap 900)" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$d" --mode staged --phase decode; then
  log "float32 복원 실패 → bfloat16으로 다시"
  step decode-bf16 "$(cap 900)" "$py" "$D/qwen-image-torchtpu.py" "${common[@]}" "$d" --mode staged --phase decode --vae-dtype bfloat16
fi
log "__TORCHTPU_MODES_DONE__ 총 $(( $(date +%s) - start ))초, 모드 $best"
