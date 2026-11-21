#!/usr/bin/env bash
# TPU VM 안에서 실행한다. MaxDiffusion으로 FLUX.2-klein을 돌려 속도·샘플·편집을 잰다(setup.sh maxdiffusion 이후).
#   1) speed/<해상도>-b<배치>: 한 번 실행(로드 → AOT 컴파일 → 워밍업 → 측정 3회). 로그 끝에 단계별 시간이 찍힌다
#   2) samples/: 대화형 모드에 프롬프트 줄(줄당 4장, '||' 구분)을 넣어 1024×1024로 생성
#   3) edit/<이름>/: 샘플 그림을 참고 이미지로 넣어 편집
# 결과 ~/out/image/ (원본 PNG, gen.log, steps.txt), 미리보기 JPEG ~/out/image/preview/ (로컬로 받는 용도, 1MB 이하)
# 사용: [MD_CONFIG=base_flux2klein_9B.yml] bash image-bench.sh <모델 폴더> [프롬프트 파일=~/image-prompts.txt] [편집 파일=~/image-edits.txt]
set -uo pipefail
model=${1:?모델 폴더 (예: ~/models/black-forest-labs/FLUX.2-klein-4B)}
prompts=${2:-$HOME/image-prompts.txt}; edits=${3:-$HOME/image-edits.txt}
out=~/out/image; py=~/venv-md/bin/python
mkdir -p "$out"; cd ~/maxdiffusion
speed_prompt="A detailed vector illustration of a robotic hummingbird"
# 4장 배치는 기본 attention 블록(block_q 4608)이 칩 내부 작업 메모리(VMEM 32MB)를 넘어 컴파일에 실패한다(1024×1024에서 39MB).
# 블록을 절반(2304, 1024 해상도의 시퀀스 4608을 나눔)으로 줄인 설정을 만들어 배치 4와 편집(참고 이미지로 시퀀스가 2배, 32.35MB)에 쓴다.
# MD_CONFIG로 다른 klein 설정(예: base_flux2klein_9B.yml)을 쓸 수 있다. 생성 스크립트는 klein 전용이다.
cfg=src/maxdiffusion/configs/${MD_CONFIG:-base_flux2klein.yml}; cfg_b4=${cfg%.yml}_bq2304.yml
sed 's/"block_q": 4608/"block_q": 2304/' "$cfg" > "$cfg_b4"

{ git rev-parse HEAD; "$py" -c 'import jax, flax, transformers; print("jax", jax.__version__, "flax", flax.__version__, "transformers", transformers.__version__); print(jax.devices())'
  VIRTUAL_ENV=~/venv-md ~/.local/bin/uv pip freeze 2>/dev/null | grep -iE '^(jax|jaxlib|libtpu|flax|torch|transformers)=' ; } > "$out/versions.txt" 2>&1

# gen <태그> [설정=값...] : 프로세스 전체 시간(콜드 스타트 포함)과 종료 코드를 steps.txt에 남긴다.
# 이미 성공한 태그는 건너뛴다(중간에 멈추고 다시 실행할 때 TPU 시간 절약).
# 배치는 batch_size가 아니라 per_device_batch_size로 준다. batch_size는 per_device × 칩 수로 덮어써진다.
gen() {
  local tag=$1; shift; local d="$out/$tag"
  grep -q "^$tag rc=0 " "$out/steps.txt" 2>/dev/null && { echo "$tag 건너뜀(이미 성공)"; return 0; }
  mkdir -p "$d"
  local t0=$(date +%s)
  "$py" src/maxdiffusion/generate_flux2klein.py "${CFG:-$cfg}" \
    run_name="${tag//\//-}" pretrained_model_name_or_path="$model" jax_cache_dir="$HOME/jax-cache" \
    output_dir="$d/" timing=True "$@" > "$d/gen.log" 2>&1 < "${GEN_STDIN:-/dev/null}"
  local rc=$?
  echo "$tag rc=$rc wall=$(( $(date +%s) - t0 ))s" | tee -a "$out/steps.txt"
  return $rc
}

# 첫 실행이 실패하면 나머지도 같은 이유로 실패할 가능성이 크므로 바로 멈춘다(TPU 켜진 채 헛도는 시간 방지).
gen speed/1024-b1 height=1024 width=1024 per_device_batch_size=1 num_reps=3 prompt="$speed_prompt" \
  || { tail -40 "$out/speed/1024-b1/gen.log"; echo "__IMAGE_BENCH_DONE__ fail"; exit 1; }
CFG=$cfg_b4 gen speed/1024-b4 height=1024 width=1024 per_device_batch_size=4 num_reps=3 prompt="$speed_prompt"
gen speed/512-b1 height=512 width=512 per_device_batch_size=1 num_reps=3 prompt="$speed_prompt"
CFG=$cfg_b4 gen speed/512-b4 height=512 width=512 per_device_batch_size=4 num_reps=3 prompt="$speed_prompt"

cut -f2 "$prompts" > "$out/samples-stdin.txt"
cut -f1 "$prompts" | nl -nrz -w3 > "$out/samples-index.txt"   # 001 photo, 002 illust ... (generated_<번호>_b<0~3>.png)
CFG=$cfg_b4 GEN_STDIN="$out/samples-stdin.txt" gen samples interactive=True height=1024 width=1024 per_device_batch_size=4

while IFS=$'\t' read -r name ref text; do
  [ -n "$name" ] || continue
  CFG=$cfg_b4 gen "edit/$name" height=1024 width=1024 per_device_batch_size=1 num_reps=1 \
    image_paths="['$out/$ref']" prompt="$text" output_name="edited.png"
  cp -f "$out/$ref" "$out/edit/$name/reference.png" 2>/dev/null
done < "$edits"

# 로컬 확인용 미리보기(JPEG, 긴 변 1024, 장당 수백 KB).
"$py" - "$out" <<'EOF'
import pathlib, sys
from PIL import Image
root = pathlib.Path(sys.argv[1])
for p in sorted(root.rglob("*.png")):
    rel = p.relative_to(root)
    if rel.parts[0] == "preview" or (rel.parts[0] == "speed" and "rep_1_" not in p.name and "rep_" in p.name):
        continue
    q = root / "preview" / rel.with_suffix(".jpg")
    q.parent.mkdir(parents=True, exist_ok=True)
    im = Image.open(p).convert("RGB"); im.thumbnail((1024, 1024)); im.save(q, quality=88)
print("preview", sum(1 for _ in (root / "preview").rglob("*.jpg")))
EOF
echo "__IMAGE_BENCH_DONE__ ok"
