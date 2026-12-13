#!/usr/bin/env bash
# TPU VM 안에서 실행하는 초기 설치. bin/tpu-setup이 모든 worker에서 부른다. 다시 실행해도 안전하다.
# 출처: uv(astral.sh 공식 설치 스크립트), torch_tpu·vllm-torchtpu(PyPI) + torch CPU 빌드(download.pytorch.org),
#       maxdiffusion 모드는 github.com/AI-Hypercomputer/maxdiffusion(고정 커밋) + jax[tpu](PyPI, jax-releases)
#       torchax 모드는 diffusers·torchax(PyPI, google/torchax) + jax[tpu]
#       diffusers 모드는 기본 설치 + diffusers==0.42.1·accelerate·torchvision(PyPI, TorchTPU로 Qwen-Image 실행)
# 사용: bash setup.sh [vllm|maxdiffusion|torchax|diffusers]
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

[ -d ~/venv ] || uv venv --python 3.12 ~/venv
source ~/venv/bin/activate
grep -q 'venv/bin/activate' ~/.bashrc || echo 'source ~/venv/bin/activate' >> ~/.bashrc

if [ "${1:-}" = maxdiffusion ]; then
  # 이미지 생성(JAX). torch_tpu와 libtpu가 섞이지 않게 별도 venv ~/venv-md를 쓰고, ~/venv에는 model-pull용 hf CLI만 둔다.
  # 설치 순서는 maxdiffusion 저장소 setup.sh(stable, tpu)와 같다. 커밋을 고정해 의존성 해결 결과가 TPU 밖 사전 점검과 같게 한다.
  MD_REV=c035f6b2aa08892167df30f45b79c596295ed521   # 2026-10-27, FLUX.2-klein 지원
  uv pip install huggingface_hub
  [ -d ~/maxdiffusion ] || git clone -q https://github.com/AI-Hypercomputer/maxdiffusion ~/maxdiffusion
  git -C ~/maxdiffusion fetch -q --depth 1 origin "$MD_REV" && git -C ~/maxdiffusion checkout -q "$MD_REV"
  [ -d ~/venv-md ] || uv venv --python 3.12 ~/venv-md
  cd ~/maxdiffusion
  VIRTUAL_ENV=~/venv-md uv pip install --resolution=lowest \
    -r dependencies/requirements/generated_requirements/requirements.txt \
    -r src/install_maxdiffusion_extra_deps/extra_deps_from_github.txt \
    'jax[tpu]>0.4' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
  VIRTUAL_ENV=~/venv-md uv pip install --no-deps -e .
  mkdir -p ~/out ~/models ~/jax-cache
  ~/venv-md/bin/python -c 'import jax, maxdiffusion; d = jax.devices(); print("TPU OK:", len(d), d[0].device_kind, "jax", jax.__version__)'
  exit 0
fi

if [ "${1:-}" = torchax ]; then
  # PyTorch(diffusers) 모델을 torchax로 JAX 위에서 실행(MaxDiffusion이 지원하지 않는 모델용). 별도 venv ~/venv-tx.
  # torchax 0.0.13은 torch 2.10이 필요하다(2.15에서 import 실패, 2026-11-02 확인).
  uv pip install huggingface_hub
  [ -d ~/venv-tx ] || uv venv --python 3.12 ~/venv-tx
  VIRTUAL_ENV=~/venv-tx uv pip install "torch==2.10.*" "torchvision==0.25.*" "diffusers==0.42.1" transformers accelerate "torchax==0.0.13" \
    'jax[tpu]' -f https://storage.googleapis.com/jax-releases/libtpu_releases.html \
    --extra-index-url https://download.pytorch.org/whl/cpu
  mkdir -p ~/out ~/models ~/jax-cache
  ~/venv-tx/bin/python -c 'import jax, torch, torchax, diffusers; d = jax.devices(); print("TPU OK:", len(d), d[0].device_kind, "jax", jax.__version__, "torch", torch.__version__, "diffusers", diffusers.__version__)'
  exit 0
fi

# extra-index-url이 없으면 CUDA용 torch가 설치된다(TorchTPU README).
# --index-strategy unsafe-best-match: pytorch CPU 인덱스의 구버전 requests(2.28.1)가
# PyPI 최신 requests(>=2.33.0)를 가려 vllm-torchtpu>=0.32가 탈락하는 문제를 막는다(2026-12-12).
pkgs=(torch_tpu huggingface_hub transformers accelerate)
# vllm-torchtpu에는 0.0.0 자리표시 버전이 있고, 하한으로 0.34 이상(vLLM 0.34 기반)을 고정한다.
[ "${1:-}" = vllm ] && pkgs+=("vllm-torchtpu>=0.34")
# diffusers 모드: Qwen-Image 2.1을 TorchTPU로 돌린다(bench/qwen-image-torchtpu.py). torchvision은 같은 설치 명령에 넣어
# torch_tpu가 고정한 torch와 맞는 버전을 uv가 고르게 한다.
[ "${1:-}" = diffusers ] && pkgs+=("diffusers==0.42.1" torchvision)
uv pip install --index-strategy unsafe-best-match "${pkgs[@]}" --extra-index-url https://download.pytorch.org/whl/cpu

mkdir -p ~/out ~/models
python - "${1:-}" <<'EOF'
import importlib.metadata as m
import sys
import torch
x = torch.ones((2, 2), device="tpu")
print("TPU OK:", x.device, (x @ x).cpu().sum().item())
def pkg_ver(name):
    try:
        return m.version(name)
    except Exception:
        return "none"
print("versions:", "torch", torch.__version__, "torch_tpu", pkg_ver("torch-tpu"),
      "libtpu", pkg_ver("libtpu"), "transformers", pkg_ver("transformers"),
      "accelerate", pkg_ver("accelerate"))
if sys.argv[1] == "diffusers":
    import diffusers, torchvision
    print("diffusers", diffusers.__version__, "torchvision", torchvision.__version__)
elif sys.argv[1] == "vllm":
    ver = m.version("vllm-torchtpu")
    if ver == "0.0.0":
        raise RuntimeError("vllm-torchtpu 자리표시 버전(0.0.0)이 설치되었습니다. torch/의존성 충돌을 확인하세요.")
    print("vllm-torchtpu", ver, "vllm-torchtpu-core", pkg_ver("vllm-torchtpu-core"))
EOF
