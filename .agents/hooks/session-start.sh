#!/usr/bin/env bash
# SessionStart 훅: 세션 시작 시 .env 준비 상태와 핵심 비용 원칙을 빠르게 주입합니다(네트워크 호출 없음).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cat >/dev/null || true

python3 - "$ROOT_DIR" <<'PY'
import json, os, shlex, sys

root = sys.argv[1]
env_path = os.path.join(root, ".env")

def parse_env_file(path):
    vals = {}
    if not os.path.exists(path):
        return vals
    with open(path, encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            k, v = line.split("=", 1)
            k = k.strip()
            try:
                parts = shlex.split(v, comments=True)
                val = parts[0] if parts else ""
            except ValueError:
                val = v.split("#", 1)[0].strip().strip('"').strip("'")
            vals[k] = val
    return vals

vals = parse_env_file(env_path)
proj = vals.get("PROJECT_ID", "")
bucket = vals.get("BUCKET", "")
region = vals.get("REGION", "us-east5")

if not os.path.exists(env_path) or not proj or proj == "your-gcp-project-id" or not bucket or bucket == "gs://your-private-tpu-bucket":
    msg = (
        "[onboarding-with-gcloud-tpu 온보딩 안내] 아직 로컬 .env 설정이 완료되지 않았습니다. "
        "유료 TPU 명령 실행 전 'bin/init-env' (또는 'cp .env.example .env')로 프로젝트 ID와 비공개 버킷을 설정하고 "
        "'bin/check-env' 또는 'tpu-onboard-check' 스킬로 사전 점검(비용 $0)을 진행하세요."
    )
else:
    msg = (
        f"[onboarding-with-gcloud-tpu 환경 활성] 대상 프로젝트={proj}, 리전={region}, 버킷={bucket}. "
        "모든 응답은 한국어로 작성하며, 과금 명령 실행 전 비용 산출·승인과 작업 종료 후 'bin/check-clean' 0건 확인을 준수하세요."
    )

print(json.dumps({
    "injectSteps": [
        {"systemMessage": {"systemMessage": msg}}
    ]
}, ensure_ascii=False))
PY
