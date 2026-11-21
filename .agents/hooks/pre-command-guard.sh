#!/usr/bin/env bash
# PreToolUse(run_command) 훅:
# 1) 자기 셸 종료를 유발하는 위험한 pkill/pgrep 복합 명령 및 .env 미설정 TPU 생성 명령 차단(deny)
# 2) 과금 생성·영구 삭제 명령 실행 시 캐시된 권한을 무시하고 사용자 확인 강제(force_ask) + 활성 마커 기록
# 3) bin/check-clean 실행 감지 시 활성 마커 해제 준비
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
PAYLOAD="$(cat)"

python3 - "$ROOT_DIR" "$PAYLOAD" <<'PY'
import json, os, re, sys, time

root = sys.argv[1]
raw = sys.argv[2]
state_dir = os.path.join(root, ".agents", ".state")
marker_path = os.path.join(state_dir, "tpu_touched")

try:
    data = json.loads(raw) if raw.strip() else {}
except Exception:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)

tool = data.get("toolCall") or {}
args = tool.get("args") or {}
cmd = args.get("CommandLine") or args.get("commandLine") or args.get("command") or ""

def reply(decision, reason=None):
    out = {"decision": decision}
    if reason:
        out["reason"] = reason
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0)

if not cmd:
    reply("allow")

# 1. 자기 종료 사고 방지: pkill -f / pgrep -f 가 세미콜론(;), &&, || 와 한 줄로 묶인 경우 차단
if re.search(r"\bpkill\s+-[a-zA-Z]*f\b", cmd) and re.search(r"(;|&&|\|\|)", cmd):
    reply(
        "deny",
        "안전 차단: 'pkill -f'를 다른 명령(; / && / ||)과 한 줄로 묶으면 실행 중인 셸 자신까지 종료되어 SSH 재시도·중복 실행 사고가 발생합니다. "
        "먼저 pgrep -f '[패]턴'으로 PID를 조회한 뒤 단독 명령으로 'kill <PID>'를 실행하세요."
    )

# 2. .env 설정 상태 읽기
env_path = os.path.join(root, ".env")
vals = {}
if os.path.exists(env_path):
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"').strip("'")

env_ready = (
    os.path.exists(env_path)
    and bool(vals.get("PROJECT_ID"))
    and vals.get("PROJECT_ID") != "your-gcp-project-id"
    and bool(vals.get("BUCKET"))
    and vals.get("BUCKET") != "gs://your-private-tpu-bucket"
)

# 3. 유료 자원 생성 및 영구 삭제 패턴 정의
paid_script_re = re.compile(r"(^|[\s/])bin/(tpu-up|tpu-race|tpu-batch)\b")
paid_gcloud_re = re.compile(
    r"\bgcloud\b.*\b("
    r"compute\s+tpus\s+(queued-resources|tpu-vm)\s+create|"
    r"compute\s+instances\s+create|"
    r"compute\s+disks\s+create|"
    r"storage\s+buckets\s+create"
    r")\b"
)
destructive_re = re.compile(
    r"(^|[\s/])bin/model-gc\s+--delete\b|"
    r"\bgcloud\b.*\bstorage\s+rm\b.*(-r|--recursive)"
)

if paid_script_re.search(cmd) and not env_ready:
    reply(
        "deny",
        "환경 미설정 차단: 로컬 '.env' 파일에 실제 PROJECT_ID와 BUCKET이 아직 설정되지 않았습니다. "
        "'cp .env.example .env'로 값을 채운 뒤 'bin/check-env'로 먼저 확인하세요."
    )

if paid_script_re.search(cmd) or paid_gcloud_re.search(cmd):
    os.makedirs(state_dir, exist_ok=True)
    with open(marker_path, "w", encoding="utf-8") as mf:
        mf.write(f"{int(time.time())} {cmd[:120]}\n")
    reply(
        "force_ask",
        "[과금 발생 명령 확인] 클라우드 TPU/VM 또는 스토리지 자원을 생성하는 명령입니다. "
        "예상 단가·사용 시간과 작업 후 정리 계획(bin/tpu-down 및 bin/check-clean)을 확인하셨다면 승인해 주세요."
    )

if destructive_re.search(cmd):
    reply(
        "force_ask",
        "[영구 삭제 명령 확인] GCS 버킷 데이터(soft delete 비활성 권장 환경)를 영구 삭제하는 명령입니다. "
        "삭제 대상 경로와 용량을 확인하셨다면 승인해 주세요."
    )

reply("allow")
PY
