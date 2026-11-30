#!/usr/bin/env bash
# PreToolUse(run_command) 훅:
# 1) 자기 셸 종료를 유발하는 위험한 pkill 복합 명령 및 .env 미설정 TPU 생성 명령 차단(deny)
# 2) 과금 생성(TPU/VM·버킷) 및 영구 삭제 명령 실행 시 사용자 확인 강제(force_ask)
# 3) TPU/VM 생성 명령에만 .agents/.state/tpu_touched 활성 마커 기록 (Stop 훅 연동)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

python3 - "$ROOT_DIR" 3<&0 <<'PY'
import json, os, re, shlex, sys, time

root = sys.argv[1]
raw = os.fdopen(3, "r", encoding="utf-8", errors="replace").read()
state_dir = os.path.join(root, ".agents", ".state")
marker_path = os.path.join(state_dir, "tpu_touched")

def reply(decision, reason=None):
    out = {"decision": decision}
    if reason:
        out["reason"] = reason
    print(json.dumps(out, ensure_ascii=False))
    sys.exit(0)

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

try:
    data = json.loads(raw) if raw.strip() else {}
except Exception:
    reply(
        "force_ask",
        "[훅 페이로드 파싱 오류] 실행 명령을 검증할 수 없어 안전을 위해 사용자 승인을 요청합니다."
    )

tool = data.get("toolCall") or {}
args = tool.get("args") or {}
cmd = args.get("CommandLine") or args.get("commandLine") or args.get("command") or ""

if not cmd:
    reply("allow")

# 1. 자기 종료 사고 방지: pkill -f / --full 이 다른 명령(; / && / || / 줄바꿈)과 묶인 경우 차단
if re.search(r"\bpkill\b[^\n]*(?:\s-[a-zA-Z]*f\b|\s--full\b)", cmd) and re.search(r"(;|&&|\|\||\n)", cmd):
    reply(
        "deny",
        "안전 차단: 'pkill -f'를 다른 명령(; / && / || / 줄바꿈)과 함께 묶으면 실행 중인 셸 자신까지 종료되어 SSH 재시도·중복 실행 사고가 발생합니다. "
        "먼저 pgrep -f '[패]턴'으로 PID를 조회한 뒤 단독 명령으로 'kill <PID>'를 실행하세요."
    )

# 2. .env 설정 상태 읽기 (인라인 주석 및 export 접두어 처리)
env_path = os.path.join(root, ".env")
vals = parse_env_file(env_path)

env_ready = (
    os.path.exists(env_path)
    and bool(vals.get("PROJECT_ID"))
    and vals.get("PROJECT_ID") != "your-gcp-project-id"
    and bool(vals.get("BUCKET"))
    and vals.get("BUCKET") != "gs://your-private-tpu-bucket"
)

# 3. 유료 자원 생성(TPU/VM vs 버킷 분리) 및 영구 삭제 패턴 정의
gcloud_cmd_prefix = r"(?:\b(?:gcloud|gc)\b|(?<!\w)\$\{?GCLOUD\}?\b)"
paid_script_re = re.compile(r"(^|[\s/])(?:bin/)?(?:tpu-up|tpu-race|tpu-batch)\b")
paid_tpu_gcloud_re = re.compile(
    gcloud_cmd_prefix + r".*\b(?:"
    r"compute\s+tpus\s+(?:queued-resources|tpu-vm)\s+create|"
    r"compute\s+instances\s+(?:bulk\s+)?create|"
    r"compute\s+disks\s+create|"
    r"compute\s+addresses\s+create"
    r")\b",
    re.DOTALL,
)
bucket_create_re = re.compile(
    gcloud_cmd_prefix + r".*\bstorage\s+buckets\s+create\b|\bgsutil\b.*\bmb\b",
    re.DOTALL,
)
destructive_re = re.compile(
    r"(^|[\s/])(?:bin/)?model-gc\b.*--delete\b|"
    + gcloud_cmd_prefix + r".*\b(?:storage\s+rm\b.*(?:-r|--recursive)|storage\s+buckets\s+delete\b)|"
    r"\bgsutil\b.*\brm\b.*-[a-zA-Z]*r",
    re.DOTALL,
)

if (paid_script_re.search(cmd) or paid_tpu_gcloud_re.search(cmd)) and not env_ready:
    reply(
        "deny",
        "환경 미설정 차단: 로컬 '.env' 파일에 실제 PROJECT_ID와 BUCKET이 아직 설정되지 않았습니다. "
        "'bin/init-env' (또는 'cp .env.example .env')로 값을 채운 뒤 'bin/check-env'로 먼저 확인하세요."
    )

if paid_script_re.search(cmd) or paid_tpu_gcloud_re.search(cmd):
    os.makedirs(state_dir, exist_ok=True)
    with open(marker_path, "w", encoding="utf-8") as mf:
        mf.write(f"{int(time.time())} {cmd[:120]}\n")
    reply(
        "force_ask",
        "[과금 발생 명령 확인] 클라우드 TPU/VM 또는 디스크 자원을 생성하는 명령입니다. "
        "예상 단가·사용 시간과 작업 후 정리 계획(bin/tpu-down 및 bin/check-clean)을 확인하셨다면 승인해 주세요."
    )

if bucket_create_re.search(cmd):
    if not env_ready:
        reply(
            "deny",
            "환경 미설정 차단: 로컬 '.env' 파일에 실제 PROJECT_ID와 BUCKET이 아직 설정되지 않았습니다. "
            "'bin/init-env' (또는 'cp .env.example .env')로 값을 채운 뒤 다시 시도하세요."
        )
    reply(
        "force_ask",
        "[스토리지 버킷 생성 확인] GCS 버킷을 생성하는 명령입니다(빈 버킷은 $0이나 리전·공개차단·soft-delete 설정 확인 필요). 승인하시겠습니까?"
    )

if destructive_re.search(cmd):
    reply(
        "force_ask",
        "[영구 삭제 명령 확인] GCS 버킷 데이터(soft delete 비활성 권장 환경)를 영구 삭제하는 명령입니다. "
        "삭제 대상 경로와 용량을 확인하셨다면 승인해 주세요."
    )

reply("allow")
PY
