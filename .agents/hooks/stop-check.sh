#!/usr/bin/env bash
# Stop 훅: 이번 세션에서 TPU 생성 명령을 실행한 기록(.agents/.state/tpu_touched)이 남아 있는데
# 아직 bin/check-clean 확인 없이 턴을 마치려 하면 단 1회(continuationActive == false) 점검을 요청합니다.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"

python3 - "$ROOT_DIR" 3<&0 <<'PY'
import json, os, sys

root = sys.argv[1]
raw = os.fdopen(3, "r", encoding="utf-8", errors="replace").read()
marker_path = os.path.join(root, ".agents", ".state", "tpu_touched")

try:
    data = json.loads(raw) if raw.strip() else {}
except Exception:
    print(json.dumps({"decision": "allow"}))
    sys.exit(0)

try:
    exec_num = int(data.get("executionNum") or 0)
except (TypeError, ValueError):
    exec_num = 0

continuation = bool(
    data.get("continuationActive")
    or data.get("continuation_active")
    or data.get("stopHookActive")
    or data.get("stop_hook_active")
    or (exec_num > 0)
)
fully_idle = data.get("fullyIdle", True)
reason = data.get("terminationReason", "")

if (
    fully_idle
    and not continuation
    and reason == "NO_TOOL_CALL"
    and os.path.exists(marker_path)
):
    print(json.dumps({
        "decision": "continue",
        "reason": (
            "[과금 안전 점검 리마인더] 이번 작업 중 유료 TPU/VM 생성 명령이 호출된 기록이 있으며 "
            "아직 'bin/check-clean' 완료 확인이 기록되지 않았습니다. "
            "의도적으로 TPU를 켜 둔 대기 상태가 아니라면 'bin/check-clean'(또는 'bin/tpu-status')을 실행해 "
            "남은 과금 자원이 0건인지 확인하고 사용자에게 한국어로 보고하세요. "
            "(의도적으로 켜 둔 상태라면 마커를 확인하고 현재 과금 상태를 명시적으로 안내하세요.)"
        )
    }, ensure_ascii=False))
else:
    print(json.dumps({"decision": "allow"}))
PY
