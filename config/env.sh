#!/usr/bin/env bash
# 공통 환경 설정 로더. bin/* 스크립트가 source 한다.
# 우선순위: 호출 시 주입된 환경변수 > 저장소 루트 .env > 기본값

_ENV_SRC="${BASH_SOURCE[0]:-}"
if [ -z "$_ENV_SRC" ] && [ -n "${ZSH_VERSION:-}" ]; then
  eval '_ENV_SRC="${(%):-%x}"'
fi
_ONBOARD_ROOT="$(cd "$(dirname "${_ENV_SRC:-$0}")/.." && pwd)"

# 호출 시 이미 지정된 환경변수를 보존하면서 .env 로드
_saved_ZONE="${ZONE:-}"
_saved_ACCEL="${ACCEL:-}"
_saved_PROJECT="${PROJECT_ID:-${PROJECT:-}}"
_saved_BUCKET="${BUCKET:-}"
_saved_REGION="${REGION:-}"
_saved_RACE_ZONES="${RACE_ZONES:-}"
_saved_GCLOUD_BIN="${GCLOUD_BIN:-}"
_saved_NOTIFY_CMD="${NOTIFY_CMD:-}"
_saved_ALERT_HOURS="${ALERT_HOURS:-}"
_saved_CREDIT_USD="${CREDIT_USD:-}"
_saved_USDKRW="${USDKRW:-}"
_saved_BUDGET_SUB="${BUDGET_SUB:-}"
_saved_WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-}"
_saved_DISPLAY_TZ="${DISPLAY_TZ:-}"

if [ -f "$_ONBOARD_ROOT/.env" ]; then
  # shellcheck disable=SC1091
  source "$_ONBOARD_ROOT/.env"
fi

[ -n "$_saved_ZONE" ] && ZONE="$_saved_ZONE"
[ -n "$_saved_ACCEL" ] && ACCEL="$_saved_ACCEL"
[ -n "$_saved_PROJECT" ] && PROJECT_ID="$_saved_PROJECT"
[ -n "$_saved_BUCKET" ] && BUCKET="$_saved_BUCKET"
[ -n "$_saved_REGION" ] && REGION="$_saved_REGION"
[ -n "$_saved_RACE_ZONES" ] && RACE_ZONES="$_saved_RACE_ZONES"
[ -n "$_saved_GCLOUD_BIN" ] && GCLOUD_BIN="$_saved_GCLOUD_BIN"
[ -n "$_saved_NOTIFY_CMD" ] && NOTIFY_CMD="$_saved_NOTIFY_CMD"
[ -n "$_saved_ALERT_HOURS" ] && ALERT_HOURS="$_saved_ALERT_HOURS"
[ -n "$_saved_CREDIT_USD" ] && CREDIT_USD="$_saved_CREDIT_USD"
[ -n "$_saved_USDKRW" ] && USDKRW="$_saved_USDKRW"
[ -n "$_saved_BUDGET_SUB" ] && BUDGET_SUB="$_saved_BUDGET_SUB"
[ -n "$_saved_WAIT_TIMEOUT_MIN" ] && WAIT_TIMEOUT_MIN="$_saved_WAIT_TIMEOUT_MIN"
[ -n "$_saved_DISPLAY_TZ" ] && DISPLAY_TZ="$_saved_DISPLAY_TZ"

PROJECT="${PROJECT_ID:-${PROJECT:-}}"
REGION="${REGION:-us-east5}"
ZONE="${ZONE:-${REGION}-b}"
RACE_ZONES="${RACE_ZONES:-${REGION}-a,${REGION}-b}"
BUCKET="${BUCKET:-}"
BUCKET="${BUCKET%/}"
ACCEL="${ACCEL:-v6e-1}"
ALERT_HOURS="${ALERT_HOURS:-4}"
CREDIT_USD="${CREDIT_USD:-1000}"
USDKRW="${USDKRW:-1350}"
BUDGET_SUB="${BUDGET_SUB:-billing-budget-pull}"
NOTIFY_CMD="${NOTIFY_CMD:-}"
WAIT_TIMEOUT_MIN="${WAIT_TIMEOUT_MIN:-60}"
DISPLAY_TZ="${DISPLAY_TZ:-Asia/Seoul}"

# gcloud 자동 탐색 (설치 중복 방지 원칙: 명시 경로 -> PATH -> 기존 설치 경로)
if [ -n "${GCLOUD_BIN:-}" ]; then
  GCLOUD="$GCLOUD_BIN"
elif [ -n "${GCLOUD:-}" ]; then
  :
elif command -v gcloud >/dev/null 2>&1; then
  GCLOUD="$(command -v gcloud)"
elif [ -x "$HOME/.local/google-cloud-sdk/bin/gcloud" ]; then
  GCLOUD="$HOME/.local/google-cloud-sdk/bin/gcloud"
elif [ -x "$HOME/google-cloud-sdk/bin/gcloud" ]; then
  GCLOUD="$HOME/google-cloud-sdk/bin/gcloud"
elif [ -x "/opt/google-cloud-sdk/bin/gcloud" ]; then
  GCLOUD="/opt/google-cloud-sdk/bin/gcloud"
elif [ -x "/opt/homebrew/share/google-cloud-sdk/bin/gcloud" ]; then
  GCLOUD="/opt/homebrew/share/google-cloud-sdk/bin/gcloud"
elif [ -x "/usr/local/share/google-cloud-sdk/bin/gcloud" ]; then
  GCLOUD="/usr/local/share/google-cloud-sdk/bin/gcloud"
else
  GCLOUD=""
fi

require_env() {
  if [ -z "$GCLOUD" ] || [ ! -x "$GCLOUD" ]; then
    echo "오류: gcloud CLI를 찾지 못했습니다. 기존 설치 경로를 확인해 .env의 GCLOUD_BIN에 지정하세요." >&2
    return 1
  fi
  if [ -z "$PROJECT" ] || [ "$PROJECT" = "your-gcp-project-id" ]; then
    echo "오류: PROJECT_ID가 설정되지 않았습니다. 'bin/init-env'로 자동 생성하거나 'cp .env.example .env' 후 실제 GCP 프로젝트 ID를 입력하세요." >&2
    return 1
  fi
  if [ -z "$BUCKET" ] || [ "$BUCKET" = "gs://your-private-tpu-bucket" ]; then
    echo "오류: BUCKET이 설정되지 않았습니다. .env에 동일 리전 비공개 GCS 버킷(예: gs://my-tpu-bucket)을 입력하세요." >&2
    return 1
  fi
  if [[ "$BUCKET" != gs://* ]]; then
    echo "오류: BUCKET('$BUCKET')은 'gs://'로 시작해야 합니다(예: gs://my-tpu-bucket)." >&2
    return 1
  fi
}

if [ "${SKIP_ENV_VALIDATION:-0}" != "1" ]; then
  if ! require_env; then
    (return 0 2>/dev/null) && return 1 || exit 1
  fi
fi

gc() { "$GCLOUD" --project "$PROJECT" "$@"; }

runtime_for() {
  case "$1" in
    v6e-*) echo v2-alpha-tpuv6e ;;
    v5litepod-*) echo v2-alpha-tpuv5-lite ;;
    v5p-*) echo v2-alpha-tpuv5 ;;
    *) echo "알 수 없는 TPU 타입: $1 (예: v6e-1, v6e-4, v5p-8)" >&2; return 1 ;;
  esac
}
