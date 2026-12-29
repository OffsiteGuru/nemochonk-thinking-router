#!/usr/bin/env bash
set -euo pipefail

STACK_DIR="${STACK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CONTAINER_NAME="${CONTAINER_NAME:-thinking-router}"
LOG_FILE="${STACK_DIR}/logs/cron.log"
LOCK_FILE="/tmp/thinking-router-nightly.lock"

mkdir -p "${STACK_DIR}/logs"

# Rotate cron.log if it exceeds 5 MiB so logs never grow unbounded
if [ -f "${LOG_FILE}" ] && [ "$(stat -c%s "${LOG_FILE}")" -gt 5242880 ]; then
  mv -f "${LOG_FILE}" "${LOG_FILE}.1"
fi

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Skipping: previous nightly run still active." >> "${LOG_FILE}"
  exit 0
fi

{
  docker exec "${CONTAINER_NAME}" python3 /app/nightly_audit.py --max-samples 20 "$@"
} >> "${LOG_FILE}" 2>&1
