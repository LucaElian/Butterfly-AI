#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT_DIR"
PY=".venv/bin/python"
if [ ! -x "$PY" ]; then PY="python3"; fi
exec "$PY" -m butterfly teacher-lessons "$@"