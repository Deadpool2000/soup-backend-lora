#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

if [ "${SOUP_MOCK_TRAIN:-0}" != "1" ]; then
  # Kaggle environment setup (runs before GET /v1/stats returns 200)
  pip uninstall -y torchao >/dev/null 2>&1 || true
  pip install -q "soup-cli[train]==0.78.0"
fi

exec python3 "$HERE/server.py" --host 127.0.0.1 --port 8000
