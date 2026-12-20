#!/usr/bin/env bash
# Start the PawPledge demo locally (http://127.0.0.1:8000).
set -euo pipefail
cd "$(dirname "$0")/app"
export PAWPLEDGE_HOST="${PAWPLEDGE_HOST:-127.0.0.1}"
export PAWPLEDGE_PORT="${PAWPLEDGE_PORT:-8000}"
exec python3 server.py
