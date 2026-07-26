#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

PORT="${OPENCLAW_GATEWAY_PORT:-18789}"
openclaw gateway --port "$PORT" --verbose
