#!/usr/bin/env bash
set -euo pipefail

cd /home/pi/Desktop/proj_claw

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY is missing. Add it in .env"
  exit 1
fi

MODEL="${GEMINI_MODEL:-google/gemini-3.1-pro-preview}"

openclaw onboard \
  --non-interactive \
  --accept-risk \
  --mode local \
  --flow quickstart \
  --workspace /home/pi/Desktop/proj_claw/openclaw_workspace \
  --auth-choice gemini-api-key \
  --gemini-api-key "$GEMINI_API_KEY" \
  --skip-channels \
  --skip-skills \
  --skip-health \
  --skip-daemon \
  --skip-ui >/dev/null

openclaw models set "$MODEL" || true

echo "Gemini connected in OpenClaw."
echo "Selected model: $MODEL"
