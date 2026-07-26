#!/usr/bin/env bash
set -euo pipefail

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -z "${TELEGRAM_BOT_TOKEN:-}" ]]; then
  echo "TELEGRAM_BOT_TOKEN is missing. Add it in .env"
  exit 1
fi

openclaw channels add --channel telegram --token "$TELEGRAM_BOT_TOKEN"
echo "Telegram channel added."

if [[ -n "${TELEGRAM_TARGET:-}" ]]; then
  openclaw message send --channel telegram --target "$TELEGRAM_TARGET" --message "OpenClaw on Raspberry Pi is connected ✅"
  echo "Test message sent to $TELEGRAM_TARGET"
else
  echo "Set TELEGRAM_TARGET in .env to send a test message."
fi
