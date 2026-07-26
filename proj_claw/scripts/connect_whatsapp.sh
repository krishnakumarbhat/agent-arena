#!/usr/bin/env bash
set -euo pipefail

cd /home/pi/Desktop/proj_claw

echo "Starting WhatsApp login flow..."
echo "A QR/pairing flow will appear in terminal. Scan with your phone WhatsApp to link."

openclaw channels login --channel whatsapp --verbose

echo "WhatsApp channel login completed."

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ -n "${WHATSAPP_TARGET:-}" ]]; then
  openclaw message send --channel whatsapp --target "$WHATSAPP_TARGET" --message "OpenClaw on Raspberry Pi is connected ✅"
  echo "Test WhatsApp message sent to $WHATSAPP_TARGET"
else
  echo "Set WHATSAPP_TARGET in .env for an automatic test message."
fi
