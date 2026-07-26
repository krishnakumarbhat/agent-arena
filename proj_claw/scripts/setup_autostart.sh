#!/usr/bin/env bash
set -euo pipefail

cd /home/pi/Desktop/proj_claw

openclaw daemon install
openclaw daemon start
openclaw daemon status

echo "OpenClaw daemon installed and started. It will auto-run after reboot."
