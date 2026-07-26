#!/bin/bash
set -e
cd /home/pi/openclaw-lite

# Add new env vars if not present
grep -q 'DAILY_REPORT_HOUR' .env || echo 'DAILY_REPORT_HOUR=9' >> .env
grep -q 'DAILY_ORIGINAL_HOUR' .env || echo 'DAILY_ORIGINAL_HOUR=18' >> .env
grep -q 'GOOGLE_CSE_KEY' .env || echo 'GOOGLE_CSE_KEY=' >> .env
grep -q 'GOOGLE_CSE_CX' .env || echo 'GOOGLE_CSE_CX=' >> .env

# Create images directory
mkdir -p state/images

# Verify syntax on Pi
/home/pi/openclaw-lite/.venv/bin/python -m py_compile /home/pi/openclaw-lite/main.py && echo "PI_SYNTAX_OK" || echo "PI_SYNTAX_FAIL"

# Show .env
echo "=== .env ==="
cat .env

# Restart service
sudo systemctl restart openclaw-lite.service
sleep 3
echo "=== service status ==="
sudo systemctl is-active openclaw-lite.service
echo "=== recent logs ==="
sudo journalctl -u openclaw-lite.service -n 20 --no-pager
echo "=== DEPLOY_DONE ==="
