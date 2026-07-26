#!/usr/bin/env bash
set -euo pipefail

URLS=(
  "https://www.naukri.com/"
  "https://www.upwork.com/"
  "https://instahyre.com/"
  "https://huggingface.co/jobs"
)

if ! command -v xdg-open >/dev/null 2>&1; then
  echo "xdg-open not found. Install a browser + desktop opener first."
  exit 1
fi

for url in "${URLS[@]}"; do
  xdg-open "$url" >/dev/null 2>&1 || true
  sleep 1
done

echo "Opened Naukri, Upwork, Instahyre, and Hugging Face Jobs tabs in default browser."
