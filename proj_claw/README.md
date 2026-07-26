# OpenClaw setup on Raspberry Pi (SSH friendly)

This project is prepared for your resume-based job workflow using OpenClaw + Telegram + WhatsApp.

## 1) Locale fix (already applied)
Your shell now uses valid UTF-8 locale and should not show:
`setlocale: LC_ALL: cannot change locale`

## 2) Performance optimizations applied (no overclock)
- Desktop-heavy apps removed: Thonny, Chromium, VLC, LXDE/LightDM, RealVNC.
- Boot target set to CLI: `multi-user.target`.
- Nonessential desktop services disabled (VNC/Bluetooth/CUPS/Avahi/ModemManager).
- GPU memory set to `gpu_mem=16` for headless mode.
- Swap size set to `512MB` for better stability under load.

## 3) Files in this folder
- `krishna_resum.pdf` → your resume
- `.env.example` → environment template
- `scripts/run_gateway.sh` → run OpenClaw gateway
- `scripts/configure_gemini.sh` → connect OpenClaw to Gemini
- `scripts/connect_telegram.sh` → connect Telegram channel + optional test message
- `scripts/connect_whatsapp.sh` → connect WhatsApp channel + optional test message
- `scripts/jd_score.py` → score JD using your ABORT/PROCEED/CAUTION rules
- `scripts/multi_job_agent.py` → scan + score + queue + WhatsApp send + CSV output
- `scripts/open_jobs_tabs.sh` → open Naukri/Upwork/Instahyre/Hugging Face tabs
- `prompts/job_apply_assistant_prompt.txt` → reusable assistant instruction

## 4) One-time env setup
```bash
cd /home/pi/Desktop/proj_claw
cp .env.example .env
nano .env
```
Fill at least:
- `GEMINI_API_KEY`
- `GEMINI_MODEL` (`gemini-3.1-thinking` or `gemini-3.1-flash` or `gemini-3.0-thinking`)
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_TARGET` (example `@username` or chat ID)
- optional `WHATSAPP_TARGET` (`+91...`) for test send

## 5) Connect OpenClaw to Gemini
```bash
cd /home/pi/Desktop/proj_claw
./scripts/configure_gemini.sh
```

## 6) Start OpenClaw gateway
```bash
cd /home/pi/Desktop/proj_claw
./scripts/run_gateway.sh
```
Keep this terminal running.

## 7) Connect Telegram (new terminal)
```bash
cd /home/pi/Desktop/proj_claw
./scripts/connect_telegram.sh
```

## 8) Connect WhatsApp (new terminal)
```bash
cd /home/pi/Desktop/proj_claw
./scripts/connect_whatsapp.sh
```
Scan the QR/pairing flow from your WhatsApp app.

## 9) Run job-application assistant turn
```bash
cd /home/pi/Desktop/proj_claw
openclaw agent --local --thinking high --message "$(cat prompts/job_apply_assistant_prompt.txt)"
```

## 10) Score any JD quickly before applying
```bash
cd /home/pi/Desktop/proj_claw
python3 scripts/jd_score.py /path/to/jd.txt
```

## 10.1) Run multi-job scanner and send one WhatsApp alert at a time
```bash
cd /home/pi/Desktop/proj_claw
python3 scripts/multi_job_agent.py \
	--name krishna \
	--browser chrome \
	--headless \
	--google-search \
	--threshold 4 \
	--max-alerts 1 \
	--send-interval 5 \
	--message-channel whatsapp \
	--message-target "$WHATSAPP_TARGET"
```

Behavior:
- Sends at most one new job per run by default (`--max-alerts 1`).
- Maintains queue and no-duplicate send state.
- Writes sent jobs CSV to `out/<name>/sent_jobs.csv` (example: `out/krishna/sent_jobs.csv`).
- CSV columns: `company_name`, `description`, `apply_link`.

Option A (OpenClaw channel API in Docker):
```bash
python3 scripts/multi_job_agent.py \
	--name krishna \
	--browser chrome \
	--headless \
	--threshold 4 \
	--max-alerts 1 \
	--message-channel telegram \
	--message-target "$TELEGRAM_TARGET" \
	--openclaw-command "docker exec openclaw_secure_agent node /app/openclaw.mjs"
```

Option B (WhatsApp Web browser automation fallback):
```bash
python3 scripts/multi_job_agent.py \
	--name krishna \
	--browser chrome \
	--headless \
	--threshold 4 \
	--max-alerts 1 \
	--message-channel whatsapp-web \
	--whatsapp-chat-name "Target Name"
```

## 11) Recommended real workflow for Naukri/LinkedIn
Because these sites often use CAPTCHA/anti-bot checks, use OpenClaw to generate tailored answers and drafts, then submit manually in browser for reliability and account safety.

## 12) Browser note (important)
- Brave Browser official package is not available on this Pi OS architecture (`armhf`) via apt.
- Auto-importing currently open tabs from your PC Brave "jobs" profile over SSH is not possible directly.
- You can still open the same job sites quickly on Pi with:
```bash
cd /home/pi/Desktop/proj_claw
./scripts/open_jobs_tabs.sh
```

Useful command to send quick Telegram update manually:
```bash
openclaw message send --channel telegram --target "$TELEGRAM_TARGET" --message "Applied to <job title>"
```
