#!/usr/bin/env bash
set -euo pipefail

cd /home/pi/Desktop/proj_claw

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

mkdir -p "$HOME/.vnc"
chmod 700 "$HOME/.vnc"

PASSWORD="${VNC_PASSWORD:-raspi1234}"
printf '%s\n%s\n\n' "$PASSWORD" "$PASSWORD" | vncpasswd
chmod 600 "$HOME/.vnc/passwd"
chmod +x "$HOME/.vnc/xstartup"

cat >/tmp/vncserver_at.service <<'SERVICE'
[Unit]
Description=TigerVNC Server for %i
After=network.target

[Service]
Type=forking
User=%i
PAMName=login
PIDFile=/home/%i/.vnc/%H:1.pid
ExecStartPre=-/usr/bin/vncserver -kill :1 > /dev/null 2>&1
ExecStart=/usr/bin/vncserver :1 -localhost no -geometry 1366x768 -depth 24
ExecStop=/usr/bin/vncserver -kill :1
Restart=on-failure
RestartSec=3

[Install]
WantedBy=multi-user.target
SERVICE

sudo install -m 644 /tmp/vncserver_at.service /etc/systemd/system/vncserver@.service
sudo systemctl daemon-reload
sudo systemctl enable --now vncserver@pi

echo "VNC server is enabled on port 5901 (display :1)."
echo "Connect from VNC Viewer to: <raspi-ip>:5901"
echo "If needed, change password with: vncpasswd"
