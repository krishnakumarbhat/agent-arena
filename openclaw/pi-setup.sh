#!/bin/bash
set -e

echo "=== Setting up WiFi priorities ==="
sudo tee /etc/wpa_supplicant/wpa_supplicant.conf > /dev/null << 'WPAEOF'
ctrl_interface=DIR=/var/run/wpa_supplicant GROUP=netdev
update_config=1

network={
	ssid="asdf"
	psk=df5a37b55032e49ea591dab9d37a1796c8a34c0662244d69edf206d928b275ee
	priority=3
}

network={
	ssid="GMR  3RD FLOOR 312_5g"
	psk="Password"
	key_mgmt=WPA-PSK
	priority=2
}

network={
	ssid="GMR 302-2.4GHz"
	psk="Password"
	key_mgmt=WPA-PSK
	priority=1
}
WPAEOF

echo "=== Creating WiFi reconnect script ==="
sudo tee /usr/local/bin/wifi-reconnect.sh > /dev/null << 'SCRIPTEOF'
#!/bin/bash
if ! ping -c 1 -W 5 8.8.8.8 >/dev/null 2>&1; then
    logger "WiFi reconnect: No connectivity, reconfiguring wlan0"
    wpa_cli -i wlan0 reconfigure
    sleep 10
    if ! ping -c 1 -W 5 8.8.8.8 >/dev/null 2>&1; then
        logger "WiFi reconnect: Still no connectivity, bringing interface down/up"
        ip link set wlan0 down
        sleep 2
        ip link set wlan0 up
    fi
fi
SCRIPTEOF
sudo chmod +x /usr/local/bin/wifi-reconnect.sh

echo "=== Setting up root crontab (WiFi check + daily reboot) ==="
(sudo crontab -l 2>/dev/null | grep -v wifi-reconnect | grep -v '/sbin/reboot'; \
 echo "*/5 * * * * /usr/local/bin/wifi-reconnect.sh"; \
 echo "0 4 * * * /sbin/reboot") | sudo crontab -

echo "=== Ensuring openclaw-lite service is enabled ==="
sudo systemctl enable openclaw-lite.service

echo "=== Verification ==="
echo "--- wpa_supplicant.conf ---"
sudo cat /etc/wpa_supplicant/wpa_supplicant.conf
echo "--- root crontab ---"
sudo crontab -l
echo "--- service enabled ---"
systemctl is-enabled openclaw-lite.service
echo "=== SETUP_DONE ==="
