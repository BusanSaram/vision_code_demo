#!/bin/bash
# Install / re-install the three drone services (run with sudo):  sudo deploy/install_services.sh
#   drone-router  mavlink-router: STM32 UART -> Mission Planner UDP 14550 + bridge UDP 127.0.0.1:14551
#   drone-vision  imx_pose_tracking.py --no-person-land off (viewer TCP 5001)
#   drone-bridge  guided_bridge_uart.py --via-router --live
# Needs mavlink-router v4 built in /home/pi/src/mavlink-router (build/src/mavlink-routerd).
# Turn off autostart:  sudo systemctl disable --now drone-bridge drone-vision drone-router
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
test -x /home/pi/src/mavlink-router/build/src/mavlink-routerd || { echo "mavlink-routerd not built"; exit 1; }
for s in drone-router drone-vision drone-bridge; do
  install -m 644 "$HERE/$s.service" "/etc/systemd/system/$s.service"
done
systemctl daemon-reload
systemctl enable drone-router drone-vision drone-bridge
echo "installed + enabled (start now: sudo systemctl start drone-router drone-vision drone-bridge)"
