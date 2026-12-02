#!/bin/bash
# Live GUIDED bridge on the real UART: shows what the Pi receives and sends, refreshed every second (Ctrl+C stops).
# This is the same bridge used for flying: once the pilot switches the ARMED flight controller INTO GUIDED and every
# precondition holds, it sends velocity targets. Only one program may use the UART (stop ~/uart_check first).
# Usage: ~/guided_live [RUN_DIR] [--via-router]   (drone-bridge service running: shows its live view instead)
#   --via-router = talk to the FC through mavlink-router (~/mp_router running) so Mission Planner can watch
#   RUN_DIR = vision pipeline output dir with follow_shadow.jsonl
#             (default ~/drone_active_project/track_run = imx_pose_tracking.py --out default)
# Logs: ~/guided_logs/<date_time>_events.txt and _rows.jsonl
PROJECT=/home/pi/drone_active_project
if systemctl is-active --quiet drone-bridge; then
  echo "drone-bridge service is running: showing its live view (Ctrl+C stops viewing only, the bridge keeps running)"
  exec journalctl -u drone-bridge -f -o cat -n 40
fi
RUN_DIR="$PROJECT/track_run"
if [ -n "$1" ] && [ "${1#--}" = "$1" ]; then RUN_DIR="$1"; shift; fi
LOG_DIR=/home/pi/guided_logs
mkdir -p "$LOG_DIR"
cd "$PROJECT/bridge" || exit 1
exec "$PROJECT/.venv-track/bin/python" -u guided_bridge_uart.py "$RUN_DIR" "$LOG_DIR/$(date +%Y%m%d_%H%M%S)" --live "$@"
