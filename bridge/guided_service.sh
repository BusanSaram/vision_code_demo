#!/bin/bash
# GUIDED bridge as a service (deploy/drone-bridge.service): talks to the FC through mavlink-router, prints the live
# table to the journal (~/guided_live shows it). Logs: ~/guided_logs/svc_<date_time>_events.txt / _rows.jsonl;
# service logs older than 7 days are deleted at start (the rows file grows about 5 KB/s).
PROJECT=/home/pi/drone_active_project
LOG_DIR=/home/pi/guided_logs
mkdir -p "$LOG_DIR"
find "$LOG_DIR" -maxdepth 1 -name 'svc_*' -mtime +7 -delete
cd "$PROJECT/bridge" || exit 1
exec "$PROJECT/.venv-track/bin/python" -u guided_bridge_uart.py "$PROJECT/track_run" \
  "$LOG_DIR/svc_$(date +%Y%m%d_%H%M%S)" --via-router --live --seconds 315360000
