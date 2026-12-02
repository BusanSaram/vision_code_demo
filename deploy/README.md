# Boot services (2026-11-21)

At power-on the Pi starts three systemd services:

| Service | Runs | Gives |
|---|---|---|
| `drone-router` | mavlink-router v4 (`/home/pi/src/mavlink-router/build/src/mavlink-routerd -c deploy/mavlink-router.conf`) | owns the STM32 UART (`/dev/ttyAMA0`, 921600); Mission Planner on UDP 14550 (Wi-Fi), bridge on UDP 127.0.0.1:14551 |
| `drone-vision` | `vision/imx_pose_tracking.py --no-person-land off` | camera, detection, tracking, poses; Windows viewer on TCP 5001; `track_run/follow_shadow.jsonl` |
| `drone-bridge` | `bridge/guided_service.sh` = `guided_bridge_uart.py --via-router --live` | GUIDED velocity targets only after the pilot switches the ARMED FC INTO GUIDED and every precondition holds |

Connect from the PC (same hotspot):
- Mission Planner: UDPCl, Pi Wi-Fi IP, port 14550
- Viewer: `python imx_track_viewer.py --host <Pi Wi-Fi IP>`

On the Pi:
- `~/guided_live` shows the bridge's live table (from the journal; Ctrl+C stops viewing only)
- `systemctl status drone-router drone-vision drone-bridge`
- `journalctl -u drone-vision -f`
- stop all: `sudo systemctl stop drone-bridge drone-vision drone-router`
- turn autostart off: `sudo systemctl disable --now drone-bridge drone-vision drone-router`
- install again (e.g. new SD card, after building mavlink-router): `sudo deploy/install_services.sh`

While the services run, the camera and the UART are in use: stop them before running the vision program,
`~/uart_check` or a direct-UART bridge by hand.

Logs: bridge `~/guided_logs/svc_*` (deleted after 7 days); vision `track_run/updates.jsonl` (no size limit yet)
and `track_run/follow_shadow.jsonl` (50 MB cap).
