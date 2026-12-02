# drone_active_project: Raspberry Pi side of the vision-based person-following drone

ECE Senior Design project. A Raspberry Pi 5 with a Sony IMX500 AI Camera detects and tracks a person and recognises
full-body pose commands. It turns them into follow commands for an ArduPilot flight controller over MAVLink.

> **Status in one sentence:** the software below passes **434 offline unit tests plus the `test_onboard_selection.py`
> script checks** (2026-11-27, after the folder reorganisation).
> Real-hardware behaviour is **not** established by those tests. See *What is and is not verified* and
> *Hardware safety restrictions* before running anything that opens a serial port.

## Architecture

```
IMX500 sensor: YOLOv8n-Pose (on-sensor, model/pack/network.rpk)
  -> vision/imx_pose_tracking.py   person tracking (Ultralytics BoT-SORT) -> track validation (CANDIDATE/CONFIRMED)
                            -> body-pose commands (ONE_ARM_UP = select/follow, T_POSE = release, DOUBLE_BICEPS = land)
                            -> target selection -> Follow controller (shadow output: follow_shadow.jsonl)
  -> control bridges (separate processes that read follow_shadow.jsonl):
       GUIDED     bridge/                  SET_POSITION_TARGET_LOCAL_NED through mavlink-router to the STM32 (drone-bridge service)
       CDR demo   archive/demo_followme/   SITL demo bridge with vision LAND forwarding (UDP to the Windows relay; archived)
  -> MAVLink 2 -> ArduPilot (ArduCopter)
```

Each stage is its own module with its own tests. Some separation rules are enforced by tests:

- The Pi vision/follow files (`vision/imx_pose_tracking.py`, `pi_follow_controller.py`, `follow_config.py`,
  `no_person_landing.py`) must not import the MAVLink stack (`test_mavlink_adapter.Step9Preserved`).
- The shadow/replay bridges must not import network, serial or camera modules
  (`test_shadow_bridge.test_no_network_in_bridge`).

## Environment

- Raspberry Pi 5, Debian GNU/Linux 13 (trixie), aarch64, Python 3.13.5
- Sony IMX500 AI Camera (CSI). The `imx500-all` / `imx500-tools` firmware and tools and `python3-picamera2` come from apt.
- Flight-controller link: Pi `/dev/ttyAMA0` (GPIO14/15), MAVLink 2. Default baud 921600
  (`bridge/mavlink/serial_transport.py` `DEFAULT_BAUD`, the single place to change it). The bench flight controller recorded
  in the project notes is an Adafruit Feather STM32F405 running a custom ArduCopter 4.7.1 build ("CONTROL v3"), on
  SERIAL2. This was not re-verified during the 2026-11-10 migration.
  The current bench board (temporary custom PCB, ArduCopter 4.7.1, board id 5405) connects through its J15 connector
  (STM32 UART4) and was measured on 2026-11-18 at **921600 baud** (`SERIAL1_BAUD`), which matches
  the code default since 2026-11-18. The Feather board above used 115200.
- Simulation: ArduPilot SITL / Gazebo on the Windows PC (WSL). The Pi bridges reach it over UDP through a Windows
  relay; those Windows-side tools are not part of this repository.

## Directory structure

Reorganised by role on 2026-11-27 (file moves and path fixes only; old → new paths in `docs/PROVENANCE.md`,
file-by-file map with a suggested reading order in `docs/CODE_MAP.md`).
Removed on 2026-11-18 (the project uses GUIDED only): `step19_stabilize/` (STABILIZE RC override, ARMED bench/AI
tools), `step21_live_*/` (its fixture), `step10e_uart/` (Feather-era UART audits) and `tools/distance_calibration.py`.
They remain in git history (commit `2c9b718`).

| Path | Contents |
|---|---|
| `vision/imx_pose_tracking.py` | **drone-vision entry point**: IMX500 → tracking → validation → pose commands → selection → follow output (`track_run/follow_shadow.jsonl`). `--no-person-land off` disables the 10 s no-person LAND (used for flights; the default `on` is kept for the CDR demo) |
| `vision/follow_config.py`, `pi_follow_controller.py`, `no_person_landing.py` | Pi follow parameters (speed / yaw gains and limits), Pi follow controller (lower-body check), no-person landing timer / Pi target selector |
| `vision/core/` | Shared vision/follow modules (BoT-SORT wrapper, track validator, COCO pose recogniser, pose stabiliser, target selector, follow controller, shadow logger). Copy of the Windows project's `src/` as of Oct 2026 (+ T-pose thresholds 2026-11-23), **not** kept in sync automatically |
| `bridge/guided_bridge_uart.py` | **drone-bridge entry point** (`guided_service.sh` = `--via-router --live`; `guided_live.sh` = `~/guided_live`). DOUBLE_BICEPS LAND on, no-person LAND ignored; the live view prints one row per second of what the Pi receives (FC status, sensor health, GPS; display only) and sends |
| `bridge/guided_supervisor.py`, `flight_tx_lock.py`, `fc_telemetry.py`, `stream_request.py`, `live_view.py` | When to send / stop, the last check on every outgoing message (`PHYSICAL_UART_ALLOWED = False`), FC telemetry, stream requests, live table |
| `bridge/guided_bridge_sim.py`, `sim_transport.py` | Loopback/SITL bridge; also provides `Tail` and `serial_forwarder_check`, which the UART entry point imports |
| `bridge/mavlink/` | MAVLink core: `mavlink_adapter`, `safety_gate`, `command_mapper`, `vehicle_state`, transports (serial, UDP, mock), `uplink_filter`, `shadow_bridge` (record → command), `uart_reconnect` |
| `deploy/` | systemd services and mavlink-router config (`deploy/README.md`) |
| `tests/vision/`, `tests/bridge/` | Offline tests for `vision/` and `bridge/` |
| `tests/fixtures/live17c_*/` | Recorded AI output from a live GUIDED session (kept as a record; no test reads it); see `docs/PROVENANCE.md` |
| `archive/` | Not used in flight, kept (ECE 57000) and still runnable/tested: `demo_followme/` (CDR SITL demo), `uart_shadow/` (step14b UART shadow bridge), `shadow_tools/` (replay/live shadow bridges), `sitl/` (SITL scenarios), `imx_pose_smoketest.py` (camera/model bring-up), `calibration/` (2026-10-18 distance measurements behind `follow_config.py`) |
| `model/` | IMX500 model package (see `docs/MODEL.md`) |
| `docs/` | `CODE_MAP.md`, `PROVENANCE.md` (history, checksums, path changes), `MODEL.md` (model provenance, licensing notes), `env/` (pip freezes) |

## Setup

```bash
cd ~/drone_active_project
python3 -m venv --system-site-packages .venv-track
.venv-track/bin/python -m pip install -r requirements-pi.txt -c constraints.txt
```

`requirements-pi.txt` is a recorded `pip freeze --local`; it has **not** been tested as a from-scratch install.
`torch`/`torchvision` are `+cpu` wheels and need the PyTorch CPU wheel index. The apt packages listed at the top of
that file must be installed first. The Ultralytics settings directory `.ultra_cfg/` is created on first use and is not
tracked.

## Offline tests

All suites use fakes only: FakeSerial, pseudo-terminals, MockTransport, loopback TCP/UDP on 127.0.0.1, and a synthetic
flight controller. They never open `/dev/ttyAMA0`. Run each suite from its own directory. Do **not** run
`unittest discover` in `tests/vision/`: `test_onboard_selection.py` is a script that executes on import.

```bash
cd ~/drone_active_project
export YOLO_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1      # no Ultralytics network check, no bytecode files
PY=$PWD/.venv-track/bin/python
(cd tests/vision && $PY -m unittest test_pi_follow test_no_person_landing)
(cd tests/vision && $PY test_onboard_selection.py)
(cd tests/vision && $PY -m unittest test_coco_keypoints test_coco_pose_recognizer test_follow_controller \
    test_follow_shadow test_head_independent_gestures test_imx500_tracking_overlay test_imx500_tracking_pipeline \
    test_keypoint_track_association test_pose_command_stabilizer test_pose_detections test_target_selector \
    test_track_validator)
(cd tests/bridge && $PY -m unittest test_mavlink_adapter test_serial_transport test_udp_transport)
(cd tests/bridge && $PY -m unittest test_shadow_bridge)
(cd tests/bridge && $PY -m unittest test_guided_bridge)
(cd archive/uart_shadow   && $PY -m unittest test_uart_shadow)
(cd archive/demo_followme && $PY test_land_request.py)
```

Expected (2026-11-27): 37 + 10 + 216 + 64 + 5 + 48 + 29 + 25 = **434 tests, 0 failures, 0 errors, 0 skips**, plus
`test_onboard_selection.py` **ALL PASS**. A skip means a fixture is missing. Importing
`picamera2` (root suites, `test_mavlink_adapter`, `test_land_request`) makes libcamera enumerate the `/dev/video*`
nodes; no camera is started.

## Hardware safety restrictions

Physical transmission is disabled in code. Each switch is a module constant that must stay `False` unless a
specific, reviewed and approved test plan says otherwise:

| Switch | File |
|---|---|
| `PHYSICAL_UART_ALLOWED` | `bridge/flight_tx_lock.py` (stays `False`; `guided_bridge_uart.py` passes `allow_physical=True` to the lock instead) |

- Never run a bridge against the real flight controller without an approved test step.
- Props off, and an independent way to cut motor power, for any powered test.

## What is and is not verified

| Area | Offline (this repo's tests) | Real hardware |
|---|---|---|
| Vision pipeline, tracking, validation, pose commands, selection, follow controller | Tested with synthetic and recorded data | Live IMX500 sessions were recorded in Oct 2026 (the fixtures come from them); detection quality is not re-verified here |
| MAVLink adapter, safety gate, UART transports | Tested (fakes, pty, recorded STM32 bytes) | RX/link checks with the STM32 recorded in project notes (Oct 2026) |
| GUIDED bridge | Tested (loopback, fake UART for `guided_bridge_uart.py`) | SITL/Gazebo; real flight 2026-11-24: GUIDED person following incl. yaw confirmed by the team (other functions not recorded here). The 2026-11-27 reorganisation was checked offline and with the services started, not yet in flight |
| CDR demo / vision LAND | Tested (`test_land_request`) | SITL/Gazebo only |

## Known limitations

- `vision/core/` is a manual copy of the Windows project's modules and can drift from it. Helpers the Pi never
  calls were removed on 2026-11-27: `follow_shadow.default_log_path` / `file_sha256` / `create_shadow` and
  `geometry_utils.edge_gaps` / `center` / `center_distance` (the Windows `src/` still has them).
- The baud must match the flight controller's `SERIALn_BAUD`. A firmware reflash can reset it; a mismatch shows up
  as a few garbage bytes per second instead of MAVLink.
- `test_onboard_selection.py` is a script, not a `unittest` module.
- `follow_config.py` line 13 still mentions the old project path, in a docstring only. Its SHA-256 is pinned by
  `test_mavlink_adapter.Step9Preserved`.
- Windows-side deployment scripts (for example `cdr_demo.ps1`) still target the old Pi path
  `~/imx500_smoketest_20261017`, and have not been updated.
- Model provenance and redistribution rights are only partly known (see `docs/MODEL.md`).
- `requirements-pi.txt` has not been tested as a clean install.
