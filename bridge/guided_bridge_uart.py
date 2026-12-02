"""Bridge program (drone-bridge service): follow_shadow.jsonl -> MAVLink velocity commands to the real drone.
요약: 비전이 적은 follow 명령을 읽어서, GUIDED 조건이 맞을 때만 FC(STM32, ArduPilot)로 속도 명령을 보낸다.

Flight path: vision/imx_pose_tracking.py writes RUN_DIR/follow_shadow.jsonl -> this program tails it (main loop
below) -> guided_supervisor.GuidedControlBridge -> flight_tx_lock -> mavlink-router (UDP 14551) or the UART
-> FC. On the drone it runs via bridge/guided_service.sh with --via-router.

Same supervisor (guided_supervisor.GuidedControlBridge), same transmit lock (flight_tx_lock.GuidedFlightTxLock) and
same 10 Hz loop as the SITL entry point guided_bridge_sim.py. Only the transport differs: ReconnectingSerial on the
Pi UART (default /dev/ttyAMA0 @ serial_transport.DEFAULT_BAUD). This is the only entry point that passes
allow_physical=True to the lock; every other path still refuses a serial port.

How it is used: start this bridge (and the vision pipeline, which writes RUN_DIR/follow_shadow.jsonl) BEFORE the
pilot switches to GUIDED, e.g. while hovering in LOITER. From the start the bridge exchanges telemetry with the FC
(DISABLED state: companion HEARTBEAT 1 Hz and one SET_MESSAGE_INTERVAL request for EKF_STATUS_REPORT 2 Hz; the FC
sends HEARTBEAT and EKF_STATUS_REPORT). When the pilot's RC mode switch changes the FC INTO GUIDED while armed, the
bridge activates at once if every precondition holds (fresh FC heartbeat, armed, GUIDED, EKF horizontal position,
fresh AI records) and sends bounded SET_POSITION_TARGET_LOCAL_NED at 10 Hz. A bridge started while the FC is already
in GUIDED does not treat that as an entry. Switching out of GUIDED stops it at once (ArduPilot also ignores velocity
targets outside GUIDED). Limits are the lock's: 0 <= vx <= MAX_VX, |yaw rate| <= MAX_YAW_RATE, vy = vz = 0
(flight_tx_lock.py).

LAND (team decision): the target's DOUBLE_BICEPS pose still sends one DO_SET_MODE(LAND), as in SITL.
The 10 s no-person LAND is OFF: run the pipeline with --no-person-land off, and this bridge also ignores a LAND
request that carries no target (zero velocity, hover in GUIDED) in case the pipeline was started without it.

--live prints one table row per second, stacking downwards (live_view.py): what the Pi receives (FC heartbeat,
armed, mode, EKF, vision state) and sends (message counts, velocity target), and which GUIDED preconditions are
missing, plus a line of sensor values under each row (gyro, accel, compass, baro, attitude; 0 until received).
Events appear between the rows as '>' lines (the periodic status events stay in <prefix>_events.txt only).
It is the same bridge: with --live it still sends velocity targets once the pilot switches the armed FC INTO GUIDED.

The bridge refuses to start while another process holds a serial device, so that only one program talks to the FC.

--via-router [HOST:PORT] (used on the drone): instead of opening the UART itself, the bridge talks UDP to mavlink-router
(default 127.0.0.1:14551 = the router's local 'bridge' endpoint in Mode = Server, ~/mavlink_router/main.conf).
The router owns /dev/ttyAMA0 and forwards the same MAVLink frames both ways, so Mission Planner (router UDP 14550,
over Wi-Fi) can watch while this bridge commands. Only the transport changes: UdpTransport
(not physical, so allow_physical is not needed for it), the same supervisor, lock, limits and preconditions. A lost
router shows up as FC_HEARTBEAT_STALE. In this mode only mavlink-routerd may hold a serial device.
Stopping the process (SIGTERM / SIGINT / --seconds) while ACTIVE first sends 1 s of explicit zero velocity.

Pose gate (TIDR 7-1): this bridge writes its state (DISABLED / ACTIVE / STOPPING, "STOPPED" at exit) to
RUN_DIR/bridge_state.json on every change and at least every 0.5 s (vision/pose_gate.py BridgeStateWriter). The vision
pipeline recognises body poses only while that file is fresh and says ACTIVE, so in LOITER (or with no bridge running)
poses are not recognised at all, and switching out of GUIDED releases the target.

Usage: python3 guided_bridge_uart.py RUN_DIR PREFIX [--port /dev/ttyAMA0] [--baud 921600] [--seconds 3600] [--live]
                                    [--via-router [127.0.0.1:14551]]
"""

import argparse
import json
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "bridge" / "mavlink"), str(PROJECT / "vision" / "core"), str(PROJECT / "vision")]

from guided_bridge_sim import Tail, serial_forwarder_check  # noqa: E402
from guided_supervisor import STOP_ZERO_S, GuidedControlBridge  # noqa: E402
from live_view import LEGEND, event_line, header_block, row, values_row  # noqa: E402
from pose_gate import BridgeStateWriter  # noqa: E402  (vision/pose_gate.py: bridge state -> vision pose gate)
from serial_transport import DEFAULT_BAUD, DEFAULT_PORT  # noqa: E402
from uart_reconnect import ReconnectingSerial  # noqa: E402


def make_bridge(transport, clock, on_event=None):
    """The physical GUIDED bridge: real UART allowed, DOUBLE_BICEPS LAND on, no-person LAND ignored."""
    return GuidedControlBridge(transport, clock, on_event=on_event, allow_physical=True, no_person_land=False)


DEFAULT_ROUTER = "127.0.0.1:14551"  # mavlink-router [UdpEndpoint bridge] Mode = Server (~/mavlink_router/main.conf)
ROUTER_PROCESS = "mavlink-routerd"


def make_router_transport(addr):
    """UDP to mavlink-router's server endpoint HOST:PORT; the router owns the UART and forwards both ways."""
    from udp_transport import UdpTransport  # bridge/mavlink/udp_transport.py
    host, port = addr.rsplit(":", 1)
    return UdpTransport(local=("127.0.0.1", 0), remote=(host, int(port)))


def fc_access_problem(holders, via_router):
    """Why this bridge must not start (None = fine). Direct UART: no other process may hold a serial device.
    Via the router: only mavlink-routerd may hold one (it owns the UART and shares it)."""
    if not via_router:
        return (f"another process holds a serial device (only one program may talk to the FC): {holders}"
                if holders else None)
    others = [h for h in holders if ROUTER_PROCESS not in h[1]]
    return f"a process other than {ROUTER_PROCESS} holds a serial device: {others}" if others else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="vision pipeline run directory (follow_shadow.jsonl is read from here)")
    ap.add_argument("prefix", help="output prefix for <prefix>_events.txt and <prefix>_rows.jsonl")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--seconds", type=float, default=3600.0)
    ap.add_argument("--live", action="store_true",
                    help="print one row per second of received / sent values (stacking table)")
    ap.add_argument("--via-router", nargs="?", const=DEFAULT_ROUTER, default=None, metavar="HOST:PORT",
                    help=f"talk UDP to mavlink-router (default {DEFAULT_ROUTER}) instead of opening the UART")
    a = ap.parse_args(argv)
    holders = serial_forwarder_check()
    problem = fc_access_problem(holders, a.via_router)
    if problem:
        print(f"REFUSED: {problem}")
        return 2
    now = time.monotonic
    ev_f = open(f"{a.prefix}_events.txt", "a", buffering=1)
    rows_f = open(f"{a.prefix}_rows.jsonl", "a", buffering=1)

    def ev(t, text):
        clock_text = time.strftime('%H:%M:%S')
        line = f"{t:.2f} [{clock_text}] {text}"
        ev_f.write(line + "\n")
        if not a.live:
            print(line, flush=True)
        elif not text.startswith("status "):
            print(event_line(clock_text, text), flush=True)

    if a.live:
        print(LEGEND + "\n\n" + header_block(), flush=True)

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, f: stop.append(s))
    shadow = Tail(Path(a.run_dir) / "follow_shadow.jsonl")
    if a.via_router:
        link = make_router_transport(a.via_router)
        where = f"VIA mavlink-router UDP {a.via_router} (the router owns the UART)"
    else:
        link = ReconnectingSerial(a.port, a.baud, clock=now, on_event=ev)
        where = f"REAL UART {a.port} @ {a.baud}"
    br = make_bridge(link, now, on_event=ev)
    state_file = BridgeStateWriter(a.run_dir, clock=now)  # vision recognises body poses only while this says ACTIVE
    state_file.update(br.state)
    ev(now(), f"STEP 18 GUIDED bridge start: {where}, state DISABLED; AI control only via "
              "the pilot's RC switch INTO GUIDED; DOUBLE_BICEPS LAND on, no-person LAND ignored")
    if a.via_router and not holders:
        ev(now(), f"warning: {ROUTER_PROCESS} is not running yet (no UART holder); the FC link stays down until it is")
    start = next_tick = now()
    last_status = last_live = 0.0
    last_ai, r = None, None
    rows_printed = 0
    while now() - start < a.seconds and not stop:
        t = now()
        for line in shadow.lines():
            if line.startswith('{"type":"new"'):
                try:
                    rec = json.loads(line)
                    br.submit_record(rec, t)
                    last_ai = rec
                except ValueError:
                    pass
        if t >= next_tick:
            next_tick = max(next_tick + 0.1, t - 0.05)
            r = br.tick(t)
            state_file.update(br.state)
            rows_f.write(json.dumps({"t": round(t, 3), "action": r.action.value, "why": r.reason.value,
                                     **br.status(t)}) + "\n")
            if t - last_status >= 5:
                last_status = t
                ev(t, f"status {br.status(t)}")
            if a.live and t - last_live >= 1.0:
                last_live = t
                if rows_printed and rows_printed % 10 == 0:  # two lines per second: headers every 10 s
                    print(header_block(), flush=True)
                print(row(br, t, last_ai, r, t - start), flush=True)
                print(values_row(br), flush=True)
                rows_printed += 1
        time.sleep(0.005)
    t = now()
    if br.state == "ACTIVE":
        br._shutdown_stop(t)
        end = t + STOP_ZERO_S + 0.3
        while now() < end and br.state != "DISABLED":
            br.tick(now())
            state_file.update(br.state)
            time.sleep(0.1)
    state_file.update("STOPPED")  # not ACTIVE: vision turns poses off at once instead of waiting for the file to age
    br.lock.close()
    ev(now(), f"bridge end: state {br.state}; tx {dict(br.lock.passed)}; blocked {dict(br.lock.blocked_types)}")
    if a.live:
        print(f"logs: {a.prefix}_events.txt, {a.prefix}_rows.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
