# Main bridge program on the Pi (service drone-bridge): reads follow_shadow.jsonl and calls the
# Guided Supervisor every 0.1 s; bytes go to the FC over UART (or through mavlink-router).

import argparse
import json
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "bridge" / "mavlink"), str(PROJECT / "vision" / "core"), str(PROJECT / "vision")]

# Only two file helpers come from the simulator file (Tail reads follow_shadow.jsonl as it grows).
from guided_bridge_sim import Tail, serial_forwarder_check
from guided_supervisor import STOP_ZERO_S, GuidedControlBridge
from live_view import LEGEND, event_line, header_block, row, values_row
from pose_gate import BridgeStateWriter
from serial_transport import DEFAULT_BAUD, DEFAULT_PORT
from uart_reconnect import ReconnectingSerial


def make_bridge(transport, clock, on_event=None):
    return GuidedControlBridge(transport, clock, on_event=on_event, allow_physical=True, no_person_land=False)


DEFAULT_ROUTER = "127.0.0.1:14551"
ROUTER_PROCESS = "mavlink-routerd"


def make_router_transport(addr):
    from udp_transport import UdpTransport
    host, port = addr.rsplit(":", 1)
    return UdpTransport(local=("127.0.0.1", 0), remote=(host, int(port)))


def fc_access_problem(holders, via_router):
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
        # Direct UART (/dev/ttyAMA0, 921600). The drone service uses --via-router (UDP to mavlink-router) instead.
        link = ReconnectingSerial(a.port, a.baud, clock=now, on_event=ev)
        where = f"REAL UART {a.port} @ {a.baud}"
    # GuidedControlBridge = the Guided Supervisor (bridge/guided_supervisor.py).
    br = make_bridge(link, now, on_event=ev)
    # TIDR 12-6: writes bridge_state.json, which vision's PoseGate reads.
    state_file = BridgeStateWriter(a.run_dir, clock=now)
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
                    # Each new vision record goes to the supervisor (a LAND request is noticed here, TIDR 5-1).
                    br.submit_record(rec, t)
                    last_ai = rec
                except ValueError:
                    pass
        if t >= next_tick:
            next_tick = max(next_tick + 0.1, t - 0.05)
            # Every 0.1 s: one supervisor tick, then the bridge state is written for the pose gate (12-6).
            r = br.tick(t)
            state_file.update(br.state)
            rows_f.write(json.dumps({"t": round(t, 3), "action": r.action.value, "why": r.reason.value,
                                     **br.status(t)}) + "\n")
            if t - last_status >= 5:
                last_status = t
                ev(t, f"status {br.status(t)}")
            if a.live and t - last_live >= 1.0:
                last_live = t
                if rows_printed and rows_printed % 10 == 0:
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
    state_file.update("STOPPED")
    br.lock.close()
    ev(now(), f"bridge end: state {br.state}; tx {dict(br.lock.passed)}; blocked {dict(br.lock.blocked_types)}")
    if a.live:
        print(f"logs: {a.prefix}_events.txt, {a.prefix}_rows.jsonl", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
