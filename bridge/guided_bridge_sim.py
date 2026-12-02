"""GUIDED bridge entry point for ArduPilot SITL simulation only (not used on the drone).
요약: 시뮬레이터용 bridge. 실제 드론은 guided_bridge_uart.py를 쓰고, 이 파일에서는 Tail과
      serial_forwarder_check만 가져다 쓴다.

    pipeline follow_shadow.jsonl (read-only tail) -> GuidedControlBridge (DISABLED at start) -> GuidedFlightTxLock
    -> transport:
         --transport loopback-tcp  LoopbackTcpTransport -> SITL serial port on this machine (WSL)
         --transport relay-udp     UdpTransport (bridge/mavlink) -> Windows relay
                                   (mav_relay_win.py, uplink filtered) -> WSL SITL; the same path the Gazebo demos use

There is deliberately no serial / UART option: GuidedFlightTxLock refuses serial transports (PHYSICAL_UART_ALLOWED
= False) and the physical STM32 is reachable only through a serial device. A network transport can reach it only if
some process on this host forwards network MAVLink to a serial port, so the bridge refuses to start while any
process holds a serial device (serial_forwarder_check). The physical entry point is guided_bridge_uart.py.
Relay path note: the relay forwards only HEARTBEAT / SET_POSITION_TARGET_LOCAL_NED, so SITL must stream
EKF_STATUS_REPORT on that link by parameters (step17b_relay.parm); the bridge's own
SET_MESSAGE_INTERVAL requests are dropped by the relay, which is harmless.

AI control is managed only by the pilot's RC LOITER/GUIDED switch: it starts after the pilot
switches the armed vehicle INTO GUIDED, once every precondition holds (armed, GUIDED, EKF position, fresh
telemetry / AI), and stops on a switch out of GUIDED or any automatic safety stop; see guided_supervisor.py.
There are no manual operator commands (no AUTHORIZE, no DISABLE, no control file). Stopping this process
(SIGTERM / SIGINT / --seconds elapsed) is not a flight control: an ACTIVE bridge first sends 1 s of explicit zero.
Usage: python3 guided_bridge_sim.py RUN_DIR PREFIX [--transport relay-udp] [--seconds 600]
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "bridge" / "mavlink"), str(PROJECT / "vision" / "core"), str(PROJECT / "vision")]

from guided_supervisor import STOP_ZERO_S, GuidedControlBridge  # noqa: E402
from sim_transport import LoopbackTcpTransport  # noqa: E402

SERIAL_PREFIXES = ("/dev/ttyAMA", "/dev/ttyS", "/dev/ttyACM", "/dev/ttyUSB", "/dev/serial", "/dev/ttyTHS")


def serial_forwarder_check(proc="/proc"):
    """Processes on this host that hold a serial device open (pid, cmdline, device). Empty list = none."""
    found = []
    for pdir in Path(proc).glob("[0-9]*"):
        try:
            fds = list((pdir / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target.startswith(SERIAL_PREFIXES):
                try:
                    cmd = (pdir / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
                except OSError:
                    cmd = "?"
                found.append((pdir.name, cmd, target))
    return found


def make_transport(kind, host, port, local, remote):
    if kind == "loopback-tcp":
        return LoopbackTcpTransport(host, port)
    if kind == "relay-udp":
        from udp_transport import UdpTransport  # bridge/mavlink/udp_transport.py
        hp = lambda s: (s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1]))  # noqa: E731
        return UdpTransport(local=hp(local), remote=hp(remote))
    raise ValueError(kind)


class Tail:
    """Reads lines appended to a growing file (like `tail -f`); used for follow_shadow.jsonl."""

    def __init__(self, path, from_end=True):
        self.path, self.f, self.from_end = Path(path), None, from_end

    def lines(self):
        if self.f is None:
            if not self.path.exists():
                return []
            self.f = open(self.path, "r")
            if self.from_end:
                self.f.seek(0, os.SEEK_END)
        out = []
        while True:
            pos = self.f.tell()
            line = self.f.readline()
            if not line:
                break
            if not line.endswith("\n"):
                self.f.seek(pos)
                break
            out.append(line)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("prefix")
    ap.add_argument("--transport", choices=("loopback-tcp", "relay-udp"), default="loopback-tcp")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5762)
    ap.add_argument("--local", default="0.0.0.0:14550", help="relay-udp: local bind (as live_ai_bridge)")
    ap.add_argument("--remote", default="192.168.137.1:14551", help="relay-udp: Windows relay (as live_ai_bridge)")
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--pipeline-pid", type=int, default=None,
                    help="imx_pose_tracking.py PID: after the FC disarms following an AI LAND, send it SIGUSR1 (its "
                         "session reset) so the next flight starts in SEARCHING instead of a stale LAND_REQUESTED")
    a = ap.parse_args()
    holders = serial_forwarder_check()
    if holders:
        print(f"REFUSED: a process holds a serial device and could forward MAVLink to a flight controller: {holders}")
        return 2
    now = time.monotonic
    ev_f = open(f"{a.prefix}_events.txt", "a", buffering=1)
    rows_f = open(f"{a.prefix}_rows.jsonl", "a", buffering=1)

    def ev(t, text):
        line = f"{t:.2f} [{time.strftime('%H:%M:%S')}] {text}"
        ev_f.write(line + "\n")
        print(line, flush=True)

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, f: stop.append(s))
    shadow = Tail(Path(a.run_dir) / "follow_shadow.jsonl")
    br = GuidedControlBridge(make_transport(a.transport, a.host, a.port, a.local, a.remote), now, on_event=ev)
    where = f"{a.host}:{a.port}" if a.transport == "loopback-tcp" else f"{a.local} -> relay {a.remote}"
    ev(now(), f"STEP 17 GUIDED bridge (SIMULATION, {a.transport}) start: {where}, state DISABLED; AI control "
              f"only via the pilot's RC switch to GUIDED (no manual commands)")
    start = next_tick = now()
    last_status = 0.0
    resets_sent = 0

    def reset_pipeline(t):
        try:
            cmd = Path(f"/proc/{a.pipeline_pid}/cmdline").read_bytes().decode(errors="replace")
        except OSError:
            cmd = ""
        if "imx_pose_tracking" not in cmd:
            ev(t, f"pipeline session reset NOT sent: pid {a.pipeline_pid} is not imx_pose_tracking.py")
            return
        os.kill(a.pipeline_pid, signal.SIGUSR1)
        ev(t, f"pipeline session reset (SIGUSR1 -> pid {a.pipeline_pid}) after the AI LAND + disarm")

    while now() - start < a.seconds and not stop:
        t = now()
        for line in shadow.lines():
            if line.startswith('{"type":"new"'):
                try:
                    br.submit_record(json.loads(line), t)
                except ValueError:
                    pass
        if t >= next_tick:
            next_tick = max(next_tick + 0.1, t - 0.05)
            r = br.tick(t)
            rows_f.write(json.dumps({"t": round(t, 3), "action": r.action.value, "why": r.reason.value,
                                     **br.status(t)}) + "\n")
            if br.ai_land_completed > resets_sent:
                resets_sent = br.ai_land_completed
                if a.pipeline_pid:
                    reset_pipeline(t)
            if t - last_status >= 5:
                last_status = t
                ev(t, f"status {br.status(t)}")
        time.sleep(0.005)
    t = now()
    if br.state == "ACTIVE":
        br._shutdown_stop(t)
        end = t + STOP_ZERO_S + 0.3
        while now() < end and br.state != "DISABLED":
            br.tick(now())
            time.sleep(0.1)
    br.lock.close()
    ev(now(), f"bridge end: state {br.state}; tx {dict(br.lock.passed)}; blocked {dict(br.lock.blocked_types)}")


if __name__ == "__main__":
    sys.exit(main())
