"""Shadow bridge (TEST ONLY): real FollowController outputs -> the adapter decision logic, nothing transmitted.
요약: 테스트용. 단, 여기 있는 command_from_record()는 실제 비행 경로에서도 쓴다 (guided_supervisor가 import).

Used in flight: command_from_record() converts a follow_shadow.jsonl "new" record for
guided_supervisor.GuidedControlBridge.submit_record(). The ShadowBridge class itself is test only.
Nothing is transmitted: both adapters use transport.MockTransport (in-memory); this module imports no socket and no
UdpTransport.

    prod     MavlinkAdapter, NEVER enabled -> every tick must be BLOCK/DISABLED (what the real path does today)
    whatif   MavlinkAdapter, enabled once at start, fed SYNTHETIC vehicle state every tick (autopilot 1/1 HEARTBEAT
             armed + GUIDED, EKF_STATUS_REPORT healthy) -> shows what the gate WOULD send while flying. Its frames
             stay in memory; each is checked with the relay's uplink_filter.check_datagram().

Input = one shadow-log "new" record (follow_shadow.ShadowFollower format), live from the running pipeline's
follow_shadow.jsonl (read-only tail) or replayed. Conversion keeps the existing semantics:
    command        FollowCommand(state, reason, fwd, yaw, hold, land, target_id, stage) from record["ctl"]
    selection      SelectionState from record["input"]["sel_state"]
    result_t       record["input"]["result_t"] (AI result time, the same clock the FollowController uses)
A record whose ctl cannot form a valid FollowCommand is submitted as-is (dict): the gate treats it as INVALID_COMMAND.
"""

import math

from pymavlink.dialects.v20 import ardupilotmega as mav

import uplink_filter
from follow_controller import FollowCommand, FollowState
from mavlink_adapter import MavlinkAdapter
from target_selector import SelectionState
from transport import MockTransport

EKF_GOOD = (mav.EKF_ATTITUDE | mav.EKF_VELOCITY_HORIZ | mav.EKF_VELOCITY_VERT | mav.EKF_POS_HORIZ_REL
            | mav.EKF_POS_HORIZ_ABS | mav.EKF_POS_VERT_ABS)
FILTER_SRC = ("in-memory", 0)


def command_from_record(rec):
    """(command, selection_state, result_t) exactly as the pipeline produced them."""
    ctl, inp = rec["ctl"], rec["input"]
    try:
        cmd = FollowCommand(FollowState(ctl["state"]), ctl["reason"], float(ctl["fwd"]), float(ctl["yaw"]),
                            bool(ctl["hold"]), bool(ctl["land"]), ctl["target_id"], stage=ctl["stage"])
    except (KeyError, ValueError, TypeError):
        cmd = dict(ctl)  # malformed -> the gate decides INVALID_COMMAND
    try:
        sel = SelectionState(inp["sel_state"])
    except (KeyError, ValueError):
        sel = None
    return cmd, sel, inp.get("result_t")


class ShadowBridge:
    def __init__(self, now):
        self.prod_tr = MockTransport()
        self.prod = MavlinkAdapter(self.prod_tr)
        self.whatif_tr = MockTransport()
        self.whatif = MavlinkAdapter(self.whatif_tr)
        self._veh = mav.MAVLink(None, srcSystem=1, srcComponent=1)
        self._parser = mav.MAVLink(None)
        self._parser.robust_parsing = True
        self._feed_vehicle()
        self.whatif.tick(now)  # learn the synthetic vehicle state, then enable (operator action in real use)
        self.whatif.enable(now)
        self.last = None
        self.filter_failures = 0

    def _pack(self, msg):
        data = msg.pack(self._veh)
        self._veh.seq = (self._veh.seq + 1) % 256
        return data

    def _feed_vehicle(self):
        self.whatif_tr.feed(self._pack(self._veh.heartbeat_encode(
            mav.MAV_TYPE_QUADROTOR, mav.MAV_AUTOPILOT_ARDUPILOTMEGA,
            mav.MAV_MODE_FLAG_SAFETY_ARMED | mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4, mav.MAV_STATE_ACTIVE)))
        self.whatif_tr.feed(self._pack(self._veh.ekf_status_report_encode(EKF_GOOD, 0.05, 0.05, 0.05, 0.05, 0.0)))

    def submit(self, rec):
        """Live / log path: a shadow-log record (values rounded by follow_shadow.command_record)."""
        cmd, sel, result_t = command_from_record(rec)
        return self.submit_command(cmd, sel, result_t, rec)

    def submit_command(self, cmd, sel, result_t, rec):
        """Direct path: the FollowCommand object itself (no log rounding); rec is kept for logging only."""
        self.last = rec
        new_prod = self.prod.submit(cmd, result_t, sel)
        new_whatif = self.whatif.submit(cmd, result_t, sel)
        return new_prod, new_whatif

    def tick(self, now):
        n_prod = len(self.prod_tr.written)
        rp = self.prod.tick(now)
        self._feed_vehicle()
        n_w = len(self.whatif_tr.written)
        rw = self.whatif.tick(now)
        frames = []
        for chunk in self.whatif_tr.written[n_w:]:
            v = uplink_filter.check_datagram(chunk, FILTER_SRC, FILTER_SRC)
            if not v.ok:
                self.filter_failures += 1
            for m in self._parser.parse_buffer(chunk) or []:
                if m.get_type() == "SET_POSITION_TARGET_LOCAL_NED":
                    frames.append({"vx": m.vx, "vy": m.vy, "vz": m.vz, "yaw_rate": m.yaw_rate,
                                   "filter_ok": v.ok})
        prod_types = sorted({m.get_type() for c in self.prod_tr.written[n_prod:]
                             for m in (self._parser.parse_buffer(c) or [])})
        rec = self.last
        ctl = rec["ctl"] if rec else {}
        return {
            "now": round(now, 3),
            "rec_t": rec and rec["t"], "result_t": rec and rec["input"].get("result_t"),
            "sel_state": rec and rec["input"].get("sel_state"), "target_id": ctl.get("target_id"),
            "ctl_state": ctl.get("state"), "stage": ctl.get("stage"), "reason": ctl.get("reason"),
            "fwd": ctl.get("fwd"), "yaw": ctl.get("yaw"),
            "prod": f"{rp.action.value}/{rp.reason.value}", "prod_written": prod_types,
            "whatif": f"{rw.action.value}/{rw.reason.value}", "land_requested": rw.land_requested,
            "cmd_age": None if rw.command_age is None else round(rw.command_age, 3),
            "sent": frames[-1] if frames else None,
            "sent_yaw_dps": None if not frames else round(math.degrees(frames[-1]["yaw_rate"]), 4),
        }
