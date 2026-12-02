# Flight TX Lock (TIDR 7-1): the last check on every message the Pi sends to the FC.
# Only 4 kinds pass: our HEARTBEAT, stream requests, the bounded velocity target, the LAND request.
# Anything else (arm, takeoff, other modes, ...) is refused and counted.

import collections
import math
import time

from pymavlink.dialects.v20 import ardupilotmega as mav

PHYSICAL_UART_ALLOWED = False

PI_SYSID, PI_COMPID = 1, mav.MAV_COMP_ID_ONBOARD_COMPUTER
FC_SYSID, FC_COMPID = 1, mav.MAV_COMP_ID_AUTOPILOT1
COPTER_GUIDED = 4
FRAME = mav.MAV_FRAME_BODY_OFFSET_NED
TYPE_MASK = 1479
# TIDR 4-1 / 10-3: second, independent limit: vx must be 0..1.5 m/s and |yaw rate| <= 30 deg/s.
MAX_VX = 1.50
MAX_YAW_RATE = math.radians(30.0)
EPS = 1e-6
# TIDR 6-8: FC heartbeat older than 1.5 s = stale.
FC_HEARTBEAT_MAX_AGE_S = 1.5
MIN_HEARTBEAT_GAP_S = 0.5
MAX_INTERVAL_REQUESTS = 60
STREAM_REQUESTS = {
    mav.MAVLINK_MSG_ID_EKF_STATUS_REPORT: 500000,
    mav.MAVLINK_MSG_ID_SYS_STATUS: 1000000,
    mav.MAVLINK_MSG_ID_GPS_RAW_INT: 1000000,
    mav.MAVLINK_MSG_ID_RAW_IMU: 1000000,
    mav.MAVLINK_MSG_ID_SCALED_PRESSURE: 1000000,
    mav.MAVLINK_MSG_ID_ATTITUDE: 1000000,
    mav.MAVLINK_MSG_ID_GLOBAL_POSITION_INT: 1000000,
}
ALLOWED_HEARTBEAT = (mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE)
# ArduPilot Copter mode numbers: 4 = GUIDED, 9 = LAND.
COPTER_LAND = 9
MAX_LAND_REQUESTS = 5
ALLOWED_LAND_REQUEST = (FC_SYSID, FC_COMPID, mav.MAV_CMD_DO_SET_MODE, 0,
                        float(mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED), float(COPTER_LAND), 0.0, 0.0, 0.0, 0.0, 0.0)


def _is_physical(inner):
    names = {c.__name__ for c in type(inner).__mro__}
    if names & {"SerialTransport", "ReconnectingSerial", "Serial"}:
        return True
    for attr in ("port", "ser", "_t"):
        v = getattr(inner, attr, None)
        if isinstance(v, str) and v.startswith("/dev/"):
            return True
        if v is not None and not isinstance(v, (str, int, float)) and _is_physical(v):
            return True
    return False


def describe(data):
    p = mav.MAVLink(None)
    p.robust_parsing = True
    try:
        return [{k: (bytes(v).hex() if isinstance(v, (bytes, bytearray)) else v) for k, v in m.to_dict().items()}
                for m in p.parse_buffer(bytes(data)) or []]
    except Exception as e:
        return [{"error": repr(e)}]


class GuidedFlightTxLock:
    def __init__(self, inner, movement_permitted, clock=time.monotonic, on_blocked=None, land_permitted=None,
                 allow_physical=False):
        if not (PHYSICAL_UART_ALLOWED or allow_physical) and _is_physical(inner):
            raise PermissionError("STEP 17: the operational GUIDED lock refuses a physical serial transport")
        self._inner = inner
        self._movement_permitted = movement_permitted
        self._land_permitted = land_permitted or (lambda: False)
        self.land_requests = 0
        self._clock = clock
        self.on_blocked = on_blocked
        self.listeners = []
        self._rx = mav.MAVLink(None)
        self._rx.robust_parsing = True
        self.fc_heartbeat_t = None
        self.fc_armed = None
        self.fc_mode = None
        self.rx_bad = 0
        self.passed = collections.Counter()
        self.blocked = collections.Counter()
        self.blocked_types = collections.Counter()
        self.passed_spt_nonzero = 0
        self.interval_requests = 0
        self._last_heartbeat_out = None

    def read(self):
        data = self._inner.read()
        if not data:
            return data
        now = self._clock()
        for m in self._rx.parse_buffer(data) or []:
            if m.get_type() == "BAD_DATA":
                self.rx_bad += 1
                continue
            if (m.get_type() == "HEARTBEAT" and (m.get_srcSystem(), m.get_srcComponent()) == (FC_SYSID, FC_COMPID)
                    and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA):
                # Every FC HEARTBEAT updates this time and the mode / armed state (used by 6-8, 6-6, 12-6).
                self.fc_heartbeat_t = now
                self.fc_armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                self.fc_mode = m.custom_mode
            for cb in self.listeners:
                cb(m, now)
        return data

    # TIDR 12-6 (layer 3): velocity and LAND need a fresh FC heartbeat, ARMED and GUIDED.
    def fc_flight_ready(self, now):
        if self.fc_heartbeat_t == None:
            return False
        heartbeat_age = now - self.fc_heartbeat_t
        heartbeat_fresh = 0.0 <= heartbeat_age <= FC_HEARTBEAT_MAX_AGE_S
        return heartbeat_fresh & (self.fc_armed == True) & (self.fc_mode == COPTER_GUIDED)

    # Every byte the bridge sends comes through here: refused -> counted, never sent; allowed -> UART.
    # Called by: the supervisor (LAND request) and the MAVLink adapter (velocity, heartbeat, stream requests).
    def write(self, data):
        now = self._clock()
        reason, kind, m = self._check(bytes(data), now)

        if reason is not None:
            self.blocked[reason] += 1
            self.blocked_types[kind] += 1
            if self.on_blocked is not None:
                self.on_blocked(now, kind, reason, describe(data))
            return

        if kind == "HEARTBEAT":
            self._last_heartbeat_out = now
        elif kind == "COMMAND_LONG" and m.command == mav.MAV_CMD_DO_SET_MODE:
            self.land_requests += 1
            kind = "COMMAND_LONG_LAND"
        elif kind == "COMMAND_LONG":
            self.interval_requests += 1
        elif m.vx != 0.0 or m.yaw_rate != 0.0:
            self.passed_spt_nonzero += 1
        self.passed[kind] += 1
        self._inner.write(bytes(data))

    def _check(self, data, now):
        p = mav.MAVLink(None)
        try:
            msgs = p.parse_buffer(data) or []
        except Exception:
            return "undecodable", "UNDECODABLE", None
        if len(msgs) != 1 or msgs[0].get_type() == "BAD_DATA":
            return "not exactly one valid frame", msgs[0].get_type() if msgs else "NONE", None
        m = msgs[0]
        kind = m.get_type()
        if bytes(m.get_msgbuf()) != data:
            return "trailing or extra bytes", kind, m
        if data[0] != 0xFD or data[2] != 0:
            return "not an unsigned MAVLink2 frame", kind, m
        if (m.get_srcSystem(), m.get_srcComponent()) != (PI_SYSID, PI_COMPID):
            return "wrong source id", kind, m

        # Rule 1: only our exact companion HEARTBEAT, at most one per 0.5 s.
        if kind == "HEARTBEAT":
            if (m.type, m.autopilot, m.base_mode, m.custom_mode, m.system_status) != ALLOWED_HEARTBEAT:
                return "HEARTBEAT fields not the companion heartbeat", kind, m
            if self._last_heartbeat_out is not None and now - self._last_heartbeat_out < MIN_HEARTBEAT_GAP_S:
                return "HEARTBEAT rate limit", kind, m
            return None, kind, m

        # Rule 4: only the exact LAND request (TIDR 5-1), at most 5, for a valid AI LAND of this session.
        if kind == "COMMAND_LONG" and m.command == mav.MAV_CMD_DO_SET_MODE:
            got = (m.target_system, m.target_component, m.command, m.confirmation, m.param1, m.param2, m.param3,
                   m.param4, m.param5, m.param6, m.param7)
            if got != ALLOWED_LAND_REQUEST:
                return "DO_SET_MODE other than the exact LAND request", kind, m
            if self.land_requests >= MAX_LAND_REQUESTS:
                return "LAND request cap reached", kind, m
            if not self._land_permitted():
                return "LAND request without a valid AI LAND request of the authorized session", kind, m
            if not self.fc_flight_ready(now):
                return "LAND request while FC not fresh+ARMED+GUIDED", kind, m
            return None, kind, m

        # Rule 2: only SET_MESSAGE_INTERVAL for the listed streams. ARM / TAKEOFF are COMMAND_LONG too -> refused here.
        if kind == "COMMAND_LONG":
            ok = ((m.target_system, m.target_component, m.command, m.confirmation) ==
                  (FC_SYSID, FC_COMPID, mav.MAV_CMD_SET_MESSAGE_INTERVAL, 0)
                  and (m.param3, m.param4, m.param5, m.param6, m.param7) == (0.0,) * 5
                  and STREAM_REQUESTS.get(int(m.param1)) == m.param2 and m.param1 == int(m.param1))
            if not ok:
                return "COMMAND_LONG not an allowlisted stream request", kind, m
            if self.interval_requests >= MAX_INTERVAL_REQUESTS:
                return "interval request cap reached", kind, m
            return None, kind, m

        # Rule 3: velocity target, body frame, only vx and yaw rate, within the limits.
        if kind == "SET_POSITION_TARGET_LOCAL_NED":
            vals = (m.x, m.y, m.z, m.vx, m.vy, m.vz, m.afx, m.afy, m.afz, m.yaw, m.yaw_rate)
            if not all(math.isfinite(v) for v in vals):
                return "SPT non-finite field", kind, m

            target = (m.target_system, m.target_component, m.coordinate_frame, m.type_mask)
            if target != (FC_SYSID, FC_COMPID, FRAME, TYPE_MASK):
                return "SPT target/frame/type_mask not allowed", kind, m

            other_fields = (m.x, m.y, m.z, m.vy, m.vz, m.afx, m.afy, m.afz, m.yaw)
            if any(v != 0.0 for v in other_fields):
                return "SPT field outside forward+yaw-rate", kind, m

            # TIDR 4-1 / 10-3: refuses vx below 0 (backward) or above 1.5 m/s, and yaw above 30 deg/s.
            vx_ok = 0.0 <= m.vx <= MAX_VX + EPS
            yaw_ok = abs(m.yaw_rate) <= MAX_YAW_RATE + EPS
            if not (vx_ok & yaw_ok):
                return "SPT velocity/yaw-rate out of range", kind, m

            if not self._movement_permitted():
                return "SPT while supervisor not ACTIVE/STOPPING", kind, m
            if not self.fc_flight_ready(now):
                return "SPT while FC not fresh+ARMED+GUIDED", kind, m
            return None, kind, m

        # TIDR 7-1: everything else is refused.
        return "message type not allowed", kind, m

    def close(self):
        self._inner.close()
