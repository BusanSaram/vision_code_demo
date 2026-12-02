# Last safety filter before the flight controller: every outgoing MAVLink message is checked here.
# 요약: Pi가 FC로 보내는 모든 메시지를 다시 해석해서, 허용된 4종류(값 범위 포함)만 통과시키고 나머지는 버린다.
#       속도 상한(MAX_VX)과 회전 상한(MAX_YAW_RATE)의 마지막 관문이다.
#
# Created by guided_supervisor.GuidedControlBridge; it wraps the transport (UART or mavlink-router UDP).
# Every outgoing write is decoded again and passed on only if it is exactly one of these four:
# 1. HEARTBEAT: the companion heartbeat (type 18, autopilot 8, status ACTIVE), at most one per 0.5 s
# 2. COMMAND_LONG SET_MESSAGE_INTERVAL for the streams in STREAM_REQUESTS, at most MAX_INTERVAL_REQUESTS
# 3. SET_POSITION_TARGET_LOCAL_NED: frame 9, type_mask 1479, only vx and yaw_rate set,
#    0 <= vx <= MAX_VX, |yaw_rate| <= MAX_YAW_RATE, supervisor ACTIVE or STOPPING, FC fresh + ARMED + GUIDED
# 4. COMMAND_LONG DO_SET_MODE(LAND): the exact AI LAND request, at most MAX_LAND_REQUESTS,
#    only with a fresh vision LAND request of this session and the FC fresh + ARMED + GUIDED
# Anything else (arm, other modes, takeoff, RC override, PARAM_SET, ...) is dropped and reported.
#
# Hardware interlock: the constructor refuses a serial port unless allow_physical=True is given;
# only guided_bridge_uart.py passes it (the real drone entry point). The router path is UDP, not serial.

import collections
import math
import time

from pymavlink.dialects.v20 import ardupilotmega as mav

PHYSICAL_UART_ALLOWED = False

PI_SYSID, PI_COMPID = 1, mav.MAV_COMP_ID_ONBOARD_COMPUTER
FC_SYSID, FC_COMPID = 1, mav.MAV_COMP_ID_AUTOPILOT1
COPTER_GUIDED = 4
FRAME = mav.MAV_FRAME_BODY_OFFSET_NED  # 9
TYPE_MASK = 1479
MAX_VX = 1.50
MAX_YAW_RATE = math.radians(30.0)
EPS = 1e-6  # float32 round trip
FC_HEARTBEAT_MAX_AGE_S = 1.5
MIN_HEARTBEAT_GAP_S = 0.5
MAX_INTERVAL_REQUESTS = 60  # 7 streams x up to 3 attempts per FC link epoch (was 20 with 1-2 streams)
STREAM_REQUESTS = {  # msg id -> interval us
    mav.MAVLINK_MSG_ID_EKF_STATUS_REPORT: 500000,  # 193, 2 Hz: position estimate health (a precondition)
    mav.MAVLINK_MSG_ID_SYS_STATUS: 1000000,  # 1, 1 Hz: sensor health + battery (live view only)
    mav.MAVLINK_MSG_ID_GPS_RAW_INT: 1000000,  # 24, 1 Hz: fix type + satellites (live view only)
    mav.MAVLINK_MSG_ID_RAW_IMU: 1000000,  # 27, 1 Hz: gyro / accel / compass values (live view only)
    mav.MAVLINK_MSG_ID_SCALED_PRESSURE: 1000000,  # 29, 1 Hz: baro pressure / temperature (live view only)
    mav.MAVLINK_MSG_ID_ATTITUDE: 1000000,  # 30, 1 Hz: AHRS roll / pitch / yaw (live view only)
    mav.MAVLINK_MSG_ID_GLOBAL_POSITION_INT: 1000000,  # 33, 1 Hz: relative altitude (live view only)
}
ALLOWED_HEARTBEAT = (mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE)
COPTER_LAND = 9
MAX_LAND_REQUESTS = 5
ALLOWED_LAND_REQUEST = (FC_SYSID, FC_COMPID, mav.MAV_CMD_DO_SET_MODE, 0,
                        float(mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED), float(COPTER_LAND), 0.0, 0.0, 0.0, 0.0, 0.0)


def _is_physical(inner):
    # True if the transport (or something it holds) is a serial port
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
    # decoded message fields, for the blocked-message log
    p = mav.MAVLink(None)
    p.robust_parsing = True
    try:
        return [{k: (bytes(v).hex() if isinstance(v, (bytes, bytearray)) else v) for k, v in m.to_dict().items()}
                for m in p.parse_buffer(bytes(data)) or []]
    except Exception as e:  # noqa: BLE001 - logging only
        return [{"error": repr(e)}]


class GuidedFlightTxLock:
    # transport wrapper
    # read(): passes FC messages through and remembers the FC heartbeat time, armed state and mode
    # write(): sends a message only if _check() accepts it, otherwise drops and counts it

    def __init__(self, inner, movement_permitted, clock=time.monotonic, on_blocked=None, land_permitted=None,
                 allow_physical=False):
        if not (PHYSICAL_UART_ALLOWED or allow_physical) and _is_physical(inner):
            raise PermissionError("STEP 17: the operational GUIDED lock refuses a physical serial transport")
        self._inner = inner
        self._movement_permitted = movement_permitted
        self._land_permitted = land_permitted or (lambda: False)  # default: no LAND request ever passes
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
            # the FC's own heartbeat: remember when, armed or not, and which mode
            if (m.get_type() == "HEARTBEAT" and (m.get_srcSystem(), m.get_srcComponent()) == (FC_SYSID, FC_COMPID)
                    and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA):
                self.fc_heartbeat_t = now
                self.fc_armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                self.fc_mode = m.custom_mode
            for cb in self.listeners:
                cb(m, now)
        return data

    def fc_flight_ready(self, now):
        # FC heartbeat fresh, ARMED and in GUIDED: needed for every velocity and LAND message
        if self.fc_heartbeat_t == None:
            return False
        heartbeat_age = now - self.fc_heartbeat_t
        heartbeat_fresh = 0.0 <= heartbeat_age <= FC_HEARTBEAT_MAX_AGE_S
        return heartbeat_fresh & (self.fc_armed == True) & (self.fc_mode == COPTER_GUIDED)

    def write(self, data):
        now = self._clock()
        reason, kind, m = self._check(bytes(data), now)

        # refused: count it, report it, do not send
        if reason is not None:
            self.blocked[reason] += 1
            self.blocked_types[kind] += 1
            if self.on_blocked is not None:
                self.on_blocked(now, kind, reason, describe(data))
            return

        # accepted: count it by type, then send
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
        # returns (reason, kind, msg); reason None = allowed (rules at the top of this file)
        # decode the bytes: exactly one valid, unsigned MAVLink2 frame from the Pi
        p = mav.MAVLink(None)
        try:
            msgs = p.parse_buffer(data) or []
        except Exception:  # noqa: BLE001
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

        # 1. companion heartbeat
        if kind == "HEARTBEAT":
            if (m.type, m.autopilot, m.base_mode, m.custom_mode, m.system_status) != ALLOWED_HEARTBEAT:
                return "HEARTBEAT fields not the companion heartbeat", kind, m
            if self._last_heartbeat_out is not None and now - self._last_heartbeat_out < MIN_HEARTBEAT_GAP_S:
                return "HEARTBEAT rate limit", kind, m
            return None, kind, m

        # 4. the AI LAND request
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

        # 2. telemetry stream requests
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

        # 3. velocity command (forward speed + yaw rate)
        if kind == "SET_POSITION_TARGET_LOCAL_NED":
            vals = (m.x, m.y, m.z, m.vx, m.vy, m.vz, m.afx, m.afy, m.afz, m.yaw, m.yaw_rate)
            if not all(math.isfinite(v) for v in vals):
                return "SPT non-finite field", kind, m

            # body frame, velocity + yaw rate only
            target = (m.target_system, m.target_component, m.coordinate_frame, m.type_mask)
            if target != (FC_SYSID, FC_COMPID, FRAME, TYPE_MASK):
                return "SPT target/frame/type_mask not allowed", kind, m

            # every field except vx and yaw_rate must be 0
            other_fields = (m.x, m.y, m.z, m.vy, m.vz, m.afx, m.afy, m.afz, m.yaw)
            if any(v != 0.0 for v in other_fields):
                return "SPT field outside forward+yaw-rate", kind, m

            # speed limits: 0 <= vx <= 1.5 m/s (never backward), |yaw rate| <= 30 deg/s
            vx_ok = 0.0 <= m.vx <= MAX_VX + EPS
            yaw_ok = abs(m.yaw_rate) <= MAX_YAW_RATE + EPS
            if not (vx_ok & yaw_ok):
                return "SPT velocity/yaw-rate out of range", kind, m

            # only while the supervisor is following (or sending zeros) and the FC is armed in GUIDED
            if not self._movement_permitted():
                return "SPT while supervisor not ACTIVE/STOPPING", kind, m
            if not self.fc_flight_ready(now):
                return "SPT while FC not fresh+ARMED+GUIDED", kind, m
            return None, kind, m

        return "message type not allowed", kind, m

    def close(self):
        self._inner.close()
