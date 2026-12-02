"""Strict filter for Pi -> SITL datagrams in the Windows relay. NOT in the drone's flight path.
요약: 예전 Windows 시뮬레이터 릴레이용 필터. 실제 비행 경로에서는 쓰지 않는다 (shadow_bridge 테스트에서만 호출).
      그래서 아래 한계값(0.20 m/s, 20 deg/s)은 비행 한계가 아니다; 비행 한계는 flight_tx_lock.py.

Fail closed: a datagram is forwarded
only if EVERY byte belongs to a complete, checksum-valid MAVLink 2 frame that passes all checks below; otherwise the
whole datagram is dropped and nothing reaches SITL.

    source      UDP source address must be exactly the Pi adapter (ip, port)
    framing     MAVLink 2 only (magic 0xFD), unsigned (incompat_flags 0), compat_flags 0, complete frame, CRC incl.
                CRC_EXTRA valid (pymavlink decoder), exactly one message per frame
    sender      system 1 / component 191 (MAV_COMP_ID_ONBOARD_COMPUTER) = the Pi adapter
    allowlist   HEARTBEAT: type ONBOARD_CONTROLLER, autopilot INVALID, base_mode 0, custom_mode 0
                SET_POSITION_TARGET_LOCAL_NED: target 1/1, frame BODY_OFFSET_NED (9), type_mask 1479,
                position / acceleration / yaw 0, vy = vz = 0, 0 <= vx <= 0.20 m/s, |yaw_rate| <= 20 deg/s, finite
Everything else (COMMAND_LONG/INT, SET_MODE, RC override, MANUAL_CONTROL, PARAM_SET, missions, ...) is rejected.
The value checks repeat the adapter's own limits on purpose (second, independent layer).
"""

import math
import struct
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

PI_SYSTEM = 1
PI_COMPONENT = mav.MAV_COMP_ID_ONBOARD_COMPUTER  # 191
TARGET_SYSTEM, TARGET_COMPONENT = 1, mav.MAV_COMP_ID_AUTOPILOT1
FRAME = mav.MAV_FRAME_BODY_OFFSET_NED  # 9
TYPE_MASK = 1479
MAX_VX = 0.20 + 1e-6  # float32 rounding of 0.20
MAX_YAW_RATE = math.radians(20.0) + 1e-6
MAX_DATAGRAM = 1024
HEADER, CRC_LEN = 10, 2
ALLOWED = {mav.MAVLINK_MSG_ID_HEARTBEAT: "HEARTBEAT",
           mav.MAVLINK_MSG_ID_SET_POSITION_TARGET_LOCAL_NED: "SET_POSITION_TARGET_LOCAL_NED"}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str  # "OK" or the first failed check
    messages: tuple = ()  # message type names (accepted datagrams only)


def _reject(reason):
    return Verdict(False, reason)


def _check_heartbeat(m):
    if (m.type, m.autopilot, m.base_mode, m.custom_mode) != (mav.MAV_TYPE_ONBOARD_CONTROLLER,
                                                            mav.MAV_AUTOPILOT_INVALID, 0, 0):
        return "HEARTBEAT_FIELDS"
    return None


def _check_target(m):
    values = (m.x, m.y, m.z, m.vx, m.vy, m.vz, m.afx, m.afy, m.afz, m.yaw, m.yaw_rate)
    if not all(math.isfinite(v) for v in values):
        return "NON_FINITE"
    if (m.target_system, m.target_component) != (TARGET_SYSTEM, TARGET_COMPONENT):
        return "TARGET_ID"
    if m.coordinate_frame != FRAME or m.type_mask != TYPE_MASK:
        return "FRAME_OR_MASK"
    if any(v != 0.0 for v in (m.x, m.y, m.z, m.afx, m.afy, m.afz, m.yaw, m.vy, m.vz)):
        return "UNUSED_FIELD_NONZERO"
    if not 0.0 <= m.vx <= MAX_VX:
        return "VX_RANGE"
    if abs(m.yaw_rate) > MAX_YAW_RATE:
        return "YAW_RATE_RANGE"
    return None


def _split(data):
    """Complete MAVLink 2 frames, or an error string."""
    frames, i = [], 0
    while i < len(data):
        if data[i] == 0xFE:
            return "MAVLINK1"
        if data[i] != 0xFD:
            return "BAD_MAGIC"
        if len(data) - i < HEADER:
            return "TRUNCATED"
        length, incompat, compat = data[i + 1], data[i + 2], data[i + 3]
        if incompat != 0:
            return "SIGNED_OR_INCOMPAT_FLAGS"
        if compat != 0:
            return "COMPAT_FLAGS"
        end = i + HEADER + length + CRC_LEN
        if end > len(data):
            return "TRUNCATED"
        frames.append(data[i:end])
        i = end
    return frames


def check_datagram(data: bytes, source, expected_source) -> Verdict:
    if tuple(source) != tuple(expected_source):
        return _reject("SOURCE_ADDRESS")
    if not data:
        return _reject("EMPTY")
    if len(data) > MAX_DATAGRAM:
        return _reject("TOO_LARGE")
    frames = _split(bytes(data))
    if isinstance(frames, str):
        return _reject(frames)
    names = []
    for frame in frames:
        sysid, compid = frame[5], frame[6]
        msgid = struct.unpack("<I", frame[7:10] + b"\x00")[0]
        if (sysid, compid) != (PI_SYSTEM, PI_COMPONENT):
            return _reject("SOURCE_ID")
        if msgid not in ALLOWED:
            return _reject("MESSAGE_NOT_ALLOWED")
        parser = mav.MAVLink(None)
        parser.robust_parsing = False
        try:
            msgs = parser.parse_buffer(frame) or []
        except Exception:  # pymavlink raises MAVError on CRC / length mismatch
            return _reject("CRC_OR_DECODE")
        if len(msgs) != 1 or msgs[0].get_msgId() != msgid or parser.buf_len() != 0:
            return _reject("CRC_OR_DECODE")
        m = msgs[0]
        if (m.get_srcSystem(), m.get_srcComponent()) != (PI_SYSTEM, PI_COMPONENT):
            return _reject("SOURCE_ID")
        problem = _check_heartbeat(m) if msgid == mav.MAVLINK_MSG_ID_HEARTBEAT else _check_target(m)
        if problem:
            return _reject(problem)
        names.append(ALLOWED[msgid])
    return Verdict(True, "OK", tuple(names))
