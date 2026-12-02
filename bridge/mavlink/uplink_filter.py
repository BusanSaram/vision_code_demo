# Old simulator relay filter, NOT in the flight path. Its limits are not the flight limits
# (those are in flight_tx_lock.py and command_mapper.py).

import math
import struct
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

PI_SYSTEM = 1
PI_COMPONENT = mav.MAV_COMP_ID_ONBOARD_COMPUTER
TARGET_SYSTEM, TARGET_COMPONENT = 1, mav.MAV_COMP_ID_AUTOPILOT1
FRAME = mav.MAV_FRAME_BODY_OFFSET_NED
TYPE_MASK = 1479
MAX_VX = 0.20 + 1e-6
MAX_YAW_RATE = math.radians(20.0) + 1e-6
MAX_DATAGRAM = 1024
HEADER, CRC_LEN = 10, 2
ALLOWED = {mav.MAVLINK_MSG_ID_HEARTBEAT: "HEARTBEAT",
           mav.MAVLINK_MSG_ID_SET_POSITION_TARGET_LOCAL_NED: "SET_POSITION_TARGET_LOCAL_NED"}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    messages: tuple = ()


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
        except Exception:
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
