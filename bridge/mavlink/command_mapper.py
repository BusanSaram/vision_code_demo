# Follow command -> SET_POSITION_TARGET_LOCAL_NED velocity fields. Pure functions, nothing is sent here.
# 요약: follow 명령(전진 m/s, 회전 deg/s)을 MAVLink 속도 필드로 바꾸고, 상한(MAX_FORWARD_MPS / MAX_YAW_RATE_DPS)으로 자른다.
#
# frame 9 (MAV_FRAME_BODY_OFFSET_NED): velocity relative to the drone's heading, x forward, y right, z down
# type_mask 1479: use only vx, vy, vz and yaw_rate (ArduPilot "Copter Commands in Guided Mode")
# vx = forward speed (never backward), vy = vz = 0, yaw_rate in rad/s, + = turn right
# a command with a missing or non-finite number maps to None, and the caller sends zero instead

import math
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

FRAME = mav.MAV_FRAME_BODY_OFFSET_NED
TYPE_MASK = (mav.POSITION_TARGET_TYPEMASK_X_IGNORE | mav.POSITION_TARGET_TYPEMASK_Y_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_Z_IGNORE | mav.POSITION_TARGET_TYPEMASK_AX_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_AY_IGNORE | mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_YAW_IGNORE)  # = 1479
MAX_FORWARD_MPS = 1.50  # same as follow_config.MAX_FORWARD_MPS; second, independent limit
MAX_YAW_RATE_DPS = 30.0  # same as PI_FOLLOW_PARAMS.max_yaw_rate_dps


@dataclass(frozen=True)
class VelocityTarget:
    # velocity fields of one SET_POSITION_TARGET_LOCAL_NED (body frame)
    vx: float  # m/s forward (body)
    vy: float  # m/s right
    vz: float  # m/s down
    yaw_rate: float  # rad/s, + = clockwise (right)

    @property
    def is_zero(self) -> bool:
        return self.vx == 0.0 and self.vy == 0.0 and self.vz == 0.0 and self.yaw_rate == 0.0


ZERO = VelocityTarget(0.0, 0.0, 0.0, 0.0)


def _number(value):
    # a finite float, or None for anything else (bool, text, NaN, inf)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def map_velocity(forward_mps, yaw_rate_dps) -> VelocityTarget | None:
    # follow command -> velocity target with the limits applied; None if a value is not a number
    forward = _number(forward_mps)
    yaw = _number(yaw_rate_dps)
    if (forward == None) | (yaw == None):
        return None

    # forward speed: 0 .. MAX_FORWARD_MPS (1.5 m/s), never backward
    if forward < 0.0:
        forward = 0.0
    elif forward > MAX_FORWARD_MPS:
        forward = MAX_FORWARD_MPS

    # yaw rate: -30 .. +30 deg/s
    if yaw < -MAX_YAW_RATE_DPS:
        yaw = -MAX_YAW_RATE_DPS
    elif yaw > MAX_YAW_RATE_DPS:
        yaw = MAX_YAW_RATE_DPS

    # MAVLink wants the yaw rate in rad/s; no sideways or vertical motion
    return VelocityTarget(forward, 0.0, 0.0, math.radians(yaw))
