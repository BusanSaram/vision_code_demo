# Command Mapper (TIDR 4-1): clamps forward speed to 0..1.5 m/s and yaw rate to +-30 deg/s,
# then builds the velocity target sent to the FC.

import math
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

FRAME = mav.MAV_FRAME_BODY_OFFSET_NED
TYPE_MASK = (mav.POSITION_TARGET_TYPEMASK_X_IGNORE | mav.POSITION_TARGET_TYPEMASK_Y_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_Z_IGNORE | mav.POSITION_TARGET_TYPEMASK_AX_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_AY_IGNORE | mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE
             | mav.POSITION_TARGET_TYPEMASK_YAW_IGNORE)
# TIDR 4-1: 1.5 m/s cap = half of the 3 m/s requirement.
MAX_FORWARD_MPS = 1.50
MAX_YAW_RATE_DPS = 30.0


@dataclass(frozen=True)
class VelocityTarget:
    vx: float
    vy: float
    vz: float
    yaw_rate: float

    @property
    def is_zero(self) -> bool:
        return self.vx == 0.0 and self.vy == 0.0 and self.vz == 0.0 and self.yaw_rate == 0.0


ZERO = VelocityTarget(0.0, 0.0, 0.0, 0.0)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


# Called by: safety_gate.decide() for a SEND. The adapter packs the result as SET_POSITION_TARGET_LOCAL_NED.
def map_velocity(forward_mps, yaw_rate_dps) -> VelocityTarget | None:
    forward = _number(forward_mps)
    yaw = _number(yaw_rate_dps)
    if (forward == None) | (yaw == None):  # not a number -> caller sends zero
        return None

    # Forward below 0 -> 0 (never backward), above 1.5 -> 1.5; yaw clamped to +-30 deg/s.
    if forward < 0.0:
        forward = 0.0  # below 0 -> 0 (never backward)
    elif forward > MAX_FORWARD_MPS:
        forward = MAX_FORWARD_MPS  # above 1.5 -> 1.5

    if yaw < -MAX_YAW_RATE_DPS:
        yaw = -MAX_YAW_RATE_DPS  # below -30 -> -30
    elif yaw > MAX_YAW_RATE_DPS:
        yaw = MAX_YAW_RATE_DPS  # above +30 -> +30

    return VelocityTarget(forward, 0.0, 0.0, math.radians(yaw))  # only forward and yaw; sideways and up/down always 0
