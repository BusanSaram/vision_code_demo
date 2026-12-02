"""What the adapter knows about the flight controller, from MAVLink messages it received.
요약: FC가 보낸 HEARTBEAT(무장/모드)와 EKF_STATUS_REPORT(위치 추정 상태)를 시간과 함께 기억한다.

Only messages from the configured autopilot (system id, component id) are used:
    HEARTBEAT          autopilot ArduPilot, armed flag (base_mode MAV_MODE_FLAG_SAFETY_ARMED), Copter mode
                       (custom_mode 4 = GUIDED)
    EKF_STATUS_REPORT  navigation health (ardupilotmega dialect): required solution flags, no bad flags,
                       variances below EKF_VARIANCE_LIMIT
Every value keeps the time it was received; old values count as missing (fail closed).
"""

import math
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

COPTER_MODE_GUIDED = 4  # ArduCopter custom_mode number (pymavlink mavutil.mode_mapping_acm[4] == "GUIDED")
EKF_REQUIRED = (mav.EKF_ATTITUDE | mav.EKF_VELOCITY_HORIZ | mav.EKF_VELOCITY_VERT | mav.EKF_POS_HORIZ_REL
                | mav.EKF_POS_VERT_ABS)
EKF_BAD = mav.EKF_CONST_POS_MODE | mav.EKF_UNINITIALIZED | mav.EKF_GPS_GLITCHING
EKF_VARIANCE_LIMIT = 0.8  # assumption: ArduPilot FS_EKF_THRESH default


@dataclass(frozen=True)
class NavHealth:
    ok: bool
    reason: str  # NAV_OK / NAV_MISSING / NAV_STALE / NAV_INVALID


class VehicleState:
    """handle() each FC message; heartbeat_age(), guided(), nav_health() answer from the stored values."""

    def __init__(self, target_system: int = 1, target_component: int = mav.MAV_COMP_ID_AUTOPILOT1):
        self.target_system = target_system
        self.target_component = target_component
        self.heartbeat_t = None
        self.armed = False
        self.custom_mode = None
        self.ekf_t = None
        self.ekf_flags = 0
        self.ekf_variances = ()

    def handle(self, msg, now: float) -> bool:
        """Use one received message; returns False if it is not from the autopilot or not used."""
        if msg.get_srcSystem() != self.target_system or msg.get_srcComponent() != self.target_component:
            return False
        kind = msg.get_type()
        if kind == "HEARTBEAT":
            if msg.autopilot != mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
                return False
            self.heartbeat_t = now
            self.armed = bool(msg.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
            self.custom_mode = msg.custom_mode
            return True
        if kind == "EKF_STATUS_REPORT":
            self.ekf_t = now
            self.ekf_flags = msg.flags
            self.ekf_variances = (msg.velocity_variance, msg.pos_horiz_variance, msg.pos_vert_variance,
                                  msg.compass_variance)
            return True
        return False

    def heartbeat_age(self, now: float):
        return None if self.heartbeat_t is None else now - self.heartbeat_t

    @property
    def guided(self) -> bool:
        return self.custom_mode == COPTER_MODE_GUIDED

    def nav_health(self, now: float, timeout_s: float) -> NavHealth:
        if self.ekf_t is None:
            return NavHealth(False, "NAV_MISSING")
        if now - self.ekf_t > timeout_s:
            return NavHealth(False, "NAV_STALE")
        if self.ekf_flags & EKF_REQUIRED != EKF_REQUIRED or self.ekf_flags & EKF_BAD:
            return NavHealth(False, "NAV_INVALID")
        if not all(math.isfinite(v) and 0.0 <= v < EKF_VARIANCE_LIMIT for v in self.ekf_variances):
            return NavHealth(False, "NAV_INVALID")
        return NavHealth(True, "NAV_OK")
