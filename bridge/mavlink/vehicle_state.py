# What the bridge knows about the FC: armed, mode (from HEARTBEAT) and position-estimate health (EKF).

import math
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

COPTER_MODE_GUIDED = 4
EKF_REQUIRED = (mav.EKF_ATTITUDE | mav.EKF_VELOCITY_HORIZ | mav.EKF_VELOCITY_VERT | mav.EKF_POS_HORIZ_REL
                | mav.EKF_POS_VERT_ABS)
EKF_BAD = mav.EKF_CONST_POS_MODE | mav.EKF_UNINITIALIZED | mav.EKF_GPS_GLITCHING
EKF_VARIANCE_LIMIT = 0.8


@dataclass(frozen=True)
class NavHealth:
    ok: bool
    reason: str


class VehicleState:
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
