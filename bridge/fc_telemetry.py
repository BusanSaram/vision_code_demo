# FC telemetry for the live view only (sensors, GPS, battery). Not used for flight decisions.

import math

from pymavlink.dialects.v20 import ardupilotmega as mav

G = 9.80665
FC_SYSID, FC_COMPID = 1, mav.MAV_COMP_ID_AUTOPILOT1
STATE_NAMES = {0: "?", 1: "BOOT", 2: "CALIB", 3: "STBY", 4: "ACT", 5: "CRIT", 6: "EMRG", 7: "OFF", 8: "TERM"}
SENSORS = (
    ("GYRO", mav.MAV_SYS_STATUS_SENSOR_3D_GYRO),
    ("ACC", mav.MAV_SYS_STATUS_SENSOR_3D_ACCEL),
    ("MAG", mav.MAV_SYS_STATUS_SENSOR_3D_MAG),
    ("BARO", mav.MAV_SYS_STATUS_SENSOR_ABSOLUTE_PRESSURE),
    ("GPS", mav.MAV_SYS_STATUS_SENSOR_GPS),
    ("AHRS", mav.MAV_SYS_STATUS_AHRS),
)
FIX_NAMES = {0: "NOGPS", 1: "NOFIX", 2: "2D", 3: "3D", 4: "DGPS", 5: "RTKFL", 6: "RTK"}


class FcTelemetry:
    def __init__(self, on_event=None):
        self.on_event = on_event or (lambda now, text: None)
        self.system_status = None
        self.sys_t = None
        self.present = self.enabled = self.health = 0
        self.voltage = None
        self.gps_t = None
        self.fix_type = None
        self.sats = None
        self._last_bad = None
        self.gyro = (0.0, 0.0, 0.0)
        self.acc = (0.0, 0.0, 0.0)
        self.mag = (0, 0, 0)
        self.press = 0.0
        self.temp = 0.0
        self.alt = 0.0
        self.att = (0.0, 0.0, 0.0)

    def on_message(self, m, now):
        if (m.get_srcSystem(), m.get_srcComponent()) != (FC_SYSID, FC_COMPID):
            return
        k = m.get_type()
        if k == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
            if m.system_status != self.system_status:
                if self.system_status is not None:
                    self.on_event(now, f"FC system status {self.state_name()} -> "
                                       f"{STATE_NAMES.get(m.system_status, m.system_status)}"
                                       + ("  (CRITICAL = a failsafe is active)" if m.system_status == 5 else ""))
                self.system_status = m.system_status
        elif k == "SYS_STATUS":
            self.sys_t = now
            self.present = m.onboard_control_sensors_present
            self.enabled = m.onboard_control_sensors_enabled
            self.health = m.onboard_control_sensors_health
            self.voltage = None if m.voltage_battery == 65535 else m.voltage_battery / 1000.0
            bad = self.unhealthy()
            if bad != self._last_bad:
                self.on_event(now, "FC sensors: " + ("all present sensors healthy" if not bad else
                                                       "NOT healthy: " + " ".join(bad)))
                self._last_bad = bad
        elif k == "GPS_RAW_INT":
            self.gps_t = now
            self.fix_type = m.fix_type
            self.sats = None if m.satellites_visible == 255 else m.satellites_visible
        elif k == "RAW_IMU":
            self.gyro = tuple(math.degrees(v / 1000.0) for v in (m.xgyro, m.ygyro, m.zgyro))
            self.acc = tuple(v * G / 1000.0 for v in (m.xacc, m.yacc, m.zacc))
            self.mag = (m.xmag, m.ymag, m.zmag)
        elif k == "SCALED_PRESSURE":
            self.press, self.temp = m.press_abs, m.temperature / 100.0
        elif k == "ATTITUDE":
            self.att = tuple(math.degrees(v) for v in (m.roll, m.pitch, m.yaw))
        elif k == "GLOBAL_POSITION_INT":
            self.alt = m.relative_alt / 1000.0

    VALUES_HEADER = (
        f"{'gyro deg/s':<21}  {'accel m/s2':<21}  {'compass mGauss':<21}  {'baro hPa / alt m':<20}  "
        f"{'AHRS attitude deg':<23}",
        f"GYR {'x':>5} {'y':>5} {'z':>5}  ACC {'x':>5} {'y':>5} {'z':>5}  MAG {'x':>5} {'y':>5} {'z':>5}  "
        f"BAR {'press':>6} ALT {'rel':>5}  ATT {'roll':>6} {'pitch':>5} {'yaw':>6}",
    )

    def values_line(self):
        g, a, mg, t = self.gyro, self.acc, self.mag, self.att
        return (f"GYR {g[0]:+5.1f} {g[1]:+5.1f} {g[2]:+5.1f}  ACC {a[0]:+5.1f} {a[1]:+5.1f} {a[2]:+5.1f}  "
                f"MAG {mg[0]:+5d} {mg[1]:+5d} {mg[2]:+5d}  BAR {self.press:6.1f} ALT {self.alt:+5.1f}  "
                f"ATT {t[0]:+6.1f} {t[1]:+5.1f} {t[2]:+6.1f}")

    def state_name(self):
        return "?" if self.system_status is None else STATE_NAMES.get(self.system_status, str(self.system_status))

    def unhealthy(self):
        return [n for n, b in SENSORS if self.present & b and self.enabled & b and not self.health & b]

    def sensor_codes(self, now, max_age_s=3.0):
        if self.sys_t is None or now - self.sys_t > max_age_s:
            return ["?"] * len(SENSORS)
        out = []
        for _, b in SENSORS:
            if not self.present & b:
                out.append("--")
            elif not self.enabled & b:
                out.append("OFF")
            else:
                out.append("OK" if self.health & b else "!!")
        return out

    def sensors_text(self, now, max_age_s=3.0):
        if self.sys_t is None or now - self.sys_t > max_age_s:
            return "?"
        bad = self.unhealthy()
        return "OK" if not bad else "!" + ",".join(bad)

    def gps_text(self, now, max_age_s=3.0):
        if self.gps_t is None or now - self.gps_t > max_age_s:
            return "?"
        sats = "?" if self.sats is None else self.sats
        return f"{FIX_NAMES.get(self.fix_type, self.fix_type)}/{sats}"

    def volt_text(self, now, max_age_s=3.0):
        if self.voltage is None or self.sys_t is None or now - self.sys_t > max_age_s:
            return "?"
        return f"{self.voltage:.1f}V"
