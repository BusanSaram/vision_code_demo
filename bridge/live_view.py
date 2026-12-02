"""Live console view for guided_bridge_uart.py --live: one table row per second, stacking downwards.
요약: bridge 상태를 1초마다 표 한 줄로 출력하는 표시 전용 함수들 (I/O 없음).

Every row shows what the Pi RECEIVES (FC heartbeat, armed, mode, FC status, EKF, sensor health, GPS fix, vision
record; FC status / sensors / GPS come from fc_telemetry.FcTelemetry and are display only) and SENDS (message counts,
current velocity target), and which GUIDED preconditions are missing. The functions only read state the bridge
already keeps (no I/O, no extra MAVLink).
"""

import math

MODE_NAMES = {0: "STABILIZE", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED", 5: "LOITER", 6: "RTL", 9: "LAND",
              16: "POSHOLD", 20: "GUIDED_NG"}
SEL_SHORT = {"FOLLOWING": "FOLLOW", "SEARCHING": "SEARCH", "LAND_REQUESTED": "LAND", "TARGET_LOST": "LOST"}
FAIL_SHORT = {"LINK_DOWN": "LINK", "FC_HEARTBEAT_STALE": "HB", "NOT_ARMED": "ARM", "NOT_GUIDED": "MODE",
              "NAV_MISSING": "EKF", "NAV_STALE": "EKF", "NAV_INVALID": "EKF", "AI_STALE": "AI"}
CONST_POS = 0x80
ROW_FMT = "{:>6} {:<3} {:<3} {:<9} {:<4} {:<6} {:<3} {:<3} {:<3} {:<3} {:<3} {:<3} {:<7} {:<9} {:>4} {:>3} {:>4}  {}"
HEADER = ROW_FMT.format("TIME", "HB", "ARM", "MODE", "STAT", "EKF", "GYR", "ACC", "MAG", "BAR", "GPS", "AHR", "FIX",
                        "AI", "TX", "CMD", "VEL", "GUIDED")
LEGEND = """\
GUIDED live view - one row per second (Ctrl+C to stop)
  RECEIVE STM32 -> Pi : HB heartbeat, ARM armed, MODE flight mode,
                        STAT FC status (CRIT = a failsafe is active), EKF position (NO_POS = none),
                        GYR ACC MAG BAR GPS AHR = gyro, accel, compass, barometer, GPS, AHRS health:
                          OK healthy, !! not healthy, -- not found, OFF disabled, ? no data yet
                        FIX = GPS fix / satellites (need 3D)
                        values line under each row (0 = no message yet):
                          GYR gyro x y z deg/s, ACC accel x y z m/s2 (level, right way up: z ~ -9.8),
                          MAG compass x y z mGauss, BAR pressure hPa, ALT height m that ArduPilot
                          computes from the baro (relative to home / start point),
                          ATT AHRS attitude roll pitch yaw deg
  RECEIVE camera -> Pi: AI = vision state (#target id)
  SEND Pi -> STM32    : TX heartbeats, CMD requests, VEL velocity commands
  GUIDED              : ACTIVE (sending) or what it still waits for
  STAT, sensors and FIX are shown only; they do not block GUIDED
  lines starting with '>' are events"""


def _group_line():
    """A line above HEADER that marks which columns are received from the FC, from the camera, and sent."""
    line = [" "] * len(HEADER)

    def span(label, start, end):  # end exclusive
        width = end - start
        text = f"<{(' ' + label + ' ').center(width - 2, '-')}>" if width > len(label) + 4 else label.center(width)
        line[start:end] = list(text[:width])

    span("STM32 -> Pi (received)", HEADER.index(" HB ") + 1, HEADER.index(" AI ") - 1)
    span("camera", HEADER.index(" AI ") + 1, HEADER.index(" AI ") + 10)
    span("sent", HEADER.index("  TX ") + 1, HEADER.index("VEL") + 3)
    return "".join(line).rstrip()


GROUP = _group_line()


def _ekf(br, now):
    v = br.adapter.vehicle
    nav = v.nav_health(now, br.adapter.nav_timeout_s)
    if nav.ok:
        return "OK"
    if nav.reason == "NAV_INVALID":
        return "NO_POS" if v.ekf_flags & CONST_POS else "BAD"
    return nav.reason.replace("NAV_", "")


def _ai(br, now, ai_rec, fails):
    if ai_rec is None or "AI_STALE" in fails:
        return "--"
    inp, ctl = ai_rec.get("input", {}), ai_rec.get("ctl", {})
    sel = SEL_SHORT.get(inp.get("sel_state"), str(inp.get("sel_state"))[:6])
    tid = ctl.get("target_id")
    return sel if tid is None else f"{sel}#{tid}"


def row(br, now, ai_rec=None, tick=None, elapsed=0.0):
    """One table row (fits 120 columns)."""
    lk, tm = br.lock, br.telemetry
    fails = br.preconditions(now)
    hb = "--" if "FC_HEARTBEAT_STALE" in fails else "OK"
    arm = "?" if lk.fc_armed is None else ("YES" if lk.fc_armed else "NO")
    mode = "?" if lk.fc_mode is None else MODE_NAMES.get(lk.fc_mode, f"MODE{lk.fc_mode}")
    p = lk.passed
    if br.state == "ACTIVE" and tick is not None and tick.sent is not None:
        guided = f"ACTIVE vx {tick.sent.vx:+.2f} yaw {math.degrees(tick.sent.yaw_rate):+.1f}"
    elif br.state != "DISABLED":
        guided = br.state
    else:
        short = []
        for f in fails:
            s = FAIL_SHORT.get(f, f)
            if s not in short:
                short.append(s)
        guided = "wait " + " ".join(short) if short else "ready: switch INTO GUIDED"
    return ROW_FMT.format(f"{elapsed:.1f}s", hb, arm, mode, tm.state_name(), _ekf(br, now),
                          *tm.sensor_codes(now), tm.gps_text(now), _ai(br, now, ai_rec, fails),
                          p.get("HEARTBEAT", 0), p.get("COMMAND_LONG", 0),
                          p.get("SET_POSITION_TARGET_LOCAL_NED", 0), guided)


VALUES_INDENT = "      "


def values_row(br):
    """The sensor-value line printed under each row."""
    return VALUES_INDENT + br.telemetry.values_line()


def header_block():
    """Printed at the start and every few rows: column groups, row header, and the value-line headers."""
    from fc_telemetry import FcTelemetry
    return "\n".join([GROUP, HEADER] + [(VALUES_INDENT + h).rstrip() for h in FcTelemetry.VALUES_HEADER])


def event_line(clock_text, text, width=96):
    """An event between rows, e.g. '       > 11:36:35 EKF_STATUS_REPORT stream: arriving'."""
    line = f"       > {clock_text} {text}"
    return line if len(line) <= width else line[:width - 3] + "..."
