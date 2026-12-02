"""GUIDED bridge core: decides WHEN the AI may control the drone (state machine DISABLED / ACTIVE / STOPPING).
요약: 조종사가 RC로 GUIDED에 넣고 모든 조건(무장, GPS/EKF, 최신 AI 결과...)이 맞을 때만 AI 명령을 보낸다.
      조건이 하나라도 깨지면 즉시 0 속도/중지. 조종사의 모드 스위치가 항상 우선이다.

Role
    Created by bridge/guided_bridge_uart.py (GuidedControlBridge). Each follow_shadow.jsonl "new" record goes in
    through submit_record(); tick() runs at 10 Hz. Inside it: MavlinkAdapter + SafetyGate (bridge/mavlink/)
    turn a follow command into SET_POSITION_TARGET_LOCAL_NED, and every byte goes out only through
    GuidedFlightTxLock (flight_tx_lock.py), which re-checks each message.
    Chain: record -> submit_record -> adapter/SafetyGate -> command_mapper -> lock -> transport -> FC

States (start: DISABLED)
    DISABLED  adapter disabled -> only the companion HEARTBEAT and stream requests are written.
              Left ONLY after the pilot's RC switch INTO GUIDED (design: the GUIDED switch is the pilot's
              authorization; there is no separate operator AUTHORIZE), and only once every precondition holds.
    ACTIVE    adapter enabled; each 10 Hz tick the unchanged SafetyGate decides SEND (bounded follow command for a
              selected target) or ZERO (no target selected / target lost, stale AI result, HOLD, ...).
    STOPPING  STOP_ZERO_S of explicit zero velocity (AI commands no longer forwarded), then DISABLED.

GUIDED entry (one-time authorization): a change of the FC HEARTBEAT mode from another mode to GUIDED, seen live by
THIS bridge while the vehicle is armed. It stays pending while the vehicle stays armed in GUIDED with a fresh
heartbeat and link, and is used once: the bridge activates as soon as every precondition holds. Leaving GUIDED,
disarming or a heartbeat / link loss cancels it. After any stop the pilot must switch out of GUIDED and back in.
A bridge started while the FC is already in GUIDED does not treat that as an entry. There are no manual operator
commands (no AUTHORIZE, no DISABLE): AI control is managed only by the pilot's RC LOITER/GUIDED switch plus the
automatic checks below.

Preconditions for activation (also re-checked every ACTIVE tick):
    UART/link connected | FC HEARTBEAT fresh (<= 1.5 s) | ARMED | mode GUIDED | EKF_STATUS_REPORT fresh with
    horizontal position and no CONST_POS_MODE (VehicleState.nav_health) | AI pipeline records fresh.
The Pi does not watch the RC sticks or RC_CHANNELS (team decision 2026-11-18): the pilot takes over only with the
RC mode switch (out of GUIDED), which ArduPilot enforces and this bridge sees in the HEARTBEAT.

Control-loss responses (Pi side) - every one ends in DISABLED and needs a NEW pilot switch into GUIDED:
AI LAND request: the vision state machine's transition into LAND (SEARCHING + no person for 10 s, or the
target's DOUBLE_BICEPS -> LAND_REQUESTED / land=True), seen while ACTIVE in the current session from a record newer
than the session start, is sent to the FC as one exact DO_SET_MODE(LAND) (<= 3 attempts, 0.5 s apart, only within
2 s of the request; the lock re-checks ARMED + GUIDED). Velocity is already zero (the Gate ZEROs LAND_REQUESTED).
A LAND state present at bridge start or session start is stale and never sent; a request is dropped as soon as the
bridge leaves ACTIVE (pilot LOITER switch, any fault), so the pilot's RC mode switch always has priority.
The FC then leaves GUIDED -> DISABLED; ArduPilot lands and disarms.

    cause                         Pi response
    vision LAND request           DO_SET_MODE(LAND) -> FC LAND -> DISABLED (mode left GUIDED)
    pilot switch out of GUIDED    DISABLED immediately (see "mode left GUIDED")
    bridge process stopped        STOPPING (1 s zero) -> DISABLED -> exit
    AI pipeline stale > 3 s       (Gate already ZERO after 0.5 s) STOPPING -> DISABLED
    target lost                   stays ACTIVE, Gate sends ZERO (hover in place); no movement until re-selected
    EKF stale / invalid > 1 s     (Gate ZERO meanwhile) DISABLED immediately - zero velocity is meaningless
                                  without a position estimate; the FC's EKF failsafe (FS_EKF_ACTION) acts
    mode left GUIDED / disarmed   DISABLED immediately (the FC ignores SPT outside GUIDED anyway)
    FC heartbeat stale > 2 s      DISABLED immediately (adapter latch HEARTBEAT_TIMEOUT); the FC holds the last
    UART failure                  target <= GUID_TIMEOUT, then zero velocity -> the FC/pilot must act
    Pi process crash              nothing from the Pi; FC side only (GUID_TIMEOUT -> hover, RC pilot, failsafes)

Constructor options: allow_physical=True lets the lock accept the real UART (guided_bridge_uart.py only).
no_person_land=False ignores a vision LAND request that carries no target (the 10 s no-person timeout): no
DO_SET_MODE is sent and the Gate keeps zero velocity (hover in GUIDED). The target's DOUBLE_BICEPS LAND (it always
carries the target id) is unchanged.

Display only: self.telemetry (fc_telemetry.FcTelemetry) keeps HEARTBEAT.system_status, SYS_STATUS
sensor health, GPS_RAW_INT fix / satellites and RAW_IMU / SCALED_PRESSURE / ATTITUDE / GLOBAL_POSITION_INT
values for the live view; those six streams are requested at 1 Hz. They are not preconditions.
"""

from pymavlink.dialects.v20 import ardupilotmega as mav

from flight_tx_lock import (COPTER_GUIDED, COPTER_LAND, FC_COMPID, FC_HEARTBEAT_MAX_AGE_S, FC_SYSID, PI_COMPID,
                            PI_SYSID, GuidedFlightTxLock)
from fc_telemetry import FcTelemetry
from follow_controller import FollowCommand, FollowState
from mavlink_adapter import MavlinkAdapter
from shadow_bridge import command_from_record
from stream_request import StreamRequester
from target_selector import SelectionState

STOP_ZERO_S = 1.0
NAV_GRACE_S = 1.0
AI_MAX_AGE_ACTIVATE_S = 1.0
AI_STALE_DISABLE_S = 3.0
HEARTBEAT_LOSS_S = 2.0  # = MavlinkAdapter.HEARTBEAT_TIMEOUT_S
LAND_REQUEST_MAX_AGE_S = 2.0  # a vision LAND request older than this is never sent
LAND_RETRY_S = 0.5
LAND_MAX_ATTEMPTS = 3


class _AdapterPort:
    """What the adapter sees as its transport: bytes the supervisor already read, writes through the lock."""

    def __init__(self, lock):
        self.lock, self.buf = lock, bytearray()

    def read(self):
        data, self.buf = bytes(self.buf), bytearray()
        return data

    def write(self, data):
        self.lock.write(data)

    def close(self):
        pass


class GuidedControlBridge:
    """The supervisor. Public use: submit_record(rec, now) per vision record, tick(now) at 10 Hz, status()."""

    def __init__(self, transport, clock, on_event=None, *, allow_physical=False, no_person_land=True):
        self.clock = clock
        self.no_person_land = no_person_land
        self.on_event = on_event or (lambda now, text: None)
        self.transport = transport
        self.lock = GuidedFlightTxLock(transport, self.movement_permitted, clock=clock, on_blocked=self._blocked,
                                       land_permitted=self.land_permitted,
                                       allow_physical=allow_physical)
        self.port = _AdapterPort(self.lock)
        self.adapter = MavlinkAdapter(self.port)
        self.ekf_req = StreamRequester(mav.MAVLINK_MSG_ID_EKF_STATUS_REPORT, self.lock.write, self.on_event)
        # display-only streams for the live view, staggered 0.5 s apart after the EKF request
        self.display_reqs = [StreamRequester(mid, self.lock.write, self.on_event, start_delay_s=0.5 * (i + 1))
                             for i, mid in enumerate((mav.MAVLINK_MSG_ID_SYS_STATUS, mav.MAVLINK_MSG_ID_GPS_RAW_INT,
                                                      mav.MAVLINK_MSG_ID_RAW_IMU, mav.MAVLINK_MSG_ID_SCALED_PRESSURE,
                                                      mav.MAVLINK_MSG_ID_ATTITUDE,
                                                      mav.MAVLINK_MSG_ID_GLOBAL_POSITION_INT))]
        self.telemetry = FcTelemetry(self.on_event)  # display only, not a precondition
        self.lock.listeners += ([self.ekf_req.on_message] + [r.on_message for r in self.display_reqs]
                                + [self.telemetry.on_message, self._on_fc_message])
        self.state, self.reason = "DISABLED", "startup"
        self.stop_until = None
        self.last_ai_t = None
        self.last_tid = None
        self.nav_bad_since = None
        self.transitions = []
        self.rejections = []  # (t, who, fails) while a GUIDED entry waits for its preconditions
        self.blocked_log = []
        self._prev_mode = None  # last FC mode seen with a fresh heartbeat (None = unknown)
        self.guided_entry = None  # time of the pilot's pending (unused) switch into GUIDED
        # AI LAND request state (target DOUBLE_BICEPS; the no-person timeout only if no_person_land=True)
        self._land_packer = mav.MAVLink(None, srcSystem=PI_SYSID, srcComponent=PI_COMPID)
        self.session_t = None  # activation time of the current authorized GUIDED session
        self._vision_land = None  # LAND state of the last vision record (None = not seen yet)
        self.land_request = None  # pending request: t, result_t, why, attempts, last_send
        self.land_latched = False  # a LAND was requested in this session: no more vision commands until it ends
        self.ai_landing = False  # the FC switched to LAND on our request (until disarm / pilot takeover)
        self.ai_land_completed = 0  # FC disarmed after an AI LAND

    # ---- inputs ----
    def movement_permitted(self):
        """Asked by the lock for every velocity frame: only ACTIVE (following) or STOPPING (sending zeros)."""
        return self.state in ("ACTIVE", "STOPPING")

    def land_permitted(self):
        """Asked by the lock for the LAND frame: a fresh vision LAND request of the current authorized session."""
        lr = self.land_request
        return (self.state == "ACTIVE" and lr is not None
                and 0.0 <= self.clock() - lr["t"] <= LAND_REQUEST_MAX_AGE_S)

    def submit_record(self, rec, now):
        """One follow_shadow.jsonl "new" record -> the adapter (only while ACTIVE); also watches for LAND."""
        cmd, sel, result_t = command_from_record(rec)
        self.last_ai_t = now
        self.last_tid = getattr(cmd, "target_id", None)
        self._observe_vision_land(cmd, sel, result_t, now)
        if self.state == "ACTIVE":
            if self.land_latched:
                # LAND requested in this session: a re-selection / gesture / pipeline reset must not resume following
                cmd, sel = FollowCommand(FollowState.LAND_REQUESTED, "AI LAND in progress", 0.0, 0.0, True, True,
                                         self.last_tid, stage="operator"), SelectionState.LAND_REQUESTED
            self.adapter.submit(cmd, result_t, sel)

    def _observe_vision_land(self, cmd, sel, result_t, now):
        """A LAND request is only the vision TRANSITION into LAND (LAND_REQUESTED / land=True) seen during the current
        authorized session, from a record newer than the session start. A LAND state that already existed when the
        bridge (re)started or the session began is stale and never triggers."""
        is_land = sel is SelectionState.LAND_REQUESTED or getattr(cmd, "land", False) is True
        prev, self._vision_land = self._vision_land, is_land
        if not is_land or prev is not False:
            if is_land and prev is None:
                self.on_event(now, "vision LAND state already present at bridge start: stale, ignored")
            return
        fresh = (isinstance(result_t, (int, float)) and not isinstance(result_t, bool) and self.session_t is not None
                 and result_t > self.session_t)
        if self.state != "ACTIVE" or not fresh or self.land_request is not None:
            self.on_event(now, f"vision LAND request ignored (state {self.state}, "
                               f"{'new' if fresh else 'not from the current session'})")
            return
        why = getattr(cmd, "reason", "") if not isinstance(cmd, dict) else cmd.get("reason", "")
        if not self.no_person_land and getattr(cmd, "target_id", None) is None:
            self.on_event(now, f"no-person LAND request ({why}, no target) ignored on this bridge: no LAND sent, "
                               "zero velocity (hover in GUIDED); only the target's DOUBLE_BICEPS lands")
            return
        self.land_request = {"t": now, "result_t": result_t, "why": why, "attempts": 0, "last_send": None}
        self.land_latched = True
        self.on_event(now, f"VISION LAND request ({why}) in the authorized GUIDED session -> LAND to the FC")

    def _on_fc_message(self, m, now):
        if (m.get_srcSystem(), m.get_srcComponent()) != (FC_SYSID, FC_COMPID):
            return
        k = m.get_type()
        if k == "COMMAND_ACK" and m.command == mav.MAV_CMD_DO_SET_MODE:
            ok = "ACCEPTED" if m.result == mav.MAV_RESULT_ACCEPTED else "NOT ACCEPTED"
            self.on_event(now, f"FC COMMAND_ACK DO_SET_MODE result {m.result} ({ok})")
        elif k == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
            armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
            if self.land_request is not None and m.custom_mode == COPTER_LAND:
                self.ai_landing, self.land_request = True, None
                self.on_event(now, "FC is in LAND (AI LAND request accepted)")
            elif self.ai_landing and not armed:
                self.ai_landing = False
                self.ai_land_completed += 1
                self.on_event(now, "FC disarmed after the AI LAND")
            elif self.ai_landing and m.custom_mode != COPTER_LAND:
                self.ai_landing = False
                self.on_event(now, f"AI LAND ended by mode {m.custom_mode} (pilot takeover)")

    def _land_frame(self):
        msg = mav.MAVLink_command_long_message(FC_SYSID, FC_COMPID, mav.MAV_CMD_DO_SET_MODE, 0,
                                               mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, COPTER_LAND, 0, 0, 0, 0, 0)
        data = msg.pack(self._land_packer)
        self._land_packer.seq = (self._land_packer.seq + 1) % 256
        return data

    def _service_land_request(self, now):
        lr = self.land_request
        if lr is None:
            return
        if self.state != "ACTIVE":
            self.land_request = None
            self.on_event(now, f"LAND request dropped: bridge {self.state} ({self.reason})")
            return
        if now - lr["t"] > LAND_REQUEST_MAX_AGE_S:
            self.land_request = None
            self.on_event(now, f"LAND request expired after {lr['attempts']} attempts without FC LAND: AI LAND FAILED, "
                               "holding zero velocity in GUIDED - the pilot must land / take over by RC")
            return
        if lr["attempts"] < LAND_MAX_ATTEMPTS and (lr["last_send"] is None or now - lr["last_send"] >= LAND_RETRY_S):
            lr["attempts"] += 1
            lr["last_send"] = now
            self.lock.write(self._land_frame())
            self.on_event(now, f"LAND command (DO_SET_MODE LAND) attempt {lr['attempts']}/{LAND_MAX_ATTEMPTS}")

    def _connected(self):
        return bool(getattr(self.transport, "connected", True))

    def preconditions(self, now):
        """List of unmet conditions for AI control (empty = all OK). Checked on GUIDED entry and every tick."""
        fails = []
        if not self._connected():
            fails.append("LINK_DOWN")
        lk = self.lock
        if lk.fc_heartbeat_t is None or now - lk.fc_heartbeat_t > FC_HEARTBEAT_MAX_AGE_S:
            fails.append("FC_HEARTBEAT_STALE")
        if lk.fc_armed is not True:
            fails.append("NOT_ARMED")
        if lk.fc_mode != COPTER_GUIDED:
            fails.append("NOT_GUIDED")
        nav = self.adapter.vehicle.nav_health(now, self.adapter.nav_timeout_s)
        if not nav.ok:
            fails.append(nav.reason)
        if self.last_ai_t is None or now - self.last_ai_t > AI_MAX_AGE_ACTIVATE_S:
            fails.append("AI_STALE")
        return fails

    # ---- pilot GUIDED switch = authorization ----
    def _track_guided_entry(self, now):
        # watch the FC mode every tick; the pilot switching INTO GUIDED is the only way AI control starts
        lk = self.lock

        # no fresh FC heartbeat: mode unknown, so the first mode seen again is not an entry
        fresh = False
        if self._connected() & (lk.fc_heartbeat_t != None):
            fresh = now - lk.fc_heartbeat_t <= HEARTBEAT_LOSS_S
        if not fresh:
            self._prev_mode = None
            self._cancel_entry(now, "FC heartbeat / link lost")
            return

        # another mode -> GUIDED while armed = the pilot's authorization
        mode = lk.fc_mode
        switched_into_guided = ((mode == COPTER_GUIDED) & (self._prev_mode != None)
                                & (self._prev_mode != COPTER_GUIDED))
        if switched_into_guided:
            if lk.fc_armed == True:
                self.guided_entry = now
                self.on_event(now, f"PILOT switched to GUIDED (from mode {self._prev_mode}): AI authorization "
                                   "pending until every precondition holds")
            else:
                self.on_event(now, "GUIDED entry while DISARMED ignored (not an authorization)")
        elif mode != COPTER_GUIDED:
            # e.g. the pilot switched to LOITER before AI control started
            self._cancel_entry(now, "mode left GUIDED")
        if lk.fc_armed != True:
            self._cancel_entry(now, "vehicle disarmed")
        self._prev_mode = mode

    def _cancel_entry(self, now, why):
        if self.guided_entry is not None:
            self.guided_entry = None
            self.on_event(now, f"pending GUIDED authorization cancelled: {why}")

    def _try_activate(self, now):
        fails = self.preconditions(now)
        if fails:
            if not self.rejections or self.rejections[-1][2] != fails:
                self.rejections.append((round(now, 3), "GUIDED entry", fails))
                self.on_event(now, f"GUIDED entry: AI waiting for {', '.join(fails)}")
            return False
        self.guided_entry = None  # used once
        self.adapter.enable(now)
        self.nav_bad_since = None
        self.session_t, self.land_request = now, None  # new session: no LAND request carried over
        self.land_latched = False
        self._go(now, "ACTIVE", "pilot RC switch to GUIDED (all preconditions met)")
        return True

    # ---- process shutdown (not an operator control: there is no manual AUTHORIZE / DISABLE) ----
    def _shutdown_stop(self, now, reason="BRIDGE_SHUTDOWN"):
        """The bridge process is being stopped (SIGTERM/SIGINT): an ACTIVE bridge sends STOP_ZERO_S of explicit zero
        instead of going silent; the caller keeps ticking until the state is DISABLED."""
        self._cancel_entry(now, reason)
        if self.state == "ACTIVE":
            self._stop(now, reason)

    # ---- 10 Hz ----
    def tick(self, now):
        """10 Hz step: read FC messages, track the GUIDED switch, check faults, send one command / zero."""
        self.port.buf += self.lock.read() or b""
        self._track_guided_entry(now)
        if self.state == "DISABLED" and self.guided_entry is not None:
            self._try_activate(now)
        if self.state in ("ACTIVE", "STOPPING"):
            hard = self._hard_fault(now)
            if hard:
                self.adapter.disable()
                self._go(now, "DISABLED", hard)
        if self.state == "ACTIVE":
            soft = self._soft_fault(now)
            if soft:
                self._stop(now, soft)
        if self.state == "STOPPING":
            if now >= self.stop_until:
                self.adapter.disable()
                self._go(now, "DISABLED", f"{self.reason} (zero-stop done)")
            else:
                self.adapter.submit(FollowCommand(FollowState.HOLD_INVALID, self.reason, 0.0, 0.0, True, False,
                                                  self.last_tid, stage="operator"), now, SelectionState.FOLLOWING)
        self._service_land_request(now)  # after the fault checks: a pilot takeover / fault drops the request
        rec = self.adapter.tick(now)
        if rec.fault is not None and self.state != "DISABLED":
            self._go(now, "DISABLED", f"adapter latch {rec.fault.value}")
        self.ekf_req.update(now)
        for req in self.display_reqs:
            req.update(now)
        return rec

    # ---- internals ----
    def _hard_fault(self, now):
        # checked every tick while ACTIVE; any reason returned stops AI control at once (DISABLED)
        lk = self.lock
        if not self._connected():
            return "UART_FAILURE"
        if lk.fc_heartbeat_t == None:
            return "FC_HEARTBEAT_STALE"
        if now - lk.fc_heartbeat_t > HEARTBEAT_LOSS_S:
            return "FC_HEARTBEAT_STALE"
        if lk.fc_armed != True:
            return "FC_DISARMED"
        # the pilot switched out of GUIDED (e.g. to LOITER) and takes over
        if lk.fc_mode != COPTER_GUIDED:
            return "MODE_LEFT_GUIDED"

        # position estimate (EKF) bad for longer than NAV_GRACE_S
        nav = self.adapter.vehicle.nav_health(now, self.adapter.nav_timeout_s)
        if nav.ok:
            self.nav_bad_since = None
        else:
            if self.nav_bad_since == None:
                self.nav_bad_since = now
            if now - self.nav_bad_since > NAV_GRACE_S:
                return f"EKF_{nav.reason}"
        return None

    def _soft_fault(self, now):
        if self.last_ai_t is None or now - self.last_ai_t > AI_STALE_DISABLE_S:
            return "AI_PIPELINE_STALE"
        return None

    def _stop(self, now, reason):
        self.stop_until = now + STOP_ZERO_S
        self._go(now, "STOPPING", reason)

    def _go(self, now, state, reason):
        self.transitions.append((round(now, 3), self.state, state, reason))
        self.on_event(now, f"STATE {self.state} -> {state}: {reason}")
        self.state, self.reason = state, reason

    def _blocked(self, now, kind, reason, decoded):
        self.blocked_log.append((round(now, 3), kind, reason))
        del self.blocked_log[:-500]
        self.on_event(now, f"TX LOCK refused {kind}: {reason}")

    def status(self, now):
        v = self.adapter.vehicle
        return {"state": self.state, "reason": self.reason, "armed": self.lock.fc_armed, "mode": self.lock.fc_mode,
                "nav": v.nav_health(now, self.adapter.nav_timeout_s).reason, "ekf_stream": self.ekf_req.state,
                "fc_status": self.telemetry.state_name(), "sensors": self.telemetry.sensors_text(now),
                "gps": self.telemetry.gps_text(now),
                "tx": dict(self.lock.passed), "tx_blocked": dict(self.lock.blocked_types)}
