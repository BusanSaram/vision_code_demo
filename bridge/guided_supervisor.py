# Guided Supervisor: decides when AI may control the drone (DISABLED / ACTIVE / STOPPING).
# TIDR 12-6 (only after the pilot switches into GUIDED), 6-6 (stop when GUIDED is left),
# 6-8 (FC heartbeat stale), 5-1 (send the LAND request).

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
# TIDR 6-8: FC heartbeat older than 1.5 s = stale (blocks start); stale for 2.0 s while ACTIVE -> DISABLED.
HEARTBEAT_LOSS_S = 2.0
# TIDR 5-1: LAND is retried every 0.5 s, at most 3 times, and given up after 2.0 s.
LAND_REQUEST_MAX_AGE_S = 2.0
LAND_RETRY_S = 0.5
LAND_MAX_ATTEMPTS = 3


class _AdapterPort:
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
    def __init__(self, transport, clock, on_event=None, *, allow_physical=False, no_person_land=True):
        self.clock = clock
        self.no_person_land = no_person_land
        self.on_event = on_event or (lambda now, text: None)
        self.transport = transport
        # Every message to the FC goes through the TX lock (bridge/flight_tx_lock.py, 7-1).
        self.lock = GuidedFlightTxLock(transport, self.movement_permitted, clock=clock, on_blocked=self._blocked,
                                       land_permitted=self.land_permitted,
                                       allow_physical=allow_physical)
        self.port = _AdapterPort(self.lock)
        self.adapter = MavlinkAdapter(self.port)
        self.ekf_req = StreamRequester(mav.MAVLINK_MSG_ID_EKF_STATUS_REPORT, self.lock.write, self.on_event)
        self.display_reqs = [StreamRequester(mid, self.lock.write, self.on_event, start_delay_s=0.5 * (i + 1))
                             for i, mid in enumerate((mav.MAVLINK_MSG_ID_SYS_STATUS, mav.MAVLINK_MSG_ID_GPS_RAW_INT,
                                                      mav.MAVLINK_MSG_ID_RAW_IMU, mav.MAVLINK_MSG_ID_SCALED_PRESSURE,
                                                      mav.MAVLINK_MSG_ID_ATTITUDE,
                                                      mav.MAVLINK_MSG_ID_GLOBAL_POSITION_INT))]
        self.telemetry = FcTelemetry(self.on_event)
        # Every message received from the FC is passed to these, including _on_fc_message below.
        self.lock.listeners += ([self.ekf_req.on_message] + [r.on_message for r in self.display_reqs]
                                + [self.telemetry.on_message, self._on_fc_message])
        self.state, self.reason = "DISABLED", "startup"
        self.stop_until = None
        self.last_ai_t = None
        self.last_tid = None
        self.nav_bad_since = None
        self.transitions = []
        self.rejections = []
        self.blocked_log = []
        self._prev_mode = None
        self.guided_entry = None
        self._land_packer = mav.MAVLink(None, srcSystem=PI_SYSID, srcComponent=PI_COMPID)
        self.session_t = None
        self._vision_land = None
        self.land_request = None
        self.land_latched = False
        self.ai_landing = False
        self.ai_land_completed = 0

    def movement_permitted(self):
        return self.state in ("ACTIVE", "STOPPING")

    def land_permitted(self):
        lr = self.land_request
        return (self.state == "ACTIVE" and lr is not None
                and 0.0 <= self.clock() - lr["t"] <= LAND_REQUEST_MAX_AGE_S)

    # Called by: bridge/guided_bridge_uart.py for each new follow_shadow.jsonl line.
    # command_from_record (bridge/mavlink/shadow_bridge.py) reads fwd / yaw / land / selection state.
    def submit_record(self, rec, now):
        cmd, sel, result_t = command_from_record(rec)  # fwd / yaw / land / selection state from vision
        self.last_ai_t = now
        self.last_tid = getattr(cmd, "target_id", None)
        self._observe_vision_land(cmd, sel, result_t, now)  # is this a new LAND request? (5-1)
        if self.state == "ACTIVE":
            if self.land_latched:
                cmd, sel = FollowCommand(FollowState.LAND_REQUESTED, "AI LAND in progress", 0.0, 0.0, True, True,
                                         self.last_tid, stage="operator"), SelectionState.LAND_REQUESTED
            # ACTIVE only: the command goes to the MAVLink adapter, sent on the next tick after the Safety Gate.
            self.adapter.submit(cmd, result_t, sel)  # hand the command to the adapter

    # TIDR 5-1: accept a LAND request only if land just turned on, the bridge is ACTIVE,
    # the record is from this GUIDED session and there is a target.
    def _observe_vision_land(self, cmd, sel, result_t, now):
        is_land = sel is SelectionState.LAND_REQUESTED or getattr(cmd, "land", False) is True  # does vision ask to land?
        prev, self._vision_land = self._vision_land, is_land  # remember last value to see the change
        if not is_land or prev is not False:  # only the change False -> True counts
            if is_land and prev is None:
                self.on_event(now, "vision LAND state already present at bridge start: stale, ignored")
            return
        fresh = (isinstance(result_t, (int, float)) and not isinstance(result_t, bool) and self.session_t is not None
                 and result_t > self.session_t)
        if self.state != "ACTIVE" or not fresh or self.land_request is not None:  # must be ACTIVE, new, no request yet
            self.on_event(now, f"vision LAND request ignored (state {self.state}, "
                               f"{'new' if fresh else 'not from the current session'})")
            return
        why = getattr(cmd, "reason", "") if not isinstance(cmd, dict) else cmd.get("reason", "")
        if not self.no_person_land and getattr(cmd, "target_id", None) is None:  # no target -> ignored on the drone
            self.on_event(now, f"no-person LAND request ({why}, no target) ignored on this bridge: no LAND sent, "
                               "zero velocity (hover in GUIDED); only the target's DOUBLE_BICEPS lands")
            return
        # Request accepted: _service_land_request() sends it on the next tick.
        self.land_request = {"t": now, "result_t": result_t, "why": why, "attempts": 0, "last_send": None}
        self.land_latched = True  # from now on only zero velocity is sent
        self.on_event(now, f"VISION LAND request ({why}) in the authorized GUIDED session -> LAND to the FC")

    # Called for every message from the FC (registered in self.lock.listeners).
    def _on_fc_message(self, m, now):
        if (m.get_srcSystem(), m.get_srcComponent()) != (FC_SYSID, FC_COMPID):
            return
        k = m.get_type()
        if k == "COMMAND_ACK" and m.command == mav.MAV_CMD_DO_SET_MODE:
            ok = "ACCEPTED" if m.result == mav.MAV_RESULT_ACCEPTED else "NOT ACCEPTED"
            self.on_event(now, f"FC COMMAND_ACK DO_SET_MODE result {m.result} ({ok})")
        elif k == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_ARDUPILOTMEGA:
            armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
            # FC heartbeat says LAND -> request done, no more sends.
            if self.land_request is not None and m.custom_mode == COPTER_LAND:  # FC heartbeat shows LAND
                self.ai_landing, self.land_request = True, None  # request done -> stop sending
                self.on_event(now, "FC is in LAND (AI LAND request accepted)")
            elif self.ai_landing and not armed:
                self.ai_landing = False
                self.ai_land_completed += 1
                self.on_event(now, "FC disarmed after the AI LAND")
            elif self.ai_landing and m.custom_mode != COPTER_LAND:
                self.ai_landing = False
                self.on_event(now, f"AI LAND ended by mode {m.custom_mode} (pilot takeover)")

    # MAVLink COMMAND_LONG DO_SET_MODE with custom mode 9 = LAND.
    def _land_frame(self):
        msg = mav.MAVLink_command_long_message(FC_SYSID, FC_COMPID, mav.MAV_CMD_DO_SET_MODE, 0,
                                               mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, COPTER_LAND, 0, 0, 0, 0, 0)  # DO_SET_MODE(LAND = 9)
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
        # Not confirmed within 2.0 s -> give up, log AI LAND FAILED; the drone holds zero velocity, pilot lands.
        if now - lr["t"] > LAND_REQUEST_MAX_AGE_S:  # more than 2.0 s
            self.land_request = None
            self.on_event(now, f"LAND request expired after {lr['attempts']} attempts without FC LAND: AI LAND FAILED, "
                               "holding zero velocity in GUIDED - the pilot must land / take over by RC")
            return
        # Checked every 0.1 s tick; sends now if never sent, else again after 0.5 s, at most 3 times.
        # lock.write() = through the TX lock (7-1), then UART to the FC.
        if lr["attempts"] < LAND_MAX_ATTEMPTS and (lr["last_send"] is None or now - lr["last_send"] >= LAND_RETRY_S):
            lr["attempts"] += 1  # count this try (max 3)
            lr["last_send"] = now  # next try 0.5 s after this
            self.lock.write(self._land_frame())  # build LAND -> TX lock -> UART -> FC
            self.on_event(now, f"LAND command (DO_SET_MODE LAND) attempt {lr['attempts']}/{LAND_MAX_ATTEMPTS}")

    def _connected(self):
        return bool(getattr(self.transport, "connected", True))

    def preconditions(self, now):
        fails = []
        if not self._connected():
            fails.append("LINK_DOWN")
        lk = self.lock
        if lk.fc_heartbeat_t is None or now - lk.fc_heartbeat_t > FC_HEARTBEAT_MAX_AGE_S:  # no FC heartbeat for 1.5 s
            # TIDR 6-8: no FC heartbeat for 1.5 s -> AI control cannot start.
            fails.append("FC_HEARTBEAT_STALE")
        if lk.fc_armed is not True:  # must be armed
            fails.append("NOT_ARMED")
        if lk.fc_mode != COPTER_GUIDED:  # must be GUIDED
            # TIDR 12-6: AI control cannot start unless the FC is in GUIDED.
            fails.append("NOT_GUIDED")
        nav = self.adapter.vehicle.nav_health(now, self.adapter.nav_timeout_s)
        if not nav.ok:
            fails.append(nav.reason)
        if self.last_ai_t is None or now - self.last_ai_t > AI_MAX_AGE_ACTIVATE_S:
            fails.append("AI_STALE")
        return fails

    def _track_guided_entry(self, now):
        lk = self.lock

        fresh = False
        if self._connected() & (lk.fc_heartbeat_t != None):
            fresh = now - lk.fc_heartbeat_t <= HEARTBEAT_LOSS_S
        if not fresh:
            self._prev_mode = None
            self._cancel_entry(now, "FC heartbeat / link lost")
            return

        mode = lk.fc_mode  # mode from the latest FC heartbeat
        # TIDR 12-6: only a live switch by the pilot from another mode INTO GUIDED (while armed) counts.
        switched_into_guided = ((mode == COPTER_GUIDED) & (self._prev_mode != None)
                                & (self._prev_mode != COPTER_GUIDED))  # was NOT GUIDED before -> a real switch
        if switched_into_guided:
            if lk.fc_armed == True:  # and armed
                self.guided_entry = now  # switch seen -> try to become ACTIVE
                self.on_event(now, f"PILOT switched to GUIDED (from mode {self._prev_mode}): AI authorization "
                                   "pending until every precondition holds")
            else:
                self.on_event(now, "GUIDED entry while DISARMED ignored (not an authorization)")
        elif mode != COPTER_GUIDED:
            self._cancel_entry(now, "mode left GUIDED")
        if lk.fc_armed != True:
            self._cancel_entry(now, "vehicle disarmed")
        self._prev_mode = mode  # remember for the next tick

    def _cancel_entry(self, now, why):
        if self.guided_entry is not None:
            self.guided_entry = None
            self.on_event(now, f"pending GUIDED authorization cancelled: {why}")

    # TIDR 12-6: becomes ACTIVE only after that switch and when every precondition holds.
    def _try_activate(self, now):
        fails = self.preconditions(now)  # link, heartbeat, armed, GUIDED, EKF, fresh AI
        if fails:
            if not self.rejections or self.rejections[-1][2] != fails:
                self.rejections.append((round(now, 3), "GUIDED entry", fails))
                self.on_event(now, f"GUIDED entry: AI waiting for {', '.join(fails)}")
            return False
        self.guided_entry = None
        self.adapter.enable(now)
        self.nav_bad_since = None
        self.session_t, self.land_request = now, None
        self.land_latched = False
        self._go(now, "ACTIVE", "pilot RC switch to GUIDED (all preconditions met)")
        return True

    def _shutdown_stop(self, now, reason="BRIDGE_SHUTDOWN"):
        self._cancel_entry(now, reason)
        if self.state == "ACTIVE":
            self._stop(now, reason)

    # Runs every 0.1 s: track the GUIDED switch, check faults, service LAND, then send one command.
    # Called by: the main loop of bridge/guided_bridge_uart.py every 0.1 s.
    def tick(self, now):
        self.port.buf += self.lock.read() or b""
        self._track_guided_entry(now)
        if self.state == "DISABLED" and self.guided_entry is not None:
            self._try_activate(now)
        if self.state in ("ACTIVE", "STOPPING"):
            # TIDR 6-6 / 6-8: left GUIDED, disarmed or FC heartbeat lost -> DISABLED at once.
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
        # TIDR 5-1: the LAND request is sent from here (checked every tick).
        self._service_land_request(now)
        # One Safety Gate decision + send (bridge/mavlink/mavlink_adapter.py).
        rec = self.adapter.tick(now)
        if rec.fault is not None and self.state != "DISABLED":
            self._go(now, "DISABLED", f"adapter latch {rec.fault.value}")
        self.ekf_req.update(now)
        for req in self.display_reqs:
            req.update(now)
        return rec

    def _hard_fault(self, now):
        lk = self.lock
        if not self._connected():
            return "UART_FAILURE"
        if lk.fc_heartbeat_t == None:
            return "FC_HEARTBEAT_STALE"
        if now - lk.fc_heartbeat_t > HEARTBEAT_LOSS_S:  # FC silent for 2.0 s
            return "FC_HEARTBEAT_STALE"
        if lk.fc_armed != True:
            return "FC_DISARMED"
        if lk.fc_mode != COPTER_GUIDED:  # pilot switched away from GUIDED
            # TIDR 6-6: the pilot left GUIDED -> next tick (<= 0.1 s) the adapter is disabled, follow commands stop.
            return "MODE_LEFT_GUIDED"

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
