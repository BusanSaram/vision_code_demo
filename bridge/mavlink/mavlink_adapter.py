"""MAVLink adapter: FollowController commands -> ArduPilot GUIDED velocity targets, 10 Hz.
요약: 최신 follow 명령을 받아 두었다가 10 Hz마다 safety_gate에 물어보고, 보낼 MAVLink 메시지를 만든다.

Role: owned by bridge/guided_supervisor.GuidedControlBridge, which calls enable() / disable() / submit() / tick();
the bytes it writes go through flight_tx_lock.GuidedFlightTxLock to the FC.

Runs on the Raspberry Pi next to the AI pipeline but shares nothing with it except submit(): the pipeline hands
over each NEW FollowController result; tick() runs at RATE_HZ (10 Hz) on its own clock and decides what to send
(safety_gate.decide). Time is always passed in (`now`), so tests use a fake clock.

Rules kept here (the per-tick decision is in safety_gate.py):
    - disabled at start; enable() must be called explicitly (by the supervisor on the pilot's GUIDED entry)
    - a sample is replaced only by a strictly newer result_t: re-submitting an old result never refreshes its age
    - watchdog latches (adapter disables itself, enable() needed again):
          HEARTBEAT_TIMEOUT  no autopilot heartbeat for > heartbeat_timeout_s (2 s), also if none since enable
          NOT_ARMED / NOT_GUIDED  the vehicle disarmed or left GUIDED after the adapter had engaged
    - after enable(), only commands from AI results newer than the enable time may move the vehicle
    - outgoing messages are limited to HEARTBEAT (own, 1 Hz) and SET_POSITION_TARGET_LOCAL_NED; this module has
      no code for arming, takeoff, mode changes, landing or RC override
"""

import math
import threading
from dataclasses import dataclass

from pymavlink.dialects.v20 import ardupilotmega as mav

import command_mapper
from safety_gate import Action, CommandSample, Decision, GateInput, Reason, decide
from vehicle_state import VehicleState

RATE_HZ = 10.0
COMMAND_MAX_AGE_S = 0.5
HEARTBEAT_TIMEOUT_S = 2.0
NAV_TIMEOUT_S = 2.0
OWN_HEARTBEAT_PERIOD_S = 1.0
ALLOWED_OUT = frozenset({mav.MAVLINK_MSG_ID_HEARTBEAT, mav.MAVLINK_MSG_ID_SET_POSITION_TARGET_LOCAL_NED})


@dataclass(frozen=True)
class TickRecord:
    now: float
    action: Action
    reason: Reason
    sent: command_mapper.VelocityTarget | None
    enabled: bool
    fault: Reason | None
    land_requested: bool
    heartbeat_age: float | None
    command_age: float | None


class MavlinkAdapter:
    """enable() / disable(), submit() per new AI result, tick(now) at RATE_HZ -> TickRecord."""

    def __init__(self, transport, *, source_system: int = 1,
                 source_component: int = mav.MAV_COMP_ID_ONBOARD_COMPUTER,
                 target_system: int = 1, target_component: int = mav.MAV_COMP_ID_AUTOPILOT1,
                 command_max_age_s: float = COMMAND_MAX_AGE_S, heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S,
                 nav_timeout_s: float = NAV_TIMEOUT_S, on_record=None):
        self.transport = transport
        self.vehicle = VehicleState(target_system, target_component)
        self.command_max_age_s = command_max_age_s
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.nav_timeout_s = nav_timeout_s
        self.on_record = on_record
        self._mav = mav.MAVLink(None, srcSystem=source_system, srcComponent=source_component)
        self._parser = mav.MAVLink(None)
        self._parser.robust_parsing = True  # corrupt bytes become BAD_DATA and are ignored
        self._lock = threading.Lock()
        self._sample: CommandSample | None = None
        self.enabled = False
        self.enabled_t = None
        self.fault: Reason | None = None
        self._engaged = False  # vehicle was armed + GUIDED while enabled
        self._boot_t = None
        self._own_heartbeat_t = None

    # ---- operator / pipeline side ----

    def enable(self, now: float) -> None:
        with self._lock:
            self.enabled, self.enabled_t, self.fault, self._engaged = True, now, None, False

    def disable(self) -> None:
        with self._lock:
            self.enabled, self._engaged = False, False

    def submit(self, command, result_t, selection_state=None) -> bool:
        """Hand over one FollowController result. Returns True only for a genuinely new result."""
        if isinstance(result_t, bool) or not isinstance(result_t, (int, float)) or not math.isfinite(result_t):
            return False
        with self._lock:
            if self._sample is not None and result_t <= self._sample.result_t:
                return False
            self._sample = CommandSample(command, float(result_t), selection_state)
            return True

    # ---- 10 Hz loop ----

    def tick(self, now: float) -> TickRecord:
        if self._boot_t is None:
            self._boot_t = now
        self._receive(now)
        with self._lock:
            sample = self._sample
            hb_age = self.vehicle.heartbeat_age(now)
            nav = self.vehicle.nav_health(now, self.nav_timeout_s)
            decision = decide(GateInput(
                now=now, enabled=self.enabled, enabled_t=self.enabled_t, heartbeat_age=hb_age,
                armed=self.vehicle.armed, guided=self.vehicle.guided, nav_ok=nav.ok, nav_reason=nav.reason,
                sample=sample, command_max_age_s=self.command_max_age_s,
                heartbeat_timeout_s=self.heartbeat_timeout_s))
            decision = self._watchdog(now, decision)
        self._send_own_heartbeat(now)
        if decision.action is not Action.BLOCK:
            target = decision.target if decision.action is Action.SEND else command_mapper.ZERO
            self._send_target(now, target, decision)
        rec = TickRecord(now, decision.action, decision.reason,
                         None if decision.action is Action.BLOCK else decision.target, self.enabled, self.fault,
                         decision.land_requested, hb_age, None if sample is None else now - sample.result_t)
        if self.on_record is not None:
            self.on_record(rec)
        return rec

    # ---- internals ----

    def _watchdog(self, now: float, d: Decision) -> Decision:
        """Latch faults that need a manual enable() again. Called with the lock held."""
        if not self.enabled:
            return d
        fault = None
        if d.reason is Reason.HEARTBEAT_TIMEOUT:
            fault = Reason.HEARTBEAT_TIMEOUT
        elif d.reason is Reason.NO_HEARTBEAT and now - self.enabled_t > self.heartbeat_timeout_s:
            fault = Reason.HEARTBEAT_TIMEOUT
        elif d.reason in (Reason.NOT_ARMED, Reason.NOT_GUIDED) and self._engaged:
            fault = d.reason
        if fault is not None:
            self.enabled, self._engaged, self.fault = False, False, fault
            return Decision(Action.BLOCK, fault, None)
        if d.action is not Action.BLOCK:
            self._engaged = True
        return d

    def _receive(self, now: float) -> None:
        data = self.transport.read()
        if not data:
            return
        msgs = self._parser.parse_buffer(data) or []
        with self._lock:
            for msg in msgs:
                if msg.get_type() != "BAD_DATA":
                    self.vehicle.handle(msg, now)

    def _time_boot_ms(self, now: float) -> int:
        return int((now - self._boot_t) * 1000) & 0xFFFFFFFF

    def _send_target(self, now: float, target, decision: Decision) -> None:
        if decision.action is not Action.SEND and not target.is_zero:
            raise AssertionError("non-zero target outside SEND")  # cannot happen: guarded for the tests
        msg = self._mav.set_position_target_local_ned_encode(
            self._time_boot_ms(now), self.vehicle.target_system, self.vehicle.target_component,
            command_mapper.FRAME, command_mapper.TYPE_MASK,
            0.0, 0.0, 0.0, target.vx, target.vy, target.vz, 0.0, 0.0, 0.0, 0.0, target.yaw_rate)
        self._write(msg)

    def _send_own_heartbeat(self, now: float) -> None:
        if self._own_heartbeat_t is not None and now - self._own_heartbeat_t < OWN_HEARTBEAT_PERIOD_S:
            return
        self._own_heartbeat_t = now
        self._write(self._mav.heartbeat_encode(mav.MAV_TYPE_ONBOARD_CONTROLLER, mav.MAV_AUTOPILOT_INVALID, 0, 0,
                                               mav.MAV_STATE_ACTIVE))

    def _write(self, msg) -> None:
        if msg.get_msgId() not in ALLOWED_OUT:
            raise ValueError(f"message {msg.get_type()} is not allowed from the follow adapter")
        data = msg.pack(self._mav)
        self._mav.seq = (self._mav.seq + 1) % 256
        self.transport.write(data)


def run_loop(adapter: MavlinkAdapter, clock, sleep, should_stop, rate_hz: float = RATE_HZ) -> None:
    """Fixed-rate loop. clock/sleep are injected (time.monotonic / time.sleep in real use, fakes in tests).
    An overrun does not cause a burst of catch-up ticks."""
    period = 1.0 / rate_hz
    next_t = clock()
    while not should_stop():
        adapter.tick(clock())
        next_t += period
        delay = next_t - clock()
        if delay > 0:
            sleep(delay)
        else:
            next_t = clock()
