"""Decide what the adapter may send this tick. Pure function, checks in a fixed order.
요약: 10 Hz마다 BLOCK(아무것도 안 보냄) / ZERO(0 속도) / SEND(follow 명령) 중 하나를 고른다.
      애매하면 항상 ZERO 쪽으로 (fail closed).

    BLOCK  send nothing      adapter disabled, no / old heartbeat, vehicle not armed, not in GUIDED
    ZERO   send vx=vy=vz=0, yaw_rate=0   vehicle armed + GUIDED but movement not allowed (navigation health,
           command missing / old / malformed, LAND_REQUESTED, SEARCHING, safety HOLD, command from before enable)
    SEND   FOLLOWING + fresh command + every check above passed, and the command is one FollowController._control()
           produces (stage "control", known reason):
               ACTIVE          forward and yaw
               HOLD_DISTANCE   yaw only, vx forced to 0 (keeps the target centred while in / above the distance band)
           Every other state, stage or reason is a safety HOLD -> ZERO (fail closed).
Zero is sent rather than nothing whenever the link and vehicle state allow it: ArduPilot keeps the last velocity
target until GUID_TIMEOUT (3 s), so stopping must be an explicit zero. It does not replace ArduPilot failsafes.
"""

import math
from dataclasses import dataclass
from enum import Enum

from command_mapper import ZERO, VelocityTarget, map_velocity
from follow_controller import FollowCommand, FollowState
from target_selector import SelectionState


class Action(Enum):
    BLOCK = "BLOCK"
    ZERO = "ZERO"
    SEND = "SEND"


class Reason(Enum):
    DISABLED = "DISABLED"
    NO_HEARTBEAT = "NO_HEARTBEAT"
    HEARTBEAT_TIMEOUT = "HEARTBEAT_TIMEOUT"
    NOT_ARMED = "NOT_ARMED"
    NOT_GUIDED = "NOT_GUIDED"
    NAV_MISSING = "NAV_MISSING"
    NAV_STALE = "NAV_STALE"
    NAV_INVALID = "NAV_INVALID"
    NO_COMMAND = "NO_COMMAND"
    COMMAND_STALE = "COMMAND_STALE"
    INVALID_COMMAND = "INVALID_COMMAND"
    LAND_REQUESTED = "LAND_REQUESTED"
    SEARCHING = "SEARCHING"
    HOLD = "HOLD"
    COMMAND_BEFORE_ENABLE = "COMMAND_BEFORE_ENABLE"
    FOLLOW = "FOLLOW"  # ACTIVE: forward + yaw
    DISTANCE_YAW = "DISTANCE_YAW"  # HOLD_DISTANCE: yaw only


# The only (state, stage, reason) combinations that may move the vehicle: exactly what
# follow_controller.FollowController._control() returns (checked against the real controller in the tests).
CONTROL_STAGE = "control"
ACTIVE_REASONS = frozenset({"following"})
DISTANCE_REASONS = frozenset({"in distance band", "too close (never backward)", "below band, inside hysteresis"})


@dataclass(frozen=True)
class CommandSample:
    """One FollowController result as submitted to the adapter. result_t: time of the AI result it came from
    (same clock as the adapter's `now`); only a strictly newer result_t replaces the previous sample."""
    command: object
    result_t: float
    selection_state: object = None  # SelectionState; movement requires FOLLOWING


@dataclass(frozen=True)
class GateInput:
    now: float
    enabled: bool
    enabled_t: float | None
    heartbeat_age: float | None
    armed: bool
    guided: bool
    nav_ok: bool
    nav_reason: str
    sample: CommandSample | None
    command_max_age_s: float
    heartbeat_timeout_s: float


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: Reason
    target: VelocityTarget | None  # None for BLOCK, ZERO for ZERO
    land_requested: bool = False


def _block(reason):
    return Decision(Action.BLOCK, reason, None)


def _zero(reason, land=False):
    return Decision(Action.ZERO, reason, ZERO, land)


def decide(g: GateInput) -> Decision:
    if not g.enabled:
        return _block(Reason.DISABLED)
    if g.heartbeat_age is None:
        return _block(Reason.NO_HEARTBEAT)
    if not 0.0 <= g.heartbeat_age <= g.heartbeat_timeout_s:
        return _block(Reason.HEARTBEAT_TIMEOUT)
    if not g.armed:
        return _block(Reason.NOT_ARMED)
    if not g.guided:
        return _block(Reason.NOT_GUIDED)
    if not g.nav_ok:
        return _zero(Reason(g.nav_reason) if g.nav_reason in Reason.__members__ else Reason.NAV_INVALID)

    s = g.sample
    if s is None:
        return _zero(Reason.NO_COMMAND)
    age = g.now - s.result_t
    if not (math.isfinite(age) and 0.0 <= age <= g.command_max_age_s):
        return _zero(Reason.COMMAND_STALE)
    cmd = s.command
    if not isinstance(cmd, FollowCommand) or not isinstance(cmd.state, FollowState):
        return _zero(Reason.INVALID_COMMAND)
    if cmd.land or cmd.state is FollowState.LAND_REQUESTED or s.selection_state is SelectionState.LAND_REQUESTED:
        return _zero(Reason.LAND_REQUESTED, land=True)
    if cmd.state is FollowState.INACTIVE or s.selection_state is not SelectionState.FOLLOWING \
            or cmd.target_id is None:
        return _zero(Reason.SEARCHING)  # movement needs a known, selected target (selection state must be given)
    if not isinstance(cmd.stage, str) or not isinstance(cmd.reason, str):
        return _zero(Reason.INVALID_COMMAND)
    if cmd.stage != CONTROL_STAGE:
        return _zero(Reason.HOLD)  # safety HOLDs (data, framing, occlusion, measurement, landmarks, revalidation)
    if cmd.state is FollowState.ACTIVE and cmd.reason in ACTIVE_REASONS:
        moving_reason = Reason.FOLLOW
    elif cmd.state is FollowState.HOLD_DISTANCE and cmd.reason in DISTANCE_REASONS:
        moving_reason = Reason.DISTANCE_YAW
    else:
        return _zero(Reason.HOLD)  # unknown state / reason combination: fail closed
    target = map_velocity(cmd.forward_mps, cmd.yaw_rate_dps)
    if target is None or cmd.hold is not (cmd.forward_mps == 0.0):
        return _zero(Reason.INVALID_COMMAND)  # non-finite values, or hold flag inconsistent with forward
    if moving_reason is Reason.DISTANCE_YAW:
        if cmd.forward_mps != 0.0:
            return _zero(Reason.INVALID_COMMAND)  # HOLD_DISTANCE never moves forward
        target = VelocityTarget(0.0, 0.0, 0.0, target.yaw_rate)
    if g.enabled_t is None or s.result_t <= g.enabled_t:
        return _zero(Reason.COMMAND_BEFORE_ENABLE)
    return Decision(Action.SEND, moving_reason, target)
