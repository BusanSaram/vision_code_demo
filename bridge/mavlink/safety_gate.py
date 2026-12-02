# Safety Gate (TIDR 10-4): every 0.1 s decides BLOCK (send nothing), ZERO (send zero velocity) or SEND.
# Checked top to bottom; anything unknown ends in ZERO.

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
    FOLLOW = "FOLLOW"
    DISTANCE_YAW = "DISTANCE_YAW"


CONTROL_STAGE = "control"
ACTIVE_REASONS = frozenset({"following"})
DISTANCE_REASONS = frozenset({"in distance band", "too close (never backward)", "below band, inside hysteresis"})


@dataclass(frozen=True)
class CommandSample:
    command: object
    result_t: float
    selection_state: object = None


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
    target: VelocityTarget | None
    land_requested: bool = False


def _block(reason):
    return Decision(Action.BLOCK, reason, None)


def _zero(reason, land=False):
    return Decision(Action.ZERO, reason, ZERO, land)


# Called by: MavlinkAdapter.tick() every 0.1 s. Output (BLOCK / ZERO / SEND) decides what the adapter sends.
def decide(g: GateInput) -> Decision:
    if not g.enabled:
        return _block(Reason.DISABLED)  # AI not authorized -> send nothing
    if g.heartbeat_age is None:
        return _block(Reason.NO_HEARTBEAT)
    if not 0.0 <= g.heartbeat_age <= g.heartbeat_timeout_s:
        return _block(Reason.HEARTBEAT_TIMEOUT)  # FC silent -> send nothing
    if not g.armed:
        return _block(Reason.NOT_ARMED)  # not armed -> send nothing
    if not g.guided:
        # BLOCK checks first: bridge disabled, no/old FC heartbeat, not armed, not GUIDED -> send nothing.
        return _block(Reason.NOT_GUIDED)  # not GUIDED -> send nothing
    if not g.nav_ok:
        return _zero(Reason(g.nav_reason) if g.nav_reason in Reason.__members__ else Reason.NAV_INVALID)

    s = g.sample
    if s is None:
        return _zero(Reason.NO_COMMAND)  # no AI command yet -> zero
    age = g.now - s.result_t
    if not (math.isfinite(age) and 0.0 <= age <= g.command_max_age_s):
        return _zero(Reason.COMMAND_STALE)  # AI command too old -> zero
    cmd = s.command
    if not isinstance(cmd, FollowCommand) or not isinstance(cmd.state, FollowState):
        return _zero(Reason.INVALID_COMMAND)
    if cmd.land or cmd.state is FollowState.LAND_REQUESTED or s.selection_state is SelectionState.LAND_REQUESTED:
        # TIDR 5-1: landing requested -> zero velocity (no moving while the FC lands).
        return _zero(Reason.LAND_REQUESTED, land=True)  # landing -> zero
    if cmd.state is FollowState.INACTIVE or s.selection_state is not SelectionState.FOLLOWING \
            or cmd.target_id is None:
        # TIDR 10-4: nobody selected -> explicit zero velocity.
        return _zero(Reason.SEARCHING)  # nobody selected -> zero (10-4)
    if not isinstance(cmd.stage, str) or not isinstance(cmd.reason, str):
        return _zero(Reason.INVALID_COMMAND)
    # TIDR 11-2: any HOLD from the controller (e.g. target not seen) -> zero velocity.
    if cmd.stage != CONTROL_STAGE:
        return _zero(Reason.HOLD)  # controller said HOLD -> zero (11-2)
    if cmd.state is FollowState.ACTIVE and cmd.reason in ACTIVE_REASONS:
        moving_reason = Reason.FOLLOW
    elif cmd.state is FollowState.HOLD_DISTANCE and cmd.reason in DISTANCE_REASONS:
        moving_reason = Reason.DISTANCE_YAW
    else:
        return _zero(Reason.HOLD)
    # TIDR 4-1: SEND -> limits applied in command_mapper.map_velocity().
    target = map_velocity(cmd.forward_mps, cmd.yaw_rate_dps)  # clamp to 1.5 m/s and 30 deg/s (4-1)
    if target is None or cmd.hold is not (cmd.forward_mps == 0.0):
        return _zero(Reason.INVALID_COMMAND)
    if moving_reason is Reason.DISTANCE_YAW:
        if cmd.forward_mps != 0.0:
            return _zero(Reason.INVALID_COMMAND)
        target = VelocityTarget(0.0, 0.0, 0.0, target.yaw_rate)
    if g.enabled_t is None or s.result_t <= g.enabled_t:
        return _zero(Reason.COMMAND_BEFORE_ENABLE)
    return Decision(Action.SEND, moving_reason, target)  # every check passed -> send the follow command
