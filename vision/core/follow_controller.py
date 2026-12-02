# Follow Controller: target box -> forward speed and yaw rate.
# TIDR 10-1 (yaw), 10-2 (forward), 10-3 (stop at 62 %, never backward), 11-2 (hover when target not seen).

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from coco_keypoints import (
    KEYPOINT_CONF_THRESHOLD, LEFT_ANKLE, LEFT_EAR, LEFT_EYE, LEFT_HIP, LEFT_KNEE, LEFT_SHOULDER, NOSE,
    NUM_KEYPOINTS, RIGHT_ANKLE, RIGHT_EAR, RIGHT_EYE, RIGHT_HIP, RIGHT_KNEE, RIGHT_SHOULDER,
)
from target_selector import SelectionState

HEAD = (NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR)
SHOULDERS = (LEFT_SHOULDER, RIGHT_SHOULDER)
HIPS = (LEFT_HIP, RIGHT_HIP)
KNEES = (LEFT_KNEE, RIGHT_KNEE)
ANKLES = (LEFT_ANKLE, RIGHT_ANKLE)


# Class defaults. On the drone they are replaced by PI_FOLLOW_PARAMS in vision/follow_config.py
# (yaw gain 45, max yaw 30 deg/s, max forward 1.5 m/s).
@dataclass(frozen=True)
class FollowParams:
    keypoint_min_conf: float = KEYPOINT_CONF_THRESHOLD
    min_head_keypoints: int = 1
    edge_margin_px: float = 2.0
    min_keypoint_span_ratio: float = 0.7
    max_torso_tilt_deg: float = 25.0
    min_leg_to_torso_ratio: float = 1.2
    min_thigh_to_torso_ratio: float = 0.5
    min_shoulder_to_torso_ratio: float = 0.45

    min_confidence: float = 0.6
    min_box_height: float = 0.25
    max_box_height: float = 0.95
    max_result_age_s: float = 0.3
    max_change_rate_per_s: float = 0.6
    change_noise_allowance: float = 0.08
    max_change_after_gap: float = 0.3

    max_other_overlap_ratio: float = 0.15
    max_lower_body_conf_drop: float = 0.35
    edge_shift_stable: float = 0.05
    edge_shift_moved: float = 0.10

    resume_valid_count: int = 4

    target_box_height_low: float = 0.55
    target_box_height_high: float = 0.70
    start_forward_hysteresis: float = 0.03
    forward_gain: float = 2.0
    max_forward_mps: float = 0.5
    max_forward_accel: float = 0.5

    # |centre error| <= 0.08 counts as centred -> no turn, so the drone does not shake left and right.
    yaw_deadband: float = 0.08  # |err| <= 0.08 = centred, no turn
    yaw_gain_dps: float = 30.0
    max_yaw_rate_dps: float = 20.0
    # TIDR 10-1: yaw rate may change by at most 40 deg/s each second (smooth turn; not in the PDP).
    max_yaw_accel_dps2: float = 40.0  # yaw changes at most 40 deg/s per second

    command_timeout_s: float = 0.3


class FollowState(Enum):
    INACTIVE = "INACTIVE"
    ACTIVE = "ACTIVE"
    HOLD_DISTANCE = "HOLD_DISTANCE"
    HOLD_INVALID = "HOLD_INVALID"
    HOLD_TARGET_LOST = "HOLD_TARGET_LOST"
    HOLD_TIMEOUT = "HOLD_TIMEOUT"
    LAND_REQUESTED = "LAND_REQUESTED"


# inp: built every result by follow_input_from_pipeline() in core/imx500_follow_adapter.py.
@dataclass(frozen=True)
class FollowInput:
    now: float
    result_timestamp: float | None
    selection_state: SelectionState
    target_id: int | None
    usable: bool
    target_observed: bool
    measurement_track_id: int | None
    bbox: tuple[float, float, float, float] | None
    confidence: float | None
    keypoints: np.ndarray | None
    frame_width: int
    frame_height: int
    other_boxes: tuple = ()


@dataclass(frozen=True)
class FollowCommand:
    state: FollowState
    reason: str
    forward_mps: float
    yaw_rate_dps: float
    hold: bool
    land: bool
    target_id: int | None
    box_height: float | None = None
    center_error: float | None = None
    stage: str = ""
    diagnostics: tuple = ()
    indicators: tuple = ()

    def __post_init__(self):
        if not (self.forward_mps >= 0.0) or not math.isfinite(self.forward_mps):
            raise ValueError(f"forward_mps must be finite and >= 0, got {self.forward_mps}")
        if not math.isfinite(self.yaw_rate_dps):
            raise ValueError(f"yaw_rate_dps must be finite, got {self.yaw_rate_dps}")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# Builds a zero-speed command (hold=True); land=True only for the target's land request (5-1).
def _stop(state: FollowState, reason: str, target_id, land: bool = False, **extra) -> FollowCommand:
    return FollowCommand(state, reason, 0.0, 0.0, True, land, target_id, **extra)  # forward 0, yaw 0, hold=True


VISIBILITY_FAILURES = ("head not visible", "shoulders not visible", "hips not visible", "legs not visible",
                       "keypoints do not span the box")


def body_metrics(keypoints, bbox, frame_width: int, frame_height: int,
                 params: FollowParams = FollowParams()) -> dict:
    if keypoints is None or bbox is None:
        return {"reason": "no keypoints", "failures": ["no keypoints"]}
    kp = np.asarray(keypoints, dtype=np.float64)
    if kp.shape != (NUM_KEYPOINTS, 3):
        return {"reason": f"keypoints shape {kp.shape}", "failures": [f"keypoints shape {kp.shape}"]}
    ok = np.isfinite(kp).all(axis=1) & (kp[:, 2] >= params.keypoint_min_conf)
    conf = np.nan_to_num(kp[:, 2])

    x1, y1, x2, y2 = (float(v) for v in bbox)
    edge = params.edge_margin_px
    head = [i for i in HEAD if ok[i]]
    knees = [i for i in KNEES if ok[i]]
    ankles = [i for i in ANKLES if ok[i]]
    m = {
        "clipped": x1 <= edge or y1 <= edge or x2 >= frame_width - 1 - edge or y2 >= frame_height - 1 - edge,
        "head": len(head), "shoulders": int(sum(ok[i] for i in SHOULDERS)), "hips": int(sum(ok[i] for i in HIPS)),
        "knees": len(knees), "ankles": len(ankles),
        "upper_conf": float(conf[list(SHOULDERS + HIPS)].mean()),
        "lower_conf": float(conf[list(KNEES + ANKLES)].mean()),
        "span": None, "upright_order": None, "tilt_deg": None, "leg_ratio": None, "thigh_ratio": None,
        "shoulder_ratio": None,
    }
    failures = []
    if m["clipped"]:
        failures.append("box clipped by image edge")
    if m["head"] < params.min_head_keypoints:
        failures.append("head not visible")
    if m["shoulders"] < 2:
        failures.append("shoulders not visible")
    if m["hips"] < 2:
        failures.append("hips not visible")
    if not knees or not ankles:
        failures.append("legs not visible")

    if head and m["shoulders"] == 2 and m["hips"] == 2 and knees and ankles:
        head_y = min(kp[i, 1] for i in head)
        shoulder = kp[list(SHOULDERS), :2].mean(axis=0)
        hip = kp[list(HIPS), :2].mean(axis=0)
        knee_y = float(np.mean([kp[i, 1] for i in knees]))
        ankle_y = float(np.mean([kp[i, 1] for i in ankles]))
        lowest_ankle = max(kp[i, 1] for i in ankles)
        m["span"] = (lowest_ankle - head_y) / (y2 - y1) if y2 > y1 else 0.0
        m["upright_order"] = bool(head_y < shoulder[1] < hip[1] < knee_y < ankle_y)
        if m["span"] < params.min_keypoint_span_ratio:
            failures.append("keypoints do not span the box")
        if not m["upright_order"]:
            failures.append("not upright (vertical order)")
        torso = hip[1] - shoulder[1]
        if torso > 0:
            m["tilt_deg"] = math.degrees(math.atan2(abs(shoulder[0] - hip[0]), torso))
            m["leg_ratio"] = (ankle_y - hip[1]) / torso
            m["thigh_ratio"] = (knee_y - hip[1]) / torso
            m["shoulder_ratio"] = abs(kp[LEFT_SHOULDER, 0] - kp[RIGHT_SHOULDER, 0]) / torso
            if m["tilt_deg"] > params.max_torso_tilt_deg:
                failures.append("torso tilted")
            if m["leg_ratio"] < params.min_leg_to_torso_ratio:
                failures.append("legs folded (crouch / sit)")
            if m["thigh_ratio"] < params.min_thigh_to_torso_ratio:
                failures.append("thighs not vertical (sitting)")
            if m["shoulder_ratio"] < params.min_shoulder_to_torso_ratio:
                failures.append("sideways to camera")
    m["failures"] = failures
    m["reason"] = failures[0] if failures else "ok"
    return m


def validate_full_body(keypoints, bbox, frame_width: int, frame_height: int,
                       params: FollowParams = FollowParams()) -> tuple[bool, str]:
    reason = body_metrics(keypoints, bbox, frame_width, frame_height, params)["reason"]
    return reason == "ok", reason


def overlap_ratio(target, other) -> float:
    tx1, ty1, tx2, ty2 = target
    ox1, oy1, ox2, oy2 = other
    w = min(tx2, ox2) - max(tx1, ox1)
    h = min(ty2, oy2) - max(ty1, oy1)
    area = (tx2 - tx1) * (ty2 - ty1)
    return max(0.0, w) * max(0.0, h) / area if area > 0 else 0.0


def allowed_relative_change(dt: float, params: FollowParams, after_rejected_jump: bool) -> float:
    if after_rejected_jump:
        return params.change_noise_allowance
    return min(params.max_change_after_gap, params.max_change_rate_per_s * max(dt, 0.0) + params.change_noise_allowance)


class FollowController:
    def __init__(self, params: FollowParams = FollowParams()):
        self.params = params
        self._target_id: int | None = None
        self._last_update_time: float | None = None
        self._last_command: FollowCommand = _stop(FollowState.INACTIVE, "not started", None)
        self._reset_target(None)

    @property
    def last_command(self) -> FollowCommand:
        return self._last_command

    @property
    def valid_streak(self) -> int:
        return self._valid_streak

    @property
    def baseline_height(self) -> float | None:
        return self._baseline_h

    @property
    def last_body_metrics(self) -> dict | None:
        return self._last_body

    def rebaseline(self) -> None:
        self._clear_baseline()
        self._invalidate()

    # Called by: ShadowFollower.on_new_result() in core/follow_shadow.py, once per new AI result.
    # Output (FollowCommand) -> follow_shadow.jsonl -> bridge.
    def update(self, inp: FollowInput) -> FollowCommand:
        self._last_update_time = inp.now
        self._last_command = self._decide(inp)
        return self._last_command

    def command_at(self, now: float) -> FollowCommand:
        if self._last_update_time is None or now - self._last_update_time > self.params.command_timeout_s:
            self._invalidate()
            return _stop(FollowState.HOLD_TIMEOUT, "no controller update within command timeout", self._target_id,
                         stage="timeout")
        cmd = self._last_command
        moving = cmd.forward_mps > 0 or cmd.yaw_rate_dps != 0
        if moving and (self._last_result_t is None or now - self._last_result_t > self.params.max_result_age_s):
            self._invalidate()
            return _stop(FollowState.HOLD_INVALID, "AI result stale", self._target_id, stage="timeout")
        return cmd


    def _clear_baseline(self) -> None:
        self._baseline_h = None
        self._baseline_t = None
        self._baseline_bbox = None
        self._baseline_lower_conf = None
        self._jump_rejected = False

    def _reset_target(self, target_id) -> None:
        self._target_id = target_id
        self._clear_baseline()
        self._last_result_t = None
        self._last_body = None
        self._invalidate()

    # Forget the current speed and yaw (used on HOLD / land) so motion restarts gently later.
    def _invalidate(self) -> None:
        self._valid_streak = 0
        self._forward = 0.0
        self._yaw = 0.0
        self._moving = False
        self._last_motion_time = None

    def _hold(self, state, reason, **extra) -> FollowCommand:
        self._invalidate()
        return _stop(state, reason, self._target_id, **extra)

    # Core version of the checks. On the drone PiFollowController._decide() (vision/pi_follow_controller.py)
    # replaces it with the same target / box checks.
    def _decide(self, inp: FollowInput) -> FollowCommand:
        p = self.params
        if inp.selection_state is SelectionState.LAND_REQUESTED:
            self._invalidate()
            return _stop(FollowState.LAND_REQUESTED, "landing requested by target", inp.target_id, land=True,
                         stage="selection")
        if inp.selection_state is not SelectionState.FOLLOWING or inp.target_id is None:
            self._reset_target(None)
            return _stop(FollowState.INACTIVE, "no target selected", None, stage="selection")
        if inp.target_id != self._target_id:
            self._reset_target(inp.target_id)

        # TIDR 11-2 (core version): target not in the latest result -> HOLD, forward 0 and yaw 0.
        if not inp.target_observed:
            return self._hold(FollowState.HOLD_TARGET_LOST, "target not in latest result", stage="data")
        if inp.result_timestamp is None or inp.now - inp.result_timestamp > p.max_result_age_s:
            return self._hold(FollowState.HOLD_INVALID, "AI result stale", stage="data")
        if not inp.usable:
            return self._hold(FollowState.HOLD_INVALID, "target status not usable", stage="data")
        if inp.measurement_track_id != inp.target_id or inp.bbox is None:
            return self._hold(FollowState.HOLD_INVALID, "no measurement for the selected track", stage="data")

        if self._last_result_t is not None and inp.result_timestamp <= self._last_result_t:
            return self._last_command
        self._last_result_t = inp.result_timestamp

        bbox = tuple(float(v) for v in inp.bbox)
        x1, y1, x2, y2 = bbox
        # h = box height as a fraction of the frame (bigger = person closer).
        h = (y2 - y1) / inp.frame_height
        # TIDR 10-1: centre error, -1 = left edge, 0 = centre, +1 = right edge.
        err = ((x1 + x2) / 2 / inp.frame_width - 0.5) * 2
        meas = {"box_height": h, "center_error": err}

        body = self._last_body = body_metrics(inp.keypoints, bbox, inp.frame_width, inp.frame_height, p)
        if body["reason"] != "ok":
            unseen = [f for f in body["failures"] if f in VISIBILITY_FAILURES]
            suspected = bool(unseen) and not body.get("clipped", False)
            return self._hold(FollowState.HOLD_INVALID, f"full body: {body['reason']}", stage="full_body",
                              diagnostics=("OCCLUSION_SUSPECTED",) if suspected else (),
                              indicators=tuple(body["failures"]), **meas)

        overlaps = [overlap_ratio(bbox, tuple(float(v) for v in o)) for o in inp.other_boxes]
        worst = max(overlaps, default=0.0)
        if worst >= p.max_other_overlap_ratio:
            return self._hold(FollowState.HOLD_INVALID, "another detection overlaps the target box",
                              stage="occlusion", diagnostics=("OCCLUSION_SUSPECTED",),
                              indicators=(f"other_overlap={worst:.2f}",), **meas)
        if self._baseline_lower_conf is not None and \
                self._baseline_lower_conf - body["lower_conf"] >= p.max_lower_body_conf_drop:
            return self._hold(FollowState.HOLD_INVALID, "lower-body keypoint confidence dropped",
                              stage="occlusion", diagnostics=("OCCLUSION_SUSPECTED",),
                              indicators=(f"lower_conf {self._baseline_lower_conf:.2f}->{body['lower_conf']:.2f}",),
                              **meas)

        if inp.confidence is None or inp.confidence < p.min_confidence:
            return self._hold(FollowState.HOLD_INVALID, "detection confidence low", stage="measurement", **meas)
        if not p.min_box_height <= h <= p.max_box_height:
            return self._hold(FollowState.HOLD_INVALID, "box height outside usable range", stage="measurement", **meas)
        if self._baseline_h is not None:
            dt = inp.result_timestamp - self._baseline_t
            change = abs(h / self._baseline_h - 1)
            if dt <= 0 or change > allowed_relative_change(dt, p, self._jump_rejected):
                self._jump_rejected = True
                edges = self._edge_indicators(bbox)
                one_edge = any(e in ("bottom edge rose, top stable", "top edge dropped, bottom stable") for e in edges)
                return self._hold(FollowState.HOLD_INVALID,
                                  f"box height change {change:.0%} not explained (ref {self._baseline_h:.2f})",
                                  stage="measurement", diagnostics=("OCCLUSION_SUSPECTED",) if one_edge else (),
                                  indicators=edges, **meas)

        self._baseline_h, self._baseline_t, self._jump_rejected = h, inp.result_timestamp, False
        self._baseline_bbox, self._baseline_lower_conf = bbox, body["lower_conf"]
        self._valid_streak += 1
        if self._valid_streak < p.resume_valid_count:
            self._forward = self._yaw = 0.0
            return _stop(FollowState.HOLD_INVALID, f"revalidating {self._valid_streak}/{p.resume_valid_count}",
                         self._target_id, stage="revalidation", **meas)
        return self._control(inp.now, h, err, meas)

    def _edge_indicators(self, bbox) -> tuple:
        if self._baseline_bbox is None:
            return ()
        p = self.params
        ref_h = self._baseline_bbox[3] - self._baseline_bbox[1]
        top = (bbox[1] - self._baseline_bbox[1]) / ref_h
        bottom = (bbox[3] - self._baseline_bbox[3]) / ref_h
        out = [f"top_shift={top:+.2f}", f"bottom_shift={bottom:+.2f}"]
        if abs(top) <= p.edge_shift_stable and bottom <= -p.edge_shift_moved:
            out.append("bottom edge rose, top stable")
        elif abs(bottom) <= p.edge_shift_stable and top >= p.edge_shift_moved:
            out.append("top edge dropped, bottom stable")
        return tuple(out)

    # Called by: PiFollowController._decide() (vision/pi_follow_controller.py) after all checks pass.
    # p = self.params = PI_FOLLOW_PARAMS on the drone.
    def _control(self, now: float, h: float, err: float, meas) -> FollowCommand:
        p = self.params

        if self._last_motion_time == None:
            dt = 0.0
        else:
            dt = max(0.0, now - self._last_motion_time)  # time since the last result
        self._last_motion_time = now

        # TIDR 10-1: yaw target = 45 x err, clamped to +-30 deg/s; changes by at most 40 deg/s each second.
        if abs(err) <= p.yaw_deadband:
            yaw_target = 0.0
        else:
            yaw_target = _clamp(p.yaw_gain_dps * err, -p.max_yaw_rate_dps, p.max_yaw_rate_dps)  # 45 x err, max +-30 deg/s

        max_yaw_change = p.max_yaw_accel_dps2 * dt  # 40 deg/s per second x dt
        self._yaw = self._yaw + _clamp(yaw_target - self._yaw, -max_yaw_change, max_yaw_change)  # move toward the target smoothly

        stop_at = p.target_box_height_low  # 0.62
        start_below = p.target_box_height_low - p.start_forward_hysteresis  # 0.62 - 0.02 = 0.60
        # TIDR 10-2 hysteresis: while moving, keep going until h reaches 0.62; when stopped, start only below 0.60.
        if self._moving:
            self._moving = h < stop_at  # moving: keep going while h < 0.62
        else:
            self._moving = h < start_below  # stopped: start only when h < 0.60

        if self._moving:
            # TIDR 10-2: 5.0 x (0.62 - h), at most 1.5 m/s.
            v_target = min(p.max_forward_mps, p.forward_gain * (stop_at - h))  # 5.0 x (0.62 - h), max 1.5 m/s
        else:
            v_target = 0.0  # not moving -> 0

        speed_up_limit = self._forward + p.max_forward_accel * dt  # may speed up by 0.5 m/s per second
        # TIDR 10-3: never below 0 (never backward). Speeds up by at most 0.5 m/s each second, slows down at once.
        self._forward = max(0.0, min(v_target, speed_up_limit))  # max(0.0, ...) = never backward

        if self._moving:
            state, reason = FollowState.ACTIVE, "following"
        elif h > p.target_box_height_high:
            state, reason = FollowState.HOLD_DISTANCE, "too close (never backward)"
        elif h >= stop_at:
            state, reason = FollowState.HOLD_DISTANCE, "in distance band"
        else:
            state, reason = FollowState.HOLD_DISTANCE, "below band, inside hysteresis"

        return FollowCommand(state, reason, forward_mps=self._forward, yaw_rate_dps=self._yaw,
                             hold=self._forward == 0.0, land=False, target_id=self._target_id,
                             stage="control", **meas)
