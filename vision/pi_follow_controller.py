# Drone version of the Follow Controller: checks that run before control
# (land request, target seen, box size, full body in view).

import math

from coco_keypoints import LEFT_ANKLE, RIGHT_ANKLE
from follow_config import ANKLE_MAX_FROM_BOTTOM, ANKLE_MIN_CONF, LOWER_BODY_CHECK_BELOW
from follow_controller import FollowController, FollowState, _stop, overlap_ratio
from target_selector import SelectionState


def box_clipped(bbox, frame_width: int, frame_height: int, edge_margin_px: float) -> bool:
    x1, y1, x2, y2 = bbox
    e = edge_margin_px
    return x1 <= e or y1 <= e or x2 >= frame_width - 1 - e or y2 >= frame_height - 1 - e


def ankle_visible(bbox, keypoints) -> bool:
    _x1, y1, _x2, y2 = bbox
    box_h = y2 - y1
    if keypoints is None or not box_h > 0:
        return False
    try:
        ankles = [tuple(float(v) for v in keypoints[i][:3]) for i in (LEFT_ANKLE, RIGHT_ANKLE)]
    except (IndexError, TypeError, ValueError):
        return False

    for x, y, conf in ankles:
        values_ok = math.isfinite(x) and math.isfinite(y) and math.isfinite(conf) and 0.0 <= conf <= 1.0
        if not values_ok:
            continue
        from_bottom = (y2 - y) / box_h
        if conf >= ANKLE_MIN_CONF and 0.0 <= from_bottom <= ANKLE_MAX_FROM_BOTTOM:
            return True
    return False


# Created by create_pi_shadow() in vision/imx_pose_tracking.py with PI_FOLLOW_PARAMS;
# replaces _decide() of core/follow_controller.py, keeps its _control().
class PiFollowController(FollowController):
    def _decide(self, inp):
        p = self.params

        # TIDR 5-1: target asked to land -> reset speed/yaw memory and output a stop command with land=True.
        # inp = this AI result packed for the controller (selection state, target ID, box, keypoints).
        if inp.selection_state == SelectionState.LAND_REQUESTED:  # TargetSelector said LAND (double-biceps)
            self._invalidate()
            return _stop(FollowState.LAND_REQUESTED, "landing requested by target", inp.target_id,
                         land=True, stage="selection")  # speed 0 + land flag -> follow_shadow.jsonl -> bridge
        # TIDR 12-2 / 10-4: no target (released by T-pose, or lost) -> stop command; the drone hovers.
        if (inp.selection_state != SelectionState.FOLLOWING) | (inp.target_id == None):
            self._reset_target(None)
            return _stop(FollowState.INACTIVE, "no target selected", None, stage="selection")  # nobody selected -> stop
        if inp.target_id != self._target_id:
            self._reset_target(inp.target_id)

        # TIDR 11-2: target not in the latest result -> HOLD (forward 0, yaw 0): the drone hovers.
        if not inp.target_observed:
            return self._hold(FollowState.HOLD_TARGET_LOST, "target not in latest result", stage="data")  # forward 0, yaw 0 -> hover (11-2)
        if inp.result_timestamp == None:
            return self._hold(FollowState.HOLD_INVALID, "AI result stale", stage="data")
        if inp.now - inp.result_timestamp > p.max_result_age_s:
            return self._hold(FollowState.HOLD_INVALID, "AI result stale", stage="data")
        if not inp.usable:
            return self._hold(FollowState.HOLD_INVALID, "target status not usable", stage="data")
        if (inp.measurement_track_id != inp.target_id) | (inp.bbox == None):
            return self._hold(FollowState.HOLD_INVALID, "no measurement for the selected track", stage="data")

        if self._last_result_t != None:
            if inp.result_timestamp <= self._last_result_t:
                return self._last_command
        self._last_result_t = inp.result_timestamp

        bbox = tuple(float(v) for v in inp.bbox)
        x1, y1, x2, y2 = bbox
        h = (y2 - y1) / inp.frame_height  # box height / frame height (bigger = closer)
        box_centre_x = (x1 + x2) / 2 / inp.frame_width  # box centre: 0 = left edge, 1 = right edge
        err = (box_centre_x - 0.5) * 2  # -1 left .. 0 centre .. +1 right (10-1)
        meas = {"box_height": h, "center_error": err}

        if box_clipped(bbox, inp.frame_width, inp.frame_height, p.edge_margin_px):
            return self._hold(FollowState.HOLD_INVALID, "box clipped by image edge", stage="framing", **meas)

        overlaps = [overlap_ratio(bbox, tuple(float(v) for v in o)) for o in inp.other_boxes]
        worst_overlap = max(overlaps, default=0.0)
        if worst_overlap >= p.max_other_overlap_ratio:
            return self._hold(FollowState.HOLD_INVALID, "another detection overlaps the target box",
                              stage="occlusion", diagnostics=("OCCLUSION_SUSPECTED",),
                              indicators=(f"other_overlap={worst_overlap:.2f}",), **meas)

        if inp.confidence == None:
            return self._hold(FollowState.HOLD_INVALID, "detection confidence low", stage="measurement", **meas)
        if inp.confidence < p.min_confidence:
            return self._hold(FollowState.HOLD_INVALID, "detection confidence low", stage="measurement", **meas)
        # Box too small (too far) or too big -> HOLD instead of moving.
        if not p.min_box_height <= h <= p.max_box_height:  # box 0.25..0.95 of the frame, else hold
            return self._hold(FollowState.HOLD_INVALID, "box height outside usable range", stage="measurement",
                              **meas)

        if (h < LOWER_BODY_CHECK_BELOW) & (ankle_visible(bbox, inp.keypoints) == False):  # far away but no ankles -> hold
            return self._hold(FollowState.HOLD_INVALID, "lower body not visible", stage="landmarks", **meas)

        self._baseline_h, self._baseline_t = h, inp.result_timestamp
        self._baseline_bbox = bbox
        self._valid_streak += 1
        if self._valid_streak < p.resume_valid_count:  # after a hold: 4 good results before moving again
            self._forward = self._yaw = 0.0
            reason = f"revalidating {self._valid_streak}/{p.resume_valid_count}"
            return _stop(FollowState.HOLD_INVALID, reason, self._target_id, stage="revalidation", **meas)

        # All checks passed -> yaw and forward speed in core/follow_controller.py _control() (10-1, 10-2, 10-3).
        return self._control(inp.now, h, err, meas)  # all checks passed -> yaw and forward speed
