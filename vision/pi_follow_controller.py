# Follow controller used on the drone: decides, for each new AI result, whether to follow and how.
# 요약: 새 AI 결과마다 "따라가도 안전한가?"를 순서대로 검사하고, 통과하면 전진 속도와 회전 속도를 계산한다.
#
# Created by vision/imx_pose_tracking.py (create_pi_shadow).
# Input: FollowInput (target box, keypoints, selection state, timestamps).
# Output: FollowCommand (state, reason, forward m/s, yaw deg/s, hold, land).
# Only _decide() is written here; _control() and command_at() come from FollowController
# in vision/core/follow_controller.py.
#
# Compared with the parent _decide(), the full-body keypoint checks, the lower-body confidence drop check
# and the box-height jump filter are removed, because they stopped following whenever one keypoint was unsure.
# The single ankle check replaces them for the case that matters for distance:
# legs hidden -> box cut short -> the person looks farther away than they are.
# Pose commands (vision/core/coco_pose_recognizer.py) keep their own keypoint checks.

import math

from coco_keypoints import LEFT_ANKLE, RIGHT_ANKLE
from follow_config import ANKLE_MAX_FROM_BOTTOM, ANKLE_MIN_CONF, LOWER_BODY_CHECK_BELOW
from follow_controller import FollowController, FollowState, _stop, overlap_ratio
from target_selector import SelectionState


def box_clipped(bbox, frame_width: int, frame_height: int, edge_margin_px: float) -> bool:
    # True if the box touches an image edge (same test as follow_controller.body_metrics()["clipped"])
    x1, y1, x2, y2 = bbox
    e = edge_margin_px
    return x1 <= e or y1 <= e or x2 >= frame_width - 1 - e or y2 >= frame_height - 1 - e


def ankle_visible(bbox, keypoints) -> bool:
    # True if ankle 15 or 16 is confident and sits in the bottom ANKLE_MAX_FROM_BOTTOM of the box
    # keypoints: (17, 3) rows of x, y, confidence in frame pixels; bad values count as not visible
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
        # distance from the box bottom as a fraction of the box height
        # an ankle below the box is the model guessing (seen with hidden legs), so it does not count
        from_bottom = (y2 - y) / box_h
        if conf >= ANKLE_MIN_CONF and 0.0 <= from_bottom <= ANKLE_MAX_FROM_BOTTOM:
            return True
    return False


class PiFollowController(FollowController):
    # FollowController with the drone's own safety checks in _decide(); _control() is inherited

    def _decide(self, inp):
        # called once per new AI result
        # each check returns a HOLD (zero speed) with a reason; only if all pass does _control() run
        p = self.params

        # 1. selection: landing requested, or nobody selected
        if inp.selection_state == SelectionState.LAND_REQUESTED:
            self._invalidate()
            return _stop(FollowState.LAND_REQUESTED, "landing requested by target", inp.target_id,
                         land=True, stage="selection")
        if (inp.selection_state != SelectionState.FOLLOWING) | (inp.target_id == None):
            self._reset_target(None)
            return _stop(FollowState.INACTIVE, "no target selected", None, stage="selection")
        if inp.target_id != self._target_id:
            self._reset_target(inp.target_id)  # new target, start fresh

        # 2. data: the selected person must be in a fresh, usable result
        if not inp.target_observed:
            return self._hold(FollowState.HOLD_TARGET_LOST, "target not in latest result", stage="data")
        if inp.result_timestamp == None:
            return self._hold(FollowState.HOLD_INVALID, "AI result stale", stage="data")
        if inp.now - inp.result_timestamp > p.max_result_age_s:
            return self._hold(FollowState.HOLD_INVALID, "AI result stale", stage="data")
        if not inp.usable:
            return self._hold(FollowState.HOLD_INVALID, "target status not usable", stage="data")
        if (inp.measurement_track_id != inp.target_id) | (inp.bbox == None):
            return self._hold(FollowState.HOLD_INVALID, "no measurement for the selected track", stage="data")

        # the same AI result again (e.g. a repeated frame): keep the last command
        if self._last_result_t != None:
            if inp.result_timestamp <= self._last_result_t:
                return self._last_command
        self._last_result_t = inp.result_timestamp

        # box height = distance (bigger = closer), box centre offset = direction
        bbox = tuple(float(v) for v in inp.bbox)
        x1, y1, x2, y2 = bbox
        h = (y2 - y1) / inp.frame_height
        box_centre_x = (x1 + x2) / 2 / inp.frame_width  # 0 left edge .. 1 right edge
        err = (box_centre_x - 0.5) * 2  # -1 left edge .. +1 right edge
        meas = {"box_height": h, "center_error": err}

        # 3. framing: the box must not touch the image edge
        if box_clipped(bbox, inp.frame_width, inp.frame_height, p.edge_margin_px):
            return self._hold(FollowState.HOLD_INVALID, "box clipped by image edge", stage="framing", **meas)

        # 4. occlusion: no other person's box may cover the target box
        overlaps = [overlap_ratio(bbox, tuple(float(v) for v in o)) for o in inp.other_boxes]
        worst_overlap = max(overlaps, default=0.0)
        if worst_overlap >= p.max_other_overlap_ratio:
            return self._hold(FollowState.HOLD_INVALID, "another detection overlaps the target box",
                              stage="occlusion", diagnostics=("OCCLUSION_SUSPECTED",),
                              indicators=(f"other_overlap={worst_overlap:.2f}",), **meas)

        # 5. measurement: confident detection and a usable box size
        if inp.confidence == None:
            return self._hold(FollowState.HOLD_INVALID, "detection confidence low", stage="measurement", **meas)
        if inp.confidence < p.min_confidence:
            return self._hold(FollowState.HOLD_INVALID, "detection confidence low", stage="measurement", **meas)
        if not p.min_box_height <= h <= p.max_box_height:
            return self._hold(FollowState.HOLD_INVALID, "box height outside usable range", stage="measurement",
                              **meas)

        # 6. legs: where the drone could move forward, an ankle must be visible
        # (hidden legs make the box short, so the person would look farther away than they are)
        if (h < LOWER_BODY_CHECK_BELOW) & (ankle_visible(bbox, inp.keypoints) == False):
            return self._hold(FollowState.HOLD_INVALID, "lower body not visible", stage="landmarks", **meas)

        # 7. all checks passed: after any HOLD, wait for resume_valid_count good results in a row
        self._baseline_h, self._baseline_t = h, inp.result_timestamp  # only logged
        self._baseline_bbox = bbox
        self._valid_streak += 1
        if self._valid_streak < p.resume_valid_count:
            self._forward = self._yaw = 0.0
            reason = f"revalidating {self._valid_streak}/{p.resume_valid_count}"
            return _stop(FollowState.HOLD_INVALID, reason, self._target_id, stage="revalidation", **meas)

        # 8. safe to move: compute forward speed and yaw rate
        return self._control(inp.now, h, err, meas)
