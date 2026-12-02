# Pose Recognizer: one person's keypoints -> ONE_ARM_UP / T_POSE / DOUBLE_BICEPS / NONE.
# TIDR 12-2 (T-pose), 12-3 (double-biceps); non-TIDR 12-7 (3 of 5 poses).
# S = shoulder width, so the same rules work at 3 m and at 5 m.

import math
from dataclasses import dataclass
from enum import Enum

from coco_keypoints import (
    KEYPOINT_CONF_THRESHOLD, LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST, RIGHT_ELBOW, RIGHT_SHOULDER, RIGHT_WRIST,
    reliable_mask, validate_keypoints,
)


class BodyPose(Enum):
    NONE = "NONE"
    ONE_ARM_UP = "ONE_ARM_UP"
    T_POSE = "T_POSE"
    DOUBLE_BICEPS = "DOUBLE_BICEPS"


class PoseCommand(Enum):
    NONE = "NONE"
    TARGET_SELECT = "TARGET_SELECT"
    HOVER = "HOVER"
    LAND = "LAND"


POSE_TO_COMMAND = {
    BodyPose.NONE: PoseCommand.NONE,
    BodyPose.ONE_ARM_UP: PoseCommand.TARGET_SELECT,
    BodyPose.T_POSE: PoseCommand.HOVER,
    BodyPose.DOUBLE_BICEPS: PoseCommand.LAND,
}

ARM_KEYPOINTS = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST)

# ONE_ARM_UP (TIDR 12-1): one arm straight and clearly up, the other arm down.
ARM_UP_MIN_WRIST_ABOVE_SHOULDER = 0.9  # wrist at least 0.9 shoulder-widths above the shoulder
ARM_UP_MIN_ELEVATION = 45.0  # shoulder->wrist at least 45 deg up
ARM_UP_MIN_ELBOW_ANGLE = 130.0  # raised arm mostly straight
ARM_DOWN_MIN_WRIST_BELOW_SHOULDER = 0.3  # other arm: wrist below the shoulder

# TIDR 12-2 T-pose: both arms straight (elbow >= 140 deg), level (within 25 deg), wrists out >= 0.8 S.
T_POSE_MIN_ELBOW_ANGLE = 140.0  # arm nearly straight (180 = fully straight)
T_POSE_MAX_ARM_TILT = 25.0  # arm within 25 deg of horizontal
T_POSE_MIN_WRIST_OUTWARD = 0.8  # wrist out to the side by 0.8 shoulder-widths

# TIDR 12-3 double-biceps: elbows bent 45-120 deg, upper arms out to the side, forearms pointing up.
# T-pose needs elbow >= 140 and double-biceps <= 120, so the two can never be confused.
DOUBLE_BICEPS_MIN_ELBOW_ANGLE = 45.0  # elbow clearly bent ...
DOUBLE_BICEPS_MAX_ELBOW_ANGLE = 120.0  # ... between 45 and 120 deg
DOUBLE_BICEPS_MIN_UPPER_ARM_ELEVATION = -30.0  # upper arm out to the side, not hanging down ...
DOUBLE_BICEPS_MAX_UPPER_ARM_ELEVATION = 50.0  # ... between -30 and +50 deg
DOUBLE_BICEPS_MIN_ELBOW_OUTWARD = 0.3  # elbow out from the shoulder
DOUBLE_BICEPS_MIN_FOREARM_ELEVATION = 45.0  # forearm pointing up


@dataclass
class Arm:
    shoulder: tuple[float, float]
    elbow: tuple[float, float]
    wrist: tuple[float, float]
    outward: int


def distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def joint_angle(a, b, c) -> float:
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos_angle = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))


def elevation(start, end) -> float:
    return math.degrees(math.atan2(start[1] - end[1], abs(end[0] - start[0])))


def height_above(a, b) -> float:
    return b[1] - a[1]


# TIDR 12-1: one arm up = straight, wrist well above the shoulder, at least 45 deg up (ARM_UP_* above).
def is_arm_raised(arm: Arm, scale: float) -> bool:
    return (
        joint_angle(arm.shoulder, arm.elbow, arm.wrist) >= ARM_UP_MIN_ELBOW_ANGLE
        and height_above(arm.elbow, arm.shoulder) > 0
        and height_above(arm.wrist, arm.shoulder) >= ARM_UP_MIN_WRIST_ABOVE_SHOULDER * scale
        and elevation(arm.shoulder, arm.wrist) >= ARM_UP_MIN_ELEVATION
    )


def is_arm_down(arm: Arm, scale: float) -> bool:
    return height_above(arm.shoulder, arm.wrist) >= ARM_DOWN_MIN_WRIST_BELOW_SHOULDER * scale


# Uses the T_POSE_* constants above; classify_pose() checks it for BOTH arms.
def is_t_pose_arm(arm: Arm, scale: float) -> bool:
    wrist_outward = (arm.wrist[0] - arm.shoulder[0]) * arm.outward  # how far the wrist is out to the side
    return (
        joint_angle(arm.shoulder, arm.elbow, arm.wrist) >= T_POSE_MIN_ELBOW_ANGLE  # straight arm
        and abs(elevation(arm.shoulder, arm.wrist)) <= T_POSE_MAX_ARM_TILT  # level arm
        and wrist_outward >= T_POSE_MIN_WRIST_OUTWARD * scale  # arm out to the side
    )


# Uses the DOUBLE_BICEPS_* constants above; classify_pose() checks it for BOTH arms.
def is_double_biceps_arm(arm: Arm, scale: float) -> bool:
    elbow_angle = joint_angle(arm.shoulder, arm.elbow, arm.wrist)  # bend at the elbow
    upper_arm_elevation = elevation(arm.shoulder, arm.elbow)  # upper-arm angle
    elbow_outward = (arm.elbow[0] - arm.shoulder[0]) * arm.outward
    return (
        DOUBLE_BICEPS_MIN_ELBOW_ANGLE <= elbow_angle <= DOUBLE_BICEPS_MAX_ELBOW_ANGLE  # bent 45-120 deg
        and DOUBLE_BICEPS_MIN_UPPER_ARM_ELEVATION <= upper_arm_elevation <= DOUBLE_BICEPS_MAX_UPPER_ARM_ELEVATION
        and elbow_outward >= DOUBLE_BICEPS_MIN_ELBOW_OUTWARD * scale
        and elevation(arm.elbow, arm.wrist) >= DOUBLE_BICEPS_MIN_FOREARM_ELEVATION  # forearm up
    )


# Uses only shoulders, elbows and wrists. If none or more than one pose matches -> NONE (refuse to guess).
# Called by: ImxTrackingPipeline.update_new() for each CONFIRMED track, every result.
# Output used by: the stabilizer (must be held 1.5 s before it counts).
# REQ 12-7: the three poses (ONE_ARM_UP, T_POSE, DOUBLE_BICEPS) are decided here.
def classify_pose(keypoints, min_conf: float = KEYPOINT_CONF_THRESHOLD) -> BodyPose:
    keypoints = validate_keypoints(keypoints)
    if not reliable_mask(keypoints, min_conf)[list(ARM_KEYPOINTS)].all():  # any of the 6 arm points unsure ...
        return BodyPose.NONE

    def px(i):
        return (float(keypoints[i, 0]), float(keypoints[i, 1]))

    left_shoulder, right_shoulder = px(LEFT_SHOULDER), px(RIGHT_SHOULDER)
    scale = distance(left_shoulder, right_shoulder)  # S = shoulder width, so 3 m and 5 m use the same rules
    if scale <= 0:
        return BodyPose.NONE

    left_outward = 1 if left_shoulder[0] >= right_shoulder[0] else -1
    arms = (
        Arm(left_shoulder, px(LEFT_ELBOW), px(LEFT_WRIST), left_outward),
        Arm(right_shoulder, px(RIGHT_ELBOW), px(RIGHT_WRIST), -left_outward),
    )

    matches = []

    if all(is_t_pose_arm(arm, scale) for arm in arms):  # BOTH arms must pass
        matches.append(BodyPose.T_POSE)

    if all(is_double_biceps_arm(arm, scale) for arm in arms):  # BOTH arms must pass
        matches.append(BodyPose.DOUBLE_BICEPS)

    a, b = arms
    if (is_arm_raised(a, scale) and is_arm_down(b, scale)) or (is_arm_raised(b, scale) and is_arm_down(a, scale)):  # one arm up AND the other down
        matches.append(BodyPose.ONE_ARM_UP)

    return matches[0] if len(matches) == 1 else BodyPose.NONE  # exactly one match, else NONE
