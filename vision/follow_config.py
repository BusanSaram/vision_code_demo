# Follow tuning used on the drone: how close to follow, how fast to move forward, how fast to turn.
# 요약: 드론 추종 튜닝 값 모음. 속도/회전 한계를 바꾸려면 여기를 고친다 (bridge 쪽 한계도 같이 확인).
#
# PI_FOLLOW_PARAMS is passed to PiFollowController by vision/imx_pose_tracking.py.
# Only the fields below change; every other FollowParams field keeps its default (vision/core/follow_controller.py).
# The control law that uses these values is FollowController._control().
#
# Distance is the box height: person box height / frame height (bigger box = closer person).
# Speed limits exist in three places and the smallest one wins:
# this file -> bridge/mavlink/command_mapper.py -> bridge/flight_tx_lock.py
#
# TARGET_BOX_HEIGHT comes from distance calibration runs on 2026-10-18 (61.49 %, 62.11 %).
# Speed and yaw values were raised after the 2026-11-24 flight test (was 0.20 m/s, 0.20 m/s^2, 20 deg/s).

from dataclasses import replace

from follow_controller import FollowParams

# distance: start forward below 60 %, stop at 62 %, never forward above 64 %
TARGET_BOX_HEIGHT = 0.62    # desired distance: forward speed is 0 at this box height
START_FORWARD_BELOW = 0.60  # start moving forward only once the box is smaller than this
NO_FORWARD_ABOVE = 0.64     # above this the person is too close: never forward

# forward speed
FORWARD_GAIN = 5.0          # speed = 5.0 * (0.62 - box height), full speed at box height 0.32 or less
MAX_FORWARD_MPS = 1.50      # forward speed cap, m/s
MAX_FORWARD_ACCEL = 0.50    # forward speed may increase by at most this much per second, m/s^2

# turning (yaw): yaw rate = 45 * centre error, at most 30 deg/s
YAW_GAIN_DPS = 45.0         # deg/s per unit of centre error (the 11-24 flight with gain 30 never passed 16 deg/s)
MAX_YAW_RATE_DPS = 30.0     # yaw rate cap, deg/s

# lower-body check (used by PiFollowController only)
# box height is only trusted as a distance if an ankle is visible; hidden legs make the box short
# from a recorded run: visible ankles had confidence >= 0.62, hidden legs <= 0.47,
# and a visible ankle sat within 10.3 % of the box bottom
LOWER_BODY_CHECK_BELOW = TARGET_BOX_HEIGHT  # check only where forward can be commanded
ANKLE_MIN_CONF = 0.5                        # COCO keypoint 15 / 16 (ankle) confidence
ANKLE_MAX_FROM_BOTTOM = 0.15                # (bbox_y2 - ankle_y) / bbox_height


# FollowParams defaults with the values above filled in
PI_FOLLOW_PARAMS = replace(
    FollowParams(),
    target_box_height_low=TARGET_BOX_HEIGHT,
    start_forward_hysteresis=round(TARGET_BOX_HEIGHT - START_FORWARD_BELOW, 6),
    target_box_height_high=NO_FORWARD_ABOVE,
    forward_gain=FORWARD_GAIN,
    max_forward_mps=MAX_FORWARD_MPS,
    max_forward_accel=MAX_FORWARD_ACCEL,
    yaw_gain_dps=YAW_GAIN_DPS,
    max_yaw_rate_dps=MAX_YAW_RATE_DPS,
)


def display_params(params: FollowParams = PI_FOLLOW_PARAMS) -> dict:
    # reference values the PC viewer draws (sent by the Pi so the viewer hardcodes nothing)
    return {"target": params.target_box_height_low,
            "start_below": round(params.target_box_height_low - params.start_forward_hysteresis, 6),
            "upper": params.target_box_height_high, "max_fwd": params.max_forward_mps,
            "max_yaw": params.max_yaw_rate_dps}
