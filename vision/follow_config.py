# Follow numbers used on the drone (TIDR 10-1, 10-2, 10-3).
# PI_FOLLOW_PARAMS replaces the class defaults in core/follow_controller.py with these values.

from dataclasses import replace

from follow_controller import FollowParams

# TIDR 10-2 / 10-3: h = box height / frame height. Stop forward at 0.62, start again only below 0.60.
TARGET_BOX_HEIGHT = 0.62  # stop forward at 62 % of the frame
START_FORWARD_BELOW = 0.60  # start forward below 60 %
# TIDR 10-3: above 0.64 = 'too close' label only; still never backward.
NO_FORWARD_ABOVE = 0.64  # 'too close' label

# TIDR 10-2: forward speed = 5.0 x (0.62 - h), at most 1.5 m/s, speeding up by at most 0.5 m/s each second.
FORWARD_GAIN = 5.0  # speed = 5.0 x (0.62 - h)
MAX_FORWARD_MPS = 1.50  # forward limit 1.5 m/s
MAX_FORWARD_ACCEL = 0.50  # speed up at most 0.5 m/s per second

# TIDR 10-1: yaw rate = 45 x centre error, limited to +-30 deg/s.
YAW_GAIN_DPS = 45.0  # yaw = 45 x err
MAX_YAW_RATE_DPS = 30.0  # yaw limit 30 deg/s

LOWER_BODY_CHECK_BELOW = TARGET_BOX_HEIGHT
ANKLE_MIN_CONF = 0.5
ANKLE_MAX_FROM_BOTTOM = 0.15


# All drone values in one object, handed to PiFollowController (and shown on the viewer).
# Used by: create_pi_shadow() in vision/imx_pose_tracking.py -> PiFollowController(params) -> p in _control().
PI_FOLLOW_PARAMS = replace(
    FollowParams(),  # start from the class defaults ...
    target_box_height_low=TARGET_BOX_HEIGHT,
    start_forward_hysteresis=round(TARGET_BOX_HEIGHT - START_FORWARD_BELOW, 6),
    target_box_height_high=NO_FORWARD_ABOVE,
    forward_gain=FORWARD_GAIN,
    max_forward_mps=MAX_FORWARD_MPS,
    max_forward_accel=MAX_FORWARD_ACCEL,
    yaw_gain_dps=YAW_GAIN_DPS,  # ... and replace them with the drone values
    max_yaw_rate_dps=MAX_YAW_RATE_DPS,
)


def display_params(params: FollowParams = PI_FOLLOW_PARAMS) -> dict:
    return {"target": params.target_box_height_low,
            "start_below": round(params.target_box_height_low - params.start_forward_hysteresis, 6),
            "upper": params.target_box_height_high, "max_fwd": params.max_forward_mps,
            "max_yaw": params.max_yaw_rate_dps}
