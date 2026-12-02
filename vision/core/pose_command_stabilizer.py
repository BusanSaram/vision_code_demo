# Pose Command Stabilizer (TIDR 12-5): a pose counts only after it is held for 1.5 s; a change restarts the timer.
# One stabilizer per track ID.

import time
from dataclasses import dataclass

from coco_pose_recognizer import BodyPose

# TIDR 12-5: hold time. A short NONE (<= 2 results and 0.2 s) does not restart the timer.
HOLD_TIME = 1.5
NONE_GRACE_FRAMES = 2
NONE_GRACE_TIME = 0.2


@dataclass
class StabilizerState:
    raw_pose: BodyPose
    candidate: BodyPose
    held_for: float
    active: BodyPose
    newly_activated: bool
    in_grace: bool = False


class PoseCommandStabilizer:
    def __init__(
        self,
        hold_time: float = HOLD_TIME,
        none_grace_frames: int = NONE_GRACE_FRAMES,
        none_grace_time: float = NONE_GRACE_TIME,
        time_fn=time.monotonic,
    ):
        self._hold_time = hold_time  # 1.5 s, from HOLD_TIME
        self._none_grace_frames = none_grace_frames
        self._none_grace_time = none_grace_time
        self._time_fn = time_fn
        self._candidate = BodyPose.NONE
        self._candidate_since = 0.0
        self._last_match_time = 0.0
        self._none_streak = 0
        self._active = BodyPose.NONE

    @property
    def hold_time(self) -> float:
        return self._hold_time

    # A different pose -> new candidate, timer restarts from now.
    def _reset(self, candidate: BodyPose, now: float) -> None:
        self._candidate = candidate  # new pose to time
        self._candidate_since = now  # timer restarts now
        self._last_match_time = now
        self._none_streak = 0
        self._active = BodyPose.NONE

    # TIDR 12-5: called every result with this track's raw pose; returns how long it has been held.
    def update(self, raw_pose: BodyPose, now: float | None = None) -> StabilizerState:
        now = now if now is not None else self._time_fn()
        in_grace = False

        if raw_pose is BodyPose.NONE and self._candidate is not BodyPose.NONE:  # pose briefly lost (bad frame?)
            self._none_streak += 1
            if (
                self._none_streak <= self._none_grace_frames
                and now - self._last_match_time <= self._none_grace_time
            ):
                in_grace = True  # <= 2 results and 0.2 s: keep the timer
            else:
                self._reset(BodyPose.NONE, now)  # lost too long: timer reset
        elif raw_pose is not self._candidate:  # a different pose ...
            self._reset(raw_pose, now)  # ... timer restarts
        elif raw_pose is not BodyPose.NONE:
            self._last_match_time = now
            self._none_streak = 0

        held_for = 0.0 if self._candidate is BodyPose.NONE else now - self._candidate_since  # how long it has been held

        newly_activated = False
        if (
            raw_pose is self._candidate
            and self._candidate is not BodyPose.NONE
            and self._active is BodyPose.NONE
            and held_for >= self._hold_time  # held 1.5 s?
        ):
            self._active = self._candidate  # the pose now counts as a command
            # Held for 1.5 s -> the command fires once; holding longer does not fire it again.
            # Output used by: the pipeline -> activations -> TargetSelector.update().
            newly_activated = True

        return StabilizerState(
            raw_pose=raw_pose,
            candidate=self._candidate,
            held_for=held_for,
            active=self._active,
            newly_activated=newly_activated,
            in_grace=in_grace,
        )


# Created by ImxTrackingPipeline (self.stabilizers); update() is called for each CONFIRMED track every result.
class TrackPoseStabilizers:
    def __init__(
        self,
        hold_time: float = HOLD_TIME,
        none_grace_frames: int = NONE_GRACE_FRAMES,
        none_grace_time: float = NONE_GRACE_TIME,
        time_fn=time.monotonic,
    ):
        self._hold_time = hold_time
        self._none_grace_frames = none_grace_frames
        self._none_grace_time = none_grace_time
        self._time_fn = time_fn
        self._stabilizers: dict[int, PoseCommandStabilizer] = {}

    @property
    def hold_time(self) -> float:
        return self._hold_time

    @property
    def track_ids(self) -> set[int]:
        return set(self._stabilizers)

    def update(self, track_id: int, raw_pose: BodyPose, now: float | None = None) -> StabilizerState:
        stabilizer = self._stabilizers.get(track_id)
        if stabilizer is None:
            # One stabilizer per new track ID, with HOLD_TIME (1.5 s).
            stabilizer = PoseCommandStabilizer(
                hold_time=self._hold_time,
                none_grace_frames=self._none_grace_frames,
                none_grace_time=self._none_grace_time,
                time_fn=self._time_fn,
            )
            self._stabilizers[track_id] = stabilizer
        return stabilizer.update(raw_pose, now)

    def reset(self) -> None:
        self._stabilizers.clear()

    def prune(self, keep_track_ids) -> None:
        keep = set(keep_track_ids)
        for track_id in list(self._stabilizers):
            if track_id not in keep:
                del self._stabilizers[track_id]
