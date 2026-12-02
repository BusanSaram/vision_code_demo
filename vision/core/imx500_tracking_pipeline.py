# Tracking pipeline, run once per AI result:
# BoT-SORT -> TrackValidator -> classify_pose -> PoseCommandStabilizer -> TargetSelector.
# TIDR 11-1 / 11-3: _select() decides whether the target is still alive.

import os
from dataclasses import dataclass, replace

import yaml
from ultralytics.utils.checks import check_yaml

from coco_pose_recognizer import BodyPose, classify_pose
from geometry_utils import as_geom_box, iou
from imx500_tracking_overlay import STALE_AFTER_S
from keypoint_track_association import match_tracks_to_detections
from person_tracker import DEFAULT_TRACKER_CONFIG, PersonTracker, TrackedPerson
from pose_command_stabilizer import StabilizerState, TrackPoseStabilizers
from pose_detections import PoseDetections
from target_selector import SelectionState, SelectorResult, TargetSelector
from track_validator import CONFIRMATION_TIME, LOST_GRACE_TIME, TrackState, TrackValidator, ValidatedTrack

NEW_TRACK_THRESH = 0.8
COMPARISON_NEW_TRACK_THRESHOLDS = (0.7, 0.6)

NO_RESULT_TIMEOUT = LOST_GRACE_TIME
TARGET_MAX_AGE_S = STALE_AFTER_S

POSSIBLE_DUPLICATE_IOU = 0.5


def tracker_config_with_buffer(track_buffer: int, directory: str) -> str:
    with open(check_yaml(DEFAULT_TRACKER_CONFIG), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["track_buffer"] = int(track_buffer)
    path = os.path.join(directory, f"botsort_track_buffer_{int(track_buffer)}.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def tracker_buffer_updates(tracker_config: str) -> int:
    with open(check_yaml(tracker_config), encoding="utf-8") as f:
        return int(yaml.safe_load(f)["track_buffer"])


def buffer_seconds(track_buffer: int, results_per_second: float) -> float:
    return track_buffer / results_per_second if results_per_second > 0 else float("inf")


class ValidationStats:
    def __init__(self):
        self.updates = 0
        self.track_ids: set[int] = set()
        self.confirmed_ids: set[int] = set()
        self.confirmation_resets = 0
        self.max_confirmed = 0
        self.possible_duplicate_updates = 0
        self._candidates: set[int] = set()

    def observe(self, validated: list[ValidatedTrack]) -> None:
        self.updates += 1
        states = {v.tracked_person.track_id: v.state for v in validated}
        self.confirmation_resets += sum(1 for tid in self._candidates if tid not in states)
        self._candidates = {tid for tid, s in states.items() if s is TrackState.CANDIDATE}
        self.track_ids |= set(states)

        confirmed = [v.tracked_person for v in validated if v.state is TrackState.CONFIRMED]
        self.confirmed_ids |= {p.track_id for p in confirmed}
        self.max_confirmed = max(self.max_confirmed, len(confirmed))
        boxes = [as_geom_box(p.bbox) for p in confirmed]
        if any(iou(boxes[i], boxes[j]) >= POSSIBLE_DUPLICATE_IOU
               for i in range(len(boxes)) for j in range(i + 1, len(boxes))):
            self.possible_duplicate_updates += 1

    def summary(self) -> str:
        return (f"ids={len(self.track_ids)} confirmed_ids={len(self.confirmed_ids)} "
                f"resets={self.confirmation_resets} max_confirmed={self.max_confirmed} "
                f"possible_dup_updates={self.possible_duplicate_updates}")


class TrackerVariant:
    def __init__(self, new_track_thresh: float, tracker_config: str = DEFAULT_TRACKER_CONFIG, use_gmc: bool = True):
        self.new_track_thresh = new_track_thresh
        self.track_buffer = tracker_buffer_updates(tracker_config)
        self.use_gmc = use_gmc
        self.label = f"thr={new_track_thresh:g} buf={self.track_buffer}" + ("" if use_gmc else " gmc=off")
        self.tracker = PersonTracker(tracker_config=tracker_config, new_track_thresh=new_track_thresh)
        # TIDR 9-3: the validator is built here with 0.5 s / 2.0 s from core/track_validator.py.
        self.validator = TrackValidator(confirmation_time=CONFIRMATION_TIME, lost_grace_time=LOST_GRACE_TIME)
        self.stats = ValidationStats()

    def update(self, detections: PoseDetections, frame, now: float):
        # BoT-SORT (not ours) gives the track IDs; the validator (9-3) then decides which IDs to trust.
        tracked = self.tracker.update(detections, frame if self.use_gmc else None)
        validated = self.validator.update(tracked, now)
        self.stats.observe(validated)
        return tracked, validated

    def expire(self, now: float) -> None:
        self.stats.observe(self.validator.update([], now))


@dataclass
class PipelineResult:
    timestamp: float
    detections: PoseDetections
    tracked_people: list[TrackedPerson]
    validated_tracks: list[ValidatedTrack]
    track_to_detection: dict[int, int]
    pose_states: dict[int, StabilizerState]
    selection: SelectorResult


@dataclass(frozen=True)
class TargetStatus:
    state: SelectionState
    target_id: int | None
    bbox: tuple[int, int, int, int] | None
    age: float | None
    usable: bool
    reason: str


class ImxTrackingPipeline:
    def __init__(self, new_track_thresh: float = NEW_TRACK_THRESH,
                 tracker_config: str = DEFAULT_TRACKER_CONFIG,
                 comparisons: tuple[tuple[float, str], ...] = (),
                 comparison_gmc: bool = False,
                 no_result_timeout: float = NO_RESULT_TIMEOUT,
                 target_max_age: float = TARGET_MAX_AGE_S,
                 target_lost_time: float | None = None):
        self.primary = TrackerVariant(new_track_thresh, tracker_config, use_gmc=True)
        self.comparisons = [TrackerVariant(thr, cfg, use_gmc=comparison_gmc) for thr, cfg in comparisons]
        self.stabilizers = TrackPoseStabilizers()
        self.selector = TargetSelector()
        self.no_result_timeout = no_result_timeout
        self.target_max_age = target_max_age
        self.target_lost_time = target_lost_time
        self.last_result: PipelineResult | None = None
        self.last_new_time: float | None = None
        self.stalled = False
        self._target_seen_at: float | None = None
        self._target_bbox: tuple[int, int, int, int] | None = None

    # Called by: the main loop in vision/imx_pose_tracking.py once per new AI result;
    # poses_enabled comes from the pose gate (12-6).
    # Output used by: follow_shadow.on_new_result() -> imx500_follow_adapter -> follow controller.
    def update_new(self, detections: PoseDetections, frame, now: float, poses_enabled: bool = True) -> PipelineResult:
        tracked, validated = self.primary.update(detections, frame, now)  # BoT-SORT IDs, then TrackValidator states
        track_to_detection = match_tracks_to_detections(tracked, detections)  # which keypoints belong to which ID

        pose_states, activations = {}, {}
        # TIDR 12-6: pose gate OFF -> no poses are classified and the hold timers are reset.
        if not poses_enabled:
            self.stabilizers.reset()
            validated_for_poses = ()  # gate OFF: no person gets a pose
        else:
            validated_for_poses = validated  # gate ON: check every track
        for v in validated_for_poses:
            # Only CONFIRMED tracks (9-3) can give pose commands.
            if v.state is not TrackState.CONFIRMED:
                continue
            track_id = v.tracked_person.track_id
            index = track_to_detection.get(track_id)
            # 12-2 / 12-3: classify_pose() in core/coco_pose_recognizer.py;
            # 12-5: the 1.5 s hold timer in core/pose_command_stabilizer.py.
            raw_pose = BodyPose.NONE if index is None else classify_pose(detections.keypoints[index])
            state = self.stabilizers.update(track_id, raw_pose, now)  # 1.5 s hold timer for this ID (12-5)
            pose_states[track_id] = state
            if state.newly_activated:
                activations[track_id] = state.active  # pose finished its hold on THIS result
        self.stabilizers.prune(pose_states)

        # Target Selector step (core/target_selector.py), through _select() below.
        selection = self._select(activations, now, tracked)
        for variant in self.comparisons:
            variant.update(detections, frame, now)

        self.last_new_time = now
        self.stalled = False
        self._update_target_observation(selection.target_id, tracked, now)
        self.last_result = PipelineResult(now, detections, tracked, validated, track_to_detection,
                                          pose_states, selection)
        return self.last_result

    def check_stall(self, now: float) -> SelectorResult | None:
        if self.last_new_time is None or self.stalled or now - self.last_new_time < self.no_result_timeout:
            return None
        self.stalled = True
        self.primary.expire(now)
        for variant in self.comparisons:
            variant.expire(now)
        self.stabilizers.prune(())
        selection = self._select({}, now, [])
        self._update_target_observation(selection.target_id, [], now)
        self.last_result = replace(self.last_result, detections=PoseDetections.empty(), tracked_people=[],
                                   validated_tracks=[], track_to_detection={}, pose_states={},
                                   selection=selection)
        return selection

    def target_status(self, now: float) -> TargetStatus:
        state, target_id = self.selector.state, self.selector.target_id
        age = None if self._target_seen_at is None else now - self._target_seen_at

        def status(usable, reason):
            return TargetStatus(state, target_id, self._target_bbox, age, usable, reason)

        if target_id is None:
            return status(False, "no target")
        if state is not SelectionState.FOLLOWING:
            return status(False, f"state {state.value}")
        if self._target_seen_at is None or self._target_seen_at != self.last_new_time:
            return status(False, "target not in latest result")
        if age > self.target_max_age:
            return status(False, "result stale")
        return status(True, "ok")

    def result_age(self, now: float) -> float | None:
        return None if self.last_new_time is None else now - self.last_new_time

    def reset_session(self) -> None:
        self.selector.reset()
        self.stabilizers.reset()
        self._target_seen_at = None
        self._target_bbox = None

    # Called by: update_new() every result. target_lost_time = 2.0, set in vision/imx_pose_tracking.py.
    def _select(self, activations: dict[int, BodyPose], now: float | None = None,
                tracked: list[TrackedPerson] | None = None) -> SelectorResult:
        target_id = self.selector.target_id  # who we are following (None if nobody)
        # TIDR 11-1 / 11-3: alive = validator still remembers it AND it was seen within target_lost_time (2.0 s).
        target_alive = target_id is not None and self.primary.validator.is_tracked(target_id)  # validator still remembers the ID (2.0 s rule)
        if target_alive and self.target_lost_time is not None and now is not None:
            seen_now = tracked is not None and any(p.track_id == target_id for p in tracked)  # is the target in THIS result?
            if not seen_now and self._target_seen_at is not None and now - self._target_seen_at > self.target_lost_time:  # gone longer than 2.0 s
                target_alive = False  # -> TargetSelector gives TARGET_LOST (11-1)
        return self.selector.update(activations, target_alive)  # Target Selector decides the state

    def _update_target_observation(self, target_id, tracked, now: float) -> None:
        if target_id is None:
            self._target_seen_at = None
            self._target_bbox = None
            return
        for person in tracked:
            if person.track_id == target_id:
                # Last time the target was in a result (used by the 2.0 s check in _select).
                self._target_seen_at = now
                self._target_bbox = person.bbox
                return
