# Target Selector state machine: SEARCHING (no target) / FOLLOWING (one target) / LAND_REQUESTED.
# TIDR 9-2, 11-1, 12-1, 12-4, 13-1, 13-2. Input each result: activations = poses whose 1.5 s hold just finished.

from dataclasses import dataclass
from enum import Enum

from coco_pose_recognizer import BodyPose


class SelectionState(Enum):
    SEARCHING = "SEARCHING"
    FOLLOWING = "FOLLOWING"
    LAND_REQUESTED = "LAND_REQUESTED"


class SelectionEvent(Enum):
    TARGET_SELECTED = "TARGET_SELECTED"
    SELECTION_AMBIGUOUS = "SELECTION_AMBIGUOUS"
    TARGET_RELEASED = "TARGET_RELEASED"
    TARGET_LOST = "TARGET_LOST"
    LAND_REQUESTED = "LAND_REQUESTED"


@dataclass
class SelectorResult:
    state: SelectionState
    target_id: int | None
    event: SelectionEvent | None = None
    event_track_ids: tuple[int, ...] = ()


class TargetSelector:
    def __init__(self):
        self._state = SelectionState.SEARCHING
        # TIDR 9-2: only one target ID variable exists, so two targets at once are impossible.
        self._target_id: int | None = None

    @property
    def state(self) -> SelectionState:
        return self._state

    @property
    def target_id(self) -> int | None:
        return self._target_id

    # SEARCHING -> _update_searching, FOLLOWING -> _update_following, LAND_REQUESTED -> ignore everything.
    # Called by: ImxTrackingPipeline._select() in core/imx500_tracking_pipeline.py, every result.
    # Output (state, target_id) used by: the follow controller input (inp.selection_state) and the bridge Safety Gate.
    def update(self, activations: dict[int, BodyPose], target_alive: bool) -> SelectorResult:
        # TIDR 13-1: only SEARCHING can select a target; _update_following() has no code that selects anyone.
        if self._state is SelectionState.SEARCHING:  # no target yet -> may select someone
            return self._update_searching(activations)  # the only place a target can be chosen (13-1)
        if self._state is SelectionState.FOLLOWING:  # already following one person
            return self._update_following(activations, target_alive)  # can only release, land or lose the target
        return self._result()  # LAND_REQUESTED: every pose is ignored

    def reset(self) -> None:
        self._clear()

    # activations come from the PoseCommandStabilizer (12-5); ONE_ARM_UP is defined in core/coco_pose_recognizer.py.
    def _update_searching(self, activations) -> SelectorResult:
        raised = sorted(tid for tid, pose in activations.items() if pose is BodyPose.ONE_ARM_UP)  # everyone whose 1.5 s one-arm-up hold finished on THIS result
        # TIDR 12-1 / 13-1: exactly one person finished ONE_ARM_UP -> that person is the target (only while SEARCHING).
        if len(raised) == 1:
            self._state = SelectionState.FOLLOWING  # state SEARCHING -> FOLLOWING
            self._target_id = raised[0]  # that person's track ID becomes the target
            return self._result(SelectionEvent.TARGET_SELECTED, raised)  # event shown on the viewer
        # TIDR 9-2: two or more on the same result -> nobody is selected (no tie-break).
        if len(raised) > 1:
            return self._result(SelectionEvent.SELECTION_AMBIGUOUS, raised)  # 2+ people at once -> nobody, stay SEARCHING
        return self._result()

    def _update_following(self, activations, target_alive) -> SelectorResult:
        target_id = self._target_id  # the person we follow
        # TIDR 11-1 / 13-2: target lost -> TARGET_LOST, back to SEARCHING (never switches to someone else).
        if not target_alive:
            self._clear()
            return self._result(SelectionEvent.TARGET_LOST, [target_id])  # back to SEARCHING; must raise an arm again

        # TIDR 12-4 / 13-2: only the target's own pose is read; other people's poses are ignored.
        pose = activations.get(target_id)  # read ONLY the target's pose; others are never looked at
        # TIDR 12-2: target's T-pose -> release, SEARCHING (the drone hovers).
        if pose is BodyPose.T_POSE:
            self._clear()
            return self._result(SelectionEvent.TARGET_RELEASED, [target_id])  # T-pose: stop following, hover
        # TIDR 12-3 / 5-1: target's double-biceps -> LAND_REQUESTED.
        if pose is BodyPose.DOUBLE_BICEPS:
            self._state = SelectionState.LAND_REQUESTED  # double-biceps: ask the bridge to land
            return self._result(SelectionEvent.LAND_REQUESTED, [target_id])
        return self._result()

    def _clear(self) -> None:
        self._state = SelectionState.SEARCHING  # clear = no target
        self._target_id = None

    def _result(self, event: SelectionEvent | None = None, track_ids=()) -> SelectorResult:
        return SelectorResult(self._state, self._target_id, event, tuple(track_ids))
