"""No-person landing: if nobody is seen for NO_PERSON_TIMEOUT_S while searching, request LAND.
요약: 타깃이 없는 상태(SEARCHING)에서 사람이 10초 동안 한 명도 안 보이면 착륙 요청 상태로 바꾼다.
      실제 비행에서는 꺼져 있다 (--no-person-land off). 착륙은 타깃의 DOUBLE_BICEPS 포즈로만 한다.

Role
    Used by vision/imx_pose_tracking.py: PiTargetSelector replaces the pipeline's selector, and
    NoPersonLandingTimer.observe() is called once per new result, only when --no-person-land on (CDR demo).
    On real flights the drone service runs with --no-person-land off, and the GUIDED bridge additionally ignores
    a LAND request without a target. This module only changes the selection state; it sends nothing.

TargetSelector itself (vision/core/target_selector.py) is not modified. This module adds:

  PiTargetSelector(TargetSelector) - the original selector plus ONE new transition, `land_no_person()`:
      SEARCHING -> LAND_REQUESTED (target stays None). Uses the existing LAND_REQUESTED state, so there is no second
      landing state: it is final until reset() / reset_session() (viewer "r" key / SIGUSR1), and people
      reappearing do not resume anything. The event is the existing SelectionEvent.LAND_REQUESTED with
      event_track_ids == () (a target's DOUBLE_BICEPS always carries the target ID).

  NoPersonLandingTimer - decides WHEN, from fresh IMX500 results only:
      * runs only while the selector is SEARCHING; any other state clears it;
      * person count = ALL detections in the result (score > 0.25), not tracks and not just a target;
      * the interval starts at the sensor timestamp of the first zero-person result, and is cleared by any result
        with >= 1 person;
      * time = SensorTimestamp of each result (monotonic sensor clock), never frame counts;
      * evidence must be continuous: if two consecutive fresh results are more than MAX_RESULT_GAP_S apart (stale
        or missing inference), the zero-person interval restarts at the later result; an output stall
        (ImxTrackingPipeline.check_stall) clears it. So missing data is never counted as "zero people".
"""

from target_selector import SelectionEvent, SelectionState, SelectorResult, TargetSelector

NO_PERSON_TIMEOUT_S = 10.0
MAX_RESULT_GAP_S = 0.5  # = STALE_AFTER_S in imx500_tracking_overlay.py (the existing "stale result" limit)


class PiTargetSelector(TargetSelector):
    """TargetSelector plus one extra transition, land_no_person()."""

    def land_no_person(self) -> SelectorResult | None:
        """SEARCHING -> LAND_REQUESTED because nobody was seen for the timeout. No-op in any other state."""
        if self._state is not SelectionState.SEARCHING:
            return None
        self._state = SelectionState.LAND_REQUESTED  # target_id is already None in SEARCHING
        return self._result(SelectionEvent.LAND_REQUESTED, ())


class NoPersonLandingTimer:
    """Measures how long the selector has been SEARCHING with zero people, using sensor timestamps only."""

    def __init__(self, timeout_s: float = NO_PERSON_TIMEOUT_S, max_result_gap_s: float = MAX_RESULT_GAP_S):
        self.timeout_s = timeout_s
        self.max_result_gap_s = max_result_gap_s
        self.zero_since: float | None = None  # sensor time of the first zero-person result of the current interval
        self.last_result_t: float | None = None
        self.restarts_for_gap = 0

    def reset(self) -> None:
        """Forget the current interval (session reset, inference stall)."""
        self.zero_since = None
        self.last_result_t = None

    def elapsed(self, now: float | None) -> float | None:
        """Seconds of zero people so far (None if no interval is running). For the viewer / STATUS line."""
        return None if self.zero_since is None or now is None else max(0.0, now - self.zero_since)

    def observe(self, t: float, people: int, selector: PiTargetSelector) -> SelectorResult | None:
        """Call once per FRESH IMX500 result, after the pipeline update. Returns the landing SelectorResult when the
        timeout fires, else None."""
        gap = None if self.last_result_t is None else t - self.last_result_t
        self.last_result_t = t
        if selector.state is not SelectionState.SEARCHING or people > 0:
            self.zero_since = None
            return None
        if self.zero_since is None:
            self.zero_since = t
        elif gap is not None and gap > self.max_result_gap_s:
            self.zero_since = t  # missing / stale inference in between: no continuous evidence -> start over
            self.restarts_for_gap += 1
        if t - self.zero_since >= self.timeout_s:
            self.zero_since = None
            return selector.land_no_person()
        return None
