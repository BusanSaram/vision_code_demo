# Optional no-person landing timer. OFF on the drone (--no-person-land off): only the target's double-biceps lands.

from target_selector import SelectionEvent, SelectionState, SelectorResult, TargetSelector

NO_PERSON_TIMEOUT_S = 10.0
MAX_RESULT_GAP_S = 0.5


class PiTargetSelector(TargetSelector):
    def land_no_person(self) -> SelectorResult | None:
        if self._state is not SelectionState.SEARCHING:
            return None
        self._state = SelectionState.LAND_REQUESTED
        return self._result(SelectionEvent.LAND_REQUESTED, ())


class NoPersonLandingTimer:
    def __init__(self, timeout_s: float = NO_PERSON_TIMEOUT_S, max_result_gap_s: float = MAX_RESULT_GAP_S):
        self.timeout_s = timeout_s
        self.max_result_gap_s = max_result_gap_s
        self.zero_since: float | None = None
        self.last_result_t: float | None = None
        self.restarts_for_gap = 0

    def reset(self) -> None:
        self.zero_since = None
        self.last_result_t = None

    def elapsed(self, now: float | None) -> float | None:
        return None if self.zero_since is None or now is None else max(0.0, now - self.zero_since)

    def observe(self, t: float, people: int, selector: PiTargetSelector) -> SelectorResult | None:
        gap = None if self.last_result_t is None else t - self.last_result_t
        self.last_result_t = t
        if selector.state is not SelectionState.SEARCHING or people > 0:
            self.zero_since = None
            return None
        if self.zero_since is None:
            self.zero_since = t
        elif gap is not None and gap > self.max_result_gap_s:
            self.zero_since = t
            self.restarts_for_gap += 1
        if t - self.zero_since >= self.timeout_s:
            self.zero_since = None
            return selector.land_no_person()
        return None
