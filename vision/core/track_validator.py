# Track Validator (TIDR 9-3, 11-3): BoT-SORT gives the IDs, this decides which IDs to trust and how long to remember them.
# New ID -> CANDIDATE; seen for 0.5 s -> CONFIRMED; a CONFIRMED track is kept for 2.0 s after it disappears.

import time
from dataclasses import dataclass, field
from enum import Enum

from person_tracker import TrackedPerson

# TIDR 9-3: seen continuously for 0.5 s -> CONFIRMED.
CONFIRMATION_TIME = 0.5
# TIDR 9-3 / 11-3: a CONFIRMED track is remembered for 2.0 s after it disappears.
LOST_GRACE_TIME = 2.0


class TrackState(Enum):
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"


@dataclass
class ValidatedTrack:
    tracked_person: TrackedPerson
    state: TrackState


@dataclass
class _TrackRecord:
    state: TrackState
    candidate_since: float
    last_seen: float
    missing_notified: bool = False


@dataclass
class _Stats:
    candidates_created: int = 0
    candidates_rejected: int = 0
    confirmed_count: int = 0
    recovered_count: int = 0
    expired_count: int = 0
    ever_confirmed: set = field(default_factory=set)
    all_ids: set = field(default_factory=set)


class TrackValidator:
    # Values from: CONFIRMATION_TIME / LOST_GRACE_TIME above, passed in by TrackerVariant
    # (core/imx500_tracking_pipeline.py) and stored as self._confirmation_time / self._lost_grace_time.
    def __init__(
        self,
        confirmation_time: float = CONFIRMATION_TIME,
        lost_grace_time: float = LOST_GRACE_TIME,
        time_fn=time.time,
        debug: bool = False,
    ):
        self._confirmation_time = confirmation_time  # 0.5 s, from CONFIRMATION_TIME
        self._lost_grace_time = lost_grace_time  # 2.0 s, from LOST_GRACE_TIME
        self._time_fn = time_fn
        self._debug = debug
        self._start_time: float | None = None
        self._records: dict[int, _TrackRecord] = {}  # one small record per track ID (state + times)
        self._stats = _Stats()

    # Called by: TrackerVariant.update() in core/imx500_tracking_pipeline.py, about 7 times per second.
    # Output used by: the pipeline (only CONFIRMED tracks get poses) and is_tracked() for 11-1 / 11-3.
    def update(self, tracked_people: list[TrackedPerson], now: float | None = None) -> list[ValidatedTrack]:
        now = now if now is not None else self._time_fn()
        if self._start_time is None:
            self._start_time = now

        current_ids = {p.track_id for p in tracked_people}  # IDs BoT-SORT sees in this result

        for track_id in list(self._records.keys()):  # first: IDs we know but did NOT see now
            if track_id in current_ids:
                continue
            record = self._records[track_id]
            if record.state is TrackState.CANDIDATE:  # never confirmed -> forget at once
                duration = now - record.candidate_since
                self._stats.candidates_rejected += 1
                self._log("CANDIDATE LOST BEFORE CONFIRMATION", track_id, now, duration)
                del self._records[track_id]
            else:
                missing_duration = now - record.last_seen
                if not record.missing_notified:
                    record.missing_notified = True
                    self._log("CONFIRMED TRACK TEMPORARILY LOST", track_id, now, missing_duration)
                # Missing for 2.0 s or more -> forget the track.
                if missing_duration >= self._lost_grace_time:
                    self._stats.expired_count += 1
                    self._log("CONFIRMED TRACK EXPIRED", track_id, now, missing_duration)
                    del self._records[track_id]

        validated = []
        for person in tracked_people:  # then: every ID seen in this result
            self._stats.all_ids.add(person.track_id)
            record = self._records.get(person.track_id)

            if record is None:
                record = _TrackRecord(state=TrackState.CANDIDATE, candidate_since=now, last_seen=now)  # new ID -> CANDIDATE, start its timer
                self._records[person.track_id] = record
                self._stats.candidates_created += 1
                self._log("CANDIDATE CREATED", person.track_id, now, 0.0)

            elif record.state is TrackState.CANDIDATE:
                record.last_seen = now
                elapsed = now - record.candidate_since  # how long it has been seen
                # CANDIDATE seen for 0.5 s -> CONFIRMED (a CANDIDATE that disappears is deleted at once).
                if elapsed >= self._confirmation_time:
                    record.state = TrackState.CONFIRMED  # 0.5 s reached -> trusted
                    self._stats.confirmed_count += 1
                    self._stats.ever_confirmed.add(person.track_id)
                    self._log("TRACK CONFIRMED", person.track_id, now, elapsed)

            else:
                if record.missing_notified:
                    missing_duration = now - record.last_seen
                    record.missing_notified = False
                    self._stats.recovered_count += 1
                    # TIDR 11-3: the same ID came back within 2.0 s -> still CONFIRMED, nothing to re-select.
                    self._log("CONFIRMED TRACK RECOVERED", person.track_id, now, missing_duration)
                record.last_seen = now

            validated.append(ValidatedTrack(tracked_person=person, state=record.state))  # same ID, now with a state

        return validated

    # Called by: ImxTrackingPipeline._select() in core/imx500_tracking_pipeline.py, every result.
    def is_tracked(self, track_id: int) -> bool:
        return track_id in self._records  # True until the 2.0 s expiry

    def _log(self, event: str, track_id: int, now: float, duration: float) -> None:
        if not self._debug:
            return
        elapsed = now - self._start_time
        print(
            f"[TrackValidator t={elapsed:.2f}s] {event} | Track ID {track_id} | duration={duration:.2f}s",
            flush=True,
        )

    def print_summary(self) -> None:
        print("--- Tracking Summary ---")
        print(f"Total unique track IDs: {len(self._stats.all_ids)}")
        print(f"Tracks promoted to CONFIRMED: {self._stats.confirmed_count}")
        print(f"Confirmed tracks recovered: {self._stats.recovered_count}")
        print(f"Confirmed tracks expired: {self._stats.expired_count}")

        if not self._debug:
            return

        print(f"Total candidate tracks: {self._stats.candidates_created}")
        print(f"Candidates rejected before confirmation: {self._stats.candidates_rejected}")

        print("\nPer-track outcome:")
        if not self._stats.all_ids:
            print("No track IDs were observed.")
        else:
            for track_id in sorted(self._stats.all_ids):
                if track_id in self._stats.ever_confirmed:
                    outcome = "confirmed at least once"
                elif track_id in self._records:
                    outcome = f"still {self._records[track_id].state.value} at program exit (never confirmed)"
                else:
                    outcome = "rejected before confirmation (never confirmed)"
                print(f"Track ID {track_id}: {outcome}")


def confirmed_only(validated_tracks: list[ValidatedTrack]) -> list[TrackedPerson]:
    return [v.tracked_person for v in validated_tracks if v.state is TrackState.CONFIRMED]
