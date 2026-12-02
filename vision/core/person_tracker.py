# Wrapper around the BoT-SORT tracker (not our algorithm): gives each person a track ID.

from dataclasses import dataclass

from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

DEFAULT_TRACKER_CONFIG = "botsort.yaml"


@dataclass
class TrackedPerson:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    detection_index: int | None = None


class PersonTracker:
    def __init__(self, tracker_config: str = DEFAULT_TRACKER_CONFIG, new_track_thresh: float | None = None):
        cfg_path = check_yaml(tracker_config)
        cfg = IterableSimpleNamespace(**YAML.load(cfg_path))
        if new_track_thresh is not None:
            cfg.new_track_thresh = new_track_thresh
        self._tracker = BOTSORT(args=cfg)

    def update(self, boxes, frame) -> list[TrackedPerson]:
        tracks = self._tracker.update(boxes, frame)

        tracked_people = []
        for x1, y1, x2, y2, track_id, confidence, _cls, det_idx in tracks:
            tracked_people.append(
                TrackedPerson(
                    track_id=int(track_id),
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(confidence),
                    detection_index=int(det_idx),
                )
            )
        return tracked_people
