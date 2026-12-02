# Matches each track to its pose detection by box overlap, so a pose belongs to the right track ID.

from geometry_utils import as_geom_box, iou

MIN_BOX_IOU = 0.5


def match_tracks_to_detections(tracked_people, detections, min_iou: float = MIN_BOX_IOU) -> dict[int, int]:
    claims: dict[int, list[int]] = {}
    for person in tracked_people:
        index = person.detection_index
        if index is None or not 0 <= index < len(detections):
            continue
        if iou(as_geom_box(person.bbox), as_geom_box(detections.xyxy[index])) < min_iou:
            continue
        claims.setdefault(index, []).append(person.track_id)

    return {track_ids[0]: index for index, track_ids in claims.items() if len(track_ids) == 1}
