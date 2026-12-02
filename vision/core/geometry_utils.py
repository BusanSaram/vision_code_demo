"""Shared pure bbox-geometry helpers used by the diagnostic and validation layers.
요약: 박스 겹침(IoU) 계산 함수.

All functions operate on `(x1, y1, x2, y2, width, height)` tuples and have no
side effects - they never read or write any detector/tracker/validator state.
"""


def iou(box_a, box_b) -> float:
    """Standard bounding-box IoU: intersection_area / (area_a + area_b - intersection_area)."""
    ax1, ay1, ax2, ay2, aw, ah = box_a
    bx1, by1, bx2, by2, bw, bh = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def as_geom_box(bbox) -> tuple[float, float, float, float, float, float]:
    x1, y1, x2, y2 = bbox
    return (float(x1), float(y1), float(x2), float(y2), float(x2 - x1), float(y2 - y1))
