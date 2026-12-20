"""
Curve Guard — Bottom-Center (Tire-Road Contact) Centroid + IoU Vehicle Tracker
and Calibrated Dual Virtual Tripwire Speed & Direction Estimator.

Key Engineering Principles (zero hardcoding):
- Tracks bottom-center `(cx, y2)` of every YOLO bounding box (tire-road contact plane)
  so tall Indian cargo truck cabs do not skew tripwire crossing times.
- Filters distant background detections above `roi_y_min` (`0.32`) and outside the
  calibrated paved carriageway ROI polygon in `config.json`.
- Enforces strict direction awareness:
  1. `VEHICLE_APPROACH` (entering curve): ONLY vehicles starting in the upper approach
     (`first_y2_norm < 0.62`) and moving downward (`y2` increasing across `y1 -> y2`)
     may compute entry speed and start a transit timer. Uses proportional span scaling
     if a track first appears slightly past `y1` so speeds never spike artificially.
  2. `VEHICLE_EXIT` (departing curve): rear-view vehicles emerging in the lower
     foreground (`first_y2_norm >= 0.65`) and moving upward (`y2` decreasing) emit
     ONLY `VEHICLE_EXIT` to clear an opposite-unit pending transit timer.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float

    @property
    def bottom_center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, self.y2)

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class Track:
    track_id: int
    bbox: Tuple[float, float, float, float]
    bottom_center: Tuple[float, float]
    class_votes: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    confidence: float = 0.0
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    first_y2_norm: float = 0.0
    prev_y2_norm: float = 0.0
    missed_frames: int = 0
    hits: int = 1

    # Virtual tripwire crossing anchors (monotonic seconds + normalized y anchor)
    t_y1: Optional[float] = None
    y1_anchor_norm: Optional[float] = None
    t_y2: Optional[float] = None
    speed_kmh: Optional[float] = None
    direction: str = "unknown"  # "approaching" | "departing" | "unknown"
    reported_approach: bool = False
    reported_exit: bool = False
    trail: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def class_name(self) -> str:
        if not self.class_votes:
            return "car"
        best_cls, total_w = max(self.class_votes.items(), key=lambda kv: kv[1])
        if best_cls == "bus" and self.class_votes.get("truck", 0.0) >= total_w * 0.25:
            return "truck"
        return best_cls

    def is_heavy(self, heavy_classes: List[str]) -> bool:
        return self.class_name in heavy_classes


def _compute_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    denom = a1 + a2 - inter
    return inter / denom if denom > 0 else 0.0


class TripwireVehicleTracker:
    """Centroid + IoU tracker with strict direction-aware virtual tripwires."""

    def __init__(self, unit_cfg: Dict[str, Any], heavy_classes: List[str]) -> None:
        self.unit_cfg = unit_cfg
        self.heavy_classes = heavy_classes
        self.roi_y_min = float(unit_cfg.get("roi_y_min", 0.32))
        self.roi_polygon_norm = unit_cfg.get("roi_polygon_norm")
        self.tripwire_y1 = float(unit_cfg["tripwire_y1_norm"])
        self.tripwire_y2 = float(unit_cfg["tripwire_y2_norm"])
        self.tripwire_distance_m = float(unit_cfg["tripwire_distance_m"])
        self.min_box_area_norm = float(unit_cfg.get("min_box_area_norm", 0.008))

        self._next_id = 1
        self.tracks: Dict[int, Track] = {}
        self.max_missed_frames = 8

    def reset(self) -> None:
        self.tracks.clear()

    def _in_roi(self, cx_norm: float, y2_norm: float, area_norm: float) -> bool:
        if y2_norm < self.roi_y_min:
            return False
        if area_norm < self.min_box_area_norm:
            return False
        if self.roi_polygon_norm:
            poly = np.array(self.roi_polygon_norm, dtype=np.float32)
            if cv2.pointPolygonTest(poly, (float(cx_norm), float(y2_norm)), False) < 0:
                return False
        return True

    def update(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
        ts_sec: float,
    ) -> Tuple[List[Track], List[Dict[str, Any]]]:
        """
        Associate YOLO detections to persistent tracks and emit strictly direction-aware
        `VEHICLE_APPROACH` (downward entry + speed) or `VEHICLE_EXIT` (upward departure) events.
        """
        frame_area = float(max(1, frame_w * frame_h))
        filtered: List[Detection] = []
        for det in detections:
            cx, y2 = det.bottom_center
            if self._in_roi(cx / frame_w, y2 / frame_h, det.area / frame_area):
                filtered.append(det)

        matched_track_ids = set()
        matched_det_indices = set()

        pairs: List[Tuple[float, int, int]] = []
        for tid, track in self.tracks.items():
            tx, ty = track.bottom_center
            for di, det in enumerate(filtered):
                iou = _compute_iou(track.bbox, (det.x1, det.y1, det.x2, det.y2))
                dx, dy = det.bottom_center
                dist_norm = float(np.hypot((dx - tx) / frame_w, (dy - ty) / frame_h))
                if iou >= 0.12 or dist_norm <= 0.16:
                    pairs.append((iou * 2.0 - dist_norm, tid, di))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _score, tid, di in pairs:
            if tid in matched_track_ids or di in matched_det_indices:
                continue
            matched_track_ids.add(tid)
            matched_det_indices.add(di)
            self._update_track(self.tracks[tid], filtered[di], frame_h, ts_sec)

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(filtered):
            if di in matched_det_indices:
                continue
            cx, y2 = det.bottom_center
            y2_n = y2 / frame_h
            tid = self._next_id
            self._next_id += 1
            tr = Track(
                track_id=tid,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                bottom_center=(cx, y2),
                confidence=det.confidence,
                first_seen_ts=ts_sec,
                last_seen_ts=ts_sec,
                first_y2_norm=y2_n,
                prev_y2_norm=y2_n,
                trail=[(int(cx), int(y2))],
            )
            tr.class_votes[det.class_name] += det.confidence * (0.5 + y2_n)
            # Anchor t_y1 if approaching vehicle first appears past TW-1 (upper/mid frame)
            if self.tripwire_y1 <= y2_n < (self.tripwire_y2 - 0.04):
                tr.t_y1 = ts_sec
                tr.y1_anchor_norm = y2_n
            self.tracks[tid] = tr
            matched_track_ids.add(tid)

        # Age unmatched tracks
        stale = []
        for tid, tr in self.tracks.items():
            if tid not in matched_track_ids:
                tr.missed_frames += 1
                if tr.missed_frames > self.max_missed_frames:
                    stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        # Collect verified direction-enforced events
        events: List[Dict[str, Any]] = []
        for tr in self.tracks.values():
            if tr.missed_frames > 0:
                continue

            if (
                tr.direction == "approaching"
                and tr.first_y2_norm < self.tripwire_y2
                and tr.speed_kmh is not None
                and not tr.reported_approach
            ):
                tr.reported_approach = True
                events.append(
                    {
                        "event": "VEHICLE_APPROACH",
                        "track_id": tr.track_id,
                        "vehicle_class": tr.class_name,
                        "is_heavy": tr.is_heavy(self.heavy_classes),
                        "speed_kmh": round(tr.speed_kmh, 1),
                        "confidence": round(tr.confidence, 2),
                        "ts": round(ts_sec, 3),
                    }
                )

            elif tr.direction == "departing" and not tr.reported_exit:
                tr.reported_exit = True
                events.append(
                    {
                        "event": "VEHICLE_EXIT",
                        "track_id": tr.track_id,
                        "vehicle_class": tr.class_name,
                        "is_heavy": tr.is_heavy(self.heavy_classes),
                        "confidence": round(tr.confidence, 2),
                        "ts": round(ts_sec, 3),
                    }
                )

        active = [tr for tr in self.tracks.values() if tr.missed_frames == 0]
        return active, events

    def _update_track(self, tr: Track, det: Detection, frame_h: int, ts_sec: float) -> None:
        cx, y2 = det.bottom_center
        y2_n = y2 / frame_h
        prev_y2_n = tr.prev_y2_norm
        prev_ts = tr.last_seen_ts
        dt_step = max(0.0, ts_sec - prev_ts)

        tr.bbox = (det.x1, det.y1, det.x2, det.y2)
        tr.bottom_center = (cx, y2)
        tr.class_votes[det.class_name] += det.confidence * (0.5 + y2_n)
        tr.confidence = det.confidence
        tr.last_seen_ts = ts_sec
        tr.missed_frames = 0
        tr.hits += 1
        tr.trail.append((int(cx), int(y2)))
        if len(tr.trail) > 22:
            tr.trail.pop(0)

        net_dy = y2_n - tr.first_y2_norm

        # Strict direction classification:
        # - Departing: spawns in lower foreground (>= 0.65) and moves upward (y2 decreasing)
        # - Approaching: moves downward (y2 increasing >= 0.04) from above tripwire_y2
        if tr.first_y2_norm >= 0.65 and (net_dy <= -0.05 or (prev_y2_n > self.tripwire_y2 >= y2_n)):
            tr.direction = "departing"
            tr.t_y1 = None
            tr.t_y2 = None
            tr.speed_kmh = None
            tr.prev_y2_norm = y2_n
            return

        if tr.first_y2_norm < self.tripwire_y2 and net_dy >= 0.04:
            tr.direction = "approaching"

        # Only approaching tracks measure tripwire speed
        if tr.first_y2_norm < self.tripwire_y2 and tr.direction != "departing":
            if tr.t_y1 is None and prev_y2_n < self.tripwire_y1 <= y2_n:
                frac = (self.tripwire_y1 - prev_y2_n) / max(1e-6, y2_n - prev_y2_n)
                tr.t_y1 = prev_ts + frac * dt_step
                tr.y1_anchor_norm = self.tripwire_y1

            if (
                tr.t_y1 is not None
                and tr.t_y2 is None
                and prev_y2_n < self.tripwire_y2 <= y2_n
            ):
                frac = (self.tripwire_y2 - prev_y2_n) / max(1e-6, y2_n - prev_y2_n)
                tr.t_y2 = prev_ts + frac * dt_step
                dt = tr.t_y2 - tr.t_y1
                full_span = max(1e-3, self.tripwire_y2 - self.tripwire_y1)
                anchor = tr.y1_anchor_norm if tr.y1_anchor_norm is not None else self.tripwire_y1
                actual_span = max(0.05, self.tripwire_y2 - anchor)
                effective_dist_m = self.tripwire_distance_m * (actual_span / full_span)
                if 0.14 <= dt <= 12.0:
                    tr.speed_kmh = (effective_dist_m / dt) * 3.6
                    tr.direction = "approaching"

        tr.prev_y2_norm = y2_n
