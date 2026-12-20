"""
Curve Guard — Automated Video Calibration Helper (`calibrate_videos.py`).

Inspects all 4 static mountain-road video clips (`cam_a_1.mp4`, `cam_b_1.mp4`,
`cam_a_2.mp4`, `cam_b_2.mp4`) using OpenCV + Ultralytics YOLOv8n to automatically find:
  - Native FPS, resolution, frame count, and duration
  - Exact clean empty-road midpoint frame (`empty_frame`) using combined pixel-median
    background difference + zero carriageway YOLO detections
  - Exact handoff timestamp (`split_sec`), `part1_end_frame`, and `part2_start_frame`
  - Verified Part 1 (approaching front-on) and Part 2 (exiting rear-view) vehicle classes

Saves the calibrated metadata directly into `config.json` under `video_sets`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "curve_guard_ultralytics"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
from ultralytics import YOLO

CONFIG_PATH = ROOT_DIR / "config.json"


def _in_roi(cx_n: float, y2_n: float, area_n: float, unit_cfg: Dict[str, Any]) -> bool:
    if y2_n < float(unit_cfg.get("roi_y_min", 0.32)):
        return False
    if area_n < float(unit_cfg.get("min_box_area_norm", 0.008)):
        return False
    poly_norm = unit_cfg.get("roi_polygon_norm")
    if poly_norm:
        poly = np.array(poly_norm, dtype=np.float32)
        if cv2.pointPolygonTest(poly, (float(cx_n), float(y2_n)), False) < 0:
            return False
    return True


def calibrate_clip(
    video_rel_path: str,
    unit_cfg: Dict[str, Any],
    model: YOLO,
    model_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    path = ROOT_DIR / video_rel_path
    if not path.exists():
        raise FileNotFoundError(f"Video clip missing: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    w, h = 640, 360
    frames: List[np.ndarray] = []
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA))
    cap.release()

    total = len(frames)
    if total < 20:
        raise RuntimeError(f"Video too short ({total} frames): {path}")

    # 1. Compute pixel-wise temporal median background (spotless static road)
    sample_idx = np.linspace(0, total - 1, min(25, total), dtype=int)
    bg_median = np.median(np.stack([frames[i] for i in sample_idx], axis=0), axis=0).astype(np.float32)

    # 2. Compute per-frame lower-half foreground diff score + YOLO carriageway detections
    class_map = {int(k): v for k, v in model_cfg["vehicle_classes"].items()}
    allowed_ids = sorted(class_map.keys())
    conf_th = float(model_cfg.get("conf_threshold", 0.34))
    iou_th = float(model_cfg.get("iou_threshold", 0.45))

    diff_scores: List[float] = []
    yolo_per_frame: List[List[Tuple[str, float, float]]] = []  # [(cls, conf, y2_n)]

    y_crop = int(h * 0.30)
    bg_roi = bg_median[y_crop:, :, :]

    for fr in frames:
        diff = np.mean(np.abs(fr[y_crop:, :, :].astype(np.float32) - bg_roi))
        diff_scores.append(float(diff))

        res = model.predict(
            fr,
            classes=allowed_ids,
            conf=conf_th,
            iou=iou_th,
            agnostic_nms=True,
            imgsz=640,
            verbose=False,
        )[0]
        frame_dets: List[Tuple[str, float, float]] = []
        if res.boxes is not None:
            for box in res.boxes:
                cid = int(box.cls[0])
                cname = class_map.get(cid)
                if not cname:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx_n = ((x1 + x2) * 0.5) / w
                y2_n = y2 / h
                area_n = ((x2 - x1) * (y2 - y1)) / (w * h)
                if _in_roi(cx_n, y2_n, area_n, unit_cfg):
                    frame_dets.append((cname, float(box.conf[0]), y2_n))
        yolo_per_frame.append(frame_dets)

    # 3. Search middle window [35%..72%] for cleanest empty-road frame
    win_start = int(total * 0.35)
    win_end = int(total * 0.72)

    # Score combines pixel background difference + penalty for any YOLO road detection
    best_frame = win_start
    best_cost = 1e9
    for i in range(win_start, win_end):
        cost = diff_scores[i] + (25.0 * len(yolo_per_frame[i]))
        if cost < best_cost:
            best_cost = cost
            best_frame = i

    # Expand outward from best_frame while frame remains near-empty (clean gap between V1 and V2)
    min_diff = diff_scores[best_frame]
    empty_thresh = max(min_diff + 2.2, min_diff * 1.85)

    part1_end = best_frame
    while part1_end > int(total * 0.20):
        prev_i = part1_end - 1
        if diff_scores[prev_i] <= empty_thresh and len(yolo_per_frame[prev_i]) == 0:
            part1_end = prev_i
        else:
            break

    part2_start = best_frame
    while part2_start < int(total * 0.85):
        next_i = part2_start + 1
        if diff_scores[next_i] <= empty_thresh and len(yolo_per_frame[next_i]) == 0:
            part2_start = next_i
        else:
            break

    # Pick midpoint of the clean empty plateau as the canonical empty_frame
    empty_frame = best_frame
    if part2_start > part1_end:
        # Choose minimum-diff frame inside the clean plateau
        empty_frame = min(range(part1_end, part2_start + 1), key=lambda k: diff_scores[k])

    # 4. Vote detected vehicle class for Part 1 (approaching) and Part 2 (departing)
    def vote_class(start_i: int, end_i: int) -> Tuple[str, float]:
        votes: Dict[str, float] = defaultdict(float)
        # Prefer strong detections when vehicle is well-sized in mid-foreground
        for idx in range(start_i, end_i):
            for cname, conf, y2_n in yolo_per_frame[idx]:
                # Normalize bus->truck only if truck dominates? No: pure weighted votes,
                # weight larger/closer boxes slightly higher for reliable class ID.
                weight = conf * (0.6 + 0.8 * y2_n)
                votes[cname] += weight
        if not votes:
            return "car", 0.0
        best_cls, total_w = max(votes.items(), key=lambda kv: kv[1])
        # Map COCO bus misclassifications on heavy cargo trucks consistently as heavy if needed?
        # Keep raw YOLO class vote, and normalize heavy truck/bus if truck is present with strong conf.
        if best_cls == "bus" and votes.get("truck", 0.0) >= total_w * 0.45:
            best_cls = "truck"
        return best_cls, round(total_w, 2)

    p1_cls, p1_score = vote_class(0, max(1, part1_end))
    p2_cls, p2_score = vote_class(min(total - 1, part2_start), total)

    return {
        "video_path": video_rel_path,
        "width": orig_w,
        "height": orig_h,
        "fps": round(fps, 3),
        "total_frames": total,
        "duration_sec": round(total / fps, 3),
        "empty_frame": int(empty_frame),
        "empty_diff_score": round(diff_scores[empty_frame], 2),
        "part1_end_frame": int(part1_end),
        "part2_start_frame": int(part2_start),
        "split_sec": round(empty_frame / fps, 3),
        "part1_class": p1_cls,
        "part2_class": p2_cls,
    }


def main() -> None:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    weights = ROOT_DIR / cfg["model"]["weights_path"]
    if not weights.exists():
        print(f"[ERROR] YOLO weights not found at {weights}")
        sys.exit(1)

    print(f"Loading YOLOv8n from {weights} ...")
    model = YOLO(str(weights))

    print("\nCalibrating all 4 sample videos (OpenCV background median + YOLOv8n)...")
    print("=" * 78)

    for set_key, cams in cfg["video_sets"].items():
        for cam_key, cam_entry in cams.items():
            unit_key = "unit_a" if cam_key == "cam_a" else "unit_b"
            meta = calibrate_clip(
                cam_entry["video_path"],
                cfg["units"][unit_key],
                model,
                cfg["model"],
            )
            cfg["video_sets"][set_key][cam_key] = meta
            print(
                f"[{set_key.upper()} | {cam_key.upper()}] {meta['video_path']:28s} | "
                f"{meta['total_frames']}f @ {meta['fps']:.0f}fps | "
                f"empty_f={meta['empty_frame']:3d} (diff={meta['empty_diff_score']:4.2f}) | "
                f"split={meta['split_sec']:.2f}s (P1:0..{meta['part1_end_frame']}, P2:{meta['part2_start_frame']}..{meta['total_frames']-1}) | "
                f"P1={meta['part1_class']:5s} -> P2={meta['part2_class']}"
            )

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print("=" * 78)
    print(f"Saved calibrated metadata to {CONFIG_PATH}")


if __name__ == "__main__":
    main()
