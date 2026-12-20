"""
Curve Guard — Scenario-Blind Autonomous Roadside Edge Node Runtime.

Executed as two completely independent Python processes (`nodes/unit_a.py` and `nodes/unit_b.py`).
Each node:
1. Reads raw camera frames from its configured camera feed URL (`config.json`).
2. Runs real Ultralytics YOLOv8n (`./models/yolov8n.pt`) + bottom-center `(cx, y2)`
   virtual tripwire tracking (ignoring distant detections above `y_norm = 0.32`).
3. Exchanges compact peer-to-peer packets directly over local UDP (`5001 <-> 5002`,
   mirroring zero-internet IN865 LoRa).
4. Runs `CurveDecisionEngine` locally to drive its own Virtual LED Board, voice alerts,
   and single-stage Missing/Accident Detection + Authority Emergency Alert.
5. Supports Fog / 24 GHz Radar Fallback Mode (synthetic fog visually blinds the optical
   frame while switching the badge to `24 GHz RADAR ACTIVE (Emulated)` and continuing
   speed/class tracking uninterrupted).

Nodes NEVER know which PoC scenario is running—they only receive simple hardware-level
switches (`system_power`, `grade_role`, `fog_mode`).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "curve_guard_ultralytics"))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import requests
import torch
from ultralytics import YOLO

# Prevent OpenMP thread thrashing when Unit A + Unit B + browser run concurrently on CPU
torch.set_num_threads(2)

from core.decision_engine import CurveDecisionEngine
from core.tracker import Detection, Track, TripwireVehicleTracker
from core.transport import UDPTransport


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    path = config_path or (ROOT_DIR / "config.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class RoadsideEdgeNode:
    """Independent, scenario-blind roadside AI edge unit."""

    def __init__(self, unit_id: str, config_path: Optional[Path] = None) -> None:
        self.unit_id = unit_id
        self.config = load_config(config_path)
        self.site_cfg = self.config["site"]
        self.model_cfg = self.config["model"]
        self.timer_cfg = self.config["timers"]
        self.net_cfg = self.config["network"]
        self.unit_cfg = self.config["units"][unit_id]

        self.stream_w = int(self.net_cfg.get("stream_width", 640))
        self.stream_h = int(self.net_cfg.get("stream_height", 360))
        self.jpeg_quality = int(self.net_cfg.get("jpeg_quality", 78))

        self.camera_feed_url = str(self.unit_cfg["camera_feed_url"])
        self.dashboard_base = (
            f"http://{self.net_cfg['dashboard_host']}:{self.net_cfg['dashboard_port']}"
        )
        self.scenario_engine_base = (
            f"http://{self.net_cfg['host']}:{self.net_cfg.get('scenario_engine_port', 8001)}"
        )

        # Load offline YOLOv8n weights
        weights_path = ROOT_DIR / self.model_cfg["weights_path"]
        if not weights_path.exists():
            raise FileNotFoundError(f"YOLO weights missing at {weights_path}")
        self.model = YOLO(str(weights_path))
        self.class_map: Dict[int, str] = {
            int(k): v for k, v in self.model_cfg["vehicle_classes"].items()
        }
        self.allowed_cls_ids: List[int] = sorted(self.class_map.keys())
        self.conf_threshold = float(self.model_cfg.get("conf_threshold", 0.34))
        self.iou_threshold = float(self.model_cfg.get("iou_threshold", 0.45))
        self.imgsz = int(self.model_cfg.get("imgsz", 640))
        self.heavy_classes = list(self.model_cfg.get("heavy_classes", ["truck", "bus"]))

        # Core tracker, scenario-blind decision engine, and P2P UDP socket
        self.tracker = TripwireVehicleTracker(self.unit_cfg, self.heavy_classes)
        self.engine = CurveDecisionEngine(unit_id, self.config)
        self.transport = UDPTransport(
            unit_id=unit_id,
            bind_host=self.net_cfg["host"],
            bind_port=int(self.unit_cfg["udp_port"]),
            peer_host=self.net_cfg["host"],
            peer_port=int(self.unit_cfg["peer_udp_port"]),
        )
        self.transport.set_control_handler(self._handle_hw_control)

        # Runtime state
        self._state_lock = threading.Lock()
        self.running = False
        self.fog_mode = False
        self._fps_ema = 0.0
        self._infer_ms_ema = 0.0
        self._last_heartbeat_t = 0.0
        self._last_measured_speed: Optional[float] = None
        self._last_measured_class: Optional[str] = None
        self._recent_detections: List[Dict[str, Any]] = []
        self._fog_grad = self._build_fog_gradient(self.stream_w, self.stream_h)

        # Background HTTP publisher (keeps YOLO inference & P2P UDP non-blocking)
        self._pub_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_telemetry: Optional[Dict[str, Any]] = None
        self._pending_measurements: List[Dict[str, Any]] = []
        self._pub_thread: Optional[threading.Thread] = None

    @staticmethod
    def _build_fog_gradient(w: int, h: int) -> np.ndarray:
        y = np.linspace(1.0, 0.60, h, dtype=np.float32)[:, None]
        x = np.sin(np.linspace(0, np.pi, w, dtype=np.float32))[None, :] * 0.06
        return np.clip(y + x, 0.58, 0.94)[:, :, None]

    def _on_peer_message(self, msg: Dict[str, Any], _addr: Tuple[str, int]) -> None:
        with self._state_lock:
            self.engine.handle_peer_packet(msg)

    def _handle_hw_control(self, cmd: Dict[str, Any]) -> None:
        """Accept ONLY hardware-level settings (system_power, grade_role, fog_mode, reset)."""
        action = cmd.get("action")
        with self._state_lock:
            if action == "hw_config":
                if "system_power" in cmd:
                    self.engine.configure(system_power=bool(cmd["system_power"]))
                if "grade_role" in cmd:
                    self.engine.configure(grade_role=str(cmd["grade_role"]))
                if "fog_mode" in cmd:
                    self.fog_mode = bool(cmd["fog_mode"])
                if cmd.get("reset"):
                    self.tracker.reset()
                    self.engine.reset_state()
                    self._last_measured_speed = None
                    self._last_measured_class = None

            elif action == "set_fog_mode":
                self.fog_mode = bool(cmd.get("fog_mode", False))

    def _run_yolo(self, frame: np.ndarray) -> Tuple[List[Detection], float]:
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            classes=self.allowed_cls_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            agnostic_nms=True,
            imgsz=self.imgsz,
            verbose=False,
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        dets: List[Detection] = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cid = int(box.cls[0])
                cname = self.class_map.get(cid)
                if not cname:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append(Detection(x1, y1, x2, y2, cname, float(box.conf[0])))
        return dets, infer_ms

    def _apply_synthetic_fog(self, frame: np.ndarray) -> np.ndarray:
        """Dense synthetic mountain fog visibly blinding optical visibility (<15m)."""
        blurred = cv2.GaussianBlur(frame, (21, 21), 0)
        t = time.time()
        w = frame.shape[1]
        drift = (0.04 * np.sin(np.linspace(0, 4.0, w, dtype=np.float32) + t * 0.9))[None, :, None]
        alpha = np.clip(self._fog_grad + drift, 0.60, 0.95)
        fog_color = np.full_like(frame, (236, 240, 244), dtype=np.float32)
        return np.clip(blurred.astype(np.float32) * (1.0 - alpha) + fog_color * alpha, 0, 255).astype(np.uint8)

    def _annotate_frame(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        fog_active: bool,
        system_power: bool,
    ) -> np.ndarray:
        vis = self._apply_synthetic_fog(frame) if fog_active else frame.copy()
        h, w = vis.shape[:2]

        # Calibrated virtual tripwires (subtle & crisp)
        y1_px = int(self.unit_cfg["tripwire_y1_norm"] * h)
        y2_px = int(self.unit_cfg["tripwire_y2_norm"] * h)
        dist_m = float(self.unit_cfg["tripwire_distance_m"])

        if system_power:
            tw1_col = (240, 215, 45) if fog_active else (255, 215, 0)
            for x in range(14, w - 14, 18):
                cv2.line(vis, (x, y1_px), (min(x + 10, w - 14), y1_px), tw1_col, 2, cv2.LINE_AA)
            tw2_col = (40, 215, 255) if fog_active else (0, 185, 255)
            cv2.line(vis, (14, y2_px), (w - 14, y2_px), tw2_col, 2, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"TW ({dist_m:.1f}m)",
                (w - 102, y2_px - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                tw2_col,
                1,
                cv2.LINE_AA,
            )

        # Draw active YOLO or 24 GHz Radar tracks
        safe_spd = float(self.site_cfg["safe_speed_kmh"])
        for tr in tracks:
            x1, y1, x2, y2 = [int(v) for v in tr.bbox]
            cx, cy_bot = int(tr.bottom_center[0]), int(tr.bottom_center[1])
            spd = tr.speed_kmh
            is_over = spd is not None and spd > safe_spd

            if fog_active and system_power:
                r_col = (60, 70, 255) if is_over else (255, 230, 0)
                c = 13
                for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
                    cv2.line(vis, (px, py), (px + dx * c, py), r_col, 2, cv2.LINE_AA)
                    cv2.line(vis, (px, py), (px, py + dy * c), r_col, 2, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy_bot), 11, r_col, 1, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy_bot), 4, (0, 255, 255), -1, cv2.LINE_AA)
                spd_txt = f"{spd:.0f} km/h" if spd is not None else ("EXITING" if tr.direction == "departing" else "LOCKED")
                label = f"RADAR {tr.class_name.upper()} | {spd_txt}"
                box_col = r_col
            else:
                if tr.direction == "departing":
                    box_col = (190, 155, 60)
                    spd_txt = "EXITING"
                else:
                    box_col = (55, 65, 255) if is_over else (45, 215, 115)
                    spd_txt = f"{spd:.0f} km/h" if spd is not None else "TRACKING"
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy_bot), 5, (0, 255, 255), -1, cv2.LINE_AA)
                label = f"{tr.class_name.upper()} | {spd_txt}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
            ly = max(th + 8, y1 - 6)
            cv2.rectangle(vis, (x1, ly - th - 6), (min(w - 4, x1 + tw + 10), ly + 3), (12, 17, 26), -1)
            cv2.rectangle(vis, (x1, ly - th - 6), (min(w - 4, x1 + tw + 10), ly + 3), box_col, 1)
            cv2.putText(vis, label, (x1 + 5, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)

        # Clean compact top-left HUD pill
        overlay = vis.copy()
        cv2.rectangle(overlay, (10, 10), (268, 52), (10, 15, 24), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)
        accent = (0, 200, 255) if self.unit_id == "unit_a" else (168, 120, 255)
        cv2.rectangle(vis, (10, 10), (14, 52), accent, -1)

        cam_tag = "CAM A • APPROACH A" if self.unit_id == "unit_a" else "CAM B • APPROACH B"
        cv2.putText(vis, cam_tag, (22, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (242, 246, 255), 1, cv2.LINE_AA)

        if not system_power:
            badge_txt = "CURVE GUARD SYSTEM OFF"
            badge_col = (120, 130, 155)
        elif fog_active:
            badge_txt = "24 GHz RADAR ACTIVE (Emulated)"
            badge_col = (255, 230, 0)
        else:
            badge_txt = f"OPTICAL AI (YOLOv8n) | {self._fps_ema:.0f} FPS"
            badge_col = (85, 235, 145)
        cv2.putText(vis, badge_txt, (22, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.38, badge_col, 1, cv2.LINE_AA)

        return vis

    def _publisher_loop(self) -> None:
        sess = requests.Session()
        frame_url = f"{self.dashboard_base}/api/frame/{self.unit_id}"
        telem_url = f"{self.dashboard_base}/api/telemetry/{self.unit_id}"
        meas_url = f"{self.scenario_engine_base}/api/node_measurement"
        last_sent_jpeg: Optional[bytes] = None
        last_telem_t = 0.0

        while self.running:
            jpeg_to_send = None
            telem_to_send = None
            meas_batch: List[Dict[str, Any]] = []

            with self._pub_lock:
                if self._latest_jpeg is not None and self._latest_jpeg is not last_sent_jpeg:
                    jpeg_to_send = self._latest_jpeg
                    last_sent_jpeg = jpeg_to_send
                now_t = time.perf_counter()
                if self._latest_telemetry is not None and (now_t - last_telem_t) >= 0.14:
                    telem_to_send = self._latest_telemetry
                    last_telem_t = now_t
                if self._pending_measurements:
                    meas_batch = list(self._pending_measurements)
                    self._pending_measurements.clear()

            if jpeg_to_send is not None:
                try:
                    sess.post(frame_url, data=jpeg_to_send, headers={"Content-Type": "image/jpeg"}, timeout=0.35)
                except requests.RequestException:
                    pass

            if telem_to_send is not None:
                try:
                    sess.post(telem_url, json=telem_to_send, timeout=0.35)
                except requests.RequestException:
                    pass

            for m in meas_batch:
                try:
                    sess.post(meas_url, json=m, timeout=0.30)
                except requests.RequestException:
                    pass

            time.sleep(0.018)

    def run(self) -> None:
        self.running = True
        self.transport.start(on_message=self._on_peer_message)
        self._pub_thread = threading.Thread(target=self._publisher_loop, name=f"pub-{self.unit_id}", daemon=True)
        self._pub_thread.start()

        cam_sess = requests.Session()
        fallback_frame = np.full((self.stream_h, self.stream_w, 3), (14, 18, 28), dtype=np.uint8)

        print(
            f"[{self.unit_id.upper()}] Started (Scenario-Blind Edge Node) | "
            f"UDP :{self.unit_cfg['udp_port']} <-> :{self.unit_cfg['peer_udp_port']} | "
            f"Feed: {self.camera_feed_url}"
        )

        prev_loop_t = time.perf_counter()
        last_raw_bytes: Optional[bytes] = None
        last_dets: List[Detection] = []
        last_decoded_frame: Optional[np.ndarray] = None

        try:
            while self.running:
                # 1. Fetch latest raw camera frame from local camera feed
                raw_bytes: Optional[bytes] = None
                try:
                    resp = cam_sess.get(self.camera_feed_url, timeout=0.4)
                    if resp.status_code == 200 and resp.content:
                        raw_bytes = resp.content
                except requests.RequestException:
                    pass

                frame_changed = raw_bytes is not None and raw_bytes != last_raw_bytes
                if frame_changed and raw_bytes is not None:
                    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                    dec = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if dec is not None:
                        if dec.shape[1] != self.stream_w or dec.shape[0] != self.stream_h:
                            dec = cv2.resize(dec, (self.stream_w, self.stream_h), interpolation=cv2.INTER_AREA)
                        last_decoded_frame = dec
                        last_raw_bytes = raw_bytes

                if last_decoded_frame is None:
                    frame = fallback_frame.copy()
                    time.sleep(0.05)
                else:
                    frame = last_decoded_frame

                # 2. Real YOLOv8n inference (skip redundant inference on byte-identical static frames!)
                if frame_changed:
                    dets, infer_ms = self._run_yolo(frame)
                    last_dets = dets
                    self._infer_ms_ema = infer_ms if self._infer_ms_ema == 0 else (0.85 * self._infer_ms_ema + 0.15 * infer_ms)
                else:
                    dets = last_dets
                    time.sleep(0.045)
                now_mono = time.perf_counter()

                new_measurements: List[Dict[str, Any]] = []

                with self._state_lock:
                    fog_active = self.fog_mode
                    sys_power = self.engine.system_power
                    sensor_mode = "RADAR_24GHZ_EMULATED" if fog_active else "OPTICAL_AI"

                    active_tracks, events = self.tracker.update(dets, self.stream_w, self.stream_h, now_mono)

                    for ev in events:
                        if ev["event"] == "VEHICLE_APPROACH":
                            self._last_measured_speed = ev["speed_kmh"]
                            self._last_measured_class = ev["vehicle_class"]
                            pkt = self.engine.register_local_approach(
                                track_id=ev["track_id"],
                                vehicle_class=ev["vehicle_class"],
                                speed_kmh=ev["speed_kmh"],
                                sensor_mode=sensor_mode,
                            )
                            if pkt is not None:
                                pkt["fog_mode"] = fog_active
                                self.transport.send(pkt, expect_ack=True)

                            new_measurements.append(
                                {
                                    "event": "VEHICLE_APPROACH",
                                    "unit_id": self.unit_id,
                                    "vehicle_class": ev["vehicle_class"],
                                    "speed_kmh": ev["speed_kmh"],
                                }
                            )
                            self._recent_detections.append(
                                {
                                    "ts": round(time.time(), 2),
                                    "unit_id": self.unit_id,
                                    "track_id": ev["track_id"],
                                    "vehicle_class": ev["vehicle_class"],
                                    "speed_kmh": ev["speed_kmh"],
                                    "is_overspeed": ev["speed_kmh"] > float(self.site_cfg["safe_speed_kmh"]),
                                    "sensor_mode": sensor_mode,
                                }
                            )
                            self._recent_detections = self._recent_detections[-30:]

                        elif ev["event"] == "VEHICLE_EXIT":
                            pkt = self.engine.register_local_exit(
                                track_id=ev["track_id"],
                                vehicle_class=ev["vehicle_class"],
                            )
                            if pkt is not None:
                                self.transport.send(pkt, expect_ack=True)

                    # Advance single-stage Missing/Accident Detection watchdog
                    acc_packets = self.engine.tick_accident_watchdog()
                    for apkt in acc_packets:
                        apkt["fog_mode"] = fog_active
                        self.transport.send(apkt, expect_ack=True)
                        new_measurements.append(
                            {
                                "event": "ACCIDENT_ALERT",
                                "unit_id": self.unit_id,
                                "alert": apkt.get("alert"),
                            }
                        )

                    # Periodic P2P heartbeat
                    now_t = time.time()
                    if sys_power and (now_t - self._last_heartbeat_t) >= float(self.timer_cfg.get("heartbeat_interval_sec", 1.0)):
                        self._last_heartbeat_t = now_t
                        self.transport.send(
                            {
                                "type": "HEARTBEAT",
                                "unit_id": self.unit_id,
                                "grade_role": self.engine.grade_role,
                                "fog_mode": fog_active,
                            },
                            expect_ack=True,
                        )

                    decision = self.engine.evaluate()
                    alerts_copy = list(self.engine.authority_alerts)
                    recent_dets_copy = list(self._recent_detections)
                    # Only report live speed badge while an approaching vehicle is actively in camera frame
                    approaching_in_frame = [
                        t for t in active_tracks if t.direction != "departing" and t.speed_kmh is not None
                    ]
                    if approaching_in_frame:
                        lead = approaching_in_frame[0]
                        active_spd = round(float(lead.speed_kmh), 1)
                        active_cls = lead.class_name
                    else:
                        active_spd = None
                        active_cls = None
                    last_spd = self._last_measured_speed
                    last_cls = self._last_measured_class

                # FPS smoothing + modest frame cap (~24 FPS matches native video)
                now_p = time.perf_counter()
                dt_loop = max(1e-4, now_p - prev_loop_t)
                if dt_loop < 0.036:
                    time.sleep(0.036 - dt_loop)
                    now_p = time.perf_counter()
                    dt_loop = max(1e-4, now_p - prev_loop_t)
                prev_loop_t = now_p
                inst_fps = min(40.0, 1.0 / dt_loop)
                self._fps_ema = inst_fps if self._fps_ema == 0 else (0.85 * self._fps_ema + 0.15 * inst_fps)

                vis = self._annotate_frame(frame, active_tracks, fog_active, sys_power)
                ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])

                telemetry = {
                    "unit_id": self.unit_id,
                    "label": self.unit_cfg["label"],
                    "system_power": sys_power,
                    "grade_role": decision["grade_role"],
                    "fog_mode": fog_active,
                    "sensor_mode": "24 GHz RADAR ACTIVE (Emulated)" if fog_active else "OPTICAL AI (YOLOv8n)",
                    "fps": round(self._fps_ema, 1),
                    "infer_ms": round(self._infer_ms_ema, 1),
                    "decision": decision,
                    "udp_stats": self.transport.get_stats(),
                    "authority_alerts": alerts_copy,
                    "recent_detections": recent_dets_copy,
                    "active_speed_kmh": active_spd,
                    "active_vehicle_class": active_cls,
                    "last_speed_kmh": last_spd,
                    "last_vehicle_class": last_cls,
                    "updated_at": round(time.time(), 3),
                }

                with self._pub_lock:
                    if ok:
                        self._latest_jpeg = enc.tobytes()
                    self._latest_telemetry = telemetry
                    if new_measurements:
                        self._pending_measurements.extend(new_measurements)

        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self.running = False
        self.transport.stop()
        if self._pub_thread and self._pub_thread.is_alive():
            self._pub_thread.join(timeout=1.0)
        print(f"[{self.unit_id.upper()}] Stopped cleanly.")


def run_node_cli(unit_id: str) -> None:
    node = RoadsideEdgeNode(unit_id=unit_id)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        node.running = False

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    node.run()
