"""
Curve Guard — PoC Scenario Engine & 2D Top-Down Hairpin Physics Synchronizer.

Architectural Boundary (Strict Separation):
- This module is ONLY a PoC test/demonstration harness. It simulates two roadside
  cameras (`GET /feed/cam_a`, `GET /feed/cam_b`) from the 4 calibrated static clips
  and synchronizes 2D top-down vehicle positions for the dashboard visualizer.
- The independent edge nodes (`nodes/unit_a.py`, `nodes/unit_b.py`) read these raw
  camera frames blindly and perform 100% real YOLOv8n detection, bottom-center
  tripwire speed measurement, peer-to-peer UDP messaging, and roadside decisions.
"""

from __future__ import annotations

import json
import random
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import uvicorn
from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel

CONFIG_PATH = ROOT_DIR / "config.json"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class CalibratedClip:
    """Pre-encoded JPEG frames of a calibrated static mountain-road clip."""

    def __init__(self, meta: Dict[str, Any], target_w: int, target_h: int) -> None:
        self.meta = meta
        self.path = ROOT_DIR / meta["video_path"]
        self.fps = float(meta.get("fps", 24.0))
        self.empty_frame_idx = int(meta.get("empty_frame", 100))
        self.part1_end_frame = int(meta.get("part1_end_frame", 90))
        self.part2_start_frame = int(meta.get("part2_start_frame", 108))
        self.part1_class = str(meta.get("part1_class", "car"))
        self.part2_class = str(meta.get("part2_class", "truck"))
        self.jpegs: List[bytes] = []
        self._load(target_w, target_h)

    def _load(self, w: int, h: int) -> None:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video clip: {self.path}")
        while True:
            ret, fr = cap.read()
            if not ret:
                break
            resized = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok:
                self.jpegs.append(buf.tobytes())
        cap.release()
        if not self.jpegs:
            raise RuntimeError(f"Clip contained 0 frames: {self.path}")
        self.empty_frame_idx = min(self.empty_frame_idx, len(self.jpegs) - 1)
        self.part1_end_frame = min(self.part1_end_frame, len(self.jpegs) - 1)
        self.part2_start_frame = min(self.part2_start_frame, len(self.jpegs) - 1)

    @property
    def num_frames(self) -> int:
        return len(self.jpegs)

    def get_empty_jpeg(self) -> bytes:
        return self.jpegs[self.empty_frame_idx]

    def get_frame_jpeg(self, idx: int) -> bytes:
        idx = max(0, min(len(self.jpegs) - 1, idx))
        return self.jpegs[idx]


@dataclass
class VehicleSim:
    """Tracks one vehicle's synchronized camera playback + 2D hairpin curve state."""

    side: str                       # "a" (travels u: 0->1) or "b" (travels u: 1->0)
    vehicle_class: str              # "truck" or "car"
    active: bool = True
    start_delay_sec: float = 0.0
    part1_speed_mult: float = 1.0
    will_overspeed: bool = False
    will_decelerate: bool = False
    will_yield: bool = False
    will_solo_stall: bool = False   # Variant A / B single-vehicle skid/breakdown inside bend
    will_brake_for_accident: bool = False
    stall_u: float = 0.50

    # Dynamic simulation state
    phase: str = "WAITING"          # WAITING | APPROACH | CURVE | YIELDING | CRASHED | STOPPED | EXITING | CLEARED
    u: float = 0.0
    display_speed_kmh: float = 0.0
    measured_speed_kmh: Optional[float] = None
    part1_frame_f: float = 0.0
    part2_frame_f: float = 0.0
    part2_active: bool = False
    yield_wait_elapsed: float = 0.0
    yield_clear_elapsed: float = 0.0
    decel_complied: bool = False
    status_label: str = ""

    def reset_for_run(self, p2_start_frame: int) -> None:
        self.phase = "WAITING" if self.active else "INACTIVE"
        self.u = 0.02 if self.side == "a" else 0.98
        self.display_speed_kmh = 0.0
        self.measured_speed_kmh = None
        self.part1_frame_f = 0.0
        self.part2_frame_f = float(p2_start_frame)
        self.part2_active = False
        self.yield_wait_elapsed = 0.0
        self.yield_clear_elapsed = 0.0
        self.decel_complied = False
        self.status_label = ""


class ScenarioEngine:
    """
    Runs one-shot randomized scenarios, generates simulated camera feeds,
    and updates 2D Top-Down Hairpin physics at 30 Hz.
    """

    SCENARIO_NAMES = {
        0: "SHARP HAIRPIN CURVE — TOP-DOWN VIEW",
        1: "1. NO SYSTEM (OVER-SPEEDING CRASH)",
        2: "2. NORMAL SAFE CROSSING",
        3: "3. OVER-SPEEDING WARNING & DECELERATION",
        4: "4. UPHILL / DOWNHILL PRIORITY",
        5: "5. CURVE ACCIDENT & AUTHORITY ALERT",
    }

    def __init__(self) -> None:
        self.cfg = load_config()
        self.net = self.cfg["network"]
        self.stream_w = int(self.net.get("stream_width", 640))
        self.stream_h = int(self.net.get("stream_height", 360))

        self.lock = threading.Lock()
        self.clips: Dict[str, Dict[str, CalibratedClip]] = {}
        for set_key, cams in self.cfg["video_sets"].items():
            self.clips[set_key] = {
                "cam_a": CalibratedClip(cams["cam_a"], self.stream_w, self.stream_h),
                "cam_b": CalibratedClip(cams["cam_b"], self.stream_w, self.stream_h),
            }

        self.scenario_id: int = 0
        self.run_id: int = 0
        self.video_set: str = "set_1"
        self.system_power: bool = True
        self.grade_a: str = "flat"
        self.grade_b: str = "flat"
        self.fog_mode: bool = False
        self.dynamic_collision_mode: bool = False

        self.veh_a = VehicleSim(side="a", vehicle_class="truck", active=False)
        self.veh_b = VehicleSim(side="b", vehicle_class="car", active=False)
        self.veh_a.phase = "INACTIVE"
        self.veh_b.phase = "INACTIVE"

        self.scenario_start_t: float = time.perf_counter()
        self.completed: bool = False
        self.completion_badge: str = ""
        self.crash_marker: Optional[Dict[str, Any]] = None
        self.accident_alert_received: bool = False
        self.accident_alert_payload: Optional[Dict[str, Any]] = None
        self.compliance_events: int = 0
        self.compliance_passed: int = 0

        self.cur_jpeg_a: bytes = self.clips["set_1"]["cam_a"].get_empty_jpeg()
        self.cur_jpeg_b: bytes = self.clips["set_1"]["cam_b"].get_empty_jpeg()
        self.frame_seq_a: int = 1
        self.frame_seq_b: int = 1

        self._last_variant_s5: Optional[str] = None
        self._forced_next_variant: Optional[str] = None

        self._running = True
        self._thread = threading.Thread(target=self._sim_loop, name="scenario-sim", daemon=True)
        self._thread.start()

    def _send_node_hw_config(self, system_power: bool, grade_a: str, grade_b: str, reset: bool = True) -> None:
        """Send ONLY hardware-level switches (`system_power`, `grade_role`, `fog_mode`, `reset`)."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for port, grade in (
                (int(self.net["unit_a_udp_port"]), grade_a),
                (int(self.net["unit_b_udp_port"]), grade_b),
            ):
                pkt = {
                    "type": "DASHBOARD_CTRL",
                    "action": "hw_config",
                    "system_power": system_power,
                    "grade_role": grade,
                    "fog_mode": self.fog_mode,
                    "reset": reset,
                }
                raw = json.dumps(pkt, separators=(",", ":")).encode("utf-8")
                sock.sendto(raw, (self.net["host"], port))
        finally:
            sock.close()

    def reset_to_idle(self) -> Dict[str, Any]:
        """Reset world + edge nodes cleanly to spotless Idle state (zero residual overlays)."""
        clip_a = self.clips["set_1"]["cam_a"]
        clip_b = self.clips["set_1"]["cam_b"]
        with self.lock:
            self.scenario_id = 0
            self.video_set = "set_1"
            self.system_power = True
            self.grade_a = "flat"
            self.grade_b = "flat"
            self.fog_mode = False
            self.dynamic_collision_mode = False
            self.veh_a = VehicleSim(side="a", vehicle_class="truck", active=False)
            self.veh_b = VehicleSim(side="b", vehicle_class="car", active=False)
            self.veh_a.phase = "INACTIVE"
            self.veh_b.phase = "INACTIVE"
            self.completed = False
            self.completion_badge = ""
            self.crash_marker = None
            self.accident_alert_received = False
            self.accident_alert_payload = None
            self.cur_jpeg_a = clip_a.get_empty_jpeg()
            self.cur_jpeg_b = clip_b.get_empty_jpeg()
            self.frame_seq_a += 1
            self.frame_seq_b += 1

        self._send_node_hw_config(True, "flat", "flat", reset=True)
        return self.get_world_state()

    def set_fog_mode(self, enabled: bool) -> None:
        with self.lock:
            self.fog_mode = bool(enabled)
            sp = self.system_power
            ga, gb = self.grade_a, self.grade_b
        self._send_node_hw_config(sp, ga, gb, reset=False)

    def set_next_variant(self, variant: Optional[str]) -> None:
        with self.lock:
            self._forced_next_variant = variant

    def ingest_node_measurement(self, data: Dict[str, Any]) -> None:
        """Sync 2D speed pills directly from real YOLO measurements emitted by Unit A / Unit B."""
        unit_id = data.get("unit_id")
        with self.lock:
            if data.get("event") == "VEHICLE_APPROACH":
                spd = float(data.get("speed_kmh", 0.0))
                vcls = str(data.get("vehicle_class", ""))
                veh = self.veh_a if unit_id == "unit_a" else self.veh_b
                if veh.active and veh.phase in ("APPROACH", "CURVE"):
                    veh.measured_speed_kmh = round(spd, 1)
                    if not veh.will_decelerate or veh.phase == "APPROACH":
                        veh.display_speed_kmh = round(spd, 1)
                    if vcls in ("truck", "car", "bus", "motorcycle"):
                        veh.vehicle_class = "truck" if vcls in ("truck", "bus") else vcls

            elif data.get("event") == "ACCIDENT_ALERT":
                self.accident_alert_received = True
                if data.get("alert"):
                    self.accident_alert_payload = data["alert"]

    @staticmethod
    def _overspeed_mult(side: str, vcls: str) -> float:
        """Calibrated fast-forward multiplier so real YOLO naturally computes 52-68 km/h."""
        if vcls == "car":
            return random.uniform(1.58, 1.72)
        # Truck clips: cam_a_1 ~26.5 km/h at 1.0x, cam_b_2 ~20 km/h at 1.0x
        return random.uniform(2.10, 2.30) if side == "a" else random.uniform(2.65, 2.85)

    def trigger_scenario(self, scenario_id: int, variant: Optional[str] = None) -> Dict[str, Any]:
        if scenario_id not in (1, 2, 3, 4, 5):
            raise ValueError("scenario_id must be 1..5")

        set_key = random.choice(["set_1", "set_2"])
        clip_a = self.clips[set_key]["cam_a"]
        clip_b = self.clips[set_key]["cam_b"]
        cls_a = clip_a.part1_class
        cls_b = clip_b.part1_class

        system_power = True
        grade_a = "flat"
        grade_b = "flat"
        dynamic_collision = False

        va = VehicleSim(side="a", vehicle_class=cls_a, active=True)
        vb = VehicleSim(side="b", vehicle_class=cls_b, active=True)

        if scenario_id == 1:
            # Scenario 1: Without System (Dynamic Over-Speeding Collision)
            system_power = False
            dynamic_collision = True
            os_choice = random.choice(["a", "b", "both"])
            if os_choice in ("a", "both"):
                va.will_overspeed = True
                va.part1_speed_mult = self._overspeed_mult("a", cls_a)
            if os_choice in ("b", "both"):
                vb.will_overspeed = True
                vb.part1_speed_mult = self._overspeed_mult("b", cls_b)
            # Small natural stagger so both vehicles meet inside the blind bend dynamically
            if os_choice == "a":
                va.start_delay_sec = 0.65
            elif os_choice == "b":
                vb.start_delay_sec = 0.65

        elif scenario_id == 2:
            # Scenario 2: Normal Safe Crossing
            system_power = True
            va.part1_speed_mult = 1.0
            vb.part1_speed_mult = 1.0

        elif scenario_id == 3:
            # Scenario 3: Over-Speeding Warning & Smooth Deceleration (<40 km/h)
            system_power = True
            os_side = random.choice(["a", "b"])
            if os_side == "a":
                va.will_overspeed = True
                va.will_decelerate = True
                va.part1_speed_mult = self._overspeed_mult("a", cls_a)
                vb.part1_speed_mult = 1.0
                vb.start_delay_sec = 0.35
            else:
                vb.will_overspeed = True
                vb.will_decelerate = True
                vb.part1_speed_mult = self._overspeed_mult("b", cls_b)
                va.part1_speed_mult = 1.0
                va.start_delay_sec = 0.35

        elif scenario_id == 4:
            # Scenario 4: Uphill / Downhill Single-Lane Passing Priority
            system_power = True
            uphill_side = random.choice(["a", "b"])
            if uphill_side == "a":
                grade_a, grade_b = "uphill", "downhill"
                vb.will_yield = True
            else:
                grade_a, grade_b = "downhill", "uphill"
                va.will_yield = True

        elif scenario_id == 5:
            # Scenario 5: Curve Accident & Authority Emergency Alert (3 sub-variants)
            system_power = True
            variants = [
                "variant_a_secondary_prevented",
                "variant_b_solo_crash",
                "variant_c_two_vehicle_collision",
            ]
            forced = variant or self._forced_next_variant
            self._forced_next_variant = None
            if forced in variants:
                chosen = forced
            else:
                pool = [v for v in variants if v != self._last_variant_s5]
                chosen = random.choice(pool)
            self._last_variant_s5 = chosen

            if chosen == "variant_a_secondary_prevented":
                # Vehicle 1 enters early & stalls inside bend -> triggers ACCIDENT IN CURVE
                # BEFORE Vehicle 2 enters its braking zone, so red LED visibly causes Vehicle 2 to halt!
                crash_side = random.choice(["a", "b"])
                if crash_side == "a":
                    va.will_solo_stall = True
                    va.stall_u = 0.48
                    va.part1_speed_mult = 1.05
                    vb.will_brake_for_accident = True
                    vb.start_delay_sec = 7.4
                else:
                    vb.will_solo_stall = True
                    vb.stall_u = 0.52
                    vb.part1_speed_mult = 1.05
                    va.will_brake_for_accident = True
                    va.start_delay_sec = 7.4

            elif chosen == "variant_b_solo_crash":
                crash_side = random.choice(["a", "b"])
                if crash_side == "a":
                    va.will_solo_stall = True
                    va.stall_u = 0.50
                    va.part1_speed_mult = 1.40
                    vb.active = False
                else:
                    vb.will_solo_stall = True
                    vb.stall_u = 0.50
                    vb.part1_speed_mult = 1.40
                    va.active = False

            else:  # variant_c_two_vehicle_collision
                dynamic_collision = True
                va.will_overspeed = True
                vb.will_overspeed = True
                va.part1_speed_mult = self._overspeed_mult("a", cls_a)
                vb.part1_speed_mult = self._overspeed_mult("b", cls_b)

        va.reset_for_run(clip_b.part2_start_frame)
        vb.reset_for_run(clip_a.part2_start_frame)

        with self.lock:
            self.run_id += 1
            self.scenario_id = scenario_id
            self.video_set = set_key
            self.system_power = system_power
            self.grade_a = grade_a
            self.grade_b = grade_b
            self.dynamic_collision_mode = dynamic_collision
            self.veh_a = va
            self.veh_b = vb
            self.scenario_start_t = time.perf_counter()
            self.completed = False
            self.completion_badge = ""
            self.crash_marker = None
            self.accident_alert_received = False
            self.accident_alert_payload = None
            self.cur_jpeg_a = clip_a.get_empty_jpeg()
            self.cur_jpeg_b = clip_b.get_empty_jpeg()
            self.frame_seq_a += 1
            self.frame_seq_b += 1

        self._send_node_hw_config(system_power, grade_a, grade_b, reset=True)
        return self.get_world_state()

    def _advance_vehicle(
        self,
        veh: VehicleSim,
        other: VehicleSim,
        own_clip: CalibratedClip,
        opp_clip: CalibratedClip,
        elapsed: float,
        dt: float,
    ) -> None:
        if not veh.active or veh.phase in ("INACTIVE", "CLEARED", "CRASHED", "STOPPED"):
            return

        # 1. Waiting for staggered start delay
        if veh.phase == "WAITING":
            if elapsed >= veh.start_delay_sec:
                veh.phase = "APPROACH"
                veh.part1_frame_f = 0.0
                veh.display_speed_kmh = 56.0 if veh.will_overspeed else (27.0 if veh.vehicle_class == "truck" else 33.0)
                veh.status_label = "APPROACHING"
            return

        # 2. Approach phase — synced 1:1 with own_clip Part 1
        if veh.phase == "APPROACH":
            veh.part1_frame_f += own_clip.fps * veh.part1_speed_mult * dt
            p1_end = max(1, own_clip.part1_end_frame)
            frac = min(1.0, veh.part1_frame_f / float(p1_end))
            veh.u = (0.02 + frac * 0.22) if veh.side == "a" else (0.98 - frac * 0.22)

            if veh.measured_speed_kmh is not None:
                veh.display_speed_kmh = veh.measured_speed_kmh

            if veh.part1_frame_f >= p1_end:
                veh.phase = "CURVE"
                veh.u = 0.24 if veh.side == "a" else 0.76
                veh.status_label = "IN CURVE"
            return

        # 3. Inside Blind Hairpin Curve (u in [0.24 .. 0.76])
        if veh.phase == "CURVE":
            base_spd = veh.measured_speed_kmh or (
                58.0 if veh.will_overspeed else (27.0 if veh.vehicle_class == "truck" else 33.0)
            )

            # Scenario 3: Smooth visible deceleration well below 40 km/h (24-30 km/h) before apex
            if veh.will_decelerate:
                target_safe = 26.0
                if veh.display_speed_kmh > target_safe:
                    veh.display_speed_kmh = max(target_safe, veh.display_speed_kmh - 38.0 * dt)
                    veh.status_label = "SLOWING DOWN"
                else:
                    veh.status_label = "SAFE SPEED"
                    if not veh.decel_complied:
                        veh.decel_complied = True
                        self.compliance_events += 1
                        self.compliance_passed += 1
            else:
                veh.display_speed_kmh = base_spd

            # Scenario 4: Downhill vehicle yields cleanly at widening bay before apex
            if veh.will_yield:
                bay_u = 0.30 if veh.side == "a" else 0.70
                approaching_bay = (veh.side == "a" and veh.u >= bay_u) or (veh.side == "b" and veh.u <= bay_u)
                other_still_in_bend = other.active and other.phase not in ("CLEARED",)
                if approaching_bay and other_still_in_bend:
                    veh.u = bay_u
                    veh.phase = "YIELDING"
                    veh.display_speed_kmh = 0.0
                    veh.yield_wait_elapsed = 0.0
                    veh.yield_clear_elapsed = 0.0
                    veh.status_label = "YIELDING"
                    return

            # Scenario 5 Variant A: Oncoming vehicle brakes smoothly to 0 km/h AFTER red LED alert fires
            if veh.will_brake_for_accident:
                stop_u = 0.31 if veh.side == "a" else 0.69
                dist_left = abs(stop_u - veh.u)
                if self.accident_alert_received or dist_left < 0.06:
                    veh.display_speed_kmh = max(0.0, veh.display_speed_kmh - 46.0 * dt)
                    veh.status_label = "BRAKING"
                if (veh.side == "a" and veh.u >= stop_u) or (veh.side == "b" and veh.u <= stop_u):
                    veh.u = stop_u
                    veh.phase = "STOPPED"
                    veh.display_speed_kmh = 0.0
                    veh.status_label = "STOPPED SAFE"
                    return

            # Convert km/h into smooth hairpin traversal rate
            du_per_sec = max(0.16, min(0.32, 0.09 + (veh.display_speed_kmh / 245.0)))
            step = du_per_sec * dt
            veh.u = (veh.u + step) if veh.side == "a" else (veh.u - step)

            # Scenario 5 Variant A / B: Single vehicle skids/stalls inside bend
            if veh.will_solo_stall:
                reached = (veh.side == "a" and veh.u >= veh.stall_u) or (veh.side == "b" and veh.u <= veh.stall_u)
                if reached:
                    veh.u = veh.stall_u
                    veh.phase = "CRASHED"
                    veh.display_speed_kmh = 0.0
                    veh.status_label = "ACCIDENT"
                    self.crash_marker = {"u": veh.stall_u, "label": "INCIDENT"}
                    return

            # Normal exit from hairpin into opposite camera (releases opposite clip Part 2)
            exited = (veh.side == "a" and veh.u >= 0.76) or (veh.side == "b" and veh.u <= 0.24)
            if exited and not self.dynamic_collision_mode:
                veh.u = 0.76 if veh.side == "a" else 0.24
                veh.phase = "EXITING"
                veh.part2_active = True
                veh.part2_frame_f = float(opp_clip.part2_start_frame)
                veh.status_label = "EXITING"
            return

        # 4. Scenario 4 Yielding — hold until uphill vehicle clears apex + pinch point + 1.35s buffer
        if veh.phase == "YIELDING":
            veh.display_speed_kmh = 0.0
            veh.yield_wait_elapsed += dt
            other_cleared_pinch = (
                (not other.active)
                or other.phase in ("EXITING", "CLEARED")
                or (other.side == "a" and other.u >= 0.74)
                or (other.side == "b" and other.u <= 0.26)
            )
            if other_cleared_pinch:
                veh.yield_clear_elapsed += dt
            if veh.yield_clear_elapsed >= 1.35 or veh.yield_wait_elapsed >= 6.8:
                veh.will_yield = False
                veh.phase = "CURVE"
                veh.display_speed_kmh = veh.measured_speed_kmh or 26.0
                veh.status_label = "RESUMING"
            return

        # 5. Exiting phase — synced 1:1 with opposite camera Part 2 (rear-view departure)
        if veh.phase == "EXITING":
            veh.part2_frame_f += opp_clip.fps * 1.0 * dt
            total_p2 = max(1, (opp_clip.num_frames - 1) - opp_clip.part2_start_frame)
            frac = min(1.0, (veh.part2_frame_f - opp_clip.part2_start_frame) / float(total_p2))
            veh.u = (0.76 + frac * 0.22) if veh.side == "a" else (0.24 - frac * 0.22)

            if veh.part2_frame_f >= (opp_clip.num_frames - 1):
                veh.phase = "CLEARED"
                veh.part2_active = False
                veh.status_label = "CLEARED"

    def _check_dynamic_collision(self) -> None:
        """
        Keep both vehicles moving smoothly at their measured speeds until they physically meet
        (`path_distance <= 0.045`), then trigger exact impact at that dynamic coordinate!
        """
        if not self.dynamic_collision_mode:
            return
        va, vb = self.veh_a, self.veh_b
        if not (va.active and vb.active):
            return
        if va.phase in ("CRASHED", "INACTIVE", "WAITING") or vb.phase in ("CRASHED", "INACTIVE", "WAITING"):
            return

        # Physical meeting threshold on hairpin arc
        if (vb.u - va.u) <= 0.045:
            impact_u = max(0.24, min(0.76, (va.u + vb.u) * 0.5))
            va.u = impact_u - 0.012
            vb.u = impact_u + 0.012
            va.phase = "CRASHED"
            vb.phase = "CRASHED"
            va.display_speed_kmh = 0.0
            vb.display_speed_kmh = 0.0
            va.status_label = "CRASH"
            vb.status_label = "CRASH"
            self.crash_marker = {"u": impact_u, "label": "COLLISION"}
            if self.scenario_id == 1:
                self.completed = True
                self.completion_badge = "COLLISION ON CURVE • SYSTEM WAS OFF"

    def _update_completion_and_frames(self, clip_a: CalibratedClip, clip_b: CalibratedClip) -> None:
        # Cam A frame: Part 1 if Veh A approaching, Part 2 if Veh B exiting, else spotless empty_frame
        if self.veh_a.active and self.veh_a.phase == "APPROACH":
            self.cur_jpeg_a = clip_a.get_frame_jpeg(int(self.veh_a.part1_frame_f))
        elif self.veh_b.active and self.veh_b.phase == "EXITING" and self.veh_b.part2_active:
            self.cur_jpeg_a = clip_a.get_frame_jpeg(int(self.veh_b.part2_frame_f))
        else:
            self.cur_jpeg_a = clip_a.get_empty_jpeg()
        self.frame_seq_a += 1

        # Cam B frame: Part 1 if Veh B approaching, Part 2 if Veh A exiting, else spotless empty_frame
        if self.veh_b.active and self.veh_b.phase == "APPROACH":
            self.cur_jpeg_b = clip_b.get_frame_jpeg(int(self.veh_b.part1_frame_f))
        elif self.veh_a.active and self.veh_a.phase == "EXITING" and self.veh_a.part2_active:
            self.cur_jpeg_b = clip_b.get_frame_jpeg(int(self.veh_a.part2_frame_f))
        else:
            self.cur_jpeg_b = clip_b.get_empty_jpeg()
        self.frame_seq_b += 1

        if self.completed or self.scenario_id == 0:
            return

        if self.scenario_id == 2:
            if self.veh_a.phase == "CLEARED" and self.veh_b.phase == "CLEARED":
                self.completed = True
                self.completion_badge = "SAFE CROSSING COMPLETE"
        elif self.scenario_id == 3:
            if self.veh_a.phase == "CLEARED" and self.veh_b.phase == "CLEARED":
                self.completed = True
                self.completion_badge = "OVER-SPEEDING DECELERATED — SAFE PASSING"
        elif self.scenario_id == 4:
            if self.veh_a.phase == "CLEARED" and self.veh_b.phase == "CLEARED":
                self.completed = True
                self.completion_badge = "UPHILL PRIORITY PASSING COMPLETE"
        elif self.scenario_id == 5:
            both_settled = all(
                (not v.active) or v.phase in ("CRASHED", "STOPPED")
                for v in (self.veh_a, self.veh_b)
            )
            if both_settled and self.accident_alert_received:
                self.completed = True
                if self.veh_a.phase == "STOPPED" or self.veh_b.phase == "STOPPED":
                    self.completion_badge = "ACCIDENT DETECTED — SECONDARY CRASH PREVENTED"
                elif self.veh_a.phase == "CRASHED" and self.veh_b.phase == "CRASHED":
                    self.completion_badge = "COLLISION DETECTED — ROAD BLOCKED • ALERT SENT"
                else:
                    self.completion_badge = "SOLO ACCIDENT DETECTED — AUTHORITY ALERT SENT"

    def _sim_loop(self) -> None:
        prev_t = time.perf_counter()
        while self._running:
            now_t = time.perf_counter()
            dt = min(0.08, max(0.005, now_t - prev_t))
            prev_t = now_t

            with self.lock:
                clip_a = self.clips[self.video_set]["cam_a"]
                clip_b = self.clips[self.video_set]["cam_b"]
                elapsed = now_t - self.scenario_start_t

                if self.scenario_id > 0 and not self.completed:
                    self._advance_vehicle(self.veh_a, self.veh_b, clip_a, clip_b, elapsed, dt)
                    self._advance_vehicle(self.veh_b, self.veh_a, clip_b, clip_a, elapsed, dt)
                    self._check_dynamic_collision()
                self._update_completion_and_frames(clip_a, clip_b)

            time.sleep(0.030)

    def get_frame(self, cam_id: str) -> bytes:
        with self.lock:
            return self.cur_jpeg_a if cam_id == "cam_a" else self.cur_jpeg_b

    def get_world_state(self) -> Dict[str, Any]:
        with self.lock:
            def _vdict(v: VehicleSim) -> Dict[str, Any]:
                return {
                    "side": v.side,
                    "active": v.active,
                    "vehicle_class": v.vehicle_class,
                    "phase": v.phase,
                    "u": round(v.u, 4),
                    "speed_kmh": round(v.display_speed_kmh, 1),
                    "measured_speed_kmh": v.measured_speed_kmh,
                    "overspeed": v.will_overspeed,
                    "decel_complied": v.decel_complied,
                    "status_label": v.status_label,
                }

            return {
                "scenario_id": self.scenario_id,
                "scenario_name": self.SCENARIO_NAMES.get(self.scenario_id, ""),
                "run_id": self.run_id,
                "video_set": self.video_set,
                "system_power": self.system_power,
                "grade_a": self.grade_a,
                "grade_b": self.grade_b,
                "fog_mode": self.fog_mode,
                "completed": self.completed,
                "completion_badge": self.completion_badge,
                "crash_marker": self.crash_marker,
                "accident_alert_received": self.accident_alert_received,
                "compliance_events": self.compliance_events,
                "compliance_passed": self.compliance_passed,
                "vehicles": {
                    "a": _vdict(self.veh_a),
                    "b": _vdict(self.veh_b),
                },
            }


ENGINE = ScenarioEngine()
app = FastAPI(title="Curve Guard — Scenario Engine")


class TriggerReq(BaseModel):
    scenario_id: int
    variant: Optional[str] = None


class FogReq(BaseModel):
    fog_mode: bool


class SeedReq(BaseModel):
    seed: int


class VariantReq(BaseModel):
    variant: Optional[str] = None


@app.post("/api/seed")
async def set_seed(req: SeedReq) -> JSONResponse:
    random.seed(req.seed)
    return JSONResponse({"ok": True, "seed": req.seed})


@app.post("/api/next_variant")
async def set_next_variant(req: VariantReq) -> JSONResponse:
    ENGINE.set_next_variant(req.variant)
    return JSONResponse({"ok": True, "variant": req.variant})


@app.post("/api/reset")
async def reset_world() -> JSONResponse:
    st = ENGINE.reset_to_idle()
    return JSONResponse({"ok": True, "world": st})


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "scenario_id": ENGINE.scenario_id}


@app.get("/feed/{cam_id}")
@app.get("/frame/{cam_id}")
async def get_cam_frame(cam_id: str) -> Response:
    if cam_id not in ("cam_a", "cam_b"):
        return Response(status_code=404)
    return Response(content=ENGINE.get_frame(cam_id), media_type="image/jpeg")


@app.get("/api/world_state")
async def get_world_state() -> JSONResponse:
    return JSONResponse(ENGINE.get_world_state())


@app.post("/api/trigger")
async def trigger(req: TriggerReq) -> JSONResponse:
    try:
        st = ENGINE.trigger_scenario(req.scenario_id, variant=req.variant)
        return JSONResponse({"ok": True, "world": st})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


@app.post("/api/fog")
async def set_fog(req: FogReq) -> JSONResponse:
    ENGINE.set_fog_mode(req.fog_mode)
    return JSONResponse({"ok": True, "fog_mode": req.fog_mode})


@app.post("/api/node_measurement")
async def node_measurement(payload: Dict[str, Any]) -> JSONResponse:
    ENGINE.ingest_node_measurement(payload)
    return JSONResponse({"ok": True})


if __name__ == "__main__":
    net = ENGINE.net
    uvicorn.run(
        app,
        host=str(net.get("host", "127.0.0.1")),
        port=int(net.get("scenario_engine_port", 8001)),
        log_level="warning",
    )
