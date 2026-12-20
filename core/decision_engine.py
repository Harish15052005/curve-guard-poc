"""
Curve Guard — Scenario-Blind Decentralized Roadside Decision Engine.

Executed independently on Unit A (`nodes/unit_a.py`) and Unit B (`nodes/unit_b.py`)
strictly from local YOLO/Radar detections and peer-to-peer UDP packets (`5001 <-> 5002`).

Implements:
1. System Power State (`system_power: True/False`): When OFF, LED board stays dark/off
   and emits no driver warnings or emergency alerts.
2. Over-Speeding Detection (`speed_kmh > safe_speed_kmh`): Immediate flashing
   `OVER-SPEEDING — SLOW DOWN` + English/Hindi voice alert.
3. Gradient-Aware Single-Lane Passing Priority (`grade_role: flat | uphill | downhill`):
   - Uphill unit displays `PROCEED — UPHILL PRIORITY`
   - Downhill unit displays `YIELD — UPHILL VEHICLE` + voice alert
4. Single-Stage Missing / Accident Detection Watchdog (NO Stage-2 clutter):
   - Logs every vehicle entering the blind curve on this unit.
   - Clears the transit immediately upon receiving a genuine `VEHICLE_EXIT` UDP packet
     from the opposite unit (when the vehicle exits in rear-view on the opposite camera).
   - If the transit timer exceeds `missing_vehicle_timeout_sec` (6.0s demo / 45-60s field),
     immediately triggers `ACCIDENT IN CURVE — STOP` on BOTH LED boards (synced via UDP)
     and emits a single Authority Emergency Alert (Curve ID, GPS, vehicle class, timestamp).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class VehiclePresence:
    unit_id: str
    track_id: int
    vehicle_class: str
    is_heavy: bool
    speed_kmh: float
    is_overspeed: bool
    detected_at: float
    sensor_mode: str = "OPTICAL_AI"


@dataclass
class PendingTransit:
    transit_id: str
    track_id: int
    vehicle_class: str
    is_heavy: bool
    speed_kmh: float
    entered_at: float
    cleared: bool = False
    alert_emitted: bool = False


class CurveDecisionEngine:
    """Autonomous, scenario-blind roadside decision logic."""

    def __init__(self, unit_id: str, config: Dict[str, Any]) -> None:
        self.unit_id = unit_id
        self.config = config
        self.site = config["site"]
        self.timers = config["timers"]
        self.safe_speed_kmh: float = float(self.site["safe_speed_kmh"])
        self.missing_timeout_sec: float = float(self.timers.get("missing_vehicle_timeout_sec", 6.0))
        self.presence_ttl_sec: float = float(self.timers.get("active_presence_ttl_sec", 5.0))
        self.heavy_classes: List[str] = list(config["model"].get("heavy_classes", ["truck", "bus"]))

        # Simple hardware-level node configuration (NOT scenario IDs)
        self.system_power: bool = True
        self.grade_role: str = "flat"  # "flat" | "uphill" | "downhill"

        # Dynamic roadside state
        self.local_vehicle: Optional[VehiclePresence] = None
        self.peer_vehicle: Optional[VehiclePresence] = None
        self.pending_transits: List[PendingTransit] = []
        self.local_accident_active: bool = False
        self.remote_accident_active: bool = False
        self.accident_info: Optional[Dict[str, Any]] = None
        self.authority_alerts: List[Dict[str, Any]] = []
        self._transit_seq: int = 0
        self._last_watchdog_ts: Optional[float] = None

    def configure(
        self,
        system_power: Optional[bool] = None,
        grade_role: Optional[str] = None,
    ) -> None:
        if system_power is not None:
            self.system_power = bool(system_power)
        if grade_role in ("flat", "uphill", "downhill"):
            self.grade_role = grade_role

    def reset_state(self) -> None:
        """Reset transient roadside state cleanly when starting a fresh run."""
        self.local_vehicle = None
        self.peer_vehicle = None
        self.pending_transits.clear()
        self.local_accident_active = False
        self.remote_accident_active = False
        self.accident_info = None
        self.authority_alerts.clear()

    def register_local_approach(
        self,
        track_id: int,
        vehicle_class: str,
        speed_kmh: float,
        sensor_mode: str = "OPTICAL_AI",
        now: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record an approaching vehicle measured across local virtual tripwires."""
        ts = now if now is not None else time.time()
        is_heavy = vehicle_class in self.heavy_classes
        is_overspeed = speed_kmh > self.safe_speed_kmh

        self.local_vehicle = VehiclePresence(
            unit_id=self.unit_id,
            track_id=track_id,
            vehicle_class=vehicle_class,
            is_heavy=is_heavy,
            speed_kmh=round(speed_kmh, 1),
            is_overspeed=is_overspeed,
            detected_at=ts,
            sensor_mode=sensor_mode,
        )

        # If system power is OFF (Scenario 1), do not arm transit alerts or emit radio warnings
        if not self.system_power:
            return None

        # If an active ACCIDENT IN CURVE alert is already flashing (ordering incoming drivers
        # to stop outside the bend), do NOT arm a new missing-vehicle timer for the halted car.
        if self.local_accident_active or self.remote_accident_active:
            return {
                "type": "VEHICLE_APPROACH",
                "unit_id": self.unit_id,
                "grade_role": self.grade_role,
                "track_id": track_id,
                "transit_id": None,
                "vehicle_class": vehicle_class,
                "is_heavy": is_heavy,
                "speed_kmh": round(speed_kmh, 1),
                "is_overspeed": is_overspeed,
                "sensor_mode": sensor_mode,
            }

        self._transit_seq += 1
        transit_id = f"{self.unit_id[-1].upper()}-{self._transit_seq:03d}"
        self.pending_transits.append(
            PendingTransit(
                transit_id=transit_id,
                track_id=track_id,
                vehicle_class=vehicle_class,
                is_heavy=is_heavy,
                speed_kmh=round(speed_kmh, 1),
                entered_at=ts,
            )
        )
        if len(self.pending_transits) > 6:
            self.pending_transits = self.pending_transits[-6:]

        return {
            "type": "VEHICLE_APPROACH",
            "unit_id": self.unit_id,
            "grade_role": self.grade_role,
            "track_id": track_id,
            "transit_id": transit_id,
            "vehicle_class": vehicle_class,
            "is_heavy": is_heavy,
            "speed_kmh": round(speed_kmh, 1),
            "is_overspeed": is_overspeed,
            "sensor_mode": sensor_mode,
        }

    def register_local_exit(
        self,
        track_id: int,
        vehicle_class: str,
        now: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record a departing rear-view vehicle exiting the curve on this camera."""
        if not self.system_power:
            return None
        # Clear peer active presence & safe local badge so LED stays calm on CURVE CLEAR
        if self.peer_vehicle is not None:
            self.peer_vehicle = None
        if self.local_vehicle is not None and not self.local_vehicle.is_overspeed:
            self.local_vehicle = None
        return {
            "type": "VEHICLE_EXIT",
            "unit_id": self.unit_id,
            "track_id": track_id,
            "vehicle_class": vehicle_class,
            "ts": round(now if now is not None else time.time(), 3),
        }

    def handle_peer_packet(self, msg: Dict[str, Any], now: Optional[float] = None) -> None:
        """Process incoming peer-to-peer UDP/LoRa telemetry from the opposite roadside unit."""
        if not self.system_power:
            return
        ts = now if now is not None else time.time()
        mtype = msg.get("type")

        if mtype == "VEHICLE_APPROACH":
            self.peer_vehicle = VehiclePresence(
                unit_id=str(msg.get("unit_id", "peer")),
                track_id=int(msg.get("track_id", 0)),
                vehicle_class=str(msg.get("vehicle_class", "car")),
                is_heavy=bool(msg.get("is_heavy", False)),
                speed_kmh=float(msg.get("speed_kmh", 0.0)),
                is_overspeed=bool(msg.get("is_overspeed", False)),
                detected_at=ts,
                sensor_mode=str(msg.get("sensor_mode", "OPTICAL_AI")),
            )

        elif mtype == "VEHICLE_EXIT":
            # Opposite camera saw our vehicle depart safely -> clear oldest pending transit!
            for tr in self.pending_transits:
                if not tr.cleared:
                    tr.cleared = True
                    break

        elif mtype == "ACCIDENT_ALERT":
            self.remote_accident_active = True
            self.accident_info = {
                "vehicle_class": msg.get("vehicle_class", "vehicle"),
                "overdue_sec": msg.get("overdue_sec", self.missing_timeout_sec),
                "alert": msg.get("alert"),
                "both_blocked": bool(self.local_accident_active),
            }
            # Clear any newly-arrived local transit (< 2.5s old) that was halted by this warning
            for tr in self.pending_transits:
                if not tr.cleared and not tr.alert_emitted and (ts - tr.entered_at) < 2.5:
                    tr.cleared = True

    def tick_accident_watchdog(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Single-stage Missing/Accident Detection watchdog.
        If any entered vehicle fails to exit the opposite unit within `missing_timeout_sec`,
        triggers immediate accident alert on both LED boards + Authority Emergency Alert.
        """
        ts = now if now is not None else time.time()
        dt = max(0.0, ts - self._last_watchdog_ts) if self._last_watchdog_ts is not None else 0.0
        self._last_watchdog_ts = ts

        if not self.system_power:
            return []

        # If this unit is actively holding a downhill vehicle at the passing bay while an
        # uphill peer occupies the single lane (or within 2.0s clearance after peer exits),
        # keep the missing-vehicle transit clock paused until the downhill vehicle resumes.
        peer_holding = (
            self.peer_vehicle is not None
            and (ts - self.peer_vehicle.detected_at) <= (self.presence_ttl_sec + 2.5)
        )
        if self.grade_role == "downhill" and peer_holding and dt < 1.0:
            for tr in self.pending_transits:
                if not tr.cleared and not tr.alert_emitted:
                    tr.entered_at += dt

        outbound: List[Dict[str, Any]] = []

        for tr in self.pending_transits:
            if tr.cleared or tr.alert_emitted:
                continue
            elapsed = ts - tr.entered_at
            if elapsed >= self.missing_timeout_sec:
                tr.alert_emitted = True
                self.local_accident_active = True
                both_blocked = self.remote_accident_active

                alert = {
                    "alert_id": f"EMG-{self.site['curve_id']}-{tr.transit_id}",
                    "curve_id": self.site["curve_id"],
                    "site_name": self.site["name"],
                    "gps_lat": self.site["gps"]["lat"],
                    "gps_lon": self.site["gps"]["lon"],
                    "vehicle_class": tr.vehicle_class,
                    "transit_id": tr.transit_id,
                    "overdue_sec": round(elapsed, 1),
                    "field_equivalent_sec": self.timers.get("field_missing_vehicle_timeout_sec", 45.0),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "severity": "EMERGENCY",
                    "both_blocked": both_blocked,
                    "message": (
                        f"ROAD BLOCKED — Multiple vehicles unaccounted inside {self.site['curve_id']}"
                        if both_blocked
                        else f"Missing {tr.vehicle_class.upper()} inside blind curve {self.site['curve_id']} ({elapsed:.1f}s overdue)"
                    ),
                }
                self.accident_info = {
                    "vehicle_class": tr.vehicle_class,
                    "overdue_sec": round(elapsed, 1),
                    "alert": alert,
                    "both_blocked": both_blocked,
                }
                self.authority_alerts.append(alert)
                outbound.append(
                    {
                        "type": "ACCIDENT_ALERT",
                        "unit_id": self.unit_id,
                        "transit_id": tr.transit_id,
                        "vehicle_class": tr.vehicle_class,
                        "overdue_sec": round(elapsed, 1),
                        "alert": alert,
                    }
                )
        return outbound

    def _active_local(self, ts: float) -> Optional[VehiclePresence]:
        if self.local_vehicle and (ts - self.local_vehicle.detected_at) <= self.presence_ttl_sec:
            return self.local_vehicle
        return None

    def _active_peer(self, ts: float) -> Optional[VehiclePresence]:
        if self.peer_vehicle and (ts - self.peer_vehicle.detected_at) <= self.presence_ttl_sec:
            return self.peer_vehicle
        return None

    def evaluate(self, now: Optional[float] = None) -> Dict[str, Any]:
        """Compute local Virtual LED Board display state, voice prompt, and curve risk score."""
        ts = now if now is not None else time.time()
        local_v = self._active_local(ts)
        peer_v = self._active_peer(ts)

        # System Powered OFF (Scenario 1 — Without System)
        if not self.system_power:
            return {
                "state": "SYSTEM_OFF",
                "severity": "off",
                "strobe": False,
                "headline": "SYSTEM OFF",
                "subline": "NO WARNING SIGNAGE ACTIVE",
                "icon": "off",
                "voice_en": "",
                "voice_hi": "",
                "risk_score": 92 if (local_v and local_v.is_overspeed) else 65,
                "accident_active": False,
                "grade_role": self.grade_role,
                "local_vehicle": self._vp_to_dict(local_v),
                "peer_vehicle": None,
            }

        # Priority 1: Single-Stage Missing Vehicle / Curve Accident Alert
        if self.local_accident_active or self.remote_accident_active:
            both_blocked = self.local_accident_active and self.remote_accident_active
            vcls = (
                self.accident_info.get("vehicle_class", "vehicle").upper()
                if self.accident_info
                else "VEHICLE"
            )
            return {
                "state": "ACCIDENT_ROAD_BLOCKED" if both_blocked else "ACCIDENT_IN_CURVE",
                "severity": "critical",
                "strobe": True,
                "headline": (
                    "ACCIDENT IN CURVE — ROAD BLOCKED"
                    if both_blocked
                    else "ACCIDENT IN CURVE — STOP"
                ),
                "subline": (
                    "BOTH APPROACHES HELD • EMERGENCY DISPATCHED"
                    if both_blocked
                    else f"UNACCOUNTED {vcls} IN BLIND BEND • SLOW / STOP"
                ),
                "icon": "accident",
                "voice_en": "Emergency! Accident detected in blind curve ahead. Stop immediately.",
                "voice_hi": "आपातकाल! अंधे मोड़ में दुर्घटना हुई है। तुरंत रुकें।",
                "risk_score": 98,
                "accident_active": True,
                "grade_role": self.grade_role,
                "local_vehicle": self._vp_to_dict(local_v),
                "peer_vehicle": self._vp_to_dict(peer_v),
            }

        # Priority 2: Uphill / Downhill Single-Lane Passing Priority (when grade configured)
        if self.grade_role in ("uphill", "downhill") and (local_v or peer_v):
            if self.grade_role == "uphill" and local_v and peer_v:
                return {
                    "state": "UPHILL_PRIORITY_PROCEED",
                    "severity": "priority",
                    "strobe": False,
                    "headline": "PROCEED — UPHILL PRIORITY",
                    "subline": f"DOWNHILL {peer_v.vehicle_class.upper()} HELD AT PASSING BAY",
                    "icon": "proceed_uphill",
                    "voice_en": "Uphill priority granted. Proceed slowly around curve.",
                    "voice_hi": "चढ़ाई को प्राथमिकता। धीरे आगे बढ़ें।",
                    "risk_score": 52,
                    "accident_active": False,
                    "grade_role": self.grade_role,
                    "local_vehicle": self._vp_to_dict(local_v),
                    "peer_vehicle": self._vp_to_dict(peer_v),
                }
            if self.grade_role == "downhill" and peer_v:
                return {
                    "state": "DOWNHILL_YIELD",
                    "severity": "danger",
                    "strobe": True,
                    "headline": f"YIELD — UPHILL {peer_v.vehicle_class.upper()}",
                    "subline": f"HOLD AT WIDENING • UPHILL VEHICLE CLIMBING ({peer_v.speed_kmh:.0f} KM/H)",
                    "icon": "yield_uphill",
                    "voice_en": f"Stop and yield! Uphill {peer_v.vehicle_class} climbing blind curve.",
                    "voice_hi": "रुकें और रास्ता दें! चढ़ाई पर वाहन आ रहा है।",
                    "risk_score": 74,
                    "accident_active": False,
                    "grade_role": self.grade_role,
                    "local_vehicle": self._vp_to_dict(local_v),
                    "peer_vehicle": self._vp_to_dict(peer_v),
                }

        # Priority 3: Local Over-Speeding Approaching Blind Curve
        if local_v and local_v.is_overspeed:
            return {
                "state": "OVERSPEED_WARNING",
                "severity": "danger",
                "strobe": True,
                "headline": "OVER-SPEEDING — SLOW DOWN",
                "subline": f"MEASURED {local_v.speed_kmh:.0f} KM/H • CURVE LIMIT {int(self.safe_speed_kmh)} KM/H",
                "icon": "overspeed",
                "voice_en": f"Over-speeding at {int(round(local_v.speed_kmh))} kilometers per hour! Slow down for blind curve.",
                "voice_hi": "तेज़ गति चेतावनी! अंधे मोड़ के लिए गति कम करें।",
                "risk_score": min(88, int(58 + (local_v.speed_kmh - self.safe_speed_kmh) * 1.2)),
                "accident_active": False,
                "grade_role": self.grade_role,
                "local_vehicle": self._vp_to_dict(local_v),
                "peer_vehicle": self._vp_to_dict(peer_v),
            }

        # Priority 4: Peer Vehicle Approaching Blind Curve (Advance Caution)
        if peer_v:
            vcls = peer_v.vehicle_class.upper()
            if peer_v.is_overspeed:
                return {
                    "state": "PEER_FAST_ONCOMING",
                    "severity": "warning",
                    "strobe": True,
                    "headline": f"FAST ONCOMING {vcls}",
                    "subline": f"KEEP LEFT • OPPOSING AT {peer_v.speed_kmh:.0f} KM/H",
                    "icon": "oncoming_truck" if peer_v.is_heavy else "oncoming_car",
                    "voice_en": f"Caution! Fast oncoming {peer_v.vehicle_class} around blind curve.",
                    "voice_hi": "सावधान! सामने से तेज़ वाहन आ रहा है।",
                    "risk_score": 66,
                    "accident_active": False,
                    "grade_role": self.grade_role,
                    "local_vehicle": self._vp_to_dict(local_v),
                    "peer_vehicle": self._vp_to_dict(peer_v),
                }
            return {
                "state": "PEER_ONCOMING_CAUTION",
                "severity": "caution",
                "strobe": False,
                "headline": f"ONCOMING {vcls} — CAUTION",
                "subline": f"KEEP TO LANE • APPROACHING AT {peer_v.speed_kmh:.0f} KM/H",
                "icon": "oncoming_truck" if peer_v.is_heavy else "oncoming_car",
                "voice_en": "",
                "voice_hi": "",
                "risk_score": 38,
                "accident_active": False,
                "grade_role": self.grade_role,
                "local_vehicle": self._vp_to_dict(local_v),
                "peer_vehicle": self._vp_to_dict(peer_v),
            }

        # Priority 5: Normal Safe Approach / Curve Clear
        if local_v:
            return {
                "state": "SAFE_APPROACH",
                "severity": "safe",
                "strobe": False,
                "headline": f"SAFE SPEED — {local_v.speed_kmh:.0f} KM/H",
                "subline": f"{local_v.vehicle_class.upper()} WITHIN {int(self.safe_speed_kmh)} KM/H CURVE LIMIT",
                "icon": "clear",
                "voice_en": "",
                "voice_hi": "",
                "risk_score": 18,
                "accident_active": False,
                "grade_role": self.grade_role,
                "local_vehicle": self._vp_to_dict(local_v),
                "peer_vehicle": None,
            }

        return {
            "state": "CURVE_CLEAR",
            "severity": "idle",
            "strobe": False,
            "headline": "CURVE CLEAR — MAX 40 KM/H",
            "subline": f"{self.site['name'].upper()} • MONITORING",
            "icon": "clear",
            "voice_en": "",
            "voice_hi": "",
            "risk_score": 8,
            "accident_active": False,
            "grade_role": self.grade_role,
            "local_vehicle": None,
            "peer_vehicle": None,
        }

    @staticmethod
    def _vp_to_dict(vp: Optional[VehiclePresence]) -> Optional[Dict[str, Any]]:
        if vp is None:
            return None
        return {
            "unit_id": vp.unit_id,
            "track_id": vp.track_id,
            "vehicle_class": vp.vehicle_class,
            "is_heavy": vp.is_heavy,
            "speed_kmh": vp.speed_kmh,
            "is_overspeed": vp.is_overspeed,
            "sensor_mode": vp.sensor_mode,
        }
