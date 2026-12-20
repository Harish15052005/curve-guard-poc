"""
Curve Guard — Minimal Single-Screen Dashboard Server (FastAPI).

Aggregates:
- Live annotated MJPEG camera frames & LED states from independent Unit A & Unit B nodes
- Live 2D Top-Down Hairpin world state from `scenario_engine.py` (:8001)
- Proxies scenario trigger / replay / fog toggles to `scenario_engine.py`
- Exports MoRTH iRAD-compatible incident CSV logs (`/api/export/irad.csv`)
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import cv2
import numpy as np
import requests
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

CONFIG_PATH = ROOT_DIR / "config.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_config() -> Dict[str, Any]:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


CONFIG = load_config()
SITE = CONFIG["site"]
NET = CONFIG["network"]
SCENARIO_BASE = f"http://{NET['host']}:{NET.get('scenario_engine_port', 8001)}"


def _make_placeholder_jpeg(label: str) -> bytes:
    img = np.full((360, 640, 3), (14, 19, 30), dtype=np.uint8)
    cv2.rectangle(img, (16, 16), (624, 344), (36, 48, 70), 1)
    cv2.putText(img, label, (255, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (190, 210, 235), 2, cv2.LINE_AA)
    cv2.putText(img, "Connecting to edge unit...", (205, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (115, 138, 168), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class DashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frames: Dict[str, bytes] = {
            "unit_a": _make_placeholder_jpeg("CAM A"),
            "unit_b": _make_placeholder_jpeg("CAM B"),
        }
        self.frame_seq: Dict[str, int] = {"unit_a": 0, "unit_b": 0}
        self.telemetry: Dict[str, Optional[Dict[str, Any]]] = {"unit_a": None, "unit_b": None}
        self.world_cache: Dict[str, Any] = {}

        # Deduplicated iRAD event log + active authority alert
        self.irad_events: List[Dict[str, Any]] = []
        self._seen_det_keys: set[str] = set()
        self._seen_alert_ids: set[str] = set()
        self.active_authority_alert: Optional[Dict[str, Any]] = None
        self.overspeed_total: int = 0
        self.vehicles_measured: int = 0

        self._sess = requests.Session()
        self._poller = threading.Thread(target=self._poll_world_loop, name="world-poll", daemon=True)
        self._poller.start()

    def _poll_world_loop(self) -> None:
        while True:
            try:
                r = self._sess.get(f"{SCENARIO_BASE}/api/world_state", timeout=0.35)
                if r.status_code == 200:
                    data = r.json()
                    with self.lock:
                        self.world_cache = data
            except requests.RequestException:
                pass
            time.sleep(0.05)

    def clear_active_alert(self) -> None:
        with self.lock:
            self.active_authority_alert = None

    def update_frame(self, unit_id: str, jpeg_bytes: bytes) -> None:
        with self.lock:
            self.frames[unit_id] = jpeg_bytes
            self.frame_seq[unit_id] = self.frame_seq.get(unit_id, 0) + 1

    def update_telemetry(self, unit_id: str, data: Dict[str, Any]) -> None:
        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock:
            self.telemetry[unit_id] = data

            for det in data.get("recent_detections", []):
                key = f"{det['unit_id']}-{det['track_id']}-{det['ts']}"
                if key not in self._seen_det_keys:
                    self._seen_det_keys.add(key)
                    self.vehicles_measured += 1
                    is_over = bool(det.get("is_overspeed", False))
                    if is_over:
                        self.overspeed_total += 1
                    self.irad_events.append(
                        {
                            "event_id": f"EVT-{len(self.irad_events) + 1:04d}",
                            "timestamp_utc": now_iso,
                            "curve_id": SITE["curve_id"],
                            "site_name": SITE["name"],
                            "highway": SITE["highway"],
                            "gps_lat": SITE["gps"]["lat"],
                            "gps_lon": SITE["gps"]["lon"],
                            "event_type": "OVERSPEED_VIOLATION" if is_over else "VEHICLE_PASS",
                            "unit_id": det["unit_id"],
                            "vehicle_class": det["vehicle_class"],
                            "speed_kmh": det["speed_kmh"],
                            "safe_limit_kmh": SITE["safe_speed_kmh"],
                            "grade_role": data.get("grade_role", "flat"),
                            "sensor_mode": det.get("sensor_mode", "OPTICAL_AI"),
                            "severity": "HIGH" if is_over else "INFO",
                            "notes": (
                                f"Exceeded {SITE['safe_speed_kmh']} km/h curve limit"
                                if is_over
                                else "Within safe curve limit"
                            ),
                        }
                    )

            for alert in data.get("authority_alerts", []):
                aid = alert.get("alert_id")
                if aid and aid not in self._seen_alert_ids:
                    self._seen_alert_ids.add(aid)
                    self.active_authority_alert = alert
                    self.irad_events.append(
                        {
                            "event_id": aid,
                            "timestamp_utc": alert.get("timestamp_utc", now_iso),
                            "curve_id": alert.get("curve_id", SITE["curve_id"]),
                            "site_name": alert.get("site_name", SITE["name"]),
                            "highway": SITE["highway"],
                            "gps_lat": alert.get("gps_lat", SITE["gps"]["lat"]),
                            "gps_lon": alert.get("gps_lon", SITE["gps"]["lon"]),
                            "event_type": "CURVE_ACCIDENT_EMERGENCY",
                            "unit_id": unit_id,
                            "vehicle_class": alert.get("vehicle_class", "vehicle"),
                            "speed_kmh": 0.0,
                            "safe_limit_kmh": SITE["safe_speed_kmh"],
                            "grade_role": data.get("grade_role", "flat"),
                            "sensor_mode": data.get("sensor_mode", "OPTICAL_AI"),
                            "severity": "CRITICAL",
                            "notes": alert.get("message", "Missing vehicle accident alert"),
                        }
                    )

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            ua = self.telemetry.get("unit_a")
            ub = self.telemetry.get("unit_b")
            world = dict(self.world_cache)
            now_t = time.time()

            ua_online = bool(ua and (now_t - float(ua.get("updated_at", 0))) < 5.0)
            ub_online = bool(ub and (now_t - float(ub.get("updated_at", 0))) < 5.0)

            ra = int(ua["decision"]["risk_score"]) if ua and ua.get("decision") else 8
            rb = int(ub["decision"]["risk_score"]) if ub and ub.get("decision") else 8
            risk_score = max(ra, rb)
            if world.get("crash_marker"):
                risk_score = 100
            elif world.get("fog_mode"):
                risk_score = min(100, risk_score + 5)

            # Active authority alert only shown when system is ON and alert active for current run
            alert = self.active_authority_alert
            if world.get("scenario_id") != 5 and not (
                (ua and ua.get("decision", {}).get("accident_active"))
                or (ub and ub.get("decision", {}).get("accident_active"))
            ):
                alert = None

            return {
                "site": SITE,
                "world": world,
                "nodes": {
                    "unit_a": {"online": ua_online, "data": ua},
                    "unit_b": {"online": ub_online, "data": ub},
                },
                "risk_score": risk_score,
                "authority_alert": alert,
                "stats": {
                    "overspeed_count": self.overspeed_total,
                    "vehicles_measured": self.vehicles_measured,
                    "compliance_events": world.get("compliance_events", 0),
                    "compliance_passed": world.get("compliance_passed", 0),
                    "irad_rows": len(self.irad_events),
                },
            }


STATE = DashboardState()
app = FastAPI(title="Curve Guard Dashboard")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class ScenarioTriggerReq(BaseModel):
    scenario_id: int
    variant: Optional[str] = None


class FogToggleReq(BaseModel):
    fog_mode: bool


class SeedReq(BaseModel):
    seed: int


class VariantReq(BaseModel):
    variant: Optional[str] = None


@app.post("/api/seed")
async def set_seed(req: SeedReq) -> JSONResponse:
    try:
        r = requests.post(
            f"{SCENARIO_BASE}/api/seed",
            json={"seed": req.seed},
            timeout=1.5,
        )
        return JSONResponse(r.json(), status_code=r.status_code)
    except requests.RequestException as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


@app.post("/api/next_variant")
async def set_next_variant(req: VariantReq) -> JSONResponse:
    try:
        r = requests.post(
            f"{SCENARIO_BASE}/api/next_variant",
            json={"variant": req.variant},
            timeout=1.5,
        )
        return JSONResponse(r.json(), status_code=r.status_code)
    except requests.RequestException as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


@app.post("/api/reset")
async def reset_system() -> JSONResponse:
    STATE.clear_active_alert()
    try:
        r = requests.post(f"{SCENARIO_BASE}/api/reset", timeout=2.0)
        return JSONResponse(r.json(), status_code=r.status_code)
    except requests.RequestException as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "curve_id": SITE["curve_id"]}


@app.post("/api/frame/{unit_id}")
async def ingest_frame(unit_id: str, request: Request) -> JSONResponse:
    if unit_id not in ("unit_a", "unit_b"):
        return JSONResponse({"error": "invalid unit_id"}, status_code=400)
    body = await request.body()
    if body:
        STATE.update_frame(unit_id, body)
    return JSONResponse({"ok": True})


@app.post("/api/telemetry/{unit_id}")
async def ingest_telemetry(unit_id: str, request: Request) -> JSONResponse:
    if unit_id not in ("unit_a", "unit_b"):
        return JSONResponse({"error": "invalid unit_id"}, status_code=400)
    payload = await request.json()
    STATE.update_telemetry(unit_id, payload)
    return JSONResponse({"ok": True})


@app.get("/api/state")
async def get_state() -> JSONResponse:
    return JSONResponse(STATE.get_snapshot())


@app.post("/api/scenario")
async def trigger_scenario(req: ScenarioTriggerReq) -> JSONResponse:
    STATE.clear_active_alert()
    try:
        payload: Dict[str, Any] = {"scenario_id": req.scenario_id}
        if req.variant:
            payload["variant"] = req.variant
        r = requests.post(
            f"{SCENARIO_BASE}/api/trigger",
            json=payload,
            timeout=2.0,
        )
        return JSONResponse(r.json(), status_code=r.status_code)
    except requests.RequestException as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


@app.post("/api/fog")
async def toggle_fog(req: FogToggleReq) -> JSONResponse:
    try:
        r = requests.post(
            f"{SCENARIO_BASE}/api/fog",
            json={"fog_mode": req.fog_mode},
            timeout=1.5,
        )
        return JSONResponse(r.json(), status_code=r.status_code)
    except requests.RequestException as exc:
        return JSONResponse({"error": str(exc)}, status_code=503)


@app.get("/video/{unit_id}")
async def stream_video(unit_id: str) -> StreamingResponse:
    if unit_id not in ("unit_a", "unit_b"):
        return Response(status_code=404)  # type: ignore[return-value]

    async def frame_generator():
        last_seq = -1
        while True:
            with STATE.lock:
                seq = STATE.frame_seq.get(unit_id, 0)
                jpg = STATE.frames.get(unit_id, b"")
            if jpg and seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\nCache-Control: no-cache\r\n\r\n" + jpg + b"\r\n"
            elif last_seq == -1 and jpg:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            await asyncio.sleep(0.033)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/api/export/irad.csv")
async def export_irad_csv() -> PlainTextResponse:
    fieldnames = [
        "event_id",
        "timestamp_utc",
        "curve_id",
        "site_name",
        "highway",
        "gps_lat",
        "gps_lon",
        "event_type",
        "unit_id",
        "vehicle_class",
        "speed_kmh",
        "safe_limit_kmh",
        "grade_role",
        "sensor_mode",
        "severity",
        "notes",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    with STATE.lock:
        rows = list(STATE.irad_events)
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})

    filename = f"curve_guard_irad_{SITE['curve_id']}.csv"
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    uvicorn.run(
        app,
        host=str(NET.get("dashboard_host", "127.0.0.1")),
        port=int(NET.get("dashboard_port", 8000)),
        log_level="warning",
    )
