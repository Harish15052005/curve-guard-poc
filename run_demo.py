"""
Curve Guard — One-Click Multi-Process Demo Launcher.

Spawns four cleanly separated local processes:
  1. `scenario_engine.py`  (PoC Camera Feed Generator & 2D Physics Sync on :8001)
  2. `dashboard/server.py` (Single-Screen Command UI on :8000)
  3. `nodes/unit_a.py`     (Scenario-Blind Edge Node A — UDP :5001)
  4. `nodes/unit_b.py`     (Scenario-Blind Edge Node B — UDP :5002)

Waits until both HTTP endpoints are ready, opens http://localhost:8000 automatically
(unless `--no-browser`), and terminates all child processes cleanly on Ctrl+C.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dependencies(python_exe: str) -> None:
    required = ["cv2", "ultralytics", "fastapi", "uvicorn", "requests", "numpy"]
    missing = [pkg for pkg in required if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"[SETUP] Installing missing packages: {', '.join(missing)} ...")
        subprocess.check_call([python_exe, "-m", "pip", "install", "-r", str(ROOT_DIR / "requirements.txt")])

    weights = ROOT_DIR / "models" / "yolov8n.pt"
    if not weights.exists():
        weights.parent.mkdir(parents=True, exist_ok=True)
        print("[SETUP] Downloading yolov8n.pt into ./models/ for offline execution...")
        subprocess.check_call(
            [python_exe, "-c", "from ultralytics import YOLO; YOLO('models/yolov8n.pt')"],
            cwd=str(ROOT_DIR),
        )

    cfg = load_config()
    needs_cal = any(
        "empty_frame" not in cam
        for cams in cfg.get("video_sets", {}).values()
        for cam in cams.values()
    )
    if needs_cal:
        print("[SETUP] Running calibrate_videos.py to auto-calibrate sample clips...")
        subprocess.check_call([python_exe, str(ROOT_DIR / "calibrate_videos.py")], cwd=str(ROOT_DIR))


def wait_for_http(url: str, timeout_sec: float = 30.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.30)
    return False


def terminate_all(procs: List[subprocess.Popen]) -> None:
    print("\n[LAUNCHER] Shutting down Curve Guard processes...")
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
    deadline = time.time() + 4.0
    for proc in procs:
        remaining = max(0.1, deadline - time.time())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
    print("[LAUNCHER] All processes stopped cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Curve Guard Launcher")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--skip-check", action="store_true", help="Skip dependency/calibration check")
    args = parser.parse_args()

    python_exe = sys.executable
    if not args.skip_check:
        ensure_dependencies(python_exe)

    cfg = load_config()
    net = cfg["network"]
    host = net.get("host", "127.0.0.1")
    dash_port = int(net.get("dashboard_port", 8000))
    sc_port = int(net.get("scenario_engine_port", 8001))

    dash_url = f"http://localhost:{dash_port}"
    dash_health = f"http://{net.get('dashboard_host', '127.0.0.1')}:{dash_port}/api/health"
    sc_health = f"http://{host}:{sc_port}/api/health"

    procs: List[subprocess.Popen] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    def _handle_sig(_signum, _frame):
        terminate_all(procs)
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    try:
        print("=" * 68)
        print("  CURVE GUARD — AI Blind-Curve Safety System (Decentralized P2P)")
        print("=" * 68)

        print(f"[1/4] Starting Scenario Engine & Camera Feed Server (:{sc_port})...")
        procs.append(subprocess.Popen([python_exe, str(ROOT_DIR / "scenario_engine.py")], cwd=str(ROOT_DIR), env=env))
        if not wait_for_http(sc_health, timeout_sec=30.0):
            print("[ERROR] Scenario Engine failed to become ready.")
            terminate_all(procs)
            sys.exit(1)

        print(f"[2/4] Starting Dashboard Server (:{dash_port})...")
        procs.append(subprocess.Popen([python_exe, str(ROOT_DIR / "dashboard" / "server.py")], cwd=str(ROOT_DIR), env=env))
        if not wait_for_http(dash_health, timeout_sec=25.0):
            print("[ERROR] Dashboard Server failed to become ready.")
            terminate_all(procs)
            sys.exit(1)

        print("[3/4] Starting Scenario-Blind Edge Node A (UDP :5001)...")
        procs.append(subprocess.Popen([python_exe, str(ROOT_DIR / "nodes" / "unit_a.py")], cwd=str(ROOT_DIR), env=env))

        print("[4/4] Starting Scenario-Blind Edge Node B (UDP :5002)...")
        procs.append(subprocess.Popen([python_exe, str(ROOT_DIR / "nodes" / "unit_b.py")], cwd=str(ROOT_DIR), env=env))

        print(f"\n[READY] Dashboard live at {dash_url}")
        print("[INFO]  Press Ctrl+C to stop all processes cleanly.\n")

        if not args.no_browser:
            time.sleep(1.5)
            webbrowser.open(dash_url)

        while True:
            for p in procs:
                code = p.poll()
                if code is not None:
                    print(f"[WARN] Child process PID {p.pid} exited with code {code}.")
                    terminate_all(procs)
                    sys.exit(code)
            time.sleep(0.5)

    except KeyboardInterrupt:
        terminate_all(procs)


if __name__ == "__main__":
    main()
