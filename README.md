# Curve Guard — Blind-Curve Warning, Passing Guidance & Incident Detection System

Software Proof of Concept for the **IIT Madras CoERS Road Safety Hackathon 2027**.

---

## 1. Theme and Problem

**Theme:** Theme 01 — Safer Speeds on Rural Roads and Highways.

On narrow rural roads, hill ghats, and mountain hairpins, drivers cannot see oncoming traffic around sharp blind curves. Passive painted signboards and roadside convex mirrors fail at night, disappear in fog or heavy rain, and give no live information about whether a vehicle is approaching, over-speeding, or stuck inside the bend.

This leads to three recurring hazards:
- **Over-speeding into blind bends:** Drivers enter curves above safe speeds and meet oncoming traffic with too little time to react (over-speeding accounted for 68.1% of road deaths in India in 2023; MoRTH).
- **Single-lane hill right-of-way confusion:** On steep narrow roads, downhill drivers do not know when an uphill vehicle is climbing around the bend, creating risky mid-curve stops or reversals.
- **Unnoticed breakdowns or crashes inside curves:** A vehicle that stalls or goes off the road inside a blind curve causes secondary crashes and delays emergency help in low-signal hill areas.

---

## 2. Solution Overview

**Curve Guard** is a decentralized blind-curve warning concept built around two roadside units (**Unit A** and **Unit B**) placed before both ends of a curve that communicate directly without needing internet access.

**This PoC is a completely software-based demonstration of the concept.** It proves the end-to-end detection, speed estimation, peer-to-peer communication, warning logic, accident watchdog, and data logging pipeline.

**What it does:**
- Detects approaching vehicles, classifies them (car, truck, bus, motorcycle), and estimates approach speed.
- Triggers clear icon-based LED warnings and short local-language (English/Hindi) voice alerts when a vehicle over-speeds (>40 km/h) or when traffic approaches from the opposite side.
- Guides passing priority on narrow hill curves so downhill drivers yield before the bend while uphill vehicles climb safely.
- Tracks whether each vehicle entering one end of the bend exits the other end; if it fails to exit within the transit window, both LED boards flash `ACCIDENT IN CURVE — STOP` to prevent secondary crashes and raise an emergency alert with GPS coordinates for authorities.
- Logs speed, over-speeding, compliance, and incident events in an **iRAD-compatible CSV** format for road safety audits.

**Who uses it:**
- **Road users:** Car, bus, and truck drivers (via visual LED boards), plus two-wheeler riders and local pedestrians (via local-language voice warnings).
- **Road & safety agencies:** State PWD, NHAI, district road safety committees, hill-district administrations, and highway patrol / traffic police.

---

## 3. How It Works

### Software PoC Architecture

To keep the software prototype close to real-world behavior, the codebase separates the **independent roadside nodes** from the **PoC test harness**:

```text
  +-------------------------------------------------------------------+
  |  PoC TEST HARNESS ONLY (Excluded from real-world deployment)      |
  |  scenario_engine.py (:8001)                                       |
  |  - Streams simulated Cam A & Cam B feeds from 4 static road clips |
  |  - Syncs the 2D top-down curve view with real speeds from nodes   |
  +-----------------+---------------------------------+---------------+
                    | Raw camera frames               | Raw camera frames
                    v                                 v
  +---------------------------+     Peer-to-Peer    +---------------------------+
  |     nodes/unit_a.py       | <=== UDP Local ===> |     nodes/unit_b.py       |
  |  (Independent Edge Node)  |    (5001 <-> 5002)  |  (Independent Edge Node)  |
  |  - YOLOv8n + ROI mask     |  APPROACH / EXIT /  |  - YOLOv8n + ROI mask     |
  |  - (cx, y2) tripwires     |  ACCIDENT packets   |  - (cx, y2) tripwires     |
  |  - Local decision_engine  |                     |  - Local decision_engine  |
  +-------------+-------------+                     +-------------+-------------+
                | Annotated video + LED state                     |
                +-----------------------+-------------------------+
                                        v
                      +-----------------------------------+
                      |    dashboard/server.py (:8000)    |
                      |  - Dual live camera + LED boards  |
                      |  - 2D sharp curve visualizer      |
                      |  - 5 one-shot scenarios + Fog/CSV |
                      +-----------------------------------+
```

**Transparency notes on this software PoC:**
- **Independent edge processes:** `nodes/unit_a.py` and `nodes/unit_b.py` run as two separate OS processes. They do not know which scenario is active; they read raw camera frames, run **Ultralytics YOLOv8n**, estimate speed across calibrated virtual tripwires using each vehicle's bottom-center tire contact point `(cx, y2)`, exchange packets directly over local UDP sockets, and compute their own LED and alert states.
- **AI-generated test footage:** The 4 static mountain-road video pairs (`sample_videos/cam_a_1.mp4`, `cam_b_1.mp4`, `cam_a_2.mp4`, `cam_b_2.mp4`) were generated using AI (Google Flow / Veo) specifically to safely test over-speeding, hill passing conflicts, and curve accidents without staging dangerous road tests.
- **PoC-only visualizer:** `scenario_engine.py` and the center **2D Top-Down Hairpin View** exist solely to help reviewers visualize vehicle movement inside the blind curve during this demonstration. They are not part of the final field system.

### Bridging This Software PoC to Real-World Field Deployment

While no physical hardware is submitted in this PoC, the software modules are structured so each layer swaps directly to field components:

| Function | In This Software PoC | In Real-World Deployment |
|---|---|---|
| **Vehicle & Speed Sensing** | Static test clips + YOLOv8n + virtual tripwires (`core/tracker.py`) + Fog/Radar fallback toggle | **24 GHz mmWave/Doppler radar** (primary all-weather speed and presence sensor) paired with a low-light roadside camera for daytime/clear-night classification |
| **Node-to-Node Communication** | Local peer-to-peer UDP sockets (`UDPTransport` on ports 5001/5002) | **Sub-GHz LoRa (IN865 MHz, 865–867 MHz)** using the 18-byte binary packet interface stubbed in `LoRaSerialTransport` (`core/transport.py`), with a compact solar apex relay where rock walls block line-of-sight |
| **Driver Warnings** | On-screen Virtual LED boards + browser EN/Hindi speech | Outdoor high-brightness icon LED signboards, amber/red strobes, and directional local-language speakers for two-wheelers and pedestrians |
| **Power Supply** | Local computer | Off-grid solar panel + MPPT controller + LiFePO4 battery with radar-triggered wake-up for displays |
| **Authority Alerts & Data** | Dashboard alert strip + `Export iRAD CSV` | Optional low-bandwidth 4G/NB-IoT uplink on one unit for emergency missing-vehicle GPS alerts and periodic iRAD-compatible analytics uploads |

---

## 4. Setup and Run

The PoC runs **100% offline on CPU** once Python dependencies are installed (`models/yolov8n.pt` and all 4 sample videos are bundled inside the archive).

- **Verified environment:** Python `3.13.17` on Windows 11 (CPU-only). Compatible with Python `3.10+` on Windows, macOS, and Linux.
- **Local ports used:** `8000` (dashboard), `8001` (scenario feed server), `5001` & `5002` (Unit A / Unit B UDP).

### Option A — Windows (One-Click)

Double-click **`START_DEMO.bat`**. It creates `.venv`, installs `requirements.txt`, launches all 4 processes (`scenario_engine.py`, `dashboard/server.py`, `nodes/unit_a.py`, `nodes/unit_b.py`), and opens `http://localhost:8000`.

Or run manually in **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_demo.py
```

### Option B — macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 run_demo.py
```

### Option C — Linux (Ubuntu / Debian)

```bash
# Install OpenCV runtime libraries if not already present:
# sudo apt-get update && sudo apt-get install -y python3-venv libgl1 libglib2.0-0

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python3 run_demo.py
```

### Using the Dashboard (`http://localhost:8000`)

Once the browser opens, click any of the **5 one-shot scenarios** in the top bar (each run randomizes vehicle order/direction; click **Replay** to re-run with fresh randomization):
1. **`1. No System (Crash)`** — Curve Guard turned OFF; over-speeding vehicle enters the blind curve and collides on the 2D map.
2. **`2. Normal Safe`** — System ON; both vehicles approach safely below 40 km/h and clear the curve.
3. **`3. Over-Speeding`** — One random vehicle approaches above 40 km/h; LED board flashes `OVER-SPEEDING — SLOW DOWN`, vehicle decelerates below 40 km/h, and compliance is logged.
4. **`4. Uphill / Downhill`** — Random uphill/downhill assignment; downhill vehicle yields at the passing bay while the uphill vehicle climbs through.
5. **`5. Curve Accident`** — Vehicle enters the curve and does not exit the opposite camera; both LEDs flash `ACCIDENT IN CURVE — STOP`, oncoming traffic halts safely, and an Authority Alert with GPS fires.

Use **`Fog / Radar`** at any time to test dense-fog optical blind-out with emulated 24 GHz radar continuity, and **`Export iRAD CSV`** to download the recorded session log. Press `Ctrl+C` in the terminal to stop all 4 processes cleanly.

### Optional: Re-run Calibration & Headless Benchmark

```bash
python calibrate_videos.py
python test_metrics.py
```

---

## 5. Data and Software Components

### Bundled Datasets & Models
- **Detection model:** `models/yolov8n.pt` (6.25 MB, Ultralytics YOLOv8n pretrained on COCO; filtered to `car`, `motorcycle`, `bus`, `truck`).
- **Sample video pairs (`sample_videos/`):**
  - **Set 1:** `cam_a_1.mp4` (truck approaches, car exits) + `cam_b_1.mp4` (car approaches, truck exits).
  - **Set 2:** `cam_a_2.mp4` (car approaches, truck exits) + `cam_b_2.mp4` (truck approaches, car exits).
- **Calibration & benchmark files:** `config.json` (virtual tripwire coordinates, ROI masks, timers) and `benchmark_results.json`.

### Software Stack (`requirements.txt`)
- Python 3.10+ (`ultralytics`, `opencv-python`, `numpy`, `fastapi`, `uvicorn`, `requests`, `pydantic`).
- Frontend: Vanilla HTML5, CSS3, SVG, JavaScript, and browser Web Speech API (English/Hindi alerts).
- **PoC software cost:** ₹0 (built entirely on open-source Python packages and offline pretrained weights).

### Sources & Credits
- Road safety statistics: MoRTH *Road Accidents in India 2022 & 2023*, NCRB 2024, and Hackathon Theme 01 brief.
- Open-source tools: Ultralytics YOLOv8, OpenCV, FastAPI, Uvicorn.
- Synthetic test clips: Generated using Google Flow (Veo) strictly for safe blind-curve PoC validation.

---

## 6. Results and Where It Fails

### Automated Headless Benchmark (`python test_metrics.py`)

Tested on CPU-only Windows 11 (`Python 3.13.17`, `yolov8n.pt`, `imgsz=448`, full output saved in `benchmark_results.json`):

| Clip | Processing FPS | Avg YOLO Inference | Tripwire Span | 1.0× Safe Speed | Fast-Forward Over-Speed | Rear Exit (`VEHICLE_EXIT`) |
|---|---:|---:|---:|---|---|---|
| `cam_a_1.mp4` | 40.44 FPS | 22.07 ms | 11.2 m | `truck` • 26.3 km/h | 57.9 km/h (2.2×) | Detected |
| `cam_b_1.mp4` | 40.51 FPS | 22.07 ms | 8.0 m | `car` • 35.8 km/h | 59.0 km/h (1.65×) | Detected |
| `cam_a_2.mp4` | 41.57 FPS | 21.46 ms | 11.2 m | `car` • 31.1 km/h | 51.3 km/h (1.65×) | Detected |
| `cam_b_2.mp4` | 41.21 FPS | 21.63 ms | 8.0 m | `truck` • 19.5 km/h | 53.7 km/h (2.75×) | Detected |

- **Peer-to-Peer UDP Latency (30/30 TX/ACK):** **0.294 ms avg** (min 0.178 ms, max 0.467 ms).
- **LoRa IN865 Binary Frame Check:** Verified **18-byte** packed frame with CRC-16/CCITT (~28.4 ms estimated Time-on-Air at SF7 / BW 250 kHz).
- **Logic Checks:** Uphill/Downhill priority (`PROCEED — UPHILL PRIORITY` / `YIELD — UPHILL TRUCK`), missing-vehicle accident alert on both LED boards, and Authority Emergency Alert (`EMG-SAP-GHAT-04-A-002`, GPS `20.5796, 73.7481`) all verified.
- **Overall Automated Suite:** **17 / 17 PASS**. *(Note: Missing-vehicle watchdog is demo-scaled to 7.8s in `config.json` to keep live testing fast; real curves use 45–60s.)*

### Where This Software PoC Fails (Honest Limitations)

1. **Night glare, heavy rain, and thick fog (optical camera limit):** Standard RGB cameras get washed out by oncoming high-beam headlights at night and lose tracking in dense fog or heavy rain. In this PoC, radar continuity is emulated via the `Fog / Radar` toggle; field deployment requires real **24 GHz radar** as the primary sensor.
2. **Camera angle and pole vibration drift:** Virtual tripwire speed estimation relies on fixed perspective calibration (`tripwire_distance_m`). Even minor pole tilt or wind vibration on rural roads introduces ~8–12% speed error, which is why field velocity must come from Doppler radar rather than monocular video alone.
3. **Dense convoys and occluded two-wheelers:** On busy rural roads, motorcycles tailgating behind trucks can be hidden in camera view, and multi-vehicle platoons make strict 1-to-1 entry/exit matching harder. Field units need radar target clustering plus conservative timeouts (45–60s) to avoid nuisance alerts.
4. **Vehicles stopping intentionally inside a curve:** Tourists stopping at a scenic bend for photos or turning into an unmarked village track can trigger false missing-vehicle alerts. Field installations should avoid bends with side turn-offs and add a verification buffer before escalating to police dispatch.
5. **Severe rock overhangs blocking radio signal:** Steep granite hairpins can block direct RF links between poles, requiring an optional solar apex relay at the bend crest.

---

## 7. Demo and Pitch Links

- **Demo Video (under 2 minutes):** `https://drive.google.com/file/d/1C86isUlfCaCIsnonqlKgq8CBh8_BeRM3/view`
- **Pitch Deck (PDF):** `https://drive.google.com/file/d/1XFo23LgwThi9SvVaST_QQ-dwlDBXfn9T/view?usp=drive_link`
- **Idea Submission Document:** `https://drive.google.com/file/d/12MxK44m9qS86uwjCH7KHNEWRQi6L8dOa/view?usp=drive_link`

---

## 8. Team

| Name | Contribution |
|---|---|
| **Meet Patel** | Document editing, demo video editing, data collection, and AI model training |
| **Alok Yadav** | Pitch deck editing, content finalization, AI video data generation, and sensor and hardware research |
| **Harish Kumawat** | PoC development and PoC README editing |
