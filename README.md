# Real-Time Unwanted Activity Detection in Industrial Environments

A Computer Vision and Edge AI system designed to detect critical safety violations and unwanted activities in industrial settings using CCTV streams.

## Features & Supported Activities

1. **Unauthorized Zone Entry (High Severity):** Detects workers stepping into prohibited/danger zones using ground foot-point tracking with debounce and cooldown.
2. **Prolonged Machine Proximity (High Severity):** Measures continuous and cumulative dwell time near operating machinery with visual countdown HUD progress bars.
3. **Loitering & Suspicious Roaming (Medium Severity):** Differentiates between normal transit and idling/roaming using trajectory dispersion and dwell thresholds.
4. **Worker Fall / Collapse Detection (High Severity):** Kinematic verification state machine analyzing downward velocity, horizontal spine inclination, bounding box aspect ratio, and post-drop immobility.
5. **Unsafe Body Postures (Medium Severity):** Evaluates all detected workers simultaneously for ergonomic hazards including excessive spinal flexion (> 45°) and deep knee squats (< 100°).
6. **Eating & Unsafe Consumption (Medium Severity):** Detects workers eating/drinking in restricted work areas using custom model (`eating.pt` / `Eatingfood.pt`) with temporal confirmation.
7. **Smoking Detection (High Severity):** Detects active cigarette/vape smoking violations (`smoking.pt` / `smoking-nosmoking.pt`) with multi-frame confirmation.
8. **Mobile Phone Usage / Presence (Medium Severity):** Detects mobile phone holding and active usage (`mobile_detection.pt` / `mobile_using_model.pt`).
9. **Fire & Smoke Detection (Critical / High Severity):** Detects open flames (CRITICAL) and smoke plumes (HIGH) via `fire_detection/fire_smoke_best.pt`.

---

## System Architecture

```
CCTV Input (Webcam / MP4 / RTSP)
       │
       ▼
Single Shared YOLOv8-Pose Model (Keypoints + Boxes in 1 Pass)
       │
       ▼
ByteTrack Multi-Object Association & State Manager
       │
       ▼
Spatial & Temporal Rules Engine (Zones, Dwell, Kinematics, Posture)
       │
       ▼
Centralized Alert & Event Manager
       ├── Live HUD & On-Screen Banners (Severity Color-Coded)
       ├── SQLite Database (`events/safety_events.db`)
       ├── CSV Audit Log (`events/events.csv`)
       └── Evidence Snapshots (`events/evidence/<category>/`)
```

---

## Installation & Requirements

Ensure Python 3.9+ is installed.

```bash
pip install -r requirements.txt
```

Core dependencies:
- `ultralytics>=8.0.0`
- `opencv-python>=4.8.0`
- `numpy>=1.24.0`
- `lapx>=0.5.2`

---

## FINAL DEMONSTRATION

### Exact Command to Run the Pipeline

```bash
python core/pipeline.py video.mp4 output.mp4
```

This processes the video stream, renders safety zones and HUD overlays, writes incident records to SQLite/CSV, saves evidence snapshots, and exports the annotated recording to `output.mp4`.

### How to Demonstrate Each Activity

| Activity | Target Zone / Condition | How to Demonstrate | Output Indicator |
| :--- | :--- | :--- | :--- |
| **1. Unauthorized Entry** | `DANGER_ZONE_A` (type: `unauthorized_entry`) | In `video.mp4`, workers naturally walk into `DANGER_ZONE_A`. The detector evaluates the bottom-center foot point against the polygon and confirms entry after 4 frames. | Red bounding box + `[HIGH] UNAUTHORIZED_ZONE_ENTRY` top banner + snapshot in `events/evidence/unauthorized_entry/`. |
| **2. Machine Proximity** | `MACHINE_OPERATING_BAY` (type: `machine_proximity`) | Provide a short video clip (or webcam feed) where a worker remains inside the machine operating bay for $> 5.0\text{s}$ (or lower `proximity_seconds` to `2.0` in `config.json`). | A live countdown progress bar (`Mach Exp: Xs / Ys`) fills above the bounding box, triggering a `[HIGH] PROLONGED_MACHINE_PROXIMITY` alert. |
| **3. Loitering** | `RESTRICTED_WALKWAY` (type: `loitering`) | Provide a clip where a person lingers inside the corridor polygon for $\ge 6.0\text{s}$ while their trajectory dispersion radius remains confined ($< 250\text{px}$). | Yellow trajectory breadcrumb trail + `[MEDIUM] LOITERING` alert + snapshot in `events/evidence/loitering/`. |
| **4. Fall Detection** | Whole Frame (Spatial Kinematics) | Provide a clip or webcam demonstration where a person drops to the floor. The state machine verifies downward velocity, horizontal body orientation (aspect ratio $> 1.35$ or spine angle $> 55^\circ$), and stillness over $\ge 5$ frames. | Red bounding box + `[HIGH] PERSON FALLEN / UNCONSCIOUS` banner + snapshot in `events/evidence/fall/`. |
| **5. Unsafe Posture** | Whole Frame / Keypoints | Provide a clip or webcam demonstration where an operator bends forward ($> 45^\circ$) or deep-squats ($< 100^\circ$) for $\ge 5$ consecutive frames. All workers in view are evaluated concurrently. | Keypoint skeleton overlay + `[MEDIUM] UNSAFE_POSTURE (Spine Bend XX°)` banner + snapshot in `events/evidence/unsafe_posture/`. |

> **Note on Video Dataset:** The provided sample video (`video.mp4`) only depicts workers walking upright through the scene. It directly demonstrates **Unauthorized Zone Entry**. To demonstrate Falls, Prolonged Proximity, Loitering, and Unsafe Posture on video, short targeted test clips or live webcam input (`python core/pipeline.py 0`) should be used.

### Where Screenshots & Event Logs are Stored

* **SQLite Database:** `events/safety_events.db` (Table: `safety_events`)
* **CSV Audit Log:** `events/events.csv`
* **Evidence Snapshots:** `events/evidence/<category>/`

---

## Standalone Feature Demonstrators

Each detector can also be executed independently:

```bash
# 1. Fall Detection
python fall_detection/fall_detector.py video.mp4

# 2. Loitering Detection
python loitering_detection/loitering_detector.py video.mp4

# 3. Prolonged Machine Exposure
python prolonged_exposure/prolonged_exposure_detector.py video.mp4

# 4. Unauthorized Zone Entry
python unauthorized_entry/unauthorized_entry_detector.py video.mp4

# 5. Unsafe Posture Detection
python unsafe_posture/unsafe_posture_detector.py video.mp4

# 6. Eating Detection
python eating_detection/detector.py video.mp4

# 7. Smoking Detection
python smoking_detection/detector.py video.mp4

# 8. Mobile Phone Detection
python mobile_detection/detector.py video.mp4

# 9. Fire & Smoke Detection
python fire_detection/detector.py video.mp4

# 10. Fallen Machine Part Detection
python fallen_part_detection/detector.py video.mp4

# 11. Machine Configuration Anomaly Detection
python machine_anomaly_detection/detector.py video.mp4
```

---

## Interactive Zone Configuration Tool

To calibrate custom safety zones for a camera angle:

```bash
python zone_setup.py video.mp4
```
- Press **N** to start drawing a new zone.
- Left-click points to draw the polygon.
- Press **ENTER** to finish the zone and assign rules.
- Press **S** to save to `config.json`.

---

## Performance & Hardware Considerations

* **CPU Throughput:** On standard desktop/laptop CPUs, processing 1054×586 video with full YOLO-Pose + ByteTrack achieves **~3.5 to 4.5 FPS** (~220–280 ms per frame).
* **GPU Acceleration:** On an NVIDIA GPU with CUDA/TensorRT, the same single-pass pipeline achieves **35 to 60+ FPS**.
* **Frame Subsampling:** For real-time playback simulation on CPU, frames can be skipped or scaled down to 640×640.

---

## Automated Verification Test Suite

To run all automated system and unit tests:

```bash
python test_all.py
```
