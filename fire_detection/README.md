# Fire & Smoke Detection Module

Detects open flames and smoke in monitored industrial spaces.

## Features
- Dynamic class inspection: automatically maps model classes for `fire` and `smoke`.
- Generates **CRITICAL** severity alerts for fire and **HIGH** severity alerts for smoke.
- Multi-frame temporal confirmation eliminates transient false positives from flickering lights.
- Graceful initialization: if `fire_detection/best.pt` is not yet present, the detector logs a notification and remains dormant without crashing the pipeline.
- Central logging to `events/safety_events.db` (SQLite) and `events/events.csv`.
- Evidence snapshots saved to `events/evidence/fire/`.

## Model Setup
- Expected model path: `fire_detection/best.pt`.
- Expected classes: `fire`, `smoke` (or `flame`, `smoke`).
- Note: If no model is found, the detector remains inactive until `best.pt` is placed in this directory.

## Configuration Options (`config.json` -> `thresholds`)
- `fire_confidence_threshold`: Minimum detection confidence (default: `0.40`).
- `fire_consecutive_frames`: Consecutive frames required before alert triggers (default: `3`).
- `fire_cooldown_seconds`: Alert cooldown period (default: `5.0`).

## Standalone Execution
```bash
python fire_detection/detector.py video.mp4
```
