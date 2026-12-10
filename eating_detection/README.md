# Eating & Unsafe Consumption Detection

Detects workers eating or consuming food/beverages in restricted industrial zones.

## Features
- Dynamically discovers target classes from the model (`food`, `drink`, etc.).
- Multi-frame temporal confirmation ensures momentary false positives do not fire alerts.
- Configurable cooldown prevents alert spamming.
- Saves annotated evidence snapshots to `events/evidence/eating/`.
- Logs events to `events/safety_events.db` (SQLite) and `events/events.csv`.

## Model Setup
- Model file: `eating_detection/eating.pt` (or `eating_detection/Eatingfood.pt`).
- Classes detected by model: `drink`, `food`, `person`.

## Configuration Options (`config.json` -> `thresholds`)
- `eating_confidence_threshold`: Minimum confidence required to consider a detection (default: `0.45`).
- `eating_consecutive_frames`: Number of consecutive frames needed before alert triggers (default: `3`).
- `eating_cooldown_seconds`: Cooldown duration between consecutive alerts (default: `8.0`).

## Standalone Execution
```bash
python eating_detection/detector.py video.mp4
```
