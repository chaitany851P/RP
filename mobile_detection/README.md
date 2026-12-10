# Mobile Phone & Distraction Detection Module

Detects mobile phone presence and usage in monitored/restricted industrial work zones.

## Features
- Dynamic class discovery: auto-identifies phone presence (`cellphone`) and active usage (`using_cellphone`) while ignoring negative classes (`not_using`).
- Does not falsely claim "phone usage" if only phone presence is detected.
- Multi-frame temporal confirmation eliminates transient detection flickers.
- Cooldown prevents alert spam.
- Saves annotated evidence snapshots to `events/evidence/mobile/`.
- Logs events to `events/safety_events.db` (SQLite) and `events/events.csv`.

## Model Setup
- Model file: `mobile_detection/mobile_detection.pt` (or `mobile_detection/mobile_using_model.pt`).
- Classes detected by model: `cellphone`, `not_using`, `using_cellphone`.

## Configuration Options (`config.json` -> `thresholds`)
- `mobile_confidence_threshold`: Minimum confidence required for a detection (default: `0.45`).
- `mobile_consecutive_frames`: Consecutive frames required before alert triggers (default: `3`).
- `mobile_cooldown_seconds`: Cooldown duration between alerts (default: `8.0`).

## Standalone Execution
```bash
python mobile_detection/detector.py video.mp4
```
