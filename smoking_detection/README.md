# Smoking Detection Module

Detects active smoking violations in monitored and restricted industrial environments.

## Features
- Dynamic class discovery: auto-identifies positive smoking classes while excluding negative classes (`notsmoking`, etc.).
- Multi-frame temporal confirmation eliminates transient flickering.
- Configurable cooldown prevents alert spamming.
- Logs events to `events/safety_events.db` (SQLite) and `events/events.csv`.
- Evidence snapshots saved to `events/evidence/smoking/`.

## Model Setup
- Model file: `smoking_detection/smoking.pt` (or `smoking_detection/smoking-nosmoking.pt`).
- Classes detected by model: `notsmoking`, `smoking`.

## Configuration Options (`config.json` -> `thresholds`)
- `smoking_confidence_threshold`: Minimum confidence required for a detection (default: `0.45`).
- `smoking_consecutive_frames`: Consecutive frames required to confirm violation (default: `3`).
- `smoking_cooldown_seconds`: Cooldown period between consecutive alerts (default: `8.0`).

## Standalone Execution
```bash
python smoking_detection/detector.py video.mp4
```
