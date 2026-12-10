"""
Configuration and model path resolver for Fire & Smoke Detection module.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config

DEFAULT_FIRE_CONFIG = {
    "confidence_threshold": 0.40,
    "consecutive_frames": 3,
    "cooldown_seconds": 5.0,
}

def get_fire_model_path(config=None):
    """
    Resolves the fire detection model path.
    Checks config, then:
    1. fire_detection/best.pt
    2. best.pt
    """
    thresholds = (config or {}).get("thresholds", {})
    configured_path = thresholds.get("fire_model_path")
    if configured_path and os.path.exists(configured_path):
        return os.path.abspath(configured_path)

    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(base_dir, "fire_smoke_best.pt"),
        os.path.join(base_dir, "best.pt"),
        os.path.join(base_dir, "..", "fire_smoke_best.pt"),
        os.path.join(base_dir, "..", "best.pt"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(os.path.join(base_dir, "fire_smoke_best.pt"))
