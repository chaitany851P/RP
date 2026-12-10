"""
Configuration and model path resolver for Mobile Phone Detection module.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config

DEFAULT_MOBILE_CONFIG = {
    "confidence_threshold": 0.45,
    "consecutive_frames": 3,
    "cooldown_seconds": 8.0,
}

def get_mobile_model_path(config=None):
    """
    Resolves the mobile detection model path.
    Checks config, then standard locations:
    1. mobile_detection/mobile_detection.pt
    2. mobile_detection/mobile_using_model.pt
    3. mobile_detection.pt
    """
    thresholds = (config or {}).get("thresholds", {})
    configured_path = thresholds.get("mobile_model_path")
    if configured_path and os.path.exists(configured_path):
        return os.path.abspath(configured_path)

    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(base_dir, "mobile_detection.pt"),
        os.path.join(base_dir, "mobile_using_model.pt"),
        os.path.join(base_dir, "..", "mobile_detection.pt"),
        os.path.join(base_dir, "..", "mobile_using_model.pt"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(os.path.join(base_dir, "mobile_detection.pt"))
