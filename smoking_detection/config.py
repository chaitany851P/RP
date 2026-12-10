"""
Configuration and model path resolver for Smoking Detection module.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config

DEFAULT_SMOKING_CONFIG = {
    "confidence_threshold": 0.45,
    "consecutive_frames": 3,
    "cooldown_seconds": 8.0,
}

def get_smoking_model_path(config=None):
    """
    Resolves the smoking detection model path.
    Prioritizes dedicated smoking-nosmoking classifier, then object detectors.
    """
    thresholds = (config or {}).get("thresholds", {})
    configured_path = thresholds.get("smoking_model_path")
    if configured_path and os.path.exists(configured_path):
        return os.path.abspath(configured_path)

    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(base_dir, "smoking-nosmoking.pt"),
        os.path.join(base_dir, "smoking.pt"),
        os.path.join(base_dir, "..", "smoking-nosmoking.pt"),
        os.path.join(base_dir, "..", "unsafe_posture", "posture_best.pt"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(os.path.join(base_dir, "smoking-nosmoking.pt"))
