"""
Configuration and model path resolver for Eating Detection module.
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config

DEFAULT_EATING_CONFIG = {
    "confidence_threshold": 0.45,
    "consecutive_frames": 3,
    "cooldown_seconds": 8.0,
    "target_keywords": ["food", "drink", "eating", "beverage", "snack"],
}

def get_eating_model_path(config=None):
    """
    Resolves the eating detection model path.
    Checks config, then standard locations:
    1. eating_detection/eating.pt
    2. eating_detection/Eatingfood.pt
    3. eating.pt
    """
    thresholds = (config or {}).get("thresholds", {})
    configured_path = thresholds.get("eating_model_path")
    if configured_path and os.path.exists(configured_path):
        return os.path.abspath(configured_path)

    base_dir = os.path.dirname(__file__)
    candidates = [
        os.path.join(base_dir, "eating.pt"),
        os.path.join(base_dir, "Eatingfood.pt"),
        os.path.join(base_dir, "..", "eating.pt"),
        os.path.join(base_dir, "..", "Eatingfood.pt"),
    ]

    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    return os.path.abspath(os.path.join(base_dir, "eating.pt"))
