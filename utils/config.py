"""
Configuration Manager for Industrial Safety Detection System.
Loads and saves config.json, provides sensible defaults, and validates zones and thresholds.
"""

import os
import json

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.json")

DEFAULT_CONFIG = {
    "thresholds": {
        "zone_grace_frames": 4,
        "loitering_seconds": 6.0,
        "proximity_seconds": 5.0,
        "alert_cooldown_seconds": 8.0,
        "fall_confirmation_frames": 5,
        "fall_aspect_ratio": 1.35,
        "posture_confirmation_frames": 5,
        "spine_bend_angle_threshold": 45.0,
        "knee_angle_threshold": 100.0,
        "lost_track_grace_frames": 30,
        "confidence_threshold": 0.35,
        "loitering_max_dispersion_px": 250.0,
        "eating_confidence_threshold": 0.45,
        "eating_consecutive_frames": 3,
        "eating_cooldown_seconds": 8.0,
        "smoking_confidence_threshold": 0.45,
        "smoking_consecutive_frames": 3,
        "smoking_cooldown_seconds": 8.0,
        "mobile_confidence_threshold": 0.45,
        "mobile_consecutive_frames": 3,
        "mobile_cooldown_seconds": 8.0,
        "fire_confidence_threshold": 0.40,
        "fire_consecutive_frames": 3,
        "fire_cooldown_seconds": 5.0
    },
    "zones": {
        "DANGER_ZONE_A": {
            "polygon": [[580, 40], [740, 40], [740, 240], [580, 240]],
            "type": "unauthorized_entry",
            "forbidden": ["unauthorized_entry", "fall"],
            "allowed": [],
            "alert_after_seconds": 0,
            "is_machine_zone": False,
            "color": [0, 0, 255]
        },
        "MACHINE_OPERATING_BAY": {
            "polygon": [[880, 0], [1054, 0], [1054, 380], [880, 380]],
            "type": "machine_proximity",
            "forbidden": ["prolonged_exposure", "unsafe_posture", "loitering"],
            "allowed": [],
            "alert_after_seconds": 5,
            "is_machine_zone": True,
            "color": [0, 255, 255]
        },
        "RESTRICTED_WALKWAY": {
            "polygon": [[100, 150], [420, 150], [420, 450], [100, 450]],
            "type": "loitering",
            "forbidden": ["loitering"],
            "allowed": [],
            "alert_after_seconds": 6,
            "is_machine_zone": False,
            "color": [0, 165, 255]
        },
        "FAN": {
            "polygon": [[423, 104], [448, 102], [538, 82], [389, 117]],
            "type": "generic",
            "forbidden": ["fall", "loitering", "unauthorized_entry", "unsafe_posture"],
            "allowed": [],
            "alert_after_seconds": 10,
            "is_machine_zone": True,
            "color": [255, 100, 0]
        }
    }
}


def load_config(path=None):
    """
    Load configuration from path or default config.json.
    If the file doesn't exist, it creates it with DEFAULT_CONFIG.
    """
    cfg_path = path or CONFIG_PATH
    if not os.path.exists(cfg_path):
        save_config(DEFAULT_CONFIG, cfg_path)
        print(f"[Config] config.json not found. Created default config at: {cfg_path}")
        return DEFAULT_CONFIG.copy()

    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        # Ensure thresholds section exists
        if "thresholds" not in cfg:
            cfg["thresholds"] = DEFAULT_CONFIG["thresholds"].copy()
        else:
            for k, v in DEFAULT_CONFIG["thresholds"].items():
                if k not in cfg["thresholds"]:
                    cfg["thresholds"][k] = v

        # Ensure zones section exists
        if "zones" not in cfg:
            cfg["zones"] = {}

        return cfg
    except Exception as e:
        print(f"[Config] Error loading {cfg_path}: {e}. Falling back to default config.")
        return DEFAULT_CONFIG.copy()


def save_config(cfg, path=None):
    """Save configuration dictionary to json."""
    cfg_path = path or CONFIG_PATH
    os.makedirs(os.path.dirname(os.path.abspath(cfg_path)), exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
