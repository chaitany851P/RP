"""
Fire & Smoke Detection Module for Industrial Safety.
Detects open flames and smoke plumes in monitored factory areas.
Dynamically inspects model class names, applies temporal confirmation,
and generates CRITICAL alerts for fire and HIGH alerts for smoke.
"""

import os
import sys
import cv2
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones, point_in_polygon
from utils.alert import AlertManager, draw_alert, get_render_scales, SEVERITY_CRITICAL, SEVERITY_HIGH

from .config import get_fire_model_path, DEFAULT_FIRE_CONFIG

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class FireDetector:
    def __init__(self, config=None, alert_manager=None, model_path=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.conf_threshold = float(self.thresholds.get("fire_confidence_threshold", DEFAULT_FIRE_CONFIG["confidence_threshold"]))
        self.confirm_frames = int(self.thresholds.get("fire_consecutive_frames", DEFAULT_FIRE_CONFIG["consecutive_frames"]))
        self.cooldown_sec = float(self.thresholds.get("fire_cooldown_seconds", DEFAULT_FIRE_CONFIG["cooldown_seconds"]))

        self.model_path = model_path or get_fire_model_path(self.config)
        self.model = None

        self.fire_class_ids = []
        self.smoke_class_ids = []
        self.class_names = {}

        # Confirmation tracking: hazard_type -> consecutive count
        self.consecutive_counts = {"FIRE": 0, "SMOKE": 0}

        self._load_model()

    def _load_model(self):
        """Loads fire detection model if present; handles absence gracefully."""
        if not YOLO_AVAILABLE:
            print("[FireDetector ERROR] Ultralytics is not installed.")
            return

        if not os.path.exists(self.model_path):
            print(f"[FireDetector NOTICE] Model '{self.model_path}' not found. Fire detection will remain inactive until model is provided.")
            return

        try:
            print(f"[FireDetector] Loading fire model from: {self.model_path}...")
            self.model = YOLO(self.model_path)
            raw_names = self.model.names
            print(f"[FireDetector] Model classes detected: {raw_names}")

            for cid, cname in raw_names.items():
                cname_lower = str(cname).lower()
                self.class_names[int(cid)] = str(cname)
                if "fire" in cname_lower or "flame" in cname_lower:
                    self.fire_class_ids.append(int(cid))
                elif "smoke" in cname_lower:
                    self.smoke_class_ids.append(int(cid))

            # If no explicit name matched, default class 0 to fire, class 1 to smoke if exists
            if not self.fire_class_ids and not self.smoke_class_ids:
                print("[FireDetector WARNING] Could not match 'fire' or 'smoke' in class names. Defaulting class 0 to FIRE.")
                self.fire_class_ids = [0]
                if len(raw_names) > 1:
                    self.smoke_class_ids = [1]

            print(f"[FireDetector] Active Fire IDs: {self.fire_class_ids} | Smoke IDs: {self.smoke_class_ids}")
        except Exception as e:
            print(f"[FireDetector ERROR] Failed to load fire model: {e}")
            self.model = None

    def process_frame(self, frame, active_tracks=None, zones=None, frame_idx=0, current_time=None, single_image=False):
        """
        Runs fire and smoke detection on the provided video frame.
        """
        alerts = []
        now = current_time if current_time is not None else time.time()
        active_zones = zones if zones is not None else self.zones
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        if self.model is None or (not self.fire_class_ids and not self.smoke_class_ids):
            return frame, alerts

        try:
            results = self.model(frame, conf=self.conf_threshold, verbose=False)
        except Exception as e:
            print(f"[FireDetector ERROR] Inference error: {e}")
            return frame, alerts

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            self.consecutive_counts["FIRE"] = max(0, self.consecutive_counts["FIRE"] - 1)
            self.consecutive_counts["SMOKE"] = max(0, self.consecutive_counts["SMOKE"] - 1)
            return frame, alerts

        boxes = results[0].boxes
        fire_dets = []
        smoke_dets = []

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i])
            conf = float(boxes.conf[i])
            bbox = tuple(map(int, boxes.xyxy[i].tolist()))

            if cls_id in self.fire_class_ids:
                fire_dets.append({"bbox": bbox, "conf": conf, "label": "FIRE"})
            elif cls_id in self.smoke_class_ids:
                smoke_dets.append({"bbox": bbox, "conf": conf, "label": "SMOKE"})

        # Process Fire
        if fire_dets:
            self.consecutive_counts["FIRE"] += 1
            f_count = self.consecutive_counts["FIRE"]
            for det in fire_dets:
                x1, y1, x2, y2 = det["bbox"]
                conf = det["conf"]

                # Drawing for unconfirmed state
                s = get_render_scales(frame)
                if f_count < required_confirms:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), s["box_lw"])
                    cv2.putText(frame, f"FIRE {conf:.2f} [{f_count}/{required_confirms}]",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.75, (0, 0, 255), s["font_th"])

                if f_count >= required_confirms:
                    triggered = self.alert_manager.trigger_alert(
                        event_type="FIRE_DETECTED",
                        track_id=None,
                        frame_idx=frame_idx,
                        current_time=now,
                        zone="MONITORED_AREA",
                        details=f"Fire detected in monitored area (conf={conf:.2f})",
                        raw_frame=frame,
                        bbox=det["bbox"],
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)

                    draw_alert(frame, "CRITICAL: FIRE DETECTED", det["bbox"],
                               alert_type="FIRE_DETECTED", extra_text=f"{conf:.2f}")
        else:
            self.consecutive_counts["FIRE"] = max(0, self.consecutive_counts["FIRE"] - 1)

        # Process Smoke
        if smoke_dets:
            self.consecutive_counts["SMOKE"] += 1
            s_count = self.consecutive_counts["SMOKE"]
            for det in smoke_dets:
                x1, y1, x2, y2 = det["bbox"]
                conf = det["conf"]

                # Drawing for unconfirmed state
                s = get_render_scales(frame)
                if s_count < required_confirms:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), max(2, int(s["box_lw"] * 0.7)))
                    cv2.putText(frame, f"SMOKE {conf:.2f} [{s_count}/{required_confirms}]",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.7, (0, 140, 255), max(1, s["font_th"] - 1))

                if s_count >= required_confirms:
                    triggered = self.alert_manager.trigger_alert(
                        event_type="SMOKE_DETECTED",
                        track_id=None,
                        frame_idx=frame_idx,
                        current_time=now,
                        zone="MONITORED_AREA",
                        details=f"Smoke plume detected in monitored area (conf={conf:.2f})",
                        raw_frame=frame,
                        bbox=det["bbox"],
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)

                    draw_alert(frame, "HIGH: SMOKE PLUME DETECTED", det["bbox"],
                               alert_type="SMOKE_DETECTED", extra_text=f"{conf:.2f}")
        else:
            self.consecutive_counts["SMOKE"] = max(0, self.consecutive_counts["SMOKE"] - 1)

        return frame, alerts

    def detect(self, frame, frame_idx=0, current_time=None):
        """Standalone execution helper."""
        now = current_time if current_time is not None else time.time()
        frame = draw_zones(frame, self.zones)
        frame, alerts = self.process_frame(frame, frame_idx=frame_idx, current_time=now)
        frame = self.alert_manager.draw_hud(frame, now, frame_idx=frame_idx)
        return frame, alerts


def run(source=0):
    cap = cv2.VideoCapture(source)
    detector = FireDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Fire Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Fire Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    try:
        src = int(src)
    except ValueError:
        pass
    run(src)
