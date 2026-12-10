"""
Mobile Phone & Distracted Worker Detector.
Detects mobile phone presence and usage in monitored/restricted industrial areas.
Distinguishes between phone presence and active phone usage dynamically.
Features temporal confirmation, alert cooldowns, and AlertManager logging.
"""

import os
import sys
import cv2
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones, point_in_polygon
from utils.alert import AlertManager, draw_alert, get_render_scales, SEVERITY_MEDIUM

from .config import get_mobile_model_path, DEFAULT_MOBILE_CONFIG

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class MobileDetector:
    def __init__(self, config=None, alert_manager=None, model_path=None, coco_model=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.conf_threshold = float(self.thresholds.get("mobile_confidence_threshold", 0.25))
        self.confirm_frames = int(self.thresholds.get("mobile_consecutive_frames", DEFAULT_MOBILE_CONFIG["consecutive_frames"]))
        self.cooldown_sec = float(self.thresholds.get("mobile_cooldown_seconds", DEFAULT_MOBILE_CONFIG["cooldown_seconds"]))

        self.model_path = model_path or get_mobile_model_path(self.config)
        self.model = None
        self.posture_model = None

        # Auxiliary COCO cell phone detection
        self.coco_model = coco_model

        # Class maps
        self.usage_class_ids = []
        self.presence_class_ids = []
        self.class_names = {}

        # Temporal confirmation tracking
        self.consecutive_counts = {}

        self._load_model()

    def _load_model(self):
        """Loads the mobile detection model and maps classes dynamically."""
        if not YOLO_AVAILABLE:
            print("[MobileDetector ERROR] Ultralytics is not installed.")
            return

        if self.model_path and os.path.exists(self.model_path):
            try:
                print(f"[MobileDetector] Loading model from: {self.model_path}...")
                self.model = YOLO(self.model_path)
                raw_names = self.model.names
                print(f"[MobileDetector] Model classes detected: {raw_names}")

                negative_keywords = ["not_", "no_", "not-", "non"]
                for cid, cname in raw_names.items():
                    cname_lower = str(cname).lower()
                    self.class_names[int(cid)] = str(cname)

                    if any(neg in cname_lower for neg in negative_keywords):
                        continue

                    if "using" in cname_lower:
                        self.usage_class_ids.append(int(cid))
                    elif any(kw in cname_lower for kw in ["phone", "cell", "mobile"]):
                        self.presence_class_ids.append(int(cid))

                if not self.usage_class_ids and not self.presence_class_ids:
                    print("[MobileDetector WARNING] No specific mobile keyword matched. Using non-negative classes.")
                    for cid, cname in raw_names.items():
                        if not any(neg in str(cname).lower() for neg in negative_keywords):
                            self.presence_class_ids.append(int(cid))

                print(f"[MobileDetector] Usage class IDs: {self.usage_class_ids} | Presence class IDs: {self.presence_class_ids}")
            except Exception as e:
                print(f"[MobileDetector ERROR] Failed to load mobile model: {e}")
                self.model = None

        # Load auxiliary posture_best model for 'mobile' class
        posture_path = os.path.join(os.path.dirname(__file__), "..", "unsafe_posture", "posture_best.pt")
        if os.path.exists(posture_path):
            try:
                self.posture_model = YOLO(posture_path)
                print(f"[MobileDetector] Loaded auxiliary mobile detector from: {posture_path}")
            except Exception as e:
                print(f"[MobileDetector WARNING] Could not load posture_best.pt: {e}")

        # Load auxiliary COCO model for cell phone (class 67) if not provided
        if self.coco_model is None:
            coco_candidates = [
                os.path.join(os.path.dirname(__file__), "..", "yolov8n.pt"),
                os.path.join(os.getcwd(), "yolov8n.pt"),
                "yolov8n.pt",
                os.path.abspath("yolov8n.pt"),
            ]
            for cp in coco_candidates:
                if os.path.exists(cp):
                    try:
                        self.coco_model = YOLO(cp)
                        print(f"[MobileDetector] Loaded auxiliary COCO cell phone detector from: {cp}")
                        break
                    except Exception as e:
                        pass

    def process_frame(self, frame, active_tracks=None, zones=None, frame_idx=0, current_time=None, single_image=False):
        """
        Runs mobile phone detection on the provided frame.
        Evaluates temporal confirmation and triggers alerts.
        """
        alerts = []
        now = current_time if current_time is not None else time.time()
        active_zones = zones if zones is not None else self.zones
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        frame_detections = []

        # 1. Primary mobile using model
        if self.model is not None and (self.usage_class_ids or self.presence_class_ids):
            try:
                results = self.model(frame, conf=self.conf_threshold, verbose=False)
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    for b in results[0].boxes:
                        cls_id = int(b.cls[0])
                        is_usage = cls_id in self.usage_class_ids
                        is_presence = cls_id in self.presence_class_ids
                        if is_usage or is_presence:
                            conf = float(b.conf[0])
                            # Gating: when only empty hands are seen, avoid false alarms below 0.45
                            if is_usage and conf < 0.45:
                                continue
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            frame_detections.append({
                                "cls_id": cls_id,
                                "class_name": self.class_names.get(cls_id, "mobile_phone"),
                                "is_usage": is_usage,
                                "conf": conf,
                                "bbox": bbox
                            })
            except Exception as e:
                print(f"[MobileDetector ERROR] Inference error: {e}")

        # 2. Auxiliary posture_best model for mobile phone
        if self.posture_model is not None:
            try:
                p_res = self.posture_model(frame, conf=0.18, verbose=False)[0]
                if p_res.boxes is not None and len(p_res.boxes) > 0:
                    for b in p_res.boxes:
                        cid = int(b.cls[0])
                        cname = p_res.names.get(cid, "")
                        if "mobile" in cname.lower():
                            conf = float(b.conf[0])
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            frame_detections.append({
                                "cls_id": cid,
                                "class_name": "mobile_phone",
                                "is_usage": True,
                                "conf": conf,
                                "bbox": bbox
                            })
            except Exception as e:
                pass

        # 3. Auxiliary COCO cell phone detection (class 67)
        if self.coco_model is not None and not frame_detections:
            try:
                c_res = self.coco_model(frame, conf=0.22, classes=[67], verbose=False)[0]
                if c_res.boxes is not None and len(c_res.boxes) > 0:
                    for b in c_res.boxes:
                        conf = float(b.conf[0])
                        bbox = tuple(map(int, b.xyxy[0].tolist()))
                        frame_detections.append({
                            "cls_id": 67,
                            "class_name": "cell phone",
                            "is_usage": True,
                            "conf": conf,
                            "bbox": bbox
                        })
            except Exception as e:
                pass

        # 4. Hand-to-Ear Phone Call Pose Kinematics
        if active_tracks and not frame_detections:
            for tid, tr in active_tracks.items():
                kpts = tr.keypoints
                if kpts is not None and len(kpts) >= 11:
                    lear, rear = kpts[3], kpts[4]
                    lw, rw = kpts[9], kpts[10]
                    ears = [e for e in [lear, rear] if len(e) > 0 and (len(e) <= 2 or e[2] > 0.20)]
                    wrists = [w for w in [lw, rw] if len(w) > 0 and (len(w) <= 2 or w[2] > 0.20)]
                    hand_to_ear = False
                    ear_pt = None
                    for ep in ears:
                        for wp in wrists:
                            if np.linalg.norm(wp[:2] - ep[:2]) < 70.0:
                                hand_to_ear = True
                                ear_pt = ep
                                break
                        if hand_to_ear:
                            break
                    if hand_to_ear and ear_pt is not None:
                        ex, ey = int(ear_pt[0]), int(ear_pt[1])
                        frame_detections.append({
                            "cls_id": 99,
                            "class_name": "Phone Call",
                            "is_usage": True,
                            "conf": 0.88,
                            "bbox": (max(0, ex - 30), max(0, ey - 30), min(frame.shape[1], ex + 30), min(frame.shape[0], ey + 40))
                        })

        if not frame_detections:
            for k in list(self.consecutive_counts.keys()):
                self.consecutive_counts[k] = max(0, self.consecutive_counts[k] - 1)
            return frame, alerts

        for det in frame_detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            cname = det["class_name"]
            is_usage = det["is_usage"]

            associated_tid = None
            zone_name = "MONITORED_AREA"

            if active_tracks:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                for tid, track in active_tracks.items():
                    px1, py1, px2, py2 = track.bbox
                    if (px1 - 60) <= cx <= (px2 + 60) and (py1 - 40) <= cy <= (py2 + 60):
                        associated_tid = tid
                        for zn, zs in track.zone_states.items():
                            if zs.get("in_zone"):
                                zone_name = zn
                                break
                        break

            track_key = associated_tid if associated_tid is not None else "global"
            self.consecutive_counts[track_key] = self.consecutive_counts.get(track_key, 0) + 1
            count = self.consecutive_counts[track_key]

            # Visual bounding box for unconfirmed state
            color = (0, 140, 255)  # Orange
            s = get_render_scales(frame)
            if count < required_confirms:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(s["box_lw"] * 0.7)))
                label_text = "Phone Usage" if is_usage else "Phone Detected"
                tag = f"{label_text}: {conf:.2f} [{count}/{required_confirms}]"
                cv2.putText(frame, tag, (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.7, color, max(1, s["font_th"] - 1), cv2.LINE_AA)

            if count >= required_confirms:
                if is_usage:
                    details = f"Mobile phone usage detected (conf={conf:.2f})"
                else:
                    details = f"Mobile phone detected (conf={conf:.2f})"

                triggered = self.alert_manager.trigger_alert(
                    event_type="MOBILE_PHONE_DETECTED",
                    track_id=associated_tid,
                    frame_idx=frame_idx,
                    current_time=now,
                    zone=zone_name,
                    details=details,
                    raw_frame=frame,
                    bbox=det["bbox"],
                    cooldown=cooldown_val
                )
                if triggered:
                    alerts.append(triggered)

                banner_label = "MOBILE PHONE USAGE" if is_usage else "MOBILE PHONE DETECTED"
                draw_alert(frame, banner_label, det["bbox"],
                           alert_type="MOBILE_PHONE_DETECTED", extra_text=f"{conf:.2f}")

                if active_tracks and associated_tid in active_tracks:
                    active_tracks[associated_tid].current_alerts["MOBILE"] = "CONFIRMED"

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
    detector = MobileDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Mobile Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Mobile Phone Detection", frame)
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
