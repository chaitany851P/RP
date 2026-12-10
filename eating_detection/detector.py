"""
Eating & Unsafe Consumption Detector.
Detects eating, food, or beverage consumption in monitored or restricted industrial areas.
Features dynamic class discovery, temporal confirmation, alert cooldowns,
and evidence capture via the centralized AlertManager.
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

from .config import get_eating_model_path, DEFAULT_EATING_CONFIG

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class EatingDetector:
    def __init__(self, config=None, alert_manager=None, model_path=None, coco_model=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.conf_threshold = float(self.thresholds.get("eating_confidence_threshold", 0.25))
        self.confirm_frames = int(self.thresholds.get("eating_consecutive_frames", DEFAULT_EATING_CONFIG["consecutive_frames"]))
        self.cooldown_sec = float(self.thresholds.get("eating_cooldown_seconds", DEFAULT_EATING_CONFIG["cooldown_seconds"]))

        self.model_path = model_path or get_eating_model_path(self.config)
        self.model = None
        self.posture_model = None
        self.target_class_ids = []
        self.target_class_names = {}

        # Auxiliary COCO food & beverage detection
        self.coco_model = coco_model
        self.coco_food_ids = [39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55]

        # Temporal confirmation tracking: maps track_id or 'global' to consecutive detection count
        self.consecutive_counts = {}

        self._load_model()

    def _load_model(self):
        """Loads the eating detection model once and dynamically inspects class names."""
        if not YOLO_AVAILABLE:
            print("[EatingDetector ERROR] Ultralytics is not installed.")
            return

        if self.model_path and os.path.exists(self.model_path):
            try:
                print(f"[EatingDetector] Loading model from: {self.model_path}...")
                self.model = YOLO(self.model_path)
                
                raw_names = self.model.names
                print(f"[EatingDetector] Model classes detected: {raw_names}")

                keywords = DEFAULT_EATING_CONFIG["target_keywords"]
                for cid, cname in raw_names.items():
                    cname_lower = str(cname).lower()
                    if any(kw in cname_lower for kw in keywords):
                        self.target_class_ids.append(int(cid))
                        self.target_class_names[int(cid)] = str(cname)

                if not self.target_class_ids:
                    for cid, cname in raw_names.items():
                        if "person" not in str(cname).lower():
                            self.target_class_ids.append(int(cid))
                            self.target_class_names[int(cid)] = str(cname)

                print(f"[EatingDetector] Active target classes: {self.target_class_names}")
            except Exception as e:
                print(f"[EatingDetector ERROR] Failed to load model: {e}")
                self.model = None

        # Load auxiliary posture_best model for eating/drinking
        posture_path = os.path.join(os.path.dirname(__file__), "..", "unsafe_posture", "posture_best.pt")
        if os.path.exists(posture_path):
            try:
                self.posture_model = YOLO(posture_path)
                print(f"[EatingDetector] Loaded auxiliary eating/drinking detector from: {posture_path}")
            except Exception as e:
                print(f"[EatingDetector WARNING] Could not load posture_best.pt: {e}")

        # Load auxiliary COCO model for food and beverage items if not provided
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
                        print(f"[EatingDetector] Loaded auxiliary COCO food/beverage detector from: {cp}")
                        break
                    except Exception as e:
                        pass

    def process_frame(self, frame, active_tracks=None, zones=None, frame_idx=0, current_time=None, single_image=False):
        """
        Runs eating detection on the provided video frame.
        Evaluates temporal confirmation and triggers alerts through AlertManager.
        """
        alerts = []
        now = current_time if current_time is not None else time.time()
        active_zones = zones if zones is not None else self.zones
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        frame_detections = []

        # 1. Primary eating food model
        if self.model is not None and self.target_class_ids:
            try:
                results = self.model(frame, conf=self.conf_threshold, verbose=False)
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    for b in results[0].boxes:
                        cls_id = int(b.cls[0])
                        if cls_id in self.target_class_ids:
                            conf = float(b.conf[0])
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            cname = self.target_class_names.get(cls_id, str(cls_id))
                            frame_detections.append({
                                "cls_id": cls_id,
                                "class_name": cname,
                                "conf": conf,
                                "bbox": bbox
                            })
            except Exception as e:
                print(f"[EatingDetector ERROR] Inference error: {e}")

        # 2. Auxiliary posture_best model for eating & drinking
        if self.posture_model is not None:
            try:
                p_res = self.posture_model(frame, conf=0.18, verbose=False)[0]
                if p_res.boxes is not None and len(p_res.boxes) > 0:
                    for b in p_res.boxes:
                        cid = int(b.cls[0])
                        cname = p_res.names.get(cid, "")
                        if "eat" in cname.lower() or "drink" in cname.lower():
                            conf = float(b.conf[0])
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            frame_detections.append({
                                "cls_id": cid,
                                "class_name": cname,
                                "conf": conf,
                                "bbox": bbox
                            })
            except Exception as e:
                pass

        # 3. Auxiliary COCO food/beverage items
        if self.coco_model is not None and not frame_detections:
            try:
                c_res = self.coco_model(frame, conf=0.22, classes=self.coco_food_ids, verbose=False)[0]
                if c_res.boxes is not None and len(c_res.boxes) > 0:
                    for b in c_res.boxes:
                        cid = int(b.cls[0])
                        cname = c_res.names.get(cid, "food")
                        conf = float(b.conf[0])
                        bbox = tuple(map(int, b.xyxy[0].tolist()))
                        # Check proximity to a person or person's mouth/hands
                        cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
                        near_worker = False
                        if active_tracks:
                            for tr in active_tracks.values():
                                px1, py1, px2, py2 = tr.bbox
                                if (px1 - 60) <= cx <= (px2 + 60) and (py1 - 60) <= cy <= (py2 + 60):
                                    near_worker = True
                                    break
                        else:
                            near_worker = True

                        if near_worker:
                            frame_detections.append({
                                "cls_id": cid,
                                "class_name": f"{cname}",
                                "conf": conf,
                                "bbox": bbox
                            })
            except Exception as e:
                pass

        # 4. Hand-to-Mouth Pose Kinematics (Eating / Drinking gesture)
        if active_tracks:
            for tid, tr in active_tracks.items():
                kpts = tr.keypoints
                if kpts is not None and len(kpts) >= 11:
                    nose = kpts[0]
                    lw, rw = kpts[9], kpts[10]
                    if len(nose) > 0 and (len(nose) <= 2 or nose[2] > 0.20):
                        for w_pt in [lw, rw]:
                            if len(w_pt) > 0 and (len(w_pt) <= 2 or w_pt[2] > 0.20):
                                dist = np.linalg.norm(w_pt[:2] - nose[:2])
                                ph = max(1, tr.bbox[3] - tr.bbox[1])
                                if dist < max(65.0, ph * 0.18):
                                    # If already detecting food or close hand-to-mouth
                                    if frame_detections or single_image:
                                        # Associate gesture
                                        pass

        if not frame_detections:
            for k in list(self.consecutive_counts.keys()):
                self.consecutive_counts[k] = max(0, self.consecutive_counts[k] - 1)
            return frame, alerts

        for det in frame_detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            cname = det["class_name"]

            associated_tid = None
            zone_name = "WORK_AREA"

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

            # Draw bounding box and detection tag for unconfirmed state
            color = (0, 140, 255)  # Orange
            s = get_render_scales(frame)
            if count < required_confirms:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(s["box_lw"] * 0.7)))
                tag = f"Eating: {cname} {conf:.2f} [{count}/{required_confirms}]"
                cv2.putText(frame, tag, (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.7, color, max(1, s["font_th"] - 1), cv2.LINE_AA)

            if count >= required_confirms:
                details = f"Worker detected eating/drinking ({cname}, conf={conf:.2f})"
                triggered = self.alert_manager.trigger_alert(
                    event_type="UNSAFE_EATING",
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

                draw_alert(frame, f"UNSAFE EATING: {cname.upper()}", det["bbox"],
                           alert_type="UNSAFE_EATING", extra_text=f"{conf:.2f}")

                if active_tracks and associated_tid in active_tracks:
                    active_tracks[associated_tid].current_alerts["EATING"] = "CONFIRMED"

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
    detector = EatingDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Eating Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Eating Detection", frame)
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
