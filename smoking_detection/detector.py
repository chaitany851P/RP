"""
Smoking Detection Module for Industrial Safety.
Detects active smoking in prohibited factory zones and monitored work areas.
Features dynamic class identification, temporal confirmation, alert cooldowns,
and central logging via AlertManager.
"""

import os
import sys
import cv2
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones, point_in_polygon
from utils.alert import AlertManager, draw_alert, get_render_scales, SEVERITY_HIGH

from .config import get_smoking_model_path, DEFAULT_SMOKING_CONFIG

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class SmokingDetector:
    def __init__(self, config=None, alert_manager=None, model_path=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.conf_threshold = float(self.thresholds.get("smoking_confidence_threshold", 0.20))
        self.confirm_frames = int(self.thresholds.get("smoking_consecutive_frames", DEFAULT_SMOKING_CONFIG["consecutive_frames"]))
        self.cooldown_sec = float(self.thresholds.get("smoking_cooldown_seconds", DEFAULT_SMOKING_CONFIG["cooldown_seconds"]))

        self.model_path = model_path or get_smoking_model_path(self.config)
        self.model = None
        self.posture_model = None
        self.fire_smoke_model = None
        self.smoking_class_ids = []
        self.class_names = {}

        # Temporal confirmation tracking
        self.consecutive_counts = {}

        self._load_model()

    def _load_model(self):
        """Loads the smoking model, posture detector, and smoke plume detector."""
        if not YOLO_AVAILABLE:
            print("[SmokingDetector ERROR] Ultralytics is not installed.")
            return

        # 1. Primary smoking classifier / detector
        if os.path.exists(self.model_path):
            try:
                print(f"[SmokingDetector] Loading model from: {self.model_path}...")
                self.model = YOLO(self.model_path)
                raw_names = self.model.names
                print(f"[SmokingDetector] Model classes detected: {raw_names}")

                negative_keywords = ["not", "no_", "no-", "non"]
                for cid, cname in raw_names.items():
                    cname_lower = str(cname).lower()
                    self.class_names[int(cid)] = str(cname)
                    if any(kw in cname_lower for kw in ["smok", "cigarette", "cigar"]) and not any(neg in cname_lower for neg in negative_keywords):
                        self.smoking_class_ids.append(int(cid))

                if not self.smoking_class_ids:
                    for cid, cname in raw_names.items():
                        if not any(neg in str(cname).lower() for neg in negative_keywords):
                            self.smoking_class_ids.append(int(cid))
                print(f"[SmokingDetector] Positive smoking class IDs: {self.smoking_class_ids}")
            except Exception as e:
                print(f"[SmokingDetector ERROR] Failed to load smoking model: {e}")
                self.model = None

        # 2. Auxiliary object detector for cigarette & forbidden items (posture_best.pt)
        posture_path = os.path.join(os.path.dirname(__file__), "..", "unsafe_posture", "posture_best.pt")
        if os.path.exists(posture_path):
            try:
                self.posture_model = YOLO(posture_path)
                print(f"[SmokingDetector] Loaded auxiliary cigarette detector from: {posture_path}")
            except Exception as e:
                print(f"[SmokingDetector WARNING] Could not load posture_best.pt: {e}")

        # 3. Auxiliary smoke plume detector (fire_smoke_best.pt)
        smoke_path = os.path.join(os.path.dirname(__file__), "..", "fire_detection", "fire_smoke_best.pt")
        if os.path.exists(smoke_path):
            try:
                self.fire_smoke_model = YOLO(smoke_path)
                print(f"[SmokingDetector] Loaded auxiliary smoke plume detector from: {smoke_path}")
            except Exception as e:
                print(f"[SmokingDetector WARNING] Could not load fire_smoke_best.pt: {e}")

    def process_frame(self, frame, active_tracks=None, zones=None, frame_idx=0, current_time=None, single_image=False):
        """
        Runs smoking detection on the provided frame.
        Evaluates temporal confirmation and triggers alerts.
        """
        alerts = []
        now = current_time if current_time is not None else time.time()
        active_zones = zones if zones is not None else self.zones
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        frame_detections = []

        # A. Auxiliary cigarette object detection from posture_best.pt
        if self.posture_model is not None:
            try:
                p_res = self.posture_model(frame, conf=0.18, verbose=False)[0]
                if p_res.boxes is not None and len(p_res.boxes) > 0:
                    for b in p_res.boxes:
                        cid = int(b.cls[0])
                        cname = p_res.names.get(cid, "")
                        if "cigarette" in cname.lower():
                            conf = float(b.conf[0])
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            frame_detections.append({
                                "cls_id": cid,
                                "class_name": "Cigarette",
                                "conf": conf,
                                "bbox": bbox,
                                "is_plume": False
                            })
            except Exception as e:
                pass

        # B. Auxiliary smoke plume detection from fire_smoke_best.pt (only if near person's mouth with cigarette or hand-to-mouth gesture)
        if self.fire_smoke_model is not None and active_tracks:
            try:
                s_res = self.fire_smoke_model(frame, conf=0.45, verbose=False)[0]
                if s_res.boxes is not None and len(s_res.boxes) > 0:
                    for b in s_res.boxes:
                        cid = int(b.cls[0])
                        cname = s_res.names.get(cid, "")
                        if "smoke" in cname.lower():
                            conf = float(b.conf[0])
                            bbox = tuple(map(int, b.xyxy[0].tolist()))
                            scx, scy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2

                            # Gating: must be near mouth of a tracked person with supporting gesture/cigarette
                            is_valid_smoke_plume = False
                            for tr in active_tracks.values():
                                kpts = tr.keypoints
                                if kpts is not None and len(kpts) >= 11:
                                    nose = kpts[0]
                                    lw, rw = kpts[9], kpts[10]
                                    if len(nose) > 0 and (len(nose) <= 2 or nose[2] > 0.20):
                                        dist_mouth = np.linalg.norm(np.array([scx, scy]) - nose[:2])
                                        if dist_mouth < 95.0:
                                            # Check hand to mouth or existing cigarette box
                                            has_cig = any(not d.get("is_plume") for d in frame_detections)
                                            hand_to_mouth = any((len(w) <= 2 or w[2] > 0.20) and np.linalg.norm(w[:2] - nose[:2]) < 75.0 for w in [lw, rw])
                                            if has_cig or hand_to_mouth or conf >= 0.65:
                                                is_valid_smoke_plume = True
                                                break
                                else:
                                    # Fallback when keypoints absent: require high confidence
                                    px1, py1, px2, py2 = tr.bbox
                                    if (px1 - 30) <= scx <= (px2 + 30) and (py1 - 30) <= scy <= (py2 + 30) and conf >= 0.65:
                                        is_valid_smoke_plume = True
                                        break

                            if is_valid_smoke_plume:
                                frame_detections.append({
                                    "cls_id": cid,
                                    "class_name": "Smoke Plume",
                                    "conf": conf,
                                    "bbox": bbox,
                                    "is_plume": True
                                })
            except Exception as e:
                pass

        # C. Primary model (handles both classification and object detection)
        if self.model is not None:
            try:
                task = getattr(self.model, "task", "")
                if task == "classify":
                    # For classification, evaluate per-person upper-body/head crop to prevent false positives
                    if active_tracks:
                        for tid, tr in active_tracks.items():
                            # Skip if person is confirmed sleeping/drowsy
                            if tr.current_alerts.get("SLEEP"):
                                continue

                            px1, py1, px2, py2 = tr.bbox
                            pw = max(1, px2 - px1)
                            ph = max(1, py2 - py1)
                            # Upper body crop (head, neck, hands)
                            head_crop = frame[max(0, py1):min(frame.shape[0], py1 + int(ph * 0.65)),
                                              max(0, px1):min(frame.shape[1], px2)]
                            if head_crop.size > 0:
                                res = self.model(head_crop, verbose=False)[0]
                                top1_idx = int(res.probs.top1)
                                top1_conf = float(res.probs.top1conf)
                                top1_name = res.names[top1_idx]

                                # Confirm with hand-to-mouth posture or existing cigarette/plume detection
                                has_cigarette = any(not d.get("is_plume") for d in frame_detections)
                                has_plume = any(d.get("is_plume") for d in frame_detections)
                                
                                hand_to_mouth = False
                                kpts = tr.keypoints
                                if kpts is not None and len(kpts) >= 11:
                                    nose = kpts[0]
                                    lw, rw = kpts[9], kpts[10]
                                    if len(nose) > 0 and (len(nose) <= 2 or nose[2] > 0.20):
                                        for w in [lw, rw]:
                                            if len(w) > 0 and (len(w) <= 2 or w[2] > 0.20):
                                                if np.linalg.norm(w[:2] - nose[:2]) < max(75.0, ph * 0.25):
                                                    hand_to_mouth = True
                                                    break

                                if top1_idx in self.smoking_class_ids:
                                    # Require strong confidence AND either hand-to-mouth gesture, smoke plume, or detected cigarette
                                    if (top1_conf >= 0.85 and (hand_to_mouth or has_plume)) or (top1_conf >= 0.95 and not has_cigarette):
                                        if not has_cigarette:
                                            # Draw over upper body / mouth region of the person
                                            mouth_y = py1 + int(ph * 0.15)
                                            frame_detections.append({
                                                "cls_id": top1_idx,
                                                "class_name": f"Smoking ({top1_name})",
                                                "conf": top1_conf,
                                                "bbox": (px1, py1, px2, min(py2, py1 + int(ph * 0.6))),
                                                "is_plume": False
                                            })
                    # No whole-frame dummy fallback for classifier; must have verified track or detected object
                else:
                    results = self.model(frame, conf=self.conf_threshold, verbose=False)
                    if results and results[0].boxes is not None:
                        for b in results[0].boxes:
                            cls_id = int(b.cls[0])
                            if cls_id in self.smoking_class_ids:
                                conf = float(b.conf[0])
                                bbox = tuple(map(int, b.xyxy[0].tolist()))
                                frame_detections.append({
                                    "cls_id": cls_id,
                                    "class_name": self.class_names.get(cls_id, "Smoking"),
                                    "conf": conf,
                                    "bbox": bbox,
                                    "is_plume": False
                                })
            except Exception as e:
                print(f"[SmokingDetector ERROR] Inference error: {e}")

        if not frame_detections:
            for k in list(self.consecutive_counts.keys()):
                self.consecutive_counts[k] = max(0, self.consecutive_counts[k] - 1)
            return frame, alerts

        for det in frame_detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            cname = det["class_name"]
            is_plume = det.get("is_plume", False)

            associated_tid = None
            zone_name = "RESTRICTED_AREA"

            if active_tracks:
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                for tid, track in active_tracks.items():
                    px1, py1, px2, py2 = track.bbox
                    if (px1 - 20) <= cx <= (px2 + 20) and (py1 - 20) <= cy <= (py2 + 20):
                        associated_tid = tid
                        for zn, zs in track.zone_states.items():
                            if zs.get("in_zone"):
                                zone_name = zn
                                break
                        break

            track_key = associated_tid if associated_tid is not None else "global"
            self.consecutive_counts[track_key] = self.consecutive_counts.get(track_key, 0) + 1
            count = self.consecutive_counts[track_key]

            # Visual bounding box with resolution scaling
            color = (180, 180, 180) if is_plume else (0, 0, 255)
            s = get_render_scales(frame)
            if count < required_confirms:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, int(s["box_lw"] * 0.7)))
                tag = f"{cname}: {conf:.2f} [{count}/{required_confirms}]"
                cv2.putText(frame, tag, (x1, max(20, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.7, color, max(1, s["font_th"] - 1), cv2.LINE_AA)

            if count >= required_confirms:
                details = f"{cname} detected (conf={conf:.2f})"
                triggered = self.alert_manager.trigger_alert(
                    event_type="SMOKING_DETECTED",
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

                draw_alert(frame, f"FORBIDDEN: {cname.upper()}", det["bbox"],
                           alert_type="SMOKING_DETECTED", extra_text=f"{conf:.2f}")

                if active_tracks and associated_tid in active_tracks:
                    active_tracks[associated_tid].current_alerts["SMOKING"] = "CONFIRMED"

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
    detector = SmokingDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Smoking Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Smoking Detection", frame)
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
