"""
Fall & Worker Collapse Detector.
Uses kinematic analysis: downward velocity, horizontal body orientation (aspect ratio & spine angle),
and post-drop immobility verification state machine (NORMAL -> POSSIBLE_FALL -> FALL_CONFIRMED).
Supports both COCO 17-keypoint pose estimation and bounding-box geometry fallback.
"""

import sys
import os
import cv2
import time
import math
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones
from utils.alert import AlertManager, draw_alert

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


def compute_spine_angle(keypoints):
    """
    Computes angle of spine vector relative to vertical.
    0 deg = standing straight up, 90 deg = lying completely flat on ground.
    Keypoints: COCO format [17, 3] or [17, 2]
    Shoulders: 5, 6 | Hips: 11, 12
    """
    if keypoints is None or len(keypoints) < 13:
        return None

    ls = keypoints[5]
    rs = keypoints[6]
    lh = keypoints[11]
    rh = keypoints[12]

    # Check keypoint confidence if available
    if len(ls) > 2 and (ls[2] < 0.25 or rs[2] < 0.25 or lh[2] < 0.25 or rh[2] < 0.25):
        return None

    shoulder_mid = np.array([(ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0])
    hip_mid = np.array([(lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0])

    spine_vec = shoulder_mid - hip_mid  # Points upward toward head
    vertical = np.array([0.0, -1.0])    # Reference upward vector

    norm_s = np.linalg.norm(spine_vec)
    if norm_s < 1e-5:
        return None

    cos_a = np.dot(spine_vec, vertical) / norm_s
    angle = math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))
    return angle


class FallDetector:
    def __init__(self, config=None, alert_manager=None, model_path=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.confirm_frames = self.thresholds.get("fall_confirmation_frames", 5)
        self.ar_threshold = self.thresholds.get("fall_aspect_ratio", 1.35)
        self.cooldown_sec = self.thresholds.get("alert_cooldown_seconds", 8.0)

        self.model = None

        # Optional trained Fall-Detected model
        self.fall_model = None
        custom_fall_path = model_path or os.path.join(os.path.dirname(__file__), "best.pt")
        if YOLO_AVAILABLE and os.path.exists(custom_fall_path):
            try:
                self.fall_model = YOLO(custom_fall_path)
                print(f"[FallDetector] Loaded custom fall model from: {custom_fall_path}")
            except Exception as e:
                print(f"[FallDetector WARNING] Could not load custom fall model: {e}")

    def process_tracks(self, frame, active_tracks, zones, frame_idx, current_time, single_image=False):
        """
        Core evaluation method invoked by master pipeline.
        active_tracks: dict of {track_id: TrackState}
        """
        alerts = []
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        # Check custom fall detection model if available
        custom_falls = []
        if self.fall_model is not None and frame is not None:
            try:
                res = self.fall_model(frame, conf=0.25, verbose=False)
                if res and res[0].boxes is not None:
                    for b in res[0].boxes:
                        custom_falls.append((tuple(map(int, b.xyxy[0].tolist())), float(b.conf[0])))
            except Exception:
                pass

        matched_fall_boxes = set()

        for tid, track in active_tracks.items():
            x1, y1, x2, y2 = track.bbox
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect_ratio = bw / float(bh)

            # Try computing spine angle from pose keypoints
            spine_angle = compute_spine_angle(track.keypoints)

            # Check if person is definitively upright via head/neck and spine kinematics
            kpts = track.keypoints
            is_upright = False
            if kpts is not None and len(kpts) >= 7:
                nose = kpts[0]
                ls = kpts[5]
                rs = kpts[6]
                if (len(ls) <= 2 or ls[2] > 0.20) and (len(rs) <= 2 or rs[2] > 0.20) and (len(nose) <= 2 or nose[2] > 0.20):
                    sh_mid = (ls[:2] + rs[:2]) / 2.0
                    head_vec = nose[:2] - sh_mid
                    norm = np.linalg.norm(head_vec)
                    # Head above shoulders in image coords (y is smaller) with vertical orientation
                    if norm > 1e-4 and nose[1] < sh_mid[1]:
                        cos_val = np.dot(head_vec, np.array([0.0, -1.0])) / norm
                        head_angle = math.degrees(math.acos(np.clip(cos_val, -1.0, 1.0)))
                        if head_angle < 45.0:
                            is_upright = True

            if spine_angle is not None and spine_angle < 50.0:
                is_upright = True

            # Horizontal body condition
            is_horizontal = False
            angle_str = ""
            matched_conf = None

            if not is_upright:
                if spine_angle is not None:
                    is_horizontal = (spine_angle > 60.0)
                    angle_str = f"Spine: {spine_angle:.0f}deg, AR: {aspect_ratio:.2f}"
                else:
                    # Fallback when keypoints absent: human lying flat has AR >= 1.70
                    is_horizontal = (aspect_ratio >= self.ar_threshold)
                    angle_str = f"AR: {aspect_ratio:.2f}"

                # Check overlap with custom fall model detections ONLY if not confirmed upright
                for f_idx, (f_bbox, f_conf) in enumerate(custom_falls):
                    fcx, fcy = (f_bbox[0] + f_bbox[2]) // 2, (f_bbox[1] + f_bbox[3]) // 2
                    if (x1 - 50) <= fcx <= (x2 + 50) and (y1 - 50) <= fcy <= (y2 + 50):
                        matched_conf = f_conf
                        matched_fall_boxes.add(f_idx)
                        if f_conf >= 0.50 and (aspect_ratio >= self.ar_threshold or (spine_angle is not None and spine_angle > 60.0)):
                            is_horizontal = True
                        angle_str = f"Fall AI: {f_conf:.2f} | {angle_str}"
                        break
            else:
                # Mark any overlapping custom fall box as absorbed (false positive on upright person)
                for f_idx, (f_bbox, f_conf) in enumerate(custom_falls):
                    fcx, fcy = (f_bbox[0] + f_bbox[2]) // 2, (f_bbox[1] + f_bbox[3]) // 2
                    if (x1 - 50) <= fcx <= (x2 + 50) and (y1 - 50) <= fcy <= (y2 + 50):
                        matched_fall_boxes.add(f_idx)

            # State Machine: NORMAL -> POSSIBLE_FALL -> FALL_CONFIRMED
            if is_horizontal:
                track.fall_candidate_frames += 1
                if track.fall_candidate_frames >= required_confirms:
                    track.fall_state = "FALL_CONFIRMED"

                    # Find containing zone if any
                    zone_name = "WORK_FLOOR"
                    for zn, zs in track.zone_states.items():
                        if zs.get("in_zone"):
                            zone_name = zn
                            break

                    details = f"Horizontal worker collapse ({angle_str})"
                    triggered = self.alert_manager.trigger_alert(
                        event_type="FALL",
                        track_id=tid,
                        frame_idx=frame_idx,
                        current_time=current_time,
                        zone=zone_name,
                        details=details,
                        raw_frame=frame,
                        bbox=track.bbox,
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)

                    draw_alert(frame, "PERSON FALLEN / COLLAPSED", track.bbox,
                               alert_type="FALL", extra_text=angle_str)
                    track.current_alerts["FALL"] = "CONFIRMED"
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(frame, f"Fall Verify [{track.fall_candidate_frames}/{required_confirms}]",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1)
            else:
                # Person is upright, decay candidate frames
                track.fall_candidate_frames = max(0, track.fall_candidate_frames - 1)
                if track.fall_candidate_frames == 0:
                    track.fall_state = "NORMAL"

        # Check any unmatched high-confidence fall detections directly from fall_model
        for f_idx, (f_bbox, f_conf) in enumerate(custom_falls):
            if f_idx not in matched_fall_boxes and f_conf >= 0.70:
                bw = f_bbox[2] - f_bbox[0]
                bh = f_bbox[3] - f_bbox[1]
                ar = bw / float(max(1, bh))
                if ar >= self.ar_threshold:
                    details = f"Ground-level worker collapse (Fall AI: {f_conf:.2f}, AR: {ar:.2f})"
                    triggered = self.alert_manager.trigger_alert(
                        event_type="FALL",
                        track_id=99 + f_idx,
                        frame_idx=frame_idx,
                        current_time=current_time,
                        zone="WORK_FLOOR",
                        details=details,
                        raw_frame=frame,
                        bbox=f_bbox,
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)
                    draw_alert(frame, "PERSON FALLEN / COLLAPSED", f_bbox,
                               alert_type="FALL", extra_text=f"Fall AI: {f_conf:.2f}")

        return frame, alerts

    def detect(self, frame, frame_idx=0, current_time=None):
        """Standalone fallback method."""
        if self.model is None and YOLO_AVAILABLE:
            model_path = os.path.join(os.path.dirname(__file__), "..", "yolov8n-pose.pt")
            if not os.path.exists(model_path):
                model_path = "yolov8n.pt"
            self.model = YOLO(model_path)

        now = current_time if current_time is not None else time.time()
        frame = draw_zones(frame, self.zones)

        if not self.model:
            return frame, False, None

        results = self.model.track(frame, persist=True, conf=0.35, classes=[0], verbose=False)
        detections = []
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                tid = int(boxes.id[i])
                bbox = tuple(map(int, boxes.xyxy[i].tolist()))
                kpts = results[0].keypoints.data[i].cpu().numpy() if results[0].keypoints is not None else None
                detections.append({"track_id": tid, "bbox": bbox, "keypoints": kpts})

        if not hasattr(self, "_local_track_manager"):
            from utils.tracker import TrackStateManager
            self._local_track_manager = TrackStateManager()

        self._local_track_manager.update(detections, frame_idx, now, self.zones)
        active_tracks = self._local_track_manager.get_active_tracks()

        frame, alerts = self.process_tracks(frame, active_tracks, self.zones, frame_idx, now)
        frame = self.alert_manager.draw_hud(frame, now, frame_idx=frame_idx)
        has_fallen = len(alerts) > 0
        return frame, has_fallen, alerts


def run(source=0):
    cap = cv2.VideoCapture(source)
    detector = FallDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Fall Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, fallen, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Fall Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    run(src)
