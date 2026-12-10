"""
Master Core Pipeline for Industrial Safety Detection System.
Executes a single shared YOLOv8-Pose model, performs ByteTrack tracking,
maintains persistent track states, evaluates all 5 safety activity detectors,
manages alerts with SQLite/CSV logging & evidence snapshots, and renders a live HUD.
"""

import sys
import os
import cv2
import time
import numpy as np

# Ensure parent directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.config import load_config
from utils.tracker import TrackStateManager
from utils.zone import draw_zones
from utils.alert import AlertManager, get_render_scales, SEVERITY_COLORS, SEVERITY_HIGH, SEVERITY_MEDIUM, SEVERITY_LOW

from fall_detection.fall_detector import FallDetector
from loitering_detection.loitering_detector import LoiteringDetector
from prolonged_exposure.prolonged_exposure_detector import ProlongedExposureDetector
from unauthorized_entry.unauthorized_entry_detector import UnauthorizedEntryDetector
from unsafe_posture.unsafe_posture_detector import UnsafePostureDetector

from eating_detection.detector import EatingDetector
from smoking_detection.detector import SmokingDetector
from mobile_detection.detector import MobileDetector
from fire_detection.detector import FireDetector

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[Pipeline ERROR] Ultralytics is not installed. Run: pip install ultralytics")


class IndustrialSafetyPipeline:
    def __init__(self, config=None, model_path=None):
        print("\n=======================================================")
        print("  Initializing Industrial Safety AI Pipeline")
        print("=======================================================")

        # 1. Load Configuration & Zones
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.enable_restricted_zones = bool(self.config.get("enable_restricted_zones", False))
        if self.enable_restricted_zones:
            print(f"[Pipeline] Loaded {len(self.zones)} safety zones from config.json:")
            for zname, zinfo in self.zones.items():
                print(f"  - Zone '{zname}': {zinfo.get('type', 'generic')} (pts: {len(zinfo.get('polygon', []))})")
        else:
            print("[Pipeline] Restricted Area & Zone Monitoring: DISABLED by user configuration.")

        # 2. Initialize Central Alert Manager
        self.alert_manager = AlertManager(
            default_cooldown=self.thresholds.get("alert_cooldown_seconds", 8.0)
        )

        # 3. Initialize Shared Track State Manager
        self.track_manager = TrackStateManager(
            lost_grace_frames=self.thresholds.get("lost_track_grace_frames", 30)
        )

        # 4. Load Single Shared YOLO Model (Preferred: YOLOv8-Pose)
        self.use_pose = False
        self.model = None

        if YOLO_AVAILABLE:
            primary_model = model_path or os.path.join(os.path.dirname(__file__), "..", "yolov8n-pose.pt")
            fallback_model = os.path.join(os.path.dirname(__file__), "..", "yolov8n.pt")

            if os.path.exists(primary_model) or not os.path.exists(fallback_model):
                try:
                    print(f"[Pipeline] Loading shared YOLO-Pose model: {primary_model}...")
                    self.model = YOLO(primary_model)
                    self.use_pose = True
                    print("[Pipeline] YOLO-Pose loaded successfully! (Pose + Detection in 1 pass)")
                except Exception as e:
                    print(f"[Pipeline WARNING] Could not load YOLO-Pose ({e}). Falling back to standard YOLO...")

            if self.model is None and os.path.exists(fallback_model):
                print(f"[Pipeline] Loading standard YOLO model: {fallback_model}...")
                self.model = YOLO(fallback_model)
                self.use_pose = False
                print("[Pipeline] Standard YOLO loaded.")
        else:
            print("[Pipeline ERROR] No YOLO library available.")

        # 5. Initialize Sub-Detectors (Using Shared Alert Manager)
        print("[Pipeline] Initializing 5 Core Activity Detectors...")
        self.fall_detector = FallDetector(self.config, self.alert_manager)
        self.unauthorized_detector = UnauthorizedEntryDetector(self.config, self.alert_manager)
        self.prolonged_detector = ProlongedExposureDetector(self.config, self.alert_manager)
        self.loitering_detector = LoiteringDetector(self.config, self.alert_manager)
        self.posture_detector = UnsafePostureDetector(self.config, self.alert_manager)

        # Auxiliary COCO model shared across detectors (Food, Beverages, Mobile Phones)
        self.coco_model = None
        if YOLO_AVAILABLE:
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
                        print(f"[Pipeline] Shared auxiliary COCO model loaded from: {cp}")
                        break
                    except Exception as e:
                        pass

        print("[Pipeline] Initializing 4 Additional Safety Detectors (Eating, Smoking, Mobile Phone, Fire & Smoke)...")
        self.eating_detector = EatingDetector(self.config, self.alert_manager, coco_model=self.coco_model)
        self.smoking_detector = SmokingDetector(self.config, self.alert_manager)
        self.mobile_detector = MobileDetector(self.config, self.alert_manager, coco_model=self.coco_model)
        self.fire_detector = FireDetector(self.config, self.alert_manager)

        # Performance cadences
        self.worker_cadence = int(self.thresholds.get("worker_activity_interval_frames", 1))

        # Performance counters
        self.frame_count = 0
        self.prev_time = time.time()
        self.current_fps = 0.0

        print("[Pipeline] System Ready.\n")

    def _extract_detections(self, frame):
        """
        Runs the single shared YOLO model and ByteTrack.
        Returns a list of detection dicts:
        [{ 'track_id': int, 'bbox': (x1, y1, x2, y2), 'keypoints': ndarray or None, 'conf': float }]
        """
        if self.model is None:
            return []

        conf_thresh = self.thresholds.get("confidence_threshold", 0.35)
        # Run YOLO with ByteTrack persistence
        try:
            results = self.model.track(frame, persist=True, conf=conf_thresh, classes=[0], verbose=False)
        except Exception:
            results = self.model(frame, conf=conf_thresh, classes=[0], verbose=False)

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        has_ids = (boxes.id is not None)
        has_kpts = (results[0].keypoints is not None and results[0].keypoints.data is not None)

        detections = []
        for i in range(len(boxes)):
            tid = int(boxes.id[i]) if has_ids else (i + 1)
            bbox = tuple(map(int, boxes.xyxy[i].tolist()))
            conf = float(boxes.conf[i])
            kpts = results[0].keypoints.data[i].cpu().numpy() if has_kpts else None

            detections.append({
                "track_id": tid,
                "bbox": bbox,
                "keypoints": kpts,
                "conf": conf
            })

        return detections

    def process_frame(self, frame, frame_idx=None, current_time=None, video_fps=25.0, single_image=False, draw_configured_zones=True):
        """
        Processes a single video frame through the full hybrid pipeline:
        Detection -> Tracking -> Track State -> 5 Detectors -> HUD & Alerts.
        Supports single_image=True for standalone photo / audit evaluation.
        """
        self.frame_count += 1
        idx = frame_idx if frame_idx is not None else self.frame_count

        # Timing abstraction: Use video-relative time for recorded files, wall-clock for live
        if current_time is not None:
            t_sec = current_time
        else:
            t_sec = idx / float(video_fps)

        # Calculate processing FPS
        now = time.time()
        dt = now - self.prev_time
        if dt > 0:
            self.current_fps = 0.9 * self.current_fps + 0.1 * (1.0 / dt)
        self.prev_time = now

        # Step 1: Draw Safety Zones on Frame if enabled and relevant
        fh, fw = frame.shape[:2]
        should_draw_zones = draw_configured_zones and self.enable_restricted_zones and bool(self.zones)
        if (fw < 800 or fh < 500) and single_image:
            # Standalone photo does not match the 1280x720 surveillance camera layout
            should_draw_zones = False
        apply_zones = self.zones if should_draw_zones else {}

        if should_draw_zones:
            frame = draw_zones(frame, self.zones)

        # Step 2: Single Shared YOLO Forward Pass + ByteTrack
        detections = self._extract_detections(frame)

        # Step 3: Update Central Track State Manager
        self.track_manager.update(detections, idx, t_sec, apply_zones)
        active_tracks = self.track_manager.get_active_tracks(max_lost=3)

        # Step 4: Run Safety Detectors on Active Tracks
        frame_alerts = []

        # 4A. Fall Detection & Worker Collapse Verification
        frame, fall_alerts = self.fall_detector.process_tracks(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
        frame_alerts.extend(fall_alerts)

        # 4B-4D. Restricted Area & Zone Monitoring (Only if feature is enabled)
        if self.enable_restricted_zones and apply_zones:
            # 4B. Unauthorized Zone Entry Detection
            frame, unauth_alerts = self.unauthorized_detector.process_tracks(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
            frame_alerts.extend(unauth_alerts)

            # 4C. Prolonged Machine Proximity Detection
            frame, prox_alerts = self.prolonged_detector.process_tracks(frame, active_tracks, apply_zones, idx, t_sec)
            frame_alerts.extend(prox_alerts)

            # 4D. Loitering Detection
            frame, loiter_alerts = self.loitering_detector.process_tracks(frame, active_tracks, apply_zones, idx, t_sec)
            frame_alerts.extend(loiter_alerts)

        # 4E. Unsafe Posture, Kinematic Pose, Sleeping & Ergonomics Detection
        frame, posture_alerts = self.posture_detector.process_tracks(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
        frame_alerts.extend(posture_alerts)

        # 4F. Eating Detection
        if len(active_tracks) > 0 or (idx % self.worker_cadence == 0) or single_image:
            try:
                frame, eat_alerts = self.eating_detector.process_frame(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
                frame_alerts.extend(eat_alerts)
            except Exception as e:
                print(f"[Pipeline WARNING] Eating detector error: {e}")

        # 4G. Smoking Detection
        if len(active_tracks) > 0 or (idx % self.worker_cadence == 0) or single_image:
            try:
                frame, smoke_alerts = self.smoking_detector.process_frame(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
                frame_alerts.extend(smoke_alerts)
            except Exception as e:
                print(f"[Pipeline WARNING] Smoking detector error: {e}")

        # 4H. Mobile Phone Detection
        if len(active_tracks) > 0 or (idx % self.worker_cadence == 0) or single_image:
            try:
                frame, mobile_alerts = self.mobile_detector.process_frame(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
                frame_alerts.extend(mobile_alerts)
            except Exception as e:
                print(f"[Pipeline WARNING] Mobile detector error: {e}")

        # 4I. Fire & Smoke Detection
        try:
            frame, fire_alerts = self.fire_detector.process_frame(frame, active_tracks, apply_zones, idx, t_sec, single_image=single_image)
            frame_alerts.extend(fire_alerts)
        except Exception as e:
            print(f"[Pipeline WARNING] Fire detector error: {e}")


        # Step 5: Draw Person Bounding Boxes and IDs
        s = get_render_scales(frame)
        for tid, track in active_tracks.items():
            x1, y1, x2, y2 = [int(v) for v in track.bbox]
            foot_x, foot_y = [int(v) for v in track.foot_point]

            # Ground contact foot point marker
            cv2.circle(frame, (foot_x, foot_y), max(4, int(5 * s["scale"])), (0, 255, 255), -1)

            # If no active alert on person, draw normal status box with solid pill badge
            if not track.current_alerts:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), s["box_lw"])
                conf_val = getattr(track, 'conf', 0.90)
                label = f"Worker #{tid} [Conf: {conf_val:.2f}]"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"], s["font_th"])
                pad_x = max(6, int(8 * s["scale"]))
                pad_y = max(4, int(6 * s["scale"]))
                ry1 = max(s["header_h"] + 5, y1 - th - pad_y * 2)
                ry2 = ry1 + th + pad_y * 2
                cv2.rectangle(frame, (x1, ry1), (min(frame.shape[1], x1 + tw + pad_x * 2), ry2), (0, 180, 0), -1)
                cv2.putText(frame, label, (x1 + pad_x, ry2 - pad_y),
                            cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"], (255, 255, 255), s["font_th"], cv2.LINE_AA)

            # Clear single-frame alert markers for next iteration
            track.current_alerts.clear()

        # Step 6: Render HUD, Active Banners, and Status Bar
        frame = self.alert_manager.draw_hud(frame, t_sec, fps=self.current_fps, frame_idx=idx)

        return frame, frame_alerts


def run_pipeline(source=0, output_path=None):
    """Main CLI execution loop."""
    # Convert numeric camera index
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Pipeline ERROR] Could not open video source: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    is_live = (source == 0)
    print(f"[Pipeline] Video Source: {source} | Resolution: {w}x{h} | FPS: {fps:.1f} | Total Frames: {total_frames}")

    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        print(f"[Pipeline] Saving output recording to: {output_path}")

    pipeline = IndustrialSafetyPipeline()
    frame_idx = 0

    print("[Pipeline] Running stream. Press 'q' to quit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time() if is_live else (frame_idx / fps)
        processed_frame, alerts = pipeline.process_frame(
            frame, frame_idx=frame_idx, current_time=current_time, video_fps=fps,
            draw_configured_zones=(not is_live)
        )

        cv2.imshow("Industrial Safety AI Monitor", processed_frame)
        if writer:
            writer.write(processed_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Pipeline] User requested quit.")
            break

        frame_idx += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\n[Pipeline] Completed processing {frame_idx} frames.")
    print(f"[Pipeline] Events database saved at: {pipeline.alert_manager.db_path}")
    print(f"[Pipeline] Evidence snapshots saved at: {pipeline.alert_manager.evidence_dir}")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    out = sys.argv[2] if len(sys.argv) > 2 else None
    run_pipeline(src, out)
