"""
Unauthorized Danger Zone Entry Detector.
Detects when a tracked person steps into restricted or danger zones.
Uses bottom-center foot point for precise ground contact evaluation,
multi-frame entry confirmation (grace period), and cooldown to prevent alert flooding.
"""

import sys
import os
import cv2
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones, point_in_polygon
from utils.alert import AlertManager, draw_alert

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


class UnauthorizedEntryDetector:
    def __init__(self, config=None, alert_manager=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.grace_frames = self.thresholds.get("zone_grace_frames", 4)
        self.cooldown_sec = self.thresholds.get("alert_cooldown_seconds", 8.0)

        # Standalone model if run independently
        self.model = None

    def _is_unauthorized_zone(self, zone_name, zone_info):
        """Check if zone is configured as restricted/danger zone."""
        ztype = zone_info.get("type", "").lower()
        forbidden = [f.lower() for f in zone_info.get("forbidden", [])]
        alert_sec = zone_info.get("alert_after_seconds", 0)

        return (
            ztype == "unauthorized_entry"
            or "unauthorized_entry" in forbidden
            or alert_sec == 0
            or "danger" in zone_name.lower()
            or "restricted" in zone_name.lower()
        )

    def process_tracks(self, frame, active_tracks, zones, frame_idx, current_time, single_image=False):
        """
        Core evaluation method invoked by master pipeline.
        active_tracks: dict of {track_id: TrackState}
        """
        alerts = []
        required_grace = 1 if single_image else self.grace_frames

        for tid, track in active_tracks.items():
            for zname, zinfo in zones.items():
                if not self._is_unauthorized_zone(zname, zinfo):
                    continue

                zstate = track.zone_states.get(zname)
                if not zstate:
                    continue

                if zstate["in_zone"]:
                    elapsed_in_zone = max(0.0, current_time - zstate["entry_time"])

                    # Require consecutive frames inside zone before triggering (debouncing)
                    if zstate["consecutive_frames"] >= required_grace:
                        details = f"{elapsed_in_zone:.1f}s in {zname}"
                        # Attempt to trigger alert via AlertManager
                        triggered = self.alert_manager.trigger_alert(
                            event_type="UNAUTHORIZED_ZONE_ENTRY",
                            track_id=tid,
                            frame_idx=frame_idx,
                            current_time=current_time,
                            zone=zname,
                            details=details,
                            raw_frame=frame,
                            bbox=track.bbox,
                            cooldown=self.cooldown_sec
                        )
                        if triggered:
                            alerts.append(triggered)

                        # Highlight person on frame with danger box
                        draw_alert(frame, f"UNAUTHORIZED: {zname}", track.bbox,
                                   alert_type="UNAUTHORIZED_ZONE_ENTRY",
                                   extra_text=f"{elapsed_in_zone:.0f}s")
                        track.current_alerts["UNAUTHORIZED"] = zname

        return frame, alerts

    def detect(self, frame, frame_idx=0, current_time=None):
        """Standalone fallback method for running this detector alone."""
        if self.model is None and YOLO_AVAILABLE:
            model_path = os.path.join(os.path.dirname(__file__), "..", "yolov8n-pose.pt")
            if not os.path.exists(model_path):
                model_path = "yolov8n.pt"
            self.model = YOLO(model_path)

        now = current_time if current_time is not None else time.time()
        frame = draw_zones(frame, self.zones)

        if not self.model:
            return frame, []

        results = self.model.track(frame, persist=True, conf=0.35, classes=[0], verbose=False)
        detections = []
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                tid = int(boxes.id[i])
                bbox = tuple(map(int, boxes.xyxy[i].tolist()))
                kpts = results[0].keypoints.data[i].cpu().numpy() if results[0].keypoints is not None else None
                detections.append({"track_id": tid, "bbox": bbox, "keypoints": kpts})

        # Local track manager for standalone mode
        if not hasattr(self, "_local_track_manager"):
            from utils.tracker import TrackStateManager
            self._local_track_manager = TrackStateManager()

        tracks = self._local_track_manager.update(detections, frame_idx, now, self.zones)
        active_tracks = self._local_track_manager.get_active_tracks()

        frame, alerts = self.process_tracks(frame, active_tracks, self.zones, frame_idx, now)
        frame = self.alert_manager.draw_hud(frame, now, frame_idx=frame_idx)
        return frame, alerts


def run(source=0):
    cap = cv2.VideoCapture(source)
    detector = UnauthorizedEntryDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Unauthorized Entry Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Unauthorized Entry Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    run(src)
