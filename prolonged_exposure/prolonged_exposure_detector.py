"""
Prolonged Machine Proximity Detector.
Tracks cumulative time spent by workers inside designated machine operating/proximity zones.
Features configurable exposure thresholds, visual countdown/progress bars,
graceful departure decay, and high-severity alert triggering.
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


class ProlongedExposureDetector:
    def __init__(self, config=None, alert_manager=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.exposure_threshold = self.thresholds.get("proximity_seconds", 5.0)
        self.cooldown_sec = self.thresholds.get("alert_cooldown_seconds", 8.0)
        self.model = None

    def _is_machine_zone(self, zone_name, zone_info):
        """Identifies if a zone represents a machine proximity area."""
        return (
            zone_info.get("is_machine_zone", False)
            or zone_info.get("type", "").lower() == "machine_proximity"
            or "prolonged_exposure" in [f.lower() for f in zone_info.get("forbidden", [])]
            or "machine" in zone_name.lower()
            or "fan" in zone_name.lower()
        )

    def process_tracks(self, frame, active_tracks, zones, frame_idx, current_time):
        """
        Core evaluation method invoked by master pipeline.
        active_tracks: dict of {track_id: TrackState}
        """
        alerts = []

        for tid, track in active_tracks.items():
            for zname, zinfo in zones.items():
                if not self._is_machine_zone(zname, zinfo):
                    continue

                zstate = track.zone_states.get(zname)
                if not zstate:
                    continue

                accumulated = zstate["accumulated_seconds"]
                limit = zinfo.get("alert_after_seconds", self.exposure_threshold)
                if limit <= 0:
                    limit = self.exposure_threshold

                # Draw Visual Exposure Progress Bar above or below bbox
                if accumulated > 0.5:
                    x1, y1, x2, y2 = track.bbox
                    bar_w = max(40, x2 - x1)
                    progress = min(1.0, accumulated / limit)
                    fill_w = int(bar_w * progress)

                    bar_color = (0, 255, 0) if progress < 0.6 else ((0, 165, 255) if progress < 1.0 else (0, 0, 255))
                    bar_y = y2 + 6
                    cv2.rectangle(frame, (x1, bar_y), (x1 + bar_w, bar_y + 8), (40, 40, 40), -1)
                    cv2.rectangle(frame, (x1, bar_y), (x1 + fill_w, bar_y + 8), bar_color, -1)
                    cv2.putText(frame, f"Mach Exp: {accumulated:.1f}s / {limit:.0f}s", (x1, bar_y + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, bar_color, 1)

                # Check if threshold reached
                if accumulated >= limit:
                    details = f"{accumulated:.1f}s near machine {zname}"
                    triggered = self.alert_manager.trigger_alert(
                        event_type="PROLONGED_MACHINE_PROXIMITY",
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

                    draw_alert(frame, f"PROLONGED: {zname}", track.bbox,
                               alert_type="PROLONGED_MACHINE_PROXIMITY",
                               extra_text=f"{accumulated:.0f}s / {limit:.0f}s")
                    track.current_alerts["PROLONGED"] = zname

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

        if not hasattr(self, "_local_track_manager"):
            from utils.tracker import TrackStateManager
            self._local_track_manager = TrackStateManager()

        self._local_track_manager.update(detections, frame_idx, now, self.zones)
        active_tracks = self._local_track_manager.get_active_tracks()

        frame, alerts = self.process_tracks(frame, active_tracks, self.zones, frame_idx, now)
        frame = self.alert_manager.draw_hud(frame, now, frame_idx=frame_idx)
        return frame, alerts


def run(source=0):
    cap = cv2.VideoCapture(source)
    detector = ProlongedExposureDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Prolonged Exposure Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Prolonged Exposure Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    run(src)
