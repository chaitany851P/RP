"""
Loitering & Suspicious Roaming Detector.
Tracks dwell duration and spatial dispersion inside restricted corridors and monitoring zones.
Distinguishes between normal pedestrian transit and unauthorized idling/loitering.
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


class LoiteringDetector:
    def __init__(self, config=None, alert_manager=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.loitering_seconds = self.thresholds.get("loitering_seconds", 6.0)
        self.cooldown_sec = self.thresholds.get("alert_cooldown_seconds", 8.0)
        self.max_dispersion_px = self.thresholds.get("loitering_max_dispersion_px", 250.0)

        self.model = None

    def _is_loitering_zone(self, zone_name, zone_info):
        """Identifies if a zone is designated for loitering/roaming monitoring."""
        ztype = zone_info.get("type", "").lower()
        forbidden = [f.lower() for f in zone_info.get("forbidden", [])]
        return (
            ztype == "loitering"
            or "loitering" in forbidden
            or "loiter" in zone_name.lower()
            or "walkway" in zone_name.lower()
            or "corridor" in zone_name.lower()
            or "hallway" in zone_name.lower()
        )

    def process_tracks(self, frame, active_tracks, zones, frame_idx, current_time):
        """
        Core evaluation method invoked by master pipeline.
        active_tracks: dict of {track_id: TrackState}
        """
        alerts = []

        for tid, track in active_tracks.items():
            # Check zones designated for loitering
            for zname, zinfo in zones.items():
                if not self._is_loitering_zone(zname, zinfo):
                    continue

                zstate = track.zone_states.get(zname)
                if not zstate:
                    continue

                if zstate["in_zone"]:
                    elapsed = max(0.0, current_time - zstate["entry_time"])
                    limit = zinfo.get("alert_after_seconds", self.loitering_seconds)
                    if limit <= 0:
                        limit = self.loitering_seconds

                    # Draw breadcrumb trajectory trail
                    recent_pts = [p[3] for p in list(track.history)[-30:]]  # center points
                    for i in range(1, len(recent_pts)):
                        cv2.line(frame, recent_pts[i-1], recent_pts[i], (0, 200, 255), 1)

                    # Show live dwell timer under bounding box
                    x1, y1, x2, y2 = track.bbox
                    cv2.putText(frame, f"Dwell: {elapsed:.1f}s / {limit:.0f}s",
                                (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

                    # Loitering condition: Time threshold met AND movement remains confined
                    dispersion = track.get_dispersion_radius(window_frames=60)
                    is_confined = dispersion < self.max_dispersion_px

                    if elapsed >= limit and is_confined:
                        details = f"{elapsed:.1f}s in {zname} (disp={dispersion:.0f}px)"
                        triggered = self.alert_manager.trigger_alert(
                            event_type="LOITERING",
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

                        draw_alert(frame, f"LOITERING: {zname}", track.bbox,
                                   alert_type="LOITERING",
                                   extra_text=f"{elapsed:.0f}s")
                        track.current_alerts["LOITERING"] = zname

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
    detector = LoiteringDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Loitering Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Loitering Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    run(src)
