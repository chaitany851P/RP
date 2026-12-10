"""
Track State Manager for Industrial Safety Detection System.
Maintains persistent track records, movement trajectories, zone dwell times,
and handles short occlusions with a configurable lost-track grace period.
"""

import numpy as np
from collections import deque
from utils.zone import get_foot_point, get_centroid, point_in_polygon


class TrackState:
    def __init__(self, track_id, bbox, keypoints, frame_idx, current_time, conf=0.90):
        self.track_id = int(track_id)
        self.bbox = bbox
        self.keypoints = keypoints
        self.conf = float(conf)
        self.center = get_centroid(bbox)
        self.foot_point = get_foot_point(bbox, keypoints)

        self.first_seen_frame = frame_idx
        self.last_seen_frame = frame_idx
        self.first_seen_time = current_time
        self.last_seen_time = current_time
        self.lost_frames = 0

        # Trajectory history: deque of (frame_idx, current_time, foot_point, center)
        self.history = deque(maxlen=150)
        self.history.append((frame_idx, current_time, self.foot_point, self.center))

        # Zone States: zone_name -> dict
        # { 'in_zone': bool, 'entry_frame': int, 'entry_time': float,
        #   'consecutive_frames': int, 'accumulated_seconds': float, 'last_active_time': float }
        self.zone_states = {}

        # Fall State Machine: NORMAL -> POSSIBLE_FALL -> FALL_CONFIRMED
        self.fall_state = "NORMAL"
        self.fall_candidate_frames = 0
        self.fall_candidate_time = 0.0

        # Posture state
        self.unsafe_posture_frames = 0
        self.last_posture_issues = []

        # Current alert tags for UI overlay
        self.current_alerts = {}

    def update(self, bbox, keypoints, frame_idx, current_time, zones, conf=None):
        self.bbox = bbox
        self.keypoints = keypoints
        if conf is not None:
            self.conf = float(conf)
        self.center = get_centroid(bbox)
        self.foot_point = get_foot_point(bbox, keypoints)
        self.last_seen_frame = frame_idx
        self.last_seen_time = current_time
        self.lost_frames = 0

        self.history.append((frame_idx, current_time, self.foot_point, self.center))

        # Update Zone Memberships
        for zname, zinfo in zones.items():
            poly = zinfo.get("polygon", [])
            in_poly = point_in_polygon(self.foot_point, poly)

            if zname not in self.zone_states:
                self.zone_states[zname] = {
                    "in_zone": False,
                    "entry_frame": frame_idx,
                    "entry_time": current_time,
                    "consecutive_frames": 0,
                    "accumulated_seconds": 0.0,
                    "last_active_time": current_time,
                    "last_active_frame": frame_idx
                }

            zstate = self.zone_states[zname]

            if in_poly:
                if not zstate["in_zone"]:
                    # Just entered or re-entered
                    zstate["in_zone"] = True
                    zstate["entry_frame"] = frame_idx
                    zstate["entry_time"] = current_time

                zstate["consecutive_frames"] += 1
                dt = max(0.0, current_time - zstate["last_active_time"])
                # Limit dt jump to avoid massive jumps if dropped
                if dt < 1.0:
                    zstate["accumulated_seconds"] += dt
                zstate["last_active_time"] = current_time
                zstate["last_active_frame"] = frame_idx
            else:
                zstate["in_zone"] = False
                zstate["consecutive_frames"] = 0
                # Decay accumulated seconds slowly when person leaves, instead of dropping to zero instantly
                # This prevents dodging proximity timers by stepping out for 1 second
                dt = max(0.0, current_time - zstate["last_active_time"])
                if dt > 10.0:  # Reset if absent for more than 10 seconds
                    zstate["accumulated_seconds"] = max(0.0, zstate["accumulated_seconds"] - dt * 0.2)

    def mark_lost(self):
        self.lost_frames += 1

    def get_dispersion_radius(self, window_frames=60):
        """
        Calculates the maximum distance from centroid across the last window_frames.
        A low dispersion radius means the person is loitering in place.
        """
        if len(self.history) < 5:
            return 999.0

        recent = [p[2] for p in list(self.history)[-window_frames:]]  # foot points
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)

        max_dist = max(np.hypot(x - mean_x, y - mean_y) for x, y in zip(xs, ys))
        return float(max_dist)

    def get_net_displacement(self, window_frames=60):
        """Calculates Euclidean distance between start and end of trajectory window."""
        if len(self.history) < 2:
            return 0.0
        recent = [p[2] for p in list(self.history)[-window_frames:]]
        p_start = recent[0]
        p_end = recent[-1]
        return float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))


class TrackStateManager:
    def __init__(self, lost_grace_frames=30):
        self.lost_grace_frames = lost_grace_frames
        self.tracks = {}  # track_id -> TrackState

    def update(self, detections, frame_idx, current_time, zones):
        """
        detections: list of dicts:
          { 'track_id': int, 'bbox': (x1, y1, x2, y2), 'keypoints': array or None, 'conf': float }
        """
        active_ids = set()

        for det in detections:
            tid = det["track_id"]
            active_ids.add(tid)
            bbox = det["bbox"]
            kpts = det.get("keypoints")

            conf = det.get("conf", 0.90)

            if tid not in self.tracks:
                self.tracks[tid] = TrackState(tid, bbox, kpts, frame_idx, current_time, conf=conf)
            self.tracks[tid].update(bbox, kpts, frame_idx, current_time, zones, conf=conf)

        # Mark tracks not seen in this frame
        to_delete = []
        for tid, track in self.tracks.items():
            if tid not in active_ids:
                track.mark_lost()
                if track.lost_frames > self.lost_grace_frames:
                    to_delete.append(tid)

        # Remove dead tracks
        for tid in to_delete:
            del self.tracks[tid]

        return self.tracks

    def get_active_tracks(self, max_lost=3):
        """Returns only tracks that are currently visible or briefly occluded (<= max_lost frames)."""
        return {tid: t for tid, t in self.tracks.items() if t.lost_frames <= max_lost}
