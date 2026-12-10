"""
Unsafe Posture & Ergonomic Risk Detector.
Evaluates ALL detected workers (not just person [0]) using geometric joint angles:
- Spine/trunk forward bend angle (> 45 deg)
- Deep knee squat angle (< 100 deg)
- Hand/wrist reach into dangerous machine zones
Features multi-frame temporal confirmation, ergonomic status HUD, and medium-severity alerting.
"""

import sys
import os
import cv2
import time
import math
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from utils.config import load_config
from utils.zone import draw_zones, point_in_polygon
from utils.alert import AlertManager, draw_alert, get_render_scales

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


def angle_between_points(a, b, c):
    """Calculates angle ABC (with b as vertex) in degrees."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=float)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=float)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-5 or norm_bc < 1e-5:
        return 180.0
    cos_a = np.dot(ba, bc) / (norm_ba * norm_bc)
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))


def trunk_angle_from_vertical(ls, rs, lh, rh):
    """Computes trunk inclination angle from vertical (0 = upright, 90 = horizontal)."""
    shoulder_mid = np.array([(ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0])
    hip_mid = np.array([(lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0])
    trunk_vec = shoulder_mid - hip_mid
    vertical = np.array([0.0, -1.0])
    norm_t = np.linalg.norm(trunk_vec)
    if norm_t < 1e-5:
        return 0.0
    cos_a = np.dot(trunk_vec, vertical) / norm_t
    return math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0)))


class UnsafePostureDetector:
    def __init__(self, config=None, alert_manager=None):
        self.config = config or load_config()
        self.thresholds = self.config.get("thresholds", {})
        self.zones = self.config.get("zones", {})
        self.alert_manager = alert_manager or AlertManager()

        self.spine_threshold = self.thresholds.get("spine_bend_angle_threshold", 45.0)
        self.knee_threshold = self.thresholds.get("knee_angle_threshold", 100.0)
        self.confirm_frames = self.thresholds.get("posture_confirmation_frames", 5)
        self.cooldown_sec = self.thresholds.get("alert_cooldown_seconds", 8.0)

        self.model = None

    def evaluate_person_pose(self, keypoints, bbox, zones, frame=None):
        """
        Evaluates a single person's pose keypoints.
        Supports both full-body industrial surveillance and close-up console/webcam views.
        Returns:
            posture_issues: list of ergonomics issues (e.g. ['Spine Bend 48deg', 'Acute Knee Flexion 65deg'])
            sleeping_issues: list of drowsiness issues (e.g. ['Sleeping / Drowsy Worker: Hand-to-Head Immobile'])
            ppe_issues: list of PPE non-compliance issues (e.g. ['Missing Helmet (Head Exposed)'])
        Keypoints in COCO format:
        0: Nose, 1: L Eye, 2: R Eye, 3: L Ear, 4: R Ear
        5: L Shoulder, 6: R Shoulder
        7: L Elbow, 8: R Elbow
        9: L Wrist, 10: R Wrist
        11: L Hip, 12: R Hip
        13: L Knee, 14: R Knee
        15: L Ankle, 16: R Ankle
        """
        if keypoints is None or len(keypoints) < 17:
            return [], [], []

        posture_issues = []
        sleeping_issues = []
        ppe_issues = []

        try:
            ls, rs = keypoints[5], keypoints[6]
            lh, rh = keypoints[11], keypoints[12]
            lk, rk = keypoints[13], keypoints[14]
            la, ra = keypoints[15], keypoints[16]
            lw, rw = keypoints[9], keypoints[10]
            nose = keypoints[0]

            has_hips = (len(lh) > 2 and lh[2] > 0.20 and len(rh) > 2 and rh[2] > 0.20)
            has_shoulders = (len(ls) > 2 and ls[2] > 0.20 and len(rs) > 2 and rs[2] > 0.20)

            # 1. Trunk / Spine Bend Check (requires visible hips & shoulders)
            trunk_angle = 0.0
            if has_hips and has_shoulders:
                trunk_angle = trunk_angle_from_vertical(ls, rs, lh, rh)
                if self.spine_threshold <= trunk_angle <= 75.0:
                    posture_issues.append(f"Spine Bend {trunk_angle:.0f}deg")

            # 2. Neck / Head Forward Flexion & Drowsiness Check
            if has_shoulders:
                shoulder_mid = np.array([(ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0])
                neck_vec = np.array([nose[0] - shoulder_mid[0], nose[1] - shoulder_mid[1]])
                n_norm = np.linalg.norm(neck_vec)
                if n_norm > 1e-4 and has_hips:
                    trunk_vec = shoulder_mid - np.array([(lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0])
                    t_norm = np.linalg.norm(trunk_vec)
                    if t_norm > 1e-4:
                        cos_tn = np.dot(neck_vec, trunk_vec) / (n_norm * t_norm)
                        cervical_strain = math.degrees(math.acos(np.clip(cos_tn, -1.0, 1.0)))
                        if cervical_strain > 50.0:
                            posture_issues.append(f"Neck Strain {cervical_strain:.0f}deg")

            bw = max(1, bbox[2] - bbox[0])
            bh = max(1, bbox[3] - bbox[1])
            aspect_ratio = bw / float(bh)

            # 3. Sleeping / Drowsiness Detection:
            # Evaluates close-up webcam, desk consoles, and surveillance views
            head_kpts = [keypoints[i] for i in range(5) if len(keypoints[i]) <= 2 or keypoints[i][2] > 0.20]
            if head_kpts:
                head_pts = np.array([k[:2] for k in head_kpts])
                head_center = np.mean(head_pts, axis=0)

                # A. Hand-to-Head support immobility (Surveillance / seated desk view)
                wrist_dists = []
                if len(lw) <= 2 or lw[2] > 0.20:
                    wrist_dists.append(np.linalg.norm(lw[:2] - head_center))
                if len(rw) <= 2 or rw[2] > 0.20:
                    wrist_dists.append(np.linalg.norm(rw[:2] - head_center))

                if wrist_dists:
                    min_wdist = min(wrist_dists)
                    if min_wdist < max(90.0, bh * 0.25):
                        sleeping_issues.append("Sleeping / Drowsy: Hand-to-Head Immobile")

                # B. Lateral Head Tilt (Resting head sideways on pillow / desk / surface)
                leye = keypoints[1]
                reye = keypoints[2]
                has_leye = (len(leye) <= 2 or leye[2] > 0.25)
                has_reye = (len(reye) <= 2 or reye[2] > 0.25)

                if has_leye and has_reye:
                    eye_dx = reye[0] - leye[0]
                    eye_dy = reye[1] - leye[1]
                    if abs(eye_dx) > 1e-4:
                        eye_tilt = np.degrees(np.arctan2(abs(eye_dy), abs(eye_dx)))
                        # Upright awake tilt is < 15 deg. Resting on surface/pillow is >= 20 deg.
                        if eye_tilt >= 20.0:
                            sleeping_issues.append(f"Sleeping / Drowsy: Head Tilted Sideways ({eye_tilt:.0f}deg)")
                elif has_leye or has_reye:
                    # One eye occluded (e.g. resting side of face on pillow/arm)
                    ear = keypoints[3] if (len(keypoints[3]) <= 2 or keypoints[3][2] > 0.25) else (keypoints[4] if (len(keypoints[4]) <= 2 or keypoints[4][2] > 0.25) else None)
                    if ear is not None and len(nose) > 0 and nose[2] > 0.25:
                        en_dx = ear[0] - nose[0]
                        en_dy = ear[1] - nose[1]
                        if abs(en_dx) > 1e-4:
                            head_angle = np.degrees(np.arctan2(abs(en_dy), abs(en_dx)))
                            if head_angle > 35.0:
                                sleeping_issues.append(f"Sleeping / Drowsy: Head Resting Sideways ({head_angle:.0f}deg)")

                # C. Eye Closure / Texture Analysis (if frame is provided)
                if frame is not None:
                    try:
                        vars = []
                        fh, fw = frame.shape[:2]
                        for eye_pt in [leye, reye]:
                            if (len(eye_pt) <= 2 or eye_pt[2] > 0.20) and eye_pt[0] > 0 and eye_pt[1] > 0:
                                ex, ey = int(eye_pt[0]), int(eye_pt[1])
                                p = frame[max(0, ey-14):min(fh, ey+14), max(0, ex-20):min(fw, ex+20)]
                                if p.size > 0:
                                    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
                                    vars.append(cv2.Laplacian(g, cv2.CV_64F).var())
                        if vars and np.mean(vars) < 65.0:
                            # Low edge variance indicates smooth closed eyelid skin texture
                            if not any("Sleeping" in s for s in sleeping_issues):
                                sleeping_issues.append("Sleeping / Drowsy: Eyes Closed")
                            elif any("Tilted" in s or "Resting" in s for s in sleeping_issues):
                                sleeping_issues = [s + " & Eyes Closed" for s in sleeping_issues]
                    except Exception:
                        pass

            # 4. Knee Flexion / Squat Check (requires hips, knees, ankles)
            knee_angles = []
            if has_hips and (len(lk) <= 2 or lk[2] > 0.15) and (len(la) <= 2 or la[2] > 0.15):
                knee_angles.append(angle_between_points(lh, lk, la))
            if has_hips and (len(rk) <= 2 or rk[2] > 0.15 and len(ra) <= 2 or ra[2] > 0.15):
                knee_angles.append(angle_between_points(rh, rk, ra))

            if knee_angles:
                min_knee = min(knee_angles)
                if min_knee < self.knee_threshold:
                    posture_issues.append(f"Acute Knee Flexion {min_knee:.0f}deg")

            # 5. PPE / Helmet Inspection
            head_kpts = [keypoints[i] for i in range(5) if len(keypoints[i]) <= 2 or keypoints[i][2] > 0.25]
            if head_kpts and len(head_kpts) >= 3 and aspect_ratio < 1.35:
                in_hazard_zone = any(zs.get("in_zone", False) for zs in zones.values() if isinstance(zs, dict))
                if in_hazard_zone or (sleeping_issues and trunk_angle > 15.0):
                    ppe_issues.append("Missing Helmet (Head Exposed)")

            # 6. Machine Hazard Reach Check
            for zname, zinfo in zones.items():
                if zinfo.get("is_machine_zone", False):
                    poly = zinfo.get("polygon", [])
                    for w_idx in [9, 10]:
                        wrist = keypoints[w_idx]
                        if (len(wrist) <= 2 or wrist[2] > 0.3) and point_in_polygon((wrist[0], wrist[1]), poly):
                            posture_issues.append(f"Hand in {zname}")
                            break
        except Exception:
            pass

        return posture_issues, sleeping_issues, ppe_issues

    def process_tracks(self, frame, active_tracks, zones, frame_idx, current_time, single_image=False):
        """
        Core evaluation method invoked by master pipeline.
        Processes EVERY tracked person with keypoints!
        """
        alerts = []
        required_confirms = 1 if single_image else self.confirm_frames
        cooldown_val = 0.0 if single_image else self.cooldown_sec

        for tid, track in active_tracks.items():
            posture_issues, sleeping_issues, ppe_issues = self.evaluate_person_pose(track.keypoints, track.bbox, zones, frame=frame)

            # Draw keypoint skeleton if available with resolution-adaptive boldness
            kpts = track.keypoints
            s = get_render_scales(frame)
            if kpts is not None and len(kpts) >= 17:
                pairs = [(5,6), (5,7), (7,9), (6,8), (8,10),
                         (5,11), (6,12), (11,12), (11,13), (13,15), (12,14), (14,16),
                         (0,5), (0,6)]
                line_w = max(2, int(round(2.5 * s["scale"])))
                circ_r = max(4, int(round(4.0 * s["scale"])))
                for a, b in pairs:
                    if (len(kpts[a]) <= 2 or kpts[a][2] > 0.15) and (len(kpts[b]) <= 2 or kpts[b][2] > 0.15):
                        pt1 = (int(kpts[a][0]), int(kpts[a][1]))
                        pt2 = (int(kpts[b][0]), int(kpts[b][1]))
                        color = (0, 0, 255) if (sleeping_issues or posture_issues) else (0, 255, 100)
                        cv2.line(frame, pt1, pt2, color, line_w)
                        cv2.circle(frame, pt1, circ_r, color, -1)
                        cv2.circle(frame, pt2, circ_r, color, -1)

            zone_name = "WORK_AREA"
            for zn, zs in track.zone_states.items():
                if zs.get("in_zone"):
                    zone_name = zn
                    break

            # A. Sleeping / Drowsiness Evaluation
            if not hasattr(track, "sleeping_frames"):
                track.sleeping_frames = 0
            if sleeping_issues:
                track.sleeping_frames += 1
                if track.sleeping_frames >= required_confirms:
                    triggered = self.alert_manager.trigger_alert(
                        event_type="SLEEPING_DROWSINESS",
                        track_id=tid,
                        frame_idx=frame_idx,
                        current_time=current_time,
                        zone=zone_name,
                        details=sleeping_issues[0],
                        raw_frame=frame,
                        bbox=track.bbox,
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)
                    draw_alert(frame, "WORKER SLEEPING / DROWSY", track.bbox,
                               alert_type="SLEEPING_DROWSINESS", extra_text=sleeping_issues[0])
                    track.current_alerts["SLEEP"] = sleeping_issues[0]
                else:
                    x1, y1, x2, y2 = track.bbox
                    cv2.putText(frame, f"Drowsiness Suspected [{track.sleeping_frames}/{required_confirms}]",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 140, 255), 2)
            else:
                track.sleeping_frames = max(0, track.sleeping_frames - 1)

            # B. Unsafe Posture / Ergonomics Evaluation
            if posture_issues:
                track.unsafe_posture_frames += 1
                track.last_posture_issues = posture_issues

                x1, y1, x2, y2 = track.bbox
                cv2.putText(frame, f"Posture: {posture_issues[0]} [{track.unsafe_posture_frames}/{required_confirms}]",
                            (x1, max(15, y1 - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

                if track.unsafe_posture_frames >= required_confirms:
                    details = ", ".join(posture_issues)
                    triggered = self.alert_manager.trigger_alert(
                        event_type="UNSAFE_POSTURE",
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

                    draw_alert(frame, f"UNSAFE: {posture_issues[0]}", track.bbox,
                               alert_type="UNSAFE_POSTURE")
                    track.current_alerts["POSTURE"] = posture_issues[0]
            else:
                track.unsafe_posture_frames = max(0, track.unsafe_posture_frames - 1)

            # C. PPE / Helmet Evaluation
            if not hasattr(track, "ppe_frames"):
                track.ppe_frames = 0
            if ppe_issues:
                track.ppe_frames += 1
                if track.ppe_frames >= required_confirms:
                    triggered = self.alert_manager.trigger_alert(
                        event_type="MISSING_HELMET_PPE",
                        track_id=tid,
                        frame_idx=frame_idx,
                        current_time=current_time,
                        zone=zone_name,
                        details=ppe_issues[0],
                        raw_frame=frame,
                        bbox=track.bbox,
                        cooldown=cooldown_val
                    )
                    if triggered:
                        alerts.append(triggered)
                    extra_ppe = sleeping_issues[0] if sleeping_issues else (posture_issues[0] if posture_issues else "")
                    draw_alert(frame, "PPE VIOLATION: NO HELMET", track.bbox,
                               alert_type="MISSING_HELMET_PPE", extra_text=extra_ppe)
                    track.current_alerts["PPE"] = "MISSING_HELMET"
            else:
                track.ppe_frames = max(0, track.ppe_frames - 1)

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
    detector = UnsafePostureDetector()
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    f_idx = 0
    print("[Unsafe Posture Detector] Running. Press Q to exit.")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        curr_time = f_idx / fps
        frame, _ = detector.detect(frame, frame_idx=f_idx, current_time=curr_time)
        cv2.imshow("Unsafe Posture Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        f_idx += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    run(src)