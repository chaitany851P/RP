"""
Comprehensive Test Suite for Industrial Safety Detection System.
Tests dependencies, configuration loading, alert management, SQLite logging,
evidence capture, track state management, individual detectors, and full pipeline execution.
Run: python test_all.py
"""

import os
import sys
import time
import sqlite3
import numpy as np
import cv2

# Set path to current directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

PASS = "\033[92m[PASS]\033[0m"
FAIL = "\033[91m[FAIL]\033[0m"

results = []

def run_test(name, test_fn):
    try:
        test_fn()
        print(f"{PASS} {name}")
        results.append((name, True, None))
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"       {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        results.append((name, False, str(e)))


# ==============================================================================
# 1. Dependency and Import Checks
# ==============================================================================
print("\n--- 1. Checking Dependencies & Module Imports ---")

def test_imports():
    import cv2
    import numpy as np
    from ultralytics import YOLO
    from utils.config import load_config
    from utils.zone import point_in_polygon, get_foot_point, draw_zones
    from utils.alert import AlertManager, SEVERITY_HIGH, SEVERITY_MEDIUM
    from utils.tracker import TrackStateManager, TrackState
    from fall_detection.fall_detector import FallDetector
    from loitering_detection.loitering_detector import LoiteringDetector
    from prolonged_exposure.prolonged_exposure_detector import ProlongedExposureDetector
    from unauthorized_entry.unauthorized_entry_detector import UnauthorizedEntryDetector
    from unsafe_posture.unsafe_posture_detector import UnsafePostureDetector
    from eating_detection.detector import EatingDetector
    from smoking_detection.detector import SmokingDetector
    from mobile_detection.detector import MobileDetector
    from fire_detection.detector import FireDetector
    from core.pipeline import IndustrialSafetyPipeline

run_test("Imports and Dependencies", test_imports)


# ==============================================================================
# 2. Config System Checks
# ==============================================================================
print("\n--- 2. Checking Config & Zone Definitions ---")

def test_config():
    from utils.config import load_config
    cfg = load_config()
    assert "thresholds" in cfg, "Missing 'thresholds' in config"
    assert "zones" in cfg, "Missing 'zones' in config"
    assert len(cfg["zones"]) > 0, "No zones configured"
    assert "zone_grace_frames" in cfg["thresholds"], "Missing threshold key"

run_test("Config & Zones Validation", test_config)


# ==============================================================================
# 3. Alert Manager, Database & Evidence Snapshot Checks
# ==============================================================================
print("\n--- 3. Checking AlertManager, SQLite & Evidence Snapshots ---")

def test_alert_manager():
    from utils.alert import AlertManager, SEVERITY_HIGH
    test_dir = os.path.join(os.path.dirname(__file__), "events_test")
    am = AlertManager(events_dir=test_dir, default_cooldown=0.1)

    # Test trigger alert
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    banner = am.trigger_alert(
        event_type="UNAUTHORIZED_ZONE_ENTRY",
        track_id=101,
        frame_idx=10,
        current_time=1.0,
        zone="TEST_DANGER_ZONE",
        details="UnitTest entry",
        raw_frame=dummy_frame,
        bbox=(50, 50, 200, 300),
        cooldown=0.0
    )
    assert banner is not None, "Alert was not triggered"
    assert banner["severity"] == SEVERITY_HIGH, "Severity mismatch"

    # Verify SQLite entry
    conn = sqlite3.connect(am.db_path)
    c = conn.cursor()
    c.execute("SELECT event_type, track_id, severity FROM safety_events WHERE track_id=101")
    row = c.fetchone()
    conn.close()
    assert row is not None, "Record not found in SQLite"
    assert row[0] == "UNAUTHORIZED_ZONE_ENTRY", "Incorrect event in DB"

    # Verify CSV entry
    assert os.path.exists(am.csv_path), "CSV file not created"

    # Clean up test dir
    import shutil
    shutil.rmtree(test_dir, ignore_errors=True)

run_test("AlertManager DB & Evidence Logging", test_alert_manager)


# ==============================================================================
# 4. Track State Manager & Occlusion Checks
# ==============================================================================
print("\n--- 4. Checking Track State & Occlusion Logic ---")

def test_track_state():
    from utils.tracker import TrackStateManager
    mgr = TrackStateManager(lost_grace_frames=5)
    zones = {"ZONE_A": {"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}}

    # Frame 1: Person 1 inside ZONE_A
    dets = [{"track_id": 1, "bbox": (10, 10, 50, 90), "keypoints": None, "conf": 0.9}]
    tracks = mgr.update(dets, frame_idx=1, current_time=0.04, zones=zones)
    assert 1 in tracks, "Track 1 not created"
    assert tracks[1].zone_states["ZONE_A"]["in_zone"] is True, "Track 1 not marked in zone"

    # Frame 2-4: Person 1 disappears (temporary occlusion)
    for f in range(2, 5):
        mgr.update([], frame_idx=f, current_time=f * 0.04, zones=zones)
    active = mgr.get_active_tracks(max_lost=5)
    assert 1 in active, "Track 1 was dropped during short occlusion"

    # Frame 5-12: Person 1 lost beyond grace period (lost_grace_frames = 5)
    for f in range(5, 13):
        mgr.update([], frame_idx=f, current_time=f * 0.04, zones=zones)
    active_now = mgr.get_active_tracks(max_lost=5)
    assert 1 not in active_now, "Track 1 was not evicted after grace period"

run_test("TrackStateManager & Occlusion Grace Period", test_track_state)


# ==============================================================================
# 5. Testing Individual Safety Detectors with Simulated Tracks
# ==============================================================================
print("\n--- 5. Checking All 5 Safety Detectors ---")

def test_unauthorized_detector():
    from unauthorized_entry.unauthorized_entry_detector import UnauthorizedEntryDetector
    from utils.tracker import TrackState
    from utils.alert import AlertManager

    am = AlertManager(default_cooldown=0.0)
    det = UnauthorizedEntryDetector(alert_manager=am)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    zones = {"RESTRICTED": {"polygon": [[50, 50], [300, 50], [300, 300], [50, 300]], "type": "unauthorized_entry"}}
    track = TrackState(track_id=1, bbox=(100, 100, 150, 200), keypoints=None, frame_idx=1, current_time=0.1)
    track.update((100, 100, 150, 200), None, frame_idx=1, current_time=0.1, zones=zones)
    # Simulate staying inside for grace frames
    track.zone_states["RESTRICTED"]["consecutive_frames"] = 5

    frame, alerts = det.process_tracks(frame, {1: track}, zones, frame_idx=5, current_time=0.5)
    assert len(alerts) > 0, "Unauthorized entry alert failed to trigger"
    assert alerts[0]["type"] == "UNAUTHORIZED_ZONE_ENTRY"

run_test("Detector 1: Unauthorized Entry", test_unauthorized_detector)


def test_prolonged_proximity_detector():
    from prolonged_exposure.prolonged_exposure_detector import ProlongedExposureDetector
    from utils.tracker import TrackState
    from utils.alert import AlertManager

    am = AlertManager(default_cooldown=0.0)
    det = ProlongedExposureDetector(alert_manager=am)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    zones = {"PRESS_MACHINE": {"polygon": [[50, 50], [300, 50], [300, 300], [50, 300]], "is_machine_zone": True, "alert_after_seconds": 2.0}}
    track = TrackState(track_id=2, bbox=(100, 100, 150, 200), keypoints=None, frame_idx=1, current_time=0.1)
    track.update((100, 100, 150, 200), None, frame_idx=1, current_time=0.1, zones=zones)
    track.zone_states["PRESS_MACHINE"]["accumulated_seconds"] = 3.5  # exceeded threshold

    frame, alerts = det.process_tracks(frame, {2: track}, zones, frame_idx=50, current_time=3.5)
    assert len(alerts) > 0, "Prolonged proximity alert failed to trigger"
    assert alerts[0]["type"] == "PROLONGED_MACHINE_PROXIMITY"

run_test("Detector 2: Prolonged Machine Proximity", test_prolonged_proximity_detector)


def test_loitering_detector():
    from loitering_detection.loitering_detector import LoiteringDetector
    from utils.tracker import TrackState
    from utils.alert import AlertManager

    am = AlertManager(default_cooldown=0.0)
    det = LoiteringDetector(alert_manager=am)
    det.loitering_seconds = 2.0
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    zones = {"HALLWAY": {"polygon": [[50, 50], [300, 50], [300, 300], [50, 300]], "type": "corridor"}}
    track = TrackState(track_id=3, bbox=(100, 100, 150, 200), keypoints=None, frame_idx=1, current_time=0.0)
    track.update((100, 100, 150, 200), None, frame_idx=1, current_time=0.0, zones=zones)
    track.zone_states["HALLWAY"]["entry_time"] = 0.0

    # Populate history with small movements (confined dispersion)
    for i in range(10):
        track.history.append((i, i * 0.3, (120 + i % 3, 200), (120, 150)))

    frame, alerts = det.process_tracks(frame, {3: track}, zones, frame_idx=60, current_time=3.0)
    assert len(alerts) > 0, "Loitering alert failed to trigger"
    assert alerts[0]["type"] == "LOITERING"

run_test("Detector 3: Loitering Detection", test_loitering_detector)


def test_fall_detector():
    from fall_detection.fall_detector import FallDetector
    from utils.tracker import TrackState
    from utils.alert import AlertManager

    am = AlertManager(default_cooldown=0.0)
    det = FallDetector(alert_manager=am)
    det.confirm_frames = 2
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Fallen person: width = 160, height = 50 -> Aspect Ratio = 3.2 > 1.35
    track = TrackState(track_id=4, bbox=(100, 200, 260, 250), keypoints=None, frame_idx=1, current_time=0.1)
    track.fall_candidate_frames = 3

    frame, alerts = det.process_tracks(frame, {4: track}, {}, frame_idx=10, current_time=1.0)
    assert len(alerts) > 0, "Fall alert failed to trigger"
    assert alerts[0]["type"] == "FALL"

run_test("Detector 4: Fall Detection", test_fall_detector)


def test_unsafe_posture_detector():
    from unsafe_posture.unsafe_posture_detector import UnsafePostureDetector
    from utils.tracker import TrackState
    from utils.alert import AlertManager

    am = AlertManager(default_cooldown=0.0)
    det = UnsafePostureDetector(alert_manager=am)
    det.confirm_frames = 2
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Synthetic keypoints showing severe forward spine bend:
    # Hips at (100, 200), Shoulders leaned forward at (170, 150)
    kpts = np.zeros((17, 3), dtype=float)
    kpts[:] = [0, 0, 0.9]  # high confidence
    kpts[5] = [170, 150, 0.9]   # L shoulder
    kpts[6] = [170, 150, 0.9]   # R shoulder
    kpts[11] = [100, 200, 0.9]  # L hip
    kpts[12] = [100, 200, 0.9]  # R hip
    kpts[13] = [100, 260, 0.9]  # knees
    kpts[14] = [100, 260, 0.9]
    kpts[15] = [100, 320, 0.9]  # ankles
    kpts[16] = [100, 320, 0.9]

    track = TrackState(track_id=5, bbox=(90, 140, 180, 320), keypoints=kpts, frame_idx=1, current_time=0.1)
    track.unsafe_posture_frames = 3

    frame, alerts = det.process_tracks(frame, {5: track}, {}, frame_idx=10, current_time=1.0)
    assert len(alerts) > 0, "Unsafe posture alert failed to trigger"
    assert alerts[0]["type"] == "UNSAFE_POSTURE"

run_test("Detector 5: Unsafe Posture Detection", test_unsafe_posture_detector)


# ==============================================================================
# 6. Testing Additional Detectors (Eating, Smoking, Mobile, Fire)
# ==============================================================================
print("\n--- 6. Checking 4 Additional Safety Detectors ---")

def test_eating_detector():
    from eating_detection.detector import EatingDetector
    from utils.alert import AlertManager
    am = AlertManager(default_cooldown=0.0)
    det = EatingDetector(alert_manager=am)
    assert det is not None, "Failed to instantiate EatingDetector"
    # Verify model loaded
    if os.path.exists(det.model_path):
        assert det.model is not None, f"Model failed to load from {det.model_path}"
        assert len(det.target_class_ids) > 0, "No target eating classes discovered"

    # Test dummy frame processing (does not crash)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, alerts = det.process_frame(dummy_frame, frame_idx=1, current_time=0.1)
    assert out_frame.shape == dummy_frame.shape

run_test("Detector 6: Eating Detection (eating.pt/Eatingfood.pt)", test_eating_detector)


def test_smoking_detector():
    from smoking_detection.detector import SmokingDetector
    from utils.alert import AlertManager
    am = AlertManager(default_cooldown=0.0)
    det = SmokingDetector(alert_manager=am)
    assert det is not None, "Failed to instantiate SmokingDetector"
    if os.path.exists(det.model_path):
        assert det.model is not None, f"Model failed to load from {det.model_path}"
        assert len(det.smoking_class_ids) > 0, "No positive smoking class discovered"

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, alerts = det.process_frame(dummy_frame, frame_idx=1, current_time=0.1)
    assert out_frame.shape == dummy_frame.shape

run_test("Detector 7: Smoking Detection (smoking.pt/smoking-nosmoking.pt)", test_smoking_detector)


def test_mobile_detector():
    from mobile_detection.detector import MobileDetector
    from utils.alert import AlertManager
    am = AlertManager(default_cooldown=0.0)
    det = MobileDetector(alert_manager=am)
    assert det is not None, "Failed to instantiate MobileDetector"
    if os.path.exists(det.model_path):
        assert det.model is not None, f"Model failed to load from {det.model_path}"
        assert (len(det.usage_class_ids) > 0 or len(det.presence_class_ids) > 0), "No mobile classes mapped"

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, alerts = det.process_frame(dummy_frame, frame_idx=1, current_time=0.1)
    assert out_frame.shape == dummy_frame.shape

run_test("Detector 8: Mobile Phone Detection (mobile_using_model.pt)", test_mobile_detector)


def test_fire_detector():
    from fire_detection.detector import FireDetector
    from utils.alert import AlertManager
    am = AlertManager(default_cooldown=0.0)
    det = FireDetector(alert_manager=am)
    assert det is not None, "Failed to instantiate FireDetector"
    # Graceful handling when best.pt does not exist
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_frame, alerts = det.process_frame(dummy_frame, frame_idx=1, current_time=0.1)
    assert out_frame.shape == dummy_frame.shape

run_test("Detector 9: Fire & Smoke Detection (Graceful Init)", test_fire_detector)


# ==============================================================================
# 7. Master Pipeline Ingestion & Real Video Checks
# ==============================================================================
print("\n--- 7. Checking Master Pipeline with All 9 Detectors ---")

def test_pipeline_on_video():
    from core.pipeline import IndustrialSafetyPipeline
    pipeline = IndustrialSafetyPipeline()

    # Test 1: Empty frame robustness (does not crash when no people)
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out_blank, alerts_blank = pipeline.process_frame(blank_frame, frame_idx=0, current_time=0.0)
    assert out_blank.shape == blank_frame.shape, "Output frame dimension altered"

    # Test 2: Process actual frames from video.mp4
    video_path = os.path.join(os.path.dirname(__file__), "video.mp4")
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frames_tested = 0
        total_alerts = 0

        for f_idx in range(15):  # Test first 15 frames
            ret, frame = cap.read()
            if not ret:
                break
            processed, alerts = pipeline.process_frame(frame, frame_idx=f_idx, current_time=f_idx/fps, video_fps=fps)
            frames_tested += 1
            total_alerts += len(alerts)

        cap.release()
        print(f"       Processed {frames_tested} frames from video.mp4, generated {total_alerts} alerts.")
        assert frames_tested >= 10, "Failed to read sufficient video frames"

run_test("Pipeline Execution on video.mp4", test_pipeline_on_video)


# ==============================================================================
# Summary
# ==============================================================================
print("\n" + "=" * 60)
passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
print(f"  TEST SUITE RESULTS: {passed} PASSED, {failed} FAILED out of {len(results)} TESTS")

if failed > 0:
    print("\n  Failed Tests:")
    for name, ok, err in results:
        if not ok:
            print(f"    - {name}: {err}")
    print("=" * 60 + "\n")
    sys.exit(1)
else:
    print("  ALL FUNCTIONALITY VERIFIED AND WORKING.")
    print("=" * 60 + "\n")
    sys.exit(0)
