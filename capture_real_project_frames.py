"""
capture_real_project_frames.py
==============================
Runs the ACTUAL project pipeline on the actual project videos (including the
exact office video from the user's screen photo) and captures the authentic,
real-time OpenCV monitor frames with the real HUD, real zones, real ByteTrack
person boxes, and real alert banners.
"""

import os
import cv2
from core.pipeline import IndustrialSafetyPipeline

os.makedirs("papers/figures/real_detections", exist_ok=True)

pipeline = IndustrialSafetyPipeline()

def extract_and_process(video_file, target_frames, prefix):
    if not os.path.exists(video_file):
        print(f"[ERROR] Video missing: {video_file}")
        return
        
    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    for fidx, desc in target_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ret, frame = cap.read()
        if not ret:
            print(f"Failed to read frame {fidx} from {video_file}")
            continue
            
        t_sec = fidx / fps
        processed, alerts = pipeline.process_frame(frame, frame_idx=fidx, current_time=t_sec, video_fps=fps)
        
        out_name = f"papers/figures/real_detections/{prefix}_f{fidx}_{desc}.png"
        cv2.imwrite(out_name, processed)
        print(f"Saved: {out_name} | Alerts: {len(alerts)}")
        
    cap.release()

print("\n--- 1. Processing Office Surveillance (video.mp4) ---")
# Exact scene from user's screen photo: Frame 307 (zones overview), Frame 45 (walking), Frame 436 (danger zone breach)
extract_and_process("video.mp4", [
    (45, "person_walking_corridor"),
    (307, "calibrated_office_zones"),
    (436, "danger_zone_intrusion")
], "office")

print("\n--- 2. Processing Fall Video (falling.mp4) ---")
extract_and_process("falling.mp4", [
    (15, "upright_worker"),
    (80, "confirmed_fall")
], "fall")

print("\n--- 3. Processing Smoking Video (smoking.mp4) ---")
extract_and_process("smoking.mp4", [
    (255, "smoking_violation")
], "smoking")

print("\n--- 4. Processing Eating Video (eating.mp4) ---")
extract_and_process("eating.mp4", [
    (50, "eating_violation")
], "eating")

print("\n[COMPLETE] All authentic real-time project frames captured!")
