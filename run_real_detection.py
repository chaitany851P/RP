"""
run_real_detection.py
=====================
Runs the ACTUAL project pipeline and deep learning models on a single image,
a folder of images, a video, or live webcam.

Usage:
  # 1. On a single image:
  python run_real_detection.py path/to/image.jpg

  # 2. On a video:
  python run_real_detection.py video.mp4

  # 3. Live webcam:
  python run_real_detection.py 0
"""

import sys
import os
import cv2

# Add workspace to path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from core.pipeline import IndustrialSafetyPipeline

def detect_single_image(image_path, output_path=None, pipeline=None, show=False):
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return None, []

    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Failed to read image: {image_path}")
        return None, []

    print(f"\n[Project Detection] Running real pipeline on: {image_path} ({img.shape[1]}x{img.shape[0]})")
    if pipeline is None:
        pipeline = IndustrialSafetyPipeline()
    pipeline.alert_manager.cooldowns.clear()
    pipeline.track_manager.tracks.clear()
    pipeline.frame_count = 0

    # Scale small images UP, and scale huge DSLR images to crisp standard CCTV resolution (max dim 1600)
    # This guarantees bold, solid bounding boxes and large, crystal-clear typography on any screen
    h, w = img.shape[:2]
    eval_img = img.copy()
    max_dim = max(h, w)
    if max_dim > 1600:
        scale = 1600.0 / float(max_dim)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        eval_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    elif w < 720 or h < 540:
        scale = max(2.0, 960.0 / float(max(1, w)))
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        eval_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    # Process frame through full real detector with single_image=True
    processed_frame, alerts = pipeline.process_frame(
        eval_img, frame_idx=1, current_time=0.0, single_image=True, draw_configured_zones=False
    )

    print(f"[Results for {os.path.basename(image_path)}]")
    print(f"  - Active Tracks / Persons Detected: {len(pipeline.track_manager.tracks)}")
    print(f"  - Alerts Triggered: {len(alerts)}")
    for a in alerts:
        event_name = a.get("event_type") or a.get("type")
        print(f"    * [{a.get('severity')}] {event_name} (Track ID: {a.get('track_id')}): {a.get('details')}")

    if output_path is None:
        base, ext = os.path.splitext(image_path)
        output_path = f"{base}_detected{ext}"

    # Save processed image with detection overlays
    cv2.imwrite(output_path, processed_frame)
    print(f"  [SUCCESS] Saved real detection output to: {output_path}")

    if show:
        try:
            wname = f"Industrial Safety AI Detection - {os.path.basename(image_path)}"
            cv2.imshow(wname, processed_frame)
            print(f"  [DISPLAY] Displaying annotated window: '{wname}'.")
            print("  [DISPLAY] Press any key on window to close (or auto-closes in 3s)...")
            cv2.waitKey(3000)
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"  [DISPLAY WARNING] Could not display window: {e}")

    return processed_frame, alerts

def detect_folder(folder_path):
    if not os.path.isdir(folder_path):
        print(f"[ERROR] Directory not found: {folder_path}")
        return

    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    image_files = [f for f in sorted(os.listdir(folder_path)) if f.lower().endswith(valid_exts) and '_detected' not in f.lower()]
    if not image_files:
        print(f"[ERROR] No images found in {folder_path}")
        return

    print(f"\n=======================================================")
    print(f"  Batch Processing {len(image_files)} Images in {folder_path}")
    print(f"=======================================================")

    pipeline = IndustrialSafetyPipeline()
    total_alerts = 0
    all_summary = []

    for f in image_files:
        p = os.path.join(folder_path, f)
        _, alerts = detect_single_image(p, pipeline=pipeline)
        total_alerts += len(alerts)
        all_summary.append((f, len(alerts), [a.get("event_type") or a.get("type") for a in alerts]))

    print(f"\n=======================================================")
    print(f"  Batch Detection Summary ({len(image_files)} images, {total_alerts} alerts)")
    print(f"=======================================================")
    for fname, count, alist in all_summary:
        print(f"  - {fname:<20} | Alerts: {count} | {', '.join(alist) if alist else 'None'}")
    print(f"  Events database updated at: {pipeline.alert_manager.db_path}")
    print(f"  Events CSV log updated at: {pipeline.alert_manager.csv_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_real_detection.py <image_path_or_folder_or_video>")
        print("Example: python run_real_detection.py scratch/raw_frames/panel_a.png")
        print("Example: python run_real_detection.py scratch/raw_frames/")
        print("Example: python run_real_detection.py video.mp4")
        sys.exit(0)

    target = sys.argv[1]
    if os.path.isdir(target):
        detect_folder(target)
    elif target.isdigit():
        # Live camera
        from core.pipeline import run_pipeline
        run_pipeline(int(target))
    elif target.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
        # Video file
        from core.pipeline import run_pipeline
        out_vid = "output_real_detection.mp4"
        run_pipeline(target, out_vid)
    else:
        # Image file
        detect_single_image(target, show=True)
