import os
import sys
import cv2

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from core.pipeline import IndustrialSafetyPipeline

pipeline = IndustrialSafetyPipeline()

raw_dir = r"scratch\raw_frames"
panels = ["panel_a.png", "panel_b.png", "panel_c.png", "panel_d.png", "panel_e.png", "panel_f.png"]

out_dir = r"scratch\real_outputs"
os.makedirs(out_dir, exist_ok=True)

for p in panels:
    img_path = os.path.join(raw_dir, p)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read {p}")
        continue

    # Note: don't draw office furniture zones on non-office images
    processed, alerts = pipeline.process_frame(
        img.copy(),
        frame_idx=1,
        current_time=0.0,
        single_image=True,
        draw_configured_zones=False
    )

    out_path = os.path.join(out_dir, f"detected_{p}")
    cv2.imwrite(out_path, processed)
    print(f"\n================ Panel {p} ================")
    print(f"Saved: {out_path}")
    print(f"Triggered {len(alerts)} alerts:")
    for a in alerts:
        print(f"  [{a.get('severity')}] {a.get('type')}: {a.get('details')}")
