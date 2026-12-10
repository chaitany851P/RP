import os
import cv2
from ultralytics import YOLO

raw_dir = r"scratch\raw_frames"
models = {
    "yolov8n-pose": "yolov8n-pose.pt",
    "yolov8n": "yolov8n.pt",
    "fall_best": r"fall_detection\best.pt",
    "posture_best": r"unsafe_posture\posture_best.pt",
    "eating_food": r"eating_detection\Eatingfood.pt",
    "mobile_using": r"mobile_detection\mobile_using_model.pt",
    "smoking_cls": r"smoking_detection\smoking-nosmoking.pt",
    "fire_smoke": r"fire_detection\fire_smoke_best.pt"
}

loaded = {}
for name, path in models.items():
    if os.path.exists(path):
        try:
            m = YOLO(path)
            loaded[name] = m
            task = getattr(m, 'task', 'unknown')
            print(f"Loaded {name}: task={task}, classes={m.names}")
        except Exception as e:
            print(f"Failed {name}: {e}")

panels = sorted([f for f in os.listdir(raw_dir) if f.startswith('panel_') and f.endswith('.png') and 'detected' not in f])
print("\nTarget panels:", panels)

for p in panels:
    img_path = os.path.join(raw_dir, p)
    img = cv2.imread(img_path)
    if img is None:
        continue
    h, w = img.shape[:2]
    print(f"\n================= {p} ({w}x{h}) =================")
    for name, model in loaded.items():
        try:
            task = getattr(model, 'task', '')
            if task == 'classify':
                res = model(img, verbose=False)[0]
                top1_idx = int(res.probs.top1)
                top1_conf = float(res.probs.top1conf)
                cname = res.names[top1_idx]
                print(f"  [{name}] CLASSIFICATION: {cname} ({top1_conf:.3f})")
            else:
                res = model(img, conf=0.15, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes:
                        cls_id = int(b.cls[0])
                        conf = float(b.conf[0])
                        cname = res.names[cls_id]
                        xyxy = [int(v) for v in b.xyxy[0].tolist()]
                        # filter out irrelevant COCO classes to keep output concise
                        if name == 'yolov8n' and cname not in ['person', 'cell phone', 'bottle', 'cup', 'chair', 'laptop']:
                            continue
                        print(f"  [{name}] DETECT: {cname} ({conf:.3f}) at {xyxy}")
                if task == 'pose' and res.keypoints is not None:
                    print(f"  [{name}] POSE: {len(res.keypoints)} persons keypointed")
        except Exception as e:
            print(f"  [{name}] Error: {e}")
