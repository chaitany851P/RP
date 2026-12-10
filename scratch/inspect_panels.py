import os
import cv2
import numpy as np
from ultralytics import YOLO

raw_dir = r"scratch\raw_frames"
images = ["panel_a.png", "panel_b.png", "panel_c.png", "panel_d.png", "panel_e.png", "panel_f.png"]

pose_model = YOLO("yolov8n-pose.pt")
yolo_model = YOLO("yolov8n.pt")
fall_model = YOLO(r"fall_detection\best.pt")
posture_model = YOLO(r"unsafe_posture\posture_best.pt")
eating_model = YOLO(r"eating_detection\Eatingfood.pt")
mobile_model = YOLO(r"mobile_detection\mobile_using_model.pt")
smoking_model = YOLO(r"smoking_detection\smoking-nosmoking.pt")
fire_model = YOLO(r"fire_detection\fire_smoke_best.pt")

print("All models loaded successfully.")

for img_name in images:
    img_path = os.path.join(raw_dir, img_name)
    img = cv2.imread(img_path)
    if img is None:
        print(f"ERROR: Cannot read {img_path}")
        continue
    h, w = img.shape[:2]
    print(f"\n==========================================")
    print(f"IMAGE: {img_name} ({w}x{h})")
    print(f"==========================================")

    # 1. Pose
    res_pose = pose_model(img, conf=0.25, verbose=False)[0]
    if res_pose.keypoints is not None and len(res_pose.keypoints.data) > 0:
        for idx, kpts in enumerate(res_pose.keypoints.data):
            kpts_np = kpts.cpu().numpy()
            b = res_pose.boxes[idx]
            bbox = [int(v) for v in b.xyxy[0].tolist()]
            conf = float(b.conf[0])
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            ar = bw / float(max(1, bh))
            print(f"  [Pose] Person #{idx}: conf={conf:.3f}, bbox={bbox}, AR={ar:.2f}")
            # keypoints check
            # 0: nose, 1: left eye, 2: right eye, 3: left ear, 4: right ear
            # 5: l_shoulder, 6: r_shoulder, 11: l_hip, 12: r_hip, 13: l_knee, 14: r_knee, 15: l_ankle, 16: r_ankle
            ls, rs = kpts_np[5], kpts_np[6]
            lh, rh = kpts_np[11], kpts_np[12]
            lk, rk = kpts_np[13], kpts_np[14]
            la, ra = kpts_np[15], kpts_np[16]
            
            # Spine angle
            shoulder_mid = (ls[:2] + rs[:2]) / 2.0
            hip_mid = (lh[:2] + rh[:2]) / 2.0
            spine_vec = shoulder_mid - hip_mid
            norm_s = np.linalg.norm(spine_vec)
            if norm_s > 1e-4:
                cos_a = np.dot(spine_vec, np.array([0.0, -1.0])) / norm_s
                spine_deg = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
                print(f"    Spine angle from vertical: {spine_deg:.1f} deg")
            
            # Knee flexion
            def calc_angle(p1, p2, p3):
                v1 = p1[:2] - p2[:2]
                v2 = p3[:2] - p2[:2]
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 > 1e-4 and n2 > 1e-4:
                    return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))
                return 180.0
            
            l_knee_ang = calc_angle(lh, lk, la)
            r_knee_ang = calc_angle(rh, rk, ra)
            print(f"    Left Knee: {l_knee_ang:.1f} deg | Right Knee: {r_knee_ang:.1f} deg")
            
            # Head keypoints (for helmet inspection)
            head_kpts = kpts_np[:5]
            head_confs = head_kpts[:, 2]
            print(f"    Head keypoints confidences (nose, eyes, ears): {head_confs.round(2).tolist()}")

    # 2. Fall
    res_fall = fall_model(img, conf=0.25, verbose=False)[0]
    if res_fall.boxes is not None and len(res_fall.boxes) > 0:
        for b in res_fall.boxes:
            print(f"  [Fall Model] {fall_model.names[int(b.cls[0])]}: conf={float(b.conf[0]):.3f}, bbox={[int(v) for v in b.xyxy[0].tolist()]}")

    # 3. Posture Best (cigarette, drinking, eating, mobile)
    res_posture = posture_model(img, conf=0.15, verbose=False)[0]
    if res_posture.boxes is not None and len(res_posture.boxes) > 0:
        for b in res_posture.boxes:
            print(f"  [Posture Best Model] {posture_model.names[int(b.cls[0])]}: conf={float(b.conf[0]):.3f}, bbox={[int(v) for v in b.xyxy[0].tolist()]}")

    # 4. Mobile Using Model
    res_mob = mobile_model(img, conf=0.20, verbose=False)[0]
    if res_mob.boxes is not None and len(res_mob.boxes) > 0:
        for b in res_mob.boxes:
            print(f"  [Mobile Model] {mobile_model.names[int(b.cls[0])]}: conf={float(b.conf[0]):.3f}, bbox={[int(v) for v in b.xyxy[0].tolist()]}")

    # 5. Eating Food Model
    res_eat = eating_model(img, conf=0.20, verbose=False)[0]
    if res_eat.boxes is not None and len(res_eat.boxes) > 0:
        for b in res_eat.boxes:
            print(f"  [Eating Model] {eating_model.names[int(b.cls[0])]}: conf={float(b.conf[0]):.3f}, bbox={[int(v) for v in b.xyxy[0].tolist()]}")

    # 6. Smoking Classification Model
    res_smk = smoking_model(img, verbose=False)[0]
    top1 = int(res_smk.probs.top1)
    print(f"  [Smoking Classifier] {res_smk.names[top1]}: conf={float(res_smk.probs.top1conf):.3f}")

    # 7. Fire & Smoke Model
    res_fire = fire_model(img, conf=0.20, verbose=False)[0]
    if res_fire.boxes is not None and len(res_fire.boxes) > 0:
        for b in res_fire.boxes:
            print(f"  [Fire Model] {fire_model.names[int(b.cls[0])]}: conf={float(b.conf[0]):.3f}, bbox={[int(v) for v in b.xyxy[0].tolist()]}")
