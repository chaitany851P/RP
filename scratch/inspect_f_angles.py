import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
img = cv2.imread(r"scratch\raw_frames\panel_f.png")
res = model(img, conf=0.5)[0]

kpts = res.keypoints.data[0].cpu().numpy()
names = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

print("Keypoint coordinates (x, y, conf):")
for i, name in enumerate(names):
    x, y, c = kpts[i]
    print(f"  {i:2d} {name:15s}: x={x:6.1f}, y={y:6.1f}, conf={c:.2f}")

# Trunk angle
ls, rs = kpts[5], kpts[6]
lh, rh = kpts[11], kpts[12]
shoulder_mid = (ls[:2] + rs[:2]) / 2.0
hip_mid = (lh[:2] + rh[:2]) / 2.0
trunk_vec = shoulder_mid - hip_mid
v_norm = np.linalg.norm(trunk_vec)
cos_trunk = np.dot(trunk_vec, np.array([0.0, -1.0])) / v_norm
trunk_angle = np.degrees(np.arccos(np.clip(cos_trunk, -1.0, 1.0)))

# Neck / head flexion angle relative to trunk
nose = kpts[0][:2]
neck_vec = nose - shoulder_mid
n_norm = np.linalg.norm(neck_vec)
cos_neck = np.dot(neck_vec, trunk_vec) / (n_norm * v_norm)
neck_angle = np.degrees(np.arccos(np.clip(cos_neck, -1.0, 1.0)))

# Knee angles
lk, la = kpts[13], kpts[15]
rk, ra = kpts[14], kpts[16]

def angle_3pts(a, b, c):
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc)), -1.0, 1.0)))

knee_l = angle_3pts(lh, lk, la)
knee_r = angle_3pts(rh, rk, ra)
hip_flexion = angle_3pts(shoulder_mid, hip_mid, lk)

print(f"\nCalculated Ergonomic Kinematics:")
print(f"  Trunk Inclination (from vertical): {trunk_angle:.1f} deg")
print(f"  Neck/Head Forward Flexion: {neck_angle:.1f} deg")
print(f"  Hip Flexion Angle: {hip_flexion:.1f} deg")
print(f"  Left Knee Angle: {knee_l:.1f} deg (< 100 deg -> Acute Flexion / Squat)")
print(f"  Right Knee Angle: {knee_r:.1f} deg")
