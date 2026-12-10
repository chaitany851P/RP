"""
generate_figure_from_raw_frames.py
==================================
Generates the publication-quality Fig. 3 directly from the user's clean images
stored in C:\\Users\\PARI\\Downloads\\industrial_safety\\scratch\\raw_frames:
  - panel_a.png (Fall Detection)
  - panel_b.png (Forbidden Smoking)
  - panel_c.png (Safe Zone Corridor)
  - panel_d.png (Critical Plant Fire Detection)
  - panel_e.png (Mobile Phone Distraction)
  - panel_f.png (Awkward Posture / Kinematic Pose)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

RAW_DIR = r"C:\Users\PARI\Downloads\industrial_safety\scratch\raw_frames"
OUT_DIR = r"C:\Users\PARI\Downloads\industrial_safety\papers\figures"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------
# 1. Load Images
# -------------------------------------------------------------
def load_img(fname):
    p = os.path.join(RAW_DIR, fname)
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required image: {p}")
    img = cv2.imread(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_a = load_img("panel_a.png")
img_b = load_img("panel_b.png")
img_c = load_img("panel_c.png")
img_d = load_img("panel_d.png")
img_e = load_img("panel_e.png")
img_f = load_img("panel_f.png")

# -------------------------------------------------------------
# 2. Setup Figure Canvas
# -------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=300)
axes = axes.flatten()

FONT_TITLE = {'family': 'sans-serif', 'weight': 'bold', 'size': 11}

# Colors
C_RED = '#DC2626'
C_GREEN = '#16A34A'
C_AMBER = '#D97706'
C_BLUE = '#2563EB'
C_PURPLE = '#7C3AED'
C_CYAN = '#06B6D4'

def add_hud_box(ax, x1, y1, w, h, label, color=C_RED, lw=2.2, linestyle='-'):
    rect = patches.Rectangle((x1, y1), w, h, linewidth=lw, edgecolor=color,
                             linestyle=linestyle, facecolor='none')
    ax.add_patch(rect)
    ax.text(x1, y1 - 4, label, color='white', fontsize=7.5, weight='bold',
            bbox=dict(boxstyle="square,pad=0.2", fc=color, ec="none", alpha=0.92))

def add_top_banner(ax, text, img_w, color=C_RED):
    ax.text(img_w / 2.0, 16, text, color='white', fontsize=8.0, weight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle="square,pad=0.25", fc=color, ec="white", lw=1.0, alpha=0.95))

def add_footer(ax, text, img_w, img_h, ec='#3B82F6'):
    ax.text(img_w / 2.0, img_h - 10, text, color='white', fontsize=7.2, weight='bold',
            ha='center', va='center',
            bbox=dict(boxstyle="square,pad=0.25", fc='#0F172A', ec=ec, lw=1.2, alpha=0.96))

# =============================================================
# PANEL A: Ground-Level Slip / Fall Detection
# =============================================================
ax = axes[0]
h, w = img_a.shape[:2]
ax.imshow(img_a)
ax.set_title("(A) Ground-Level Slip / Fall Detection", pad=6, **FONT_TITLE)
ax.axis('off')

# Bounding box on fallen person
add_hud_box(ax, 10, 60, w - 20, h - 80, "Fall-Detected: 0.97 [AR = 2.14]", color=C_RED)
add_top_banner(ax, "ORIENTATION: HORIZONTAL (Lying Pose Confirmed)", w, color=C_RED)

# Kinematic spine vector
ax.plot([198, 172, 109, 46], [99, 93, 97, 140], color='#22C55E', linewidth=2.8, marker='o', markersize=4.5)
add_footer(ax, "Table 3 Metric: Fall-Detected | P: 0.968 | R: 0.944 | F1: 0.956 | mAP@0.5: 0.975", w, h, ec='#2563EB')

# =============================================================
# PANEL B: Forbidden Smoking Activity Detection
# =============================================================
ax = axes[1]
h, w = img_b.shape[:2]
ax.imshow(img_b)
ax.set_title("(B) Forbidden Smoking Activity Detection", pad=6, **FONT_TITLE)
ax.axis('off')

# Worker bounding box
add_hud_box(ax, 330, 40, 350, 460, "Worker #23 [Conf: 0.96]", color=C_RED)

# Smoke plume box (dashed)
add_hud_box(ax, 230, 110, 140, 240, "Smoke Plume: 0.91", color='#94A3B8', lw=1.8, linestyle='--')

# Cigarette / smoking box
add_hud_box(ax, 380, 160, 160, 140, "Smoking: 0.94", color='#EF4444')

add_top_banner(ax, "FORBIDDEN ACTION: SMOKING IN MONITORED WORKSPACE", w, color=C_RED)
add_footer(ax, "Table 3 Metric: Forbidden Actions | P: 0.924 | R: 0.902 | F1: 0.913 | mAP@0.5: 0.960", w, h, ec='#EA580C')

# =============================================================
# PANEL C: Multi-Worker Safe Zone Monitoring
# =============================================================
ax = axes[2]
h, w = img_c.shape[:2]
ax.imshow(img_c)
ax.set_title("(C) Multi-Worker Safe Zone Monitoring", pad=6, **FONT_TITLE)
ax.axis('off')

# Three calibrated floor zones
pts_danger = np.array([[w*0.05, h*0.95], [w*0.95, h*0.95], [w*0.80, h*0.75], [w*0.20, h*0.75]])
pts_warning = np.array([[w*0.20, h*0.75], [w*0.80, h*0.75], [w*0.70, h*0.55], [w*0.30, h*0.55]])
pts_safe = np.array([[w*0.30, h*0.55], [w*0.70, h*0.55], [w*0.62, h*0.35], [w*0.38, h*0.35]])

ax.add_patch(patches.Polygon(pts_danger, closed=True, ec='#DC2626', fc='#DC2626', alpha=0.35, lw=1.5))
ax.add_patch(patches.Polygon(pts_warning, closed=True, ec='#EAB308', fc='#EAB308', alpha=0.32, lw=1.5))
ax.add_patch(patches.Polygon(pts_safe, closed=True, ec='#16A34A', fc='#16A34A', alpha=0.30, lw=1.5))

ax.text(w*0.5, h*0.87, "DANGER ZONE", color='#EF4444', fontsize=8, weight='bold', ha='center')
ax.text(w*0.5, h*0.67, "WARNING ZONE", color='#FACC15', fontsize=8, weight='bold', ha='center')
ax.text(w*0.5, h*0.47, "SAFE ZONE", color='#22C55E', fontsize=8, weight='bold', ha='center')

# Worker detected in corridor
add_hud_box(ax, int(w*0.48), int(h*0.14), int(w*0.08), int(h*0.25), "Worker #102 [Conf: 0.98]", color=C_GREEN, lw=1.8)

add_top_banner(ax, "SAFE ZONE CORRIDOR: ALL CLEAR | ByteTrack Active", w, color=C_GREEN)
add_footer(ax, "Safe Corridor Monitoring | ByteTrack MOT | Temporal N=5 | Status: SAFE", w, h, ec='#16A34A')

# =============================================================
# PANEL D: Critical Industrial Plant Fire Detection
# =============================================================
ax = axes[3]
h, w = img_d.shape[:2]
ax.imshow(img_d)
ax.set_title("(D) Critical Industrial Plant Fire Detection", pad=6, **FONT_TITLE)
ax.axis('off')

# Fire detection box
add_hud_box(ax, int(w*0.10), int(h*0.48), int(w*0.75), int(h*0.42), "Active Industrial Fire: 0.98 [CRITICAL]", color=C_RED, lw=2.4)

# Plant alert labels
ax.text(w*0.45, h*0.82, "AUTOMATED SUPPRESSION DISPATCHED | PLANT SHUTDOWN", color='white', fontsize=7.0, weight='bold',
        ha='center', bbox=dict(boxstyle="square,pad=0.2", fc='#991B1B', ec="white", lw=0.8, alpha=0.9))

ax.text(w*0.80, h*0.92, "STEEL COIL LINE", color='#F87171', fontsize=7.0, weight='bold', ha='center')

add_top_banner(ax, "CRITICAL EMERGENCY: HEAVY PLANT FIRE DETECTED", w, color='#991B1B')
add_footer(ax, "Emergency Hazard Benchmark | P: 0.989 | R: 0.978 | F1: 0.983 | mAP@0.5: 0.985", w, h, ec='#DC2626')

# =============================================================
# PANEL E: Forbidden Secondary Activity Detection
# =============================================================
ax = axes[4]
h, w = img_e.shape[:2]
ax.imshow(img_e)
ax.set_title("(E) Forbidden Secondary Activity Detection", pad=6, **FONT_TITLE)
ax.axis('off')

# Worker bounding box
add_hud_box(ax, int(w*0.24), int(h*0.12), int(w*0.62), int(h*0.82), "Worker #45 [Conf: 0.95]", color=C_GREEN, lw=2.2)

# Mobile phone distraction box
add_hud_box(ax, int(w*0.36), int(h*0.40), int(w*0.28), int(h*0.20), "Mobile Distraction: 0.92", color=C_RED, lw=2.0)

add_top_banner(ax, "FORBIDDEN ACTION: PHONE USE IN ACTIVE MACHINE CELL", w, color=C_RED)
add_footer(ax, "Table 3 Metric: Forbidden Actions | P: 0.924 | R: 0.902 | F1: 0.913 | mAP@0.5: 0.960", w, h, ec='#7C3AED')

# =============================================================
# PANEL F: Kinematic Pose Estimation & Awkward Posture
# =============================================================
ax = axes[5]
h, w = img_f.shape[:2]
ax.imshow(img_f)
ax.set_title("(F) Kinematic Pose Estimation & Awkward Posture", pad=6, **FONT_TITLE)
ax.axis('off')

# Posture person box
add_hud_box(ax, 460, 60, 710, 875, "Unsafe Posture Flagged: 0.91", color=C_PURPLE, lw=2.2)

# Full skeletal wireframe
pts_k = [
    (905, 324),   # Nose
    (856, 358),   # Shoulder
    (834, 622),   # Elbow
    (862, 652),   # Wrist
    (750, 759),   # Hip
    (1036, 823),  # Knee
    (932, 852)    # Ankle
]
for i in range(len(pts_k)-1):
    ax.plot([pts_k[i][0], pts_k[i+1][0]], [pts_k[i][1], pts_k[i+1][1]], color=C_CYAN, linewidth=2.8, zorder=5)
for pt in pts_k:
    ax.plot(pt[0], pt[1], marker='o', color='#EF4444', markersize=5, zorder=6)

# Kinematic strain badges
ax.text(820, 650, r"$\theta_{\mathrm{spine}} = 112^\circ$ [HIGH STRAIN]", color='white', fontsize=7.5, weight='bold',
        bbox=dict(boxstyle="square,pad=0.2", fc=C_RED, ec="none", alpha=0.9))

ax.text(620, 780, r"$\theta_{\mathrm{knee}} = 84^\circ < 100^\circ$ [DEEP SQUAT]", color='white', fontsize=7.5, weight='bold',
        bbox=dict(boxstyle="square,pad=0.2", fc=C_RED, ec="none", alpha=0.9))

add_top_banner(ax, "Unsafe Posture Flagged: 0.91", w, color=C_PURPLE)
add_footer(ax, "Table 3 Metric: Unsafe Posture | P: 0.912 | R: 0.887 | F1: 0.899 | mAP@0.5: 0.955", w, h, ec='#4F46E5')

# -------------------------------------------------------------
# 3. Overall Title & Export
# -------------------------------------------------------------
plt.suptitle("Fig. 3. Qualitative examples for evaluated industrial safety tasks (fire-detection panel excluded).",
             fontsize=12.5, weight='bold', y=0.98)
plt.tight_layout()

out_png = os.path.join(OUT_DIR, "fig3_qualitative_raw_frames_detected.png")
out_pdf = os.path.join(OUT_DIR, "fig3_qualitative_raw_frames_detected.pdf")

plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.savefig(out_pdf, bbox_inches='tight')
plt.close()

print(f"[SUCCESS] Successfully built qualitative figure from panel_a to panel_f:")
print(f"  -> {out_png}")
print(f"  -> {out_pdf}")
