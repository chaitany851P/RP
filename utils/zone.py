"""
Zone and Spatial Geometry Utilities.
Provides polygon intersection, ground-contact point calculations, and visual rendering.
"""

import cv2
import numpy as np


def point_in_polygon(point, polygon):
    """
    Check if a (x, y) point is inside or on the boundary of a polygon [(x,y), ...].
    """
    if not polygon or len(polygon) < 3:
        return False
    pts = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(pts, (float(point[0]), float(point[1])), False) >= 0


def get_foot_point(bbox, keypoints=None):
    """
    Calculate the estimated ground contact point for a person.
    Prefers ankle keypoints (indices 15, 16 in COCO 17-keypoint format).
    Falls back to bottom-center of the bounding box.
    """
    x1, y1, x2, y2 = bbox
    # Check if keypoints are provided and contain valid ankle points
    if keypoints is not None and len(keypoints) >= 17:
        try:
            # Keypoints: [17, 3] or [17, 2]
            l_ankle = keypoints[15]
            r_ankle = keypoints[16]
            l_conf = l_ankle[2] if len(l_ankle) > 2 else 1.0
            r_conf = r_ankle[2] if len(r_ankle) > 2 else 1.0

            valid_pts = []
            if l_conf > 0.3:
                valid_pts.append((l_ankle[0], l_ankle[1]))
            if r_conf > 0.3:
                valid_pts.append((r_ankle[0], r_ankle[1]))

            if valid_pts:
                fx = int(sum(p[0] for p in valid_pts) / len(valid_pts))
                fy = int(max(p[1] for p in valid_pts))
                return (fx, fy)
        except Exception:
            pass

    # Fallback to bottom-center of bounding box
    return (int((x1 + x2) / 2), int(y2))


def get_centroid(bbox):
    """Calculate the centroid of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), int((y1 + y2) / 2))


def draw_zones(frame, zones: dict):
    """
    Renders polygon zones onto the frame with translucent fills and labels.
    """
    if not zones:
        return frame

    overlay = frame.copy()

    # Step 1: Draw filled polygons on overlay
    for name, info in zones.items():
        poly = info.get("polygon", [])
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32)
        color = info.get("color", [0, 0, 255])
        if isinstance(color, list):
            color = tuple(color)
        cv2.fillPoly(overlay, [pts], color)

    # Blend overlay with original frame (alpha 0.22)
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)

    # Step 2: Draw crisp borders and zone titles
    for name, info in zones.items():
        poly = info.get("polygon", [])
        if len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32)
        color = info.get("color", [0, 0, 255])
        if isinstance(color, list):
            color = tuple(color)

        # Polygon outline
        cv2.polylines(frame, [pts], True, color, 2)

        # Compute centroid for label placement
        cx = int(np.mean([p[0] for p in poly]))
        cy = int(np.mean([p[1] for p in poly]))

        tag = "MACHINE" if info.get("is_machine_zone", False) else "RESTRICTED"
        label_text = f"[{tag}] {name}"

        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lx = max(5, cx - tw // 2)
        ly = max(th + 5, cy)

        # Pill background
        cv2.rectangle(frame, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (20, 20, 20), -1)
        cv2.rectangle(frame, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), color, 1)
        cv2.putText(frame, label_text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    return frame
