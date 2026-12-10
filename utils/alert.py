"""
Centralized Alert & Event Manager for Industrial Safety System.
Handles alert generation, severity arbitration, deduplication cooldowns,
SQLite database persistence, CSV logging, and automated evidence snapshot capturing.
"""

import os
import cv2
import time
import sqlite3
import csv
from datetime import datetime

# Severities
SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_HIGH = "HIGH"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_LOW = "LOW"

EVENT_SEVERITIES = {
    "FALL": SEVERITY_HIGH,
    "UNAUTHORIZED_ZONE_ENTRY": SEVERITY_HIGH,
    "PROLONGED_MACHINE_PROXIMITY": SEVERITY_HIGH,
    "UNSAFE_POSTURE": SEVERITY_MEDIUM,
    "LOITERING": SEVERITY_MEDIUM,
    "UNSAFE_EATING": SEVERITY_MEDIUM,
    "SMOKING_DETECTED": SEVERITY_HIGH,
    "MOBILE_PHONE_DETECTED": SEVERITY_MEDIUM,
    "FIRE_DETECTED": SEVERITY_CRITICAL,
    "SMOKE_DETECTED": SEVERITY_HIGH,
    "SLEEPING_DROWSINESS": SEVERITY_HIGH,
    "MISSING_HELMET_PPE": SEVERITY_HIGH,
    "WARNING": SEVERITY_LOW
}

SEVERITY_COLORS = {
    SEVERITY_CRITICAL: (0, 0, 255),   # Bright Red
    SEVERITY_HIGH: (0, 0, 255),       # Bright Red
    SEVERITY_MEDIUM: (0, 140, 255),   # Orange
    SEVERITY_LOW: (0, 215, 255)       # Yellow
}

ALERT_COLORS = {
    "FALL": (0, 0, 255),
    "UNAUTHORIZED_ZONE_ENTRY": (0, 0, 255),
    "PROLONGED_MACHINE_PROXIMITY": (0, 215, 255),
    "LOITERING": (0, 140, 255),
    "UNSAFE_POSTURE": (0, 100, 255),
    "UNSAFE_EATING": (0, 140, 255),
    "SMOKING_DETECTED": (0, 0, 255),
    "MOBILE_PHONE_DETECTED": (0, 140, 255),
    "FIRE_DETECTED": (0, 0, 255),
    "SMOKE_DETECTED": (0, 0, 255),
    "SLEEPING_DROWSINESS": (0, 0, 255),
    "MISSING_HELMET_PPE": (0, 140, 255),
}

DEFAULT_EVENTS_DIR = os.path.join(os.path.dirname(__file__), "..", "events")
DB_PATH = os.path.join(DEFAULT_EVENTS_DIR, "safety_events.db")
CSV_PATH = os.path.join(DEFAULT_EVENTS_DIR, "events.csv")
EVIDENCE_DIR = os.path.join(DEFAULT_EVENTS_DIR, "evidence")


def get_render_scales(frame):
    """
    Computes resolution-adaptive rendering metrics for bold, highly visible
    computer vision overlays, robust bounding boxes, and crisp readable typography.
    """
    h, w = frame.shape[:2]
    # Reference baseline is 1080p surveillance video
    base_dim = max(w, h)
    scale = max(0.9, base_dim / 1100.0)
    
    box_lw = max(3, int(round(3.5 * scale)))
    font_scale = max(0.60, 0.62 * scale)
    font_th = max(2, int(round(2.0 * scale)))
    header_h = max(38, int(round(38.0 * scale)))
    banner_h = max(30, int(round(32.0 * scale)))
    footer_h = max(26, int(round(28.0 * scale)))
    
    return {
        "scale": scale,
        "box_lw": box_lw,
        "font_scale": font_scale,
        "font_th": font_th,
        "header_h": header_h,
        "banner_h": banner_h,
        "footer_h": footer_h
    }


class AlertManager:
    def __init__(self, events_dir=DEFAULT_EVENTS_DIR, default_cooldown=8.0):
        self.events_dir = events_dir
        self.db_path = os.path.join(self.events_dir, "safety_events.db")
        self.csv_path = os.path.join(self.events_dir, "events.csv")
        self.evidence_dir = os.path.join(self.events_dir, "evidence")
        self.default_cooldown = default_cooldown

        # Active banners for on-screen HUD: list of dicts
        self.active_banners = []

        # Cooldown tracking: (event_type, track_id) -> last_triggered_time_or_frame
        self.cooldowns = {}

        self._init_storage()

    def _init_storage(self):
        """Initializes database and evidence directory structure."""
        os.makedirs(self.evidence_dir, exist_ok=True)
        for category in [
            "fall", "unauthorized_entry", "proximity", "loitering", "unsafe_posture",
            "eating", "smoking", "mobile", "fire", "sleeping", "ppe", "other"
        ]:
            os.makedirs(os.path.join(self.evidence_dir, category), exist_ok=True)

        # Initialize SQLite database
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS safety_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    event_type TEXT,
                    track_id INTEGER,
                    severity TEXT,
                    zone TEXT,
                    frame_number INTEGER,
                    details TEXT,
                    evidence_path TEXT
                )
            """)
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[AlertManager] DB Init Error: {e}")

        # Initialize CSV log with header if not exists
        if not os.path.exists(self.csv_path):
            try:
                with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["Timestamp", "EventType", "TrackID", "Severity", "Zone", "Frame", "Details", "EvidencePath"])
            except Exception as e:
                print(f"[AlertManager] CSV Init Error: {e}")

    def can_trigger(self, event_type, track_id, current_time, cooldown=None):
        """
        Check if event is allowed under cooldown rules.
        """
        cd = cooldown if cooldown is not None else self.default_cooldown
        if cd <= 0.0:
            return True
        key = (event_type, int(track_id) if track_id is not None else -1)
        last_time = self.cooldowns.get(key, -999.0)
        return (current_time - last_time) >= cd

    def trigger_alert(self, event_type, track_id, frame_idx, current_time,
                      zone="GENERAL", details="", raw_frame=None, bbox=None, cooldown=None):
        """
        Processes a confirmed safety violation.
        Saves snapshot, writes SQLite/CSV log, adds to HUD banners.
        """
        if not self.can_trigger(event_type, track_id, current_time, cooldown):
            return None

        key = (event_type, int(track_id) if track_id is not None else -1)
        self.cooldowns[key] = current_time

        severity = EVENT_SEVERITIES.get(event_type, SEVERITY_MEDIUM)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ts_filename = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save Evidence Snapshot if frame is provided
        evidence_path = ""
        if raw_frame is not None:
            subfolder = "other"
            if "FALL" in event_type:
                subfolder = "fall"
            elif "SLEEP" in event_type or "DROWS" in event_type:
                subfolder = "sleeping"
            elif "HELMET" in event_type or "PPE" in event_type:
                subfolder = "ppe"
            elif "UNAUTHORIZED" in event_type:
                subfolder = "unauthorized_entry"
            elif "PROXIMITY" in event_type:
                subfolder = "proximity"
            elif "LOITER" in event_type:
                subfolder = "loitering"
            elif "POSTURE" in event_type:
                subfolder = "unsafe_posture"
            elif "EAT" in event_type:
                subfolder = "eating"
            elif "SMOK" in event_type:
                subfolder = "smoking"
            elif "MOBILE" in event_type or "PHONE" in event_type:
                subfolder = "mobile"
            elif "FIRE" in event_type or "SMOKE_DETECTED" in event_type:
                subfolder = "fire"

            tid_str = f"id{track_id}" if track_id is not None and track_id != -1 else "general"
            filename = f"event_{event_type.lower()}_{tid_str}_{ts_filename}_f{frame_idx}.jpg"
            evidence_path = os.path.join(self.evidence_dir, subfolder, filename)

            # Draw annotation on snapshot
            snap = raw_frame.copy()
            if bbox:
                x1, y1, x2, y2 = bbox
                col = SEVERITY_COLORS.get(severity, (0, 0, 255))
                cv2.rectangle(snap, (x1, y1), (x2, y2), col, 3)
                label = f"[{severity}] {event_type} (ID: {track_id})"
                cv2.putText(snap, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

            # Snapshot top banner
            h, w = snap.shape[:2]
            cv2.rectangle(snap, (0, 0), (w, 35), (20, 20, 20), -1)
            cv2.putText(snap, f"EVIDENCE LOG | {event_type} | ID: {track_id} | {ts} | Frame {frame_idx}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            try:
                cv2.imwrite(evidence_path, snap)
            except Exception as e:
                print(f"[AlertManager] Error saving snapshot: {e}")
                evidence_path = ""

        # Write to SQLite
        try:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute("""
                INSERT INTO safety_events (timestamp, event_type, track_id, severity, zone, frame_number, details, evidence_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (ts, event_type, int(track_id) if track_id is not None else -1, severity, zone, frame_idx, details, evidence_path))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[AlertManager] DB Insert Error: {e}")

        # Write to CSV
        try:
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([ts, event_type, track_id, severity, zone, frame_idx, details, evidence_path])
        except Exception as e:
            print(f"[AlertManager] CSV Log Error: {e}")

        # Print console message
        print(f"[{ts}] [{severity}] ALERT: {event_type} | ID: {track_id} | Zone: {zone} | {details}")

        # Add to HUD Active Banners
        banner = {
            "type": event_type,
            "event_type": event_type,
            "track_id": track_id,
            "severity": severity,
            "zone": zone,
            "details": details,
            "evidence_path": evidence_path,
            "expire_time": current_time + 4.0,  # show for 4 seconds
            "color": SEVERITY_COLORS.get(severity, (0, 0, 255))
        }
        self.active_banners.append(banner)
        return banner

    def draw_hud(self, frame, current_time, fps=None, frame_idx=None):
        """
        Renders top notification banners, severity headers, and performance HUD
        with dynamic resolution scaling so text and boxes are bold and crystal-clear.
        """
        h, w = frame.shape[:2]
        s = get_render_scales(frame)

        # Filter out expired banners
        self.active_banners = [b for b in self.active_banners if b["expire_time"] > current_time]

        # Top System Title Bar
        hh = s["header_h"]
        cv2.rectangle(frame, (0, 0), (w, hh), (22, 22, 22), -1)
        fps_text = f" | FPS: {fps:.1f}" if fps else ""
        frame_text = f" | Frame: {frame_idx}" if frame_idx is not None else ""
        ts_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sys_title = f"INDUSTRIAL SAFETY AI MONITOR | {ts_text}{fps_text}{frame_text}"
        cv2.putText(frame, sys_title, (int(14 * s["scale"]), int(hh * 0.68)),
                    cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.85, (225, 225, 225), s["font_th"], cv2.LINE_AA)

        # Draw Active Event Banners (up to 3 most recent)
        bh = s["banner_h"]
        accent_w = max(8, int(10 * s["scale"]))
        for i, b in enumerate(self.active_banners[-3:]):
            by = hh + int(4 * s["scale"]) + i * (bh + int(4 * s["scale"]))
            color = b["color"]
            cv2.rectangle(frame, (0, by), (w, by + bh), (20, 20, 20), -1)
            cv2.rectangle(frame, (0, by), (accent_w, by + bh), color, -1)  # Color accent bar

            tid = b.get("track_id")
            target_str = f"Person ID {tid} in {b['zone']}" if (tid is not None and tid != -1) else f"Zone: {b['zone']}"
            msg = f"[{b['severity']}] {b['type']} - {target_str} ({b['details']})"
            cv2.putText(frame, msg, (accent_w + int(10 * s["scale"]), by + int(bh * 0.70)),
                        cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.85, color, s["font_th"], cv2.LINE_AA)

        # Bottom Legend / Severity indicator
        fh = s["footer_h"]
        cv2.rectangle(frame, (0, h - fh), (w, h), (18, 18, 18), -1)
        legend_items = [
            ("CRITICAL", SEVERITY_COLORS[SEVERITY_CRITICAL]),
            ("HIGH SEVERITY", SEVERITY_COLORS[SEVERITY_HIGH]),
            ("MEDIUM SEVERITY", SEVERITY_COLORS[SEVERITY_MEDIUM]),
            ("LOW / SAFE", (0, 220, 0))
        ]
        lx = int(14 * s["scale"])
        box_sz = int(13 * s["scale"])
        for text, col in legend_items:
            cv2.rectangle(frame, (lx, h - int(fh * 0.75)), (lx + box_sz, h - int(fh * 0.25)), col, -1)
            cv2.putText(frame, text, (lx + box_sz + int(8 * s["scale"]), h - int(fh * 0.30)),
                        cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"] * 0.65, (210, 210, 210), max(1, s["font_th"] - 1), cv2.LINE_AA)
            lx += int((len(text) * 9 + 42) * s["scale"])

        return frame


def draw_alert(frame, label, bbox, alert_type="FALL", extra_text=""):
    """
    Renders a bold, highly-visible annotated alert box with solid pill badge
    and clear, crisp, readable typography.
    """
    color = ALERT_COLORS.get(alert_type, (0, 0, 255))
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = frame.shape[:2]
    s = get_render_scales(frame)

    # 1. Draw bold, thick bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, s["box_lw"])

    # 2. Label pill with clear high-contrast background
    text = f"{label}"
    if extra_text:
        text += f" | {extra_text}"
        
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"], s["font_th"])
    pad_x = max(6, int(8 * s["scale"]))
    pad_y = max(4, int(6 * s["scale"]))
    
    # Position pill above box if space, otherwise inside/below
    if y1 - th - pad_y * 2 > s["header_h"] + 10:
        ry1 = y1 - th - pad_y * 2
        ry2 = y1
        ty = y1 - pad_y
    else:
        ry1 = y1
        ry2 = y1 + th + pad_y * 2
        ty = ry2 - pad_y

    rx1 = max(0, x1)
    rx2 = min(w, rx1 + tw + pad_x * 2)

    # Draw solid pill
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, -1)
    cv2.putText(frame, text, (rx1 + pad_x, ty),
                cv2.FONT_HERSHEY_SIMPLEX, s["font_scale"], (255, 255, 255), s["font_th"], cv2.LINE_AA)

    return frame


def log_alert(alert_type, track_id=None, extra=""):
    """Simple stdout logging helper."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    msg = f"[{ts}] ALERT: {alert_type}"
    if track_id is not None:
        msg += f" | Track ID: {track_id}"
    if extra:
        msg += f" | {extra}"
    print(msg)
