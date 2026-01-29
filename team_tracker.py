import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


# -------------------------------------------------
# Team classification (unchanged)
# -------------------------------------------------
def classify_team(frame, bbox):
    x1, y1, x2, y2 = bbox
    h = y2 - y1

    jersey = frame[y1 : y1 + int(0.5 * h), x1:x2]
    if jersey.size == 0:
        return "UNKNOWN"

    hsv = cv2.cvtColor(jersey, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)

    pixels = pixels[pixels[:, 2] > 50]
    if len(pixels) < 50:
        return "UNKNOWN"

    mean_hue = np.mean(pixels[:, 0])
    mean_sat = np.mean(pixels[:, 1])

    if mean_sat < 60:
        return "BLACK"

    if 90 <= mean_hue <= 130:
        return "BLUE"

    return "UNKNOWN"


# -------------------------------------------------
# TeamTracker (local + global IDs)
# -------------------------------------------------
class TeamTracker:
    def __init__(self):
        self.tracker = DeepSort(
            max_age=15,
            n_init=3,
            max_iou_distance=0.5
        )

        # Global identity memory (placeholder for SAM)
        self.local_to_global = {}   # local_id -> global_id
        self.next_global_id = 0

    # ----------------------------
    # OLD behavior (single video)
    # ----------------------------
    def reset(self):
        """Used by /detect-players"""
        self.tracker.tracks = []
        self.local_to_global.clear()
        self.next_global_id = 0

    # ----------------------------
    # NEW behavior (multi-video)
    # ----------------------------
    def reset_local(self):
        """Reset DeepSORT only (between videos)"""
        self.tracker.tracks = []

    def reset_global(self):
        """Reset global identity memory (between API calls)"""
        self.local_to_global.clear()
        self.next_global_id = 0

    # ----------------------------
    # Update
    # ----------------------------
    def update(self, frame, detections):
        """
        detections: YOLO detections (players only)
        returns: frame, list of tracked players
        """

        ds_inputs = []

        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            w = x2 - x1
            h = y2 - y1
            ds_inputs.append(([x1, y1, w, h], d["conf"], "player"))

        tracks = self.tracker.update_tracks(ds_inputs, frame=frame)

        results = []

        for t in tracks:
            if not t.is_confirmed():
                continue
            if t.time_since_update > 1:
                continue

            x1, y1, x2, y2 = map(int, t.to_ltrb())
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            local_id = t.track_id

            # ----------------------------
            # Global ID assignment
            # ----------------------------
            if local_id not in self.local_to_global:
                self.local_to_global[local_id] = self.next_global_id
                self.next_global_id += 1

            global_id = self.local_to_global[local_id]

            # Team classification
            team = classify_team(frame, (x1, y1, x2, y2))

            results.append({
                "id": local_id,                 # local DeepSORT ID
                "global_id": global_id,         # persistent (batch)
                "team": team,
                "bbox": (x1, y1, x2, y2),
                "center": (cx, cy)
            })

        return frame, results
