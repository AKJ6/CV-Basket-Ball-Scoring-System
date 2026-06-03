# shot_logic.py
from collections import deque
import math


class ShotDetector:
    def __init__(self, fps=30):
        self.ball_history = deque(maxlen=30)
        self.ball_visible = False
        self.frames_since_seen = 0

        self.shot_active = False
        self.shot_result = None

        self.fps = fps

    # -------------------------------------------------
    # Utility functions
    # -------------------------------------------------
    def distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def estimate_velocity(self):
        if len(self.ball_history) < 3:
            return None

        (x1, y1) = self.ball_history[-3]
        (x2, y2) = self.ball_history[-1]

        return (x2 - x1, y2 - y1)

    # -------------------------------------------------
    # Public API
    # -------------------------------------------------
    def update_ball(self, ball_center):
        """Call this when ball is detected"""
        self.ball_history.append(ball_center)
        self.ball_visible = True
        self.frames_since_seen = 0

    def mark_ball_missing(self):
        """Call this when ball is NOT detected"""
        self.ball_visible = False
        self.frames_since_seen += 1

    def update(self, hoop_bbox):
        """
        hoop_bbox: (x1, y1, x2, y2)
        Returns: None | "MADE" | "MISSED"
        """

        if len(self.ball_history) < 6:
            return None

        # ------------------------------
        # Compute hoop geometry
        # ------------------------------
        x1, y1, x2, y2 = hoop_bbox
        hoop_center = ((x1 + x2) // 2, int(y1 + 0.35 * (y2 - y1)))
        hoop_radius = (x2 - x1) * 0.45

        # ------------------------------
        # Detect upward arc (shot start)
        # ------------------------------
        if not self.shot_active:
            dy = [
                self.ball_history[i][1] - self.ball_history[i + 1][1]
                for i in range(-6, -1)
            ]

            upward_frames = sum(d > 2 for d in dy)

            if upward_frames >= 4:
                self.shot_active = True
                return None

        # ------------------------------
        # Rim interaction check
        # ------------------------------
        passed_rim = False
        below_rim = False

        for (bx, by) in self.ball_history:
            if self.distance((bx, by), hoop_center) < hoop_radius:
                passed_rim = True
            if passed_rim and by > hoop_center[1] + hoop_radius:
                below_rim = True

        # ------------------------------
        # Ball disappeared → predict
        # ------------------------------
        if self.shot_active and not self.ball_visible and self.frames_since_seen <= 5:
            velocity = self.estimate_velocity()
            if velocity:
                vx, vy = velocity
                last_x, last_y = self.ball_history[-1]

                for t in range(1, 6):
                    px = last_x + vx * t
                    py = last_y + vy * t

                    if self.distance((px, py), hoop_center) < hoop_radius:
                        passed_rim = True
                    if passed_rim and py > hoop_center[1] + hoop_radius:
                        below_rim = True

        # ------------------------------
        # Final decision
        # ------------------------------
        if self.shot_active:
            if passed_rim and below_rim:
                self.shot_active = False
                self.ball_history.clear()
                return "MADE"

            if passed_rim and self.frames_since_seen > 8:
                self.shot_active = False
                self.ball_history.clear()
                return "MISSED"

        return None
