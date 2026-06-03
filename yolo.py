# yolo.py
import cv2
from ultralytics import YOLO


class BallDetector:
    def __init__(
        self,
        main_model_path="new.pt",
        player_model_path="last.pt"
    ):
        self.main_model = YOLO(main_model_path)
        self.player_model = YOLO(player_model_path)

    def reset(self):
        pass  # nothing to reset (pure detection)

    def detect_frame(self, frame):
        detections = []

        # ===============================
        # MODEL 1: BALL + HOOP
        # ===============================
        main_results = self.main_model(frame, conf=0.4)

        for r in main_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = self.main_model.names[cls_id]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                detections.append({
                    "source": "main",
                    "label": label,
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "center": (cx, cy)
                })

        # ===============================
        # MODEL 2: PLAYER DETECTION ONLY
        # ===============================
        player_results = self.player_model(frame, conf=0.6)

        for r in player_results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = self.player_model.names[cls_id]

                if label.lower() != "player":
                    continue

                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                detections.append({
                    "source": "player",
                    "label": "player",
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2)
                })

        return frame, detections
