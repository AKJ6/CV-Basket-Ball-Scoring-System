# yolo.py
import cv2
from ultralytics import YOLO

class BallDetector:
    def __init__(self, model_path="new.pt"):
        self.model = YOLO(model_path)

    def detect_frame(self, frame):
        results = self.model(frame, conf=0.4)
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = self.model.names[cls_id]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, max(y1 - 10, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append({
                    "label": label,
                    "conf": conf,
                    "bbox": (x1, y1, x2, y2),
                    "center": (cx, cy)
                })

        return frame, detections