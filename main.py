from fastapi import FastAPI, UploadFile, File
import cv2
import os
import shutil

from yolo import BallDetector

app = FastAPI()
detector = BallDetector()

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.post("/api/cv/detect-ball")
async def detect_ball(file: UploadFile = File(...)):
    input_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        return {"error": "Cannot open video"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = os.path.join(OUTPUT_DIR, "result.mp4")
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detections
        frame, detections = detector.detect_frame(frame)

        # YOLO hoop center
        for d in detections:
            if d["label"].lower() == "basketball hoop":
                print("YOLO Hoop center:", d["center"])

        # CV hoop detection
       

        out.write(frame)

    cap.release()
    out.release()

    return {
        "status": "success",
        "output_video": output_path
    }
