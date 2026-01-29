from fastapi import FastAPI, UploadFile, File, HTTPException
import cv2
import os
import shutil
import uuid

from yolo import BallDetector
from team_tracker import TeamTracker
from shot_logic import ShotDetector
from appearance_id import AppearanceIDManager
import json
OUTPUT_DIR = "outputs"
def make_output_dirs():
    for d in ["detections", "global", "shots", "tracking-local"]:
        os.makedirs(os.path.join(OUTPUT_DIR, d), exist_ok=True)

make_output_dirs()


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
# -------------------------------------------------
# App
# -------------------------------------------------
app = FastAPI()


# -------------------------------------------------
# Singletons (shared models)
# -------------------------------------------------
detector = BallDetector()
team_tracker = TeamTracker()
global_appearance = AppearanceIDManager()

# -------------------------------------------------
# Paths
# -------------------------------------------------
UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -------------------------------------------------
# Utils
# -------------------------------------------------
def save_video(file: UploadFile) -> str:
    if not file.filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 supported")

    name = f"{uuid.uuid4()}.mp4"
    path = os.path.join(UPLOAD_DIR, name)
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return path, name


def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    return cap, fps


# =================================================
# 1RAW YOLO DETECTION
# =================================================
@app.post("/api/cv/detect")
async def detect_objects(file: UploadFile = File(...)):
    # ----------------------------
    # Save uploaded video
    # ----------------------------
    video_path, saved_name = save_video(file)

    # ----------------------------
    # Open video safely
    # ----------------------------
    cap, fps = open_video(video_path)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(f"{OUTPUT_DIR}/detections", exist_ok=True)

    base, _ = os.path.splitext(saved_name)
    out_video = f"{OUTPUT_DIR}/detections/{base}.mp4"
    out_json  = f"{OUTPUT_DIR}/detections/{base}.json"

    writer = cv2.VideoWriter(
        out_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise HTTPException(500, "VideoWriter failed")

    detector.reset()

    frame_id = 0
    detections_json = []

    # ----------------------------
    # Processing loop
    # ----------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, detections = detector.detect_frame(frame)

        # Ensure frame size consistency
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))

        for d in detections:
            x1, y1, x2, y2 = map(int, d["bbox"])
            label = d["label"]
            conf = float(d.get("conf", 0))

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw label + confidence
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            detections_json.append({
                "frame": frame_id,
                "time_sec": round(frame_id / fps, 3),
                "label": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2]
            })

        writer.write(frame)
        frame_id += 1

    # ----------------------------
    # Cleanup
    # ----------------------------
    cap.release()
    writer.release()
    save_json(detections_json, out_json)

    print(f"[detect-objects] Video saved at: {out_video}")
    print(f"[detect-objects] JSON  saved at: {out_json}")

    return {
        "status": "success",
        "output_video": out_video,
        "output_json": out_json,
        "frames_processed": frame_id
    }

# =================================================
#  PLAYER TRACKING (DeepSORT)
# =================================================
@app.post("/api/cv/detect-players")
async def detect_players(file: UploadFile = File(...)):
    video_path, saved_name = save_video(file)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise HTTPException(500, "Cannot open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(f"{OUTPUT_DIR}/tracking-local", exist_ok=True)

    base, _ = os.path.splitext(saved_name)
    out_video = f"{OUTPUT_DIR}/tracking-local/{base}.mp4"
    out_json  = f"{OUTPUT_DIR}/tracking-local/{base}.json"

    out = cv2.VideoWriter(
        out_video,
        cv2.VideoWriter_fourcc(*"mp4v"),  # safer than avc1
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise HTTPException(500, "VideoWriter failed")

    detector.reset()
    team_tracker.reset()

    frame_id = 0
    tracking_data = []

    TEAM_COLORS = {
        "blue":  (255, 0, 0),     # BGR
        "black": (0, 0, 0),
        "white": (255, 255, 255)
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, detections = detector.detect_frame(frame)

        players = [
            d for d in detections
            if d["label"].lower() == "player"
        ]

        # Do NOT let tracker draw boxes
        _, tracked_players = team_tracker.update(frame.copy(), players)

        for t in tracked_players:
            x1, y1, x2, y2 = map(int, t["bbox"])
            cx, cy = map(int, t["center"])

            team = t["team"].lower()
            color = TEAM_COLORS.get(team, (0, 255, 0))  # default green

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Extra outline for white so it’s visible
            if team == "white":
                cv2.rectangle(frame, (x1-1, y1-1), (x2+1, y2+1), (0, 0, 0), 1)

            # Draw label
            label = f"ID {t['id']} | {team.upper()}"
            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA
            )

            tracking_data.append({
                "frame": frame_id,
                "time_sec": round(frame_id / fps, 3),
                "player_id": int(t["id"]),
                "team": team,
                "bbox": [x1, y1, x2, y2],
                "center": [cx, cy]
            })

        out.write(frame)
        frame_id += 1

    cap.release()
    out.release()
    save_json(tracking_data, out_json)

    print(f"[detect-players] Video saved at: {out_video}")
    print(f"[detect-players] JSON  saved at: {out_json}")

    return {
        "status": "success",
        "tracked_video": out_video,
        "tracking_json": out_json,
        "frames_processed": frame_id
    }
#Detects shots  
@app.post("/api/cv/detect-shots")
async def detect_shots(file: UploadFile = File(...)):
    video_path, saved_name = save_video(file)
    cap, fps = open_video(video_path)

    fps = int(fps) if fps and fps > 0 else 30

    # ----------------------------
    # Output paths
    # ----------------------------
    shots_dir = os.path.join(OUTPUT_DIR, "shots")
    os.makedirs(shots_dir, exist_ok=True)

    base, _ = os.path.splitext(file.filename)
    out_video = os.path.join(shots_dir, f"{base}.mp4")
    out_json  = os.path.join(shots_dir, f"{base}.json")

    # ----------------------------
    # Init
    # ----------------------------
    detector.reset()
    shot_detector = ShotDetector(fps=fps)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        out_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("VideoWriter failed to open")

    frame_id = 0
    score = 0
    shots_json = []

    score_flash_frames = 0  # controls "SCORE!" flash duration

    # ----------------------------
    # Processing loop
    # ----------------------------
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame, detections = detector.detect_frame(frame)

        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))

        ball_found = False
        hoop_bbox = None

        for d in detections:
            label = d["label"].lower()

            if label == "basketball":
                ball_found = True
                shot_detector.update_ball(d["center"])

            elif label == "basketball hoop":
                hoop_bbox = d["bbox"]

        if not ball_found:
            shot_detector.mark_ball_missing()

        if hoop_bbox:
            result = shot_detector.update(hoop_bbox)
            if result:
                shots_json.append({
                    "frame": frame_id,
                    "time_sec": frame_id / fps,
                    "result": result
                })

                if result == "MADE":
                    score += 1
                    score_flash_frames = int(0.8 * fps)  # flash for ~0.8s

        # ----------------------------
        # Draw score overlay
        # ----------------------------
        cv2.putText(
            frame,
            f"SCORE: {score}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
            cv2.LINE_AA
        )

        if score_flash_frames > 0:
            cv2.putText(
                frame,
                "SCORE!",
                (width // 2 - 120, height // 2),
                cv2.FONT_HERSHEY_DUPLEX,
                2.0,
                (0, 255, 255),
                4,
                cv2.LINE_AA
            )
            score_flash_frames -= 1

        writer.write(frame)
        frame_id += 1

    # ----------------------------
    # Cleanup
    # ----------------------------
    cap.release()
    writer.release()
    save_json(shots_json, out_json)

    print(f"[detect-shots] Video saved at: {out_video}")
    print(f"[detect-shots] JSON  saved at: {out_json}")

    return {
        "final_score": score,
        "shots_video": out_video,
        "shots_json": out_json,
        "frames_processed": frame_id
    }


# =================================================
#  GLOBAL TRACKING (Appearance-based)
# =================================================
@app.post("/api/cv/global-tracking")
async def global_tracking_batch(files: list[UploadFile] = File(...)):
    results = []

    detector.reset()
    team_tracker.reset_global()  #  global ID memory persists across all videos

    os.makedirs(f"{OUTPUT_DIR}/global", exist_ok=True)

    for idx, file in enumerate(files):
        # ----------------------------
        # Save & open input video
        # ----------------------------
        video_path, saved_name = save_video(file)
        cap, fps = open_video(video_path)

        team_tracker.reset_local()  # reset DeepSORT per video

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        base, _ = os.path.splitext(saved_name)
        out_video = f"{OUTPUT_DIR}/global/{base}.mp4"
        out_json  = f"{OUTPUT_DIR}/global/{base}.json"

        writer = cv2.VideoWriter(
            out_video,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            cap.release()
            raise HTTPException(500, "VideoWriter failed")

        frame_id = 0
        video_tracks = []

        # ----------------------------
        # Processing loop
        # ----------------------------
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame, detections = detector.detect_frame(frame)

            players = [
                d for d in detections
                if d["label"].lower() == "player"
            ]

            _, tracked = team_tracker.update(frame, players)

            for t in tracked:
                x1, y1, x2, y2 = map(int, t["bbox"])
                cx, cy = map(int, t["center"])

                # Draw GLOBAL ID on video
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"GID {t['global_id']} ({t['team']})",
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                video_tracks.append({
                    "video_index": idx,
                    "frame": frame_id,
                    "time_sec": round(frame_id / fps, 3),
                    "global_id": int(t["global_id"]),
                    "team": t["team"],
                    "bbox": [x1, y1, x2, y2],
                    "center": [cx, cy]
                })

            writer.write(frame)
            frame_id += 1

        # ----------------------------
        # Cleanup per video
        # ----------------------------
        cap.release()
        writer.release()
        save_json(video_tracks, out_json)

        print(f"[global-tracking] Video saved at: {out_video}")
        print(f"[global-tracking] JSON  saved at: {out_json}")

        results.append({
            "video": saved_name,
            "output_video": out_video,
            "output_json": out_json,
            "frames_processed": frame_id
        })

    return {
        "status": "success",
        "videos_processed": len(files),
        "results": results
    }
