# Basket Ball Scoring System

A computer-vision backend that analyses basketball videos. Upload an `.mp4` and the API returns an annotated video plus a JSON log for one of four tasks:

| Task | Endpoint | What you get |
|------|----------|--------------|
| Raw detection | `POST /api/cv/detect` | Ball, hoop and player bounding boxes with confidence scores |
| Player tracking | `POST /api/cv/detect-players` | Persistent player IDs (DeepSORT) and team labels from jersey colour |
| Shot scoring | `POST /api/cv/detect-shots` | Each shot marked `MADE` / `MISSED`, plus a running score overlay |
| Global tracking | `POST /api/cv/global-tracking` | Player IDs that stay unique across a batch of videos |

Built with **FastAPI**, **Ultralytics YOLO**, **OpenCV** and **DeepSORT**.

---

## Architecture

```
                    ┌──────────────────────────────┐
  .mp4 upload ───▶  │  FastAPI app  (main.py)      │
                    │  save_video → uploads/       │
                    └──────────────┬───────────────┘
                                   │ frame by frame (OpenCV)
                                   ▼
                    ┌──────────────────────────────┐
                    │  BallDetector  (yolo.py)     │
                    │  ├─ new.pt  → ball + hoop    │
                    │  └─ last.pt → players        │
                    └──────────────┬───────────────┘
                                   │ detections
          ┌────────────────────────┼─────────────────────────┐
          ▼                        ▼                         ▼
 ┌─────────────────┐   ┌────────────────────────┐   ┌──────────────────────┐
 │ /detect         │   │ TeamTracker            │   │ ShotDetector         │
 │ draw boxes only │   │ (team_tracker.py)      │   │ (shot_logic.py)      │
 └─────────────────┘   │ DeepSORT + jersey HSV  │   │ ball trajectory vs.  │
                       │ → /detect-players      │   │ hoop geometry        │
                       │ → /global-tracking     │   │ → /detect-shots      │
                       └────────────────────────┘   └──────────────────────┘
                                   │
                                   ▼
                    outputs/<task>/<id>.mp4  +  <id>.json
```

### Components

| File | Responsibility |
|------|----------------|
| `main.py` | FastAPI app. Defines the four endpoints, handles upload, the frame loop, drawing overlays and writing outputs. Models are loaded once at startup and shared across requests. |
| `yolo.py` | `BallDetector`: runs two YOLO models on every frame. `new.pt` detects `basketball` and `basketball hoop` (conf ≥ 0.4); `last.pt` detects `player` (conf ≥ 0.6). |
| `team_tracker.py` | `TeamTracker`: wraps DeepSORT (`max_age=15`, `n_init=3`, `max_iou_distance=0.5`) to give players stable IDs, and `classify_team()` labels each player from the HSV colour of the top half of their box. |
| `shot_logic.py` | `ShotDetector`: a small state machine over the last 30 ball positions that decides when a shot starts and whether it went in. |
| `appearance_id.py` | `AppearanceIDManager`: experimental cosine-similarity re-ID over a hand-built feature vector. Instantiated in `main.py` but **not yet used** by any endpoint. |
| `cv_hoop.py` | `detect_hoop_circle()`: experimental colour/circularity based hoop finder (red rim). **Not used**; hoop detection comes from YOLO. |
| `new.pt`, `last.pt` | Trained YOLO weights (ball + hoop, and players). |

---

## How it works

### 1. Detection (`/api/cv/detect`)
Every frame goes through both YOLO models. Each detection is drawn as a green box with `label confidence`, and logged to JSON with its frame number and timestamp.

### 2. Player tracking (`/api/cv/detect-players`)
1. Keep only `player` detections.
2. Feed them to DeepSORT, which matches boxes across frames using motion and appearance, and assigns a track ID once a player is seen in 3 consecutive frames.
3. For each confirmed track, crop the upper half of the box (the jersey), convert to HSV, drop dark pixels, and classify:
   - mean saturation < 60 → `BLACK`
   - mean hue in 90–130 → `BLUE`
   - otherwise → `UNKNOWN`
4. Draw `ID <n> | <TEAM>` in the team colour.

> Team colours are hard-coded for the footage this was built on. Change `classify_team()` in `team_tracker.py` for other jerseys.

### 3. Shot scoring (`/api/cv/detect-shots`)
`ShotDetector` keeps a rolling history of ball centres and, on each frame where the hoop is visible:

1. **Shot start:** if the ball moved upward (by more than 2 px) in at least 4 of the last 5 frame steps, a shot becomes active.
2. **Hoop zone:** the target is a circle centred at 35% down the hoop box, with a radius of 45% of the box width.
3. **Rim pass:** the ball enters that circle → `passed_rim`.
4. **Through the net:** after passing the rim, the ball goes below the circle → `below_rim`.
5. **Occlusion:** if the ball disappears for 5 frames or fewer during a shot, its path is extrapolated from recent velocity so a shot hidden by the net still counts.
6. **Decision:**
   - `passed_rim` and `below_rim` → **MADE** (score +1, "SCORE!" flashes for ~0.8 s)
   - `passed_rim` but ball missing for more than 8 frames → **MISSED**

### 4. Global tracking (`/api/cv/global-tracking`)
Accepts several videos in one request. DeepSORT is reset between videos, but the global ID counter is kept for the whole batch, so every player track in the batch gets a unique `GID`.

> This is *not* cross-video re-identification yet: the same person in two videos gets two different GIDs. Matching people across videos (for example with `appearance_id.py`) is the next step.

---

## Setup

Python 3.9+ is required.

```bash
git clone https://github.com/AKJ6/CV-Basket-Ball-Scoring-System.git
cd CV-Basket-Ball-Scoring-System

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install fastapi uvicorn python-multipart ultralytics opencv-python deep-sort-realtime numpy
```

Keep `new.pt` and `last.pt` in the project root; `yolo.py` loads them by relative path.

### Run the server

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Interactive API docs: <http://127.0.0.1:8000/docs>

---

## API usage

Only `.mp4` files are accepted.

**Detection only**
```bash
curl -X POST http://127.0.0.1:8000/api/cv/detect -F "file=@game.mp4"
```

**Player tracking + teams**
```bash
curl -X POST http://127.0.0.1:8000/api/cv/detect-players -F "file=@game.mp4"
```

**Shot detection + score**
```bash
curl -X POST http://127.0.0.1:8000/api/cv/detect-shots -F "file=@game.mp4"
```
```json
{
  "final_score": 3,
  "shots_video": "outputs/shots/game.mp4",
  "shots_json": "outputs/shots/game.json",
  "frames_processed": 1820
}
```

**Global tracking (multiple videos)**: note the form field is `files`:
```bash
curl -X POST http://127.0.0.1:8000/api/cv/global-tracking \
  -F "files=@clip1.mp4" \
  -F "files=@clip2.mp4"
```

---

## Outputs

```
uploads/                    # raw uploaded videos (saved under a UUID name)
outputs/
├── detections/             # /detect
├── tracking-local/         # /detect-players
├── shots/                  # /detect-shots   (named after the original file)
└── global/                 # /global-tracking
```

Each run writes an annotated `.mp4` and a `.json` with the same base name.

Example JSON records:

```jsonc
// detections
{"frame": 12, "time_sec": 0.4, "label": "basketball", "confidence": 0.81, "bbox": [x1, y1, x2, y2]}

// tracking-local
{"frame": 12, "time_sec": 0.4, "player_id": 4, "team": "blue", "bbox": [...], "center": [cx, cy]}

// shots
{"frame": 240, "time_sec": 8.0, "result": "MADE"}

// global
{"video_index": 1, "frame": 12, "time_sec": 0.4, "global_id": 7, "team": "BLACK", "bbox": [...], "center": [...]}
```

---

## Known limitations

- Processing is synchronous: a long video blocks the request until it finishes.
- `/detect-shots` names its outputs after the uploaded filename, so uploading two files with the same name overwrites the earlier result.
- Team classification only knows blue and black jerseys.
- Scoring counts made baskets (+1 each); it doesn't tell 2-pointers from 3-pointers.
- SAM-based segmentation was tried and removed because it didn't work well.

## Roadmap

- Cross-video player re-identification using appearance embeddings
- 2-pt / 3-pt classification from court position
- Background job queue for long videos
- `requirements.txt` and Docker image
