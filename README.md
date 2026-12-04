# Soccer CV: player tracking and 2D minimap (Group 29)

Sections 1-8 are Nihal's part (pitch mask, HOG + NMS, K-means teams, homography). Section 9 is Nikil's part (minimap projection, Lucas-Kanade tracking, smoothing, camera motion, evaluation), which runs on the files Nihal's code writes.

## 1. Setup
```bash
pip install opencv-python numpy
```

## 2. Get data (choose one)

**Option A: SoccerNet-Tracking (recommended).** 30-second broadcast clips that come with ground-truth boxes, so you don't have to label boxes yourself.
```bash
pip install SoccerNet
python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; d=D(LocalDirectory='SoccerNet'); d.downloadDataTask(task='tracking', split=['test'])"
```
Unzip it. Each clip is a folder like `SoccerNet/tracking/test/SNMOT-116/` that holds:
- `img1/*.jpg`: the frames (pass this folder as `--input`)
- `gt/gt.txt`: ground-truth boxes in MOT format: `frame,id,x,y,w,h,...`
- `gameinfo.ini`: role of each track id (player team left/right, referee, ball), which gives you ground-truth team labels

Pick a clip with a **mostly static camera** where **penalty-box lines are visible**.

**Option B: FIFA 19 gameplay.** Screen-record 30 s with a fixed camera angle (e.g. "Tele Broadcast") using OBS, and save it as `clip.mp4`. You get clean lines and a stable camera, but no ground truth.

## 3. Run your part
```bash
# (a) click pitch landmarks on frame 0 -> anchors.json   (needs a screen; run on your laptop)
python src/annotate_anchors.py --input SoccerNet/tracking/test/SNMOT-116/img1 --out anchors.json
#     click >= 4 spread-out landmarks (penalty box corners, halfway line ends, ...); press 's' to skip one, 'q' to save

# (b) mask + detection + teams + homography
python src/run_my_part.py --input SoccerNet/tracking/test/SNMOT-116/img1 --anchors anchors.json --out results/
```
Useful flags:
- `--detector hog|blob|hybrid`. `hog` is the proposal method. HOG misses small, far-away players, so compare it with `hybrid` (HOG plus non-grass connected components) for the report.
- `--hog-upscale 2.0`. Raise this to 2.5–3 if players are under about 60 px tall.
- `--max-frames 100` for quick tests (HOG is slow).

## 4. What each file does
| File | What it does |
|---|---|
| `src/pitch_mask.py` | HSV threshold. The green hue is estimated from each frame's hue histogram (the "dynamic" part). Morphology, then the convex hull of the largest grass region gives the field mask, which removes the crowd. |
| `src/detect.py` | OpenCV HOG + linear-SVM people detector on an upscaled frame. Keeps boxes whose feet are inside the field mask. Our own greedy NMS and IoU. Optional blob fallback. |
| `src/teams.py` | Per box: torso crop with grass pixels removed, then K-means (k=2) in Lab, keeping the larger cluster as the jersey color. Global: K-means (k=3) over all players. The two largest clusters are Team A and B, the smallest is the referee. |
| `src/homography.py` | `cv2.findHomography` (RANSAC if more than 4 points) from clicked points to the known pitch landmarks in meters. Also gives the reprojection error and `project()`. |
| `src/pitch.py` | 105×68 m pitch landmarks, plus a top-down template Nikil can draw the minimap on. |
| `src/annotate_anchors.py` | Click tool that writes `anchors.json`. |
| `src/run_my_part.py` | Runs everything and writes the outputs. |

## 5. Outputs (in `results/`)
- `debug_grass_mask.png`, `debug_field_mask.png`, `debug_field_only.png`, `debug_detections.png`: ready-made slide images
- `detections.mp4`: video with team-colored boxes
- `detections.csv`: `frame,x,y,w,h,team,foot_x,foot_y`
- `H.npy`: the homography (image pixels to pitch meters)

## 6. Hand-off to Nikil
```python
import numpy as np, pandas as pd
from homography import project
from pitch import PitchTemplate
H = np.load("results/H.npy"); det = pd.read_csv("results/detections.csv")
pitch_m  = project(H, det[["foot_x", "foot_y"]].values)   # meters on the pitch
minimap  = PitchTemplate(scale=6); px = minimap.m2px(pitch_m); img = minimap.draw()
```
He adds LK tracking (persistent IDs between frames) and smoothing on top of this.

## 7. Evaluating your part (for the report)
- **Detection IoU:** match `detections.csv` to SoccerNet `gt/gt.txt` per frame (IoU ≥ 0.5). Report precision, recall and mean IoU, for HOG vs. hybrid.
- **Team confusion matrix:** compare to the `gameinfo.ini` roles (left→A, right→B, referee→REF). K-means names clusters arbitrarily, so try both A/B mappings and keep the better one.
- **Homography:** click 2–3 *extra* landmarks that were not used as anchors and report how many meters off `project()` puts them.

## 8. Known limitations (good for the "challenges" slide)
- HOG was trained on upright pedestrians, so it struggles with small, far-away, occluded or running players.
- Green or white jerseys mix with grass and pitch lines. The torso crop and grass removal help.
- H is fixed to frame 0. If the camera pans, re-click anchors on a later frame (`--frame N`) or use a static clip.

## 9. Nikil's part (tracking, minimap, camera motion, evaluation)

### Run it
Run these after Nihal's `run_my_part.py` has written `results/H.npy` and `results/detections.csv`.
```bash
# (a) LK tracking on the detections -> results/tracks.csv, results/tracked.mp4
python src/run_tracking.py --input SoccerNet/tracking/test/SNMOT-116/img1 --dets results/detections.csv --out results/

# (b) per-frame homography for the panning camera -> results/H_per_frame.npy
python src/camera_motion.py --input SoccerNet/tracking/test/SNMOT-116/img1 --H results/H.npy --dets results/detections.csv --out results/H_per_frame.npy

# (c) foot points onto the minimap, smoothed -> results/pitch_tracks.csv, results/minimap.mp4
python src/minimap.py --input SoccerNet/tracking/test/SNMOT-116/img1 --tracks results/tracks.csv --H results/H_per_frame.npy --out results/

# (d) compare to SoccerNet ground truth
python src/eval_tracking.py --gt SoccerNet/tracking/test/SNMOT-116 --pred results/tracks.csv --pitch results/pitch_tracks.csv
```
Useful flags: `--max-lost` (frames a track can coast on LK, default 15), `--min-hits` (detections before a track shows, default 5), `--alpha` (box smoothing, default 0.4), `--window` (minimap moving average, default 7).

### What each file does
| File | What it does |
|---|---|
| `src/track_lk.py` | Tracker. Pyramidal LK moves points inside each box frame to frame, with a forward-backward check to drop bad points. New detections are matched to tracks by IoU >= 0.3. A missed player coasts on LK for up to 15 frames. Box center smoothed with an EMA, box size is the median of the last 15 frames, and team is a vote over the last 25 frames. |
| `src/run_tracking.py` | Runs the tracker on `detections.csv` and writes `tracks.csv` and a video with steady boxes. |
| `src/camera_motion.py` | Tracks grass/line points with LK between frames, fits a frame-to-frame homography with RANSAC, and chains it onto Nihal's H so the projection follows the camera pan. |
| `src/minimap.py` | Takes the bottom center of each box (the feet), projects it through H onto the 105x68 m pitch, smooths it with a 7-frame moving average, and draws the minimap. |
| `src/eval_tracking.py` | Precision, recall, mean IoU, flicker (drop-outs), jitter, ID switches, team confusion matrix, and minimap RMSE against SoccerNet `gt.txt` and `gameinfo.ini`. |

### Outputs in `results/`
- `tracks.csv`: tracked boxes with ids and teams
- `H_per_frame.npy`: one homography per frame
- `pitch_tracks.csv`: smoothed pitch positions in meters
- `figures/minimap_f50.png`, `figures/minimap_f300.png`: broadcast frame next to the minimap
- `figures/flicker_before_after_strip.png`: same players over 8 frames, detection only (top) vs with tracking (bottom)
- `figures/trajectory_raw_vs_smoothed.png`: one player's minimap path, raw vs smoothed
- `figures/homography_drift_f750.png`: frame 750 with the pitch lines projected, fixed H (left) vs per-frame H (right)

The videos are too big for GitHub, so they are not included. Running the commands above recreates them.

### Results on SNMOT-116
- Drop-outs: 788 with detection only, 261 with tracking
- Box jitter about 4x lower (box height change 6.6 px to 1.6 px)
- Mean IoU 0.649, recall 0.54, precision about 0.39
- Team accuracy 93.6% per frame from detection, 91.9% with tracking
- Minimap RMSE about 1.3 m (about 8 px on the minimap)
- Minimap jitter for one player: 0.342 to 0.058 m/frame^2 after smoothing
- Fixed H is about 43 m off by frame 750. Per-frame H stays good to about frame 575 and is about 3 m off by frame 750.

### Known limitations
- Too many IDs (736 for about 26 players, 78 switches), mostly when players cross or overlap.
- Tracking can only follow what HOG finds, so missed small or far players hurt recall.
- The per-frame H builds up a little error over long clips.
