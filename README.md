# Soccer player tracking and 2D minimap (Group 29)

Take a broadcast soccer clip, find the players, figure out which team they are on, track them across frames, and show where they are on a top-down 2D minimap of the field. We used SoccerNet SNMOT-116 so we could compare against ground truth boxes.

## Setup
```bash
pip install opencv-python numpy
```

## Get data (pick one)

**Option A: SoccerNet-Tracking (recommended).** 30-second broadcast clips that come with ground-truth boxes, so you don't have to label them yourself.
```bash
pip install SoccerNet
python -c "from SoccerNet.Downloader import SoccerNetDownloader as D; d=D(LocalDirectory='SoccerNet'); d.downloadDataTask(task='tracking', split=['test'])"
```
Unzip it. Each clip is a folder like `SoccerNet/tracking/test/SNMOT-116/` that holds:
- `img1/*.jpg`: the frames (pass this folder as `--input`)
- `gt/gt.txt`: ground-truth boxes in MOT format: `frame,id,x,y,w,h,...`
- `gameinfo.ini`: role of each track id (player team left/right, referee, ball)

A clip where the penalty-box lines are visible is easiest for the homography. If the camera pans, `camera_motion.py` updates H each frame.

**Option B: FIFA 19 gameplay.** Screen-record 30 s with a fixed camera angle (e.g. "Tele Broadcast") using OBS, and save it as `clip.mp4`. You get clean lines and a stable camera, but no ground truth.

## Run the pipeline
```bash
# (a) click pitch landmarks on frame 0 -> anchors.json   (needs a screen)
python src/annotate_anchors.py --input SoccerNet/tracking/test/SNMOT-116/img1 --out anchors.json
#     click >= 4 spread-out landmarks (penalty box corners, halfway line ends, ...); press 's' to skip one, 'q' to save

# (b) pitch mask + detection + teams + homography
python src/run_my_part.py --input SoccerNet/tracking/test/SNMOT-116/img1 --anchors anchors.json --out results/

# (c) LK tracking on the detections -> results/tracks.csv, results/tracked.mp4
python src/run_tracking.py --input SoccerNet/tracking/test/SNMOT-116/img1 --dets results/detections.csv --out results/

# (d) per-frame homography if the camera pans -> results/H_per_frame.npy
python src/camera_motion.py --input SoccerNet/tracking/test/SNMOT-116/img1 --H results/H.npy --dets results/detections.csv --out results/H_per_frame.npy

# (e) foot points onto the minimap, smoothed -> results/pitch_tracks.csv, results/minimap.mp4
python src/minimap.py --input SoccerNet/tracking/test/SNMOT-116/img1 --tracks results/tracks.csv --H results/H_per_frame.npy --out results/

# (f) compare to SoccerNet ground truth
python src/eval_tracking.py --gt SoccerNet/tracking/test/SNMOT-116 --pred results/tracks.csv --pitch results/pitch_tracks.csv
```
Useful flags:
- `--detector hog|blob|hybrid`. `hog` is the main method. HOG misses small, far-away players, so compare it with `hybrid` (HOG plus non-grass connected components).
- `--hog-upscale 2.0`. Raise this to 2.5-3 if players are under about 60 px tall.
- `--max-frames 100` for quick tests (HOG is slow).
- `--max-lost` (how long a track can coast on LK, default 15), `--min-hits` (detections before a track shows up, default 5), `--alpha` (box smoothing, default 0.4), `--window` (minimap moving average, default 7).

`eval_tracking.py` matches boxes at IoU >= 0.5 and reports precision, recall, mean IoU, flicker, jitter, ID switches, a team confusion matrix, and minimap RMSE. K-means names the team clusters arbitrarily, so the eval tries both A/B mappings against `gameinfo.ini` (left -> A, right -> B, referee -> REF) and keeps the better one. To check the homography itself, you can click 2-3 extra landmarks that were not used as anchors and see how many meters off `project()` puts them.

## What each file does
| File | What it does |
|---|---|
| `src/pitch_mask.py` | HSV threshold. The green hue is estimated from each frame's hue histogram. Morphology, then the convex hull of the largest grass region gives the field mask, which removes the crowd. |
| `src/detect.py` | OpenCV HOG + linear-SVM people detector on an upscaled frame. Keeps boxes whose feet are inside the field mask. Greedy NMS and IoU. Optional blob fallback. |
| `src/teams.py` | Per box: torso crop with grass pixels removed, then K-means (k=2) in Lab, keeping the larger cluster as the jersey color. Global: K-means (k=3) over all players. The two largest clusters are Team A and B, the smallest is the referee. |
| `src/homography.py` | `cv2.findHomography` (RANSAC if more than 4 points) from clicked points to the known pitch landmarks in meters. Also gives the reprojection error and `project()`. |
| `src/pitch.py` | 105x68 m pitch landmarks, plus a top-down template for the minimap. |
| `src/annotate_anchors.py` | Click tool that writes `anchors.json`. |
| `src/run_my_part.py` | Runs detection, teams, and the homography, and writes those outputs. |
| `src/video_io.py` | Reads frames from a video file or a folder of images. |
| `src/track_lk.py` | The tracker. Pyramidal LK follows points inside each box, and a forward-backward check drops bad points. New detections get matched to tracks if IoU >= 0.3. If a player is missed, the track keeps going on LK for up to 15 frames. Box center is an EMA, box size is the median of the last 15 frames, and team is a vote over the last 25 frames. |
| `src/run_tracking.py` | Runs the tracker on `detections.csv` and writes `tracks.csv` plus a video with the boxes. |
| `src/camera_motion.py` | Tracks grass/line points with LK, fits a frame-to-frame homography with RANSAC, and chains it onto the original H so the map follows the camera pan. |
| `src/minimap.py` | Takes the bottom center of each box (the feet), projects it through H onto the 105x68 m pitch, smooths with a 7-frame moving average, and draws the minimap. |
| `src/eval_tracking.py` | Precision, recall, mean IoU, flicker (drop-outs), jitter, ID switches, team confusion matrix, and minimap RMSE vs SoccerNet `gt.txt` and `gameinfo.ini`. |

## Outputs in `results/`
- `debug_grass_mask.png`, `debug_field_mask.png`, `debug_field_only.png`, `debug_detections.png`: first-frame debug images
- `detections.mp4`: video with team-colored detection boxes
- `detections.csv`: `frame,x,y,w,h,team,foot_x,foot_y`
- `H.npy`: the homography from frame 0 (image pixels to pitch meters)
- `tracks.csv`: tracked boxes with ids and teams
- `H_per_frame.npy`: one homography per frame
- `pitch_tracks.csv`: smoothed pitch positions in meters
- `figures/minimap_f50.png`, `figures/minimap_f300.png`: broadcast frame next to the minimap
- `figures/flicker_before_after_strip.png`: same players over 8 frames, detection only on top, tracking on the bottom
- `figures/trajectory_raw_vs_smoothed.png`: one player's minimap path, raw vs smoothed
- `figures/homography_drift_f750.png`: frame 750 with the pitch lines projected, fixed H on the left, per-frame H on the right

The videos (`tracked.mp4`, `minimap.mp4`) are too big for GitHub so they are not included. The commands above will remake them.

## Results on SNMOT-116
- Drop-outs: 788 with detection only, 261 with tracking
- Box jitter about 4x lower (box height change 6.6 px to 1.6 px)
- Mean IoU 0.649, recall 0.54, precision about 0.39
- Team accuracy 93.6% per frame from detection, 91.9% with tracking
- Minimap RMSE about 1.3 m (about 8 px on the minimap)
- Minimap jitter for one player: 0.342 to 0.058 m/frame^2 after smoothing
- Fixed H is about 43 m off by frame 750. Per-frame H stays good to about frame 575 and is about 3 m off by frame 750.

## Known limitations
- HOG was trained on upright pedestrians, so it struggles with small, far-away, occluded or running players.
- Green or white jerseys mix with grass and pitch lines. The torso crop and grass removal help.
- Too many IDs (736 for about 26 players, 78 switches), mostly when players cross or overlap.
- Tracking can only follow what HOG finds, so missed small or far players hurt recall.
- The per-frame H builds up a little error over long clips.
