"""Runs Nihal's half of the pipeline and writes the hand-off files for Nikil.

  python src/run_my_part.py --input clip.mp4 --anchors anchors.json --out results/
  python src/run_my_part.py --input SoccerNet/tracking/test/SNMOT-116/img1 --anchors anchors.json --out results/

Steps per frame: HSV pitch mask -> HOG (+NMS) detections -> jersey color -> K-means team label.
Once: anchors.json -> homography H (image px -> pitch meters).

Outputs in --out:
  detections.csv   frame,x,y,w,h,team,foot_x,foot_y     (frame is 1-based; foot = bottom-center, image px)
  H.npy            3x3 homography  (Nikil: pitch_xy = homography.project(H, [[foot_x, foot_y]]))
  detections.mp4   video with team-colored boxes
  debug_*.png      masks / detections on the first frame (use these in slides)
"""
import argparse, csv, os
import cv2
import numpy as np

from video_io import frame_source
from pitch_mask import pitch_mask
from detect import Detector
from teams import TeamClassifier, jersey_color
from homography import load_anchors, compute_homography, reprojection_error, save_H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--anchors", help="anchors.json from annotate_anchors.py (skip to only run detection)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--detector", default="hog", choices=["hog", "blob", "hybrid"])
    ap.add_argument("--hog-upscale", type=float, default=2.0, help="upscale so small players fit HOG's 64x128 window")
    ap.add_argument("--fit-frames", type=int, default=20, help="frames used to fit team K-means")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    det = Detector(a.detector, upscale=a.hog_upscale) if a.detector != "blob" else Detector("blob")

    # ---- homography ----
    if a.anchors:
        img_pts, pitch_pts, _ = load_anchors(a.anchors)
        H = compute_homography(img_pts, pitch_pts)
        save_H(os.path.join(a.out, "H.npy"), H)
        print(f"homography from {len(img_pts)} anchors, reprojection error "
              f"{reprojection_error(H, img_pts, pitch_pts):.3f} m")

    # ---- pass 1: fit team K-means on the first few frames ----
    colors = []
    for i, fr in enumerate(frame_source(a.input)):
        if i >= a.fit_frames:
            break
        grass, field = pitch_mask(fr)
        colors += [jersey_color(fr, b, grass) for b in det.detect(fr, field, grass)]
    teams = TeamClassifier(3).fit(colors)
    bgr = {n: teams.bgr_of(n) for n in ("A", "B", "REF")}
    print("team cluster colors (BGR):", bgr)

    # ---- pass 2: detect + classify every frame ----
    rows, writer = [], None
    for fi, fr in enumerate(frame_source(a.input)):
        if a.max_frames and fi >= a.max_frames:
            break
        grass, field = pitch_mask(fr)
        boxes = det.detect(fr, field, grass)
        vis = fr.copy()
        for (x, y, w, h) in boxes:
            team = teams.predict(jersey_color(fr, (x, y, w, h), grass)) or ""
            rows.append([fi + 1, round(x, 1), round(y, 1), round(w, 1), round(h, 1), team,
                         round(x + w / 2, 1), round(y + h, 1)])
            col = bgr.get(team, (200, 200, 200))
            cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), col, 2)
            cv2.putText(vis, team, (int(x), int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        if fi == 0:
            cv2.imwrite(os.path.join(a.out, "debug_grass_mask.png"), grass)
            cv2.imwrite(os.path.join(a.out, "debug_field_mask.png"), field)
            cv2.imwrite(os.path.join(a.out, "debug_field_only.png"), cv2.bitwise_and(fr, fr, mask=field))
            cv2.imwrite(os.path.join(a.out, "debug_detections.png"), vis)
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(a.out, "detections.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 25, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    if writer:
        writer.release()

    with open(os.path.join(a.out, "detections.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "w", "h", "team", "foot_x", "foot_y"])
        w.writerows(rows)
    print(f"{len(rows)} detections over {fi + 1} frames -> {a.out}/")


if __name__ == "__main__":
    main()
