# camera pans in the clip so H from frame 0 goes stale
# track grass/line points between frames with LK, fit a frame-to-frame homography (RANSAC)
# and chain it: H_t = H_0 @ inv(C_t) where C_t maps frame-0 pixels to frame-t pixels
#   python src/camera_motion.py --input .../img1 --H results/H.npy --dets results/detections.csv --out results/H_per_frame.npy
import argparse
from collections import defaultdict
import csv
import cv2
import numpy as np

from video_io import frame_source
from pitch_mask import pitch_mask

LK = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def bg_mask(field, boxes):
    # field pixels minus the players, so we only follow the ground plane
    m = cv2.erode(field, np.ones((15, 15), np.uint8))
    for x, y, w, h in boxes:
        cv2.rectangle(m, (int(x - 10), int(y - 10)), (int(x + w + 10), int(y + h + 10)), 0, -1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--H", default="results/H.npy")
    ap.add_argument("--dets", default="results/detections.csv")
    ap.add_argument("--out", default="results/H_per_frame.npy")
    a = ap.parse_args()

    boxes = defaultdict(list)
    with open(a.dets) as f:
        for r in csv.DictReader(f):
            boxes[int(r["frame"])].append([float(r[k]) for k in "xywh"])

    H0 = np.load(a.H)
    # keyframe version: keep following the same points from a keyframe so error doesnt pile up every frame
    C_key = np.eye(3)  # frame 0 -> keyframe
    Hs, prev, key_pts, cur_pts = [], None, None, None
    C = np.eye(3)
    for fi, fr in enumerate(frame_source(a.input)):
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        _, field = pitch_mask(fr)
        m = bg_mask(field, boxes.get(fi + 1, []))
        if prev is not None and cur_pts is not None:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, gray, cur_pts, None, **LK)
            p0, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev, p1, None, **LK)
            fb = np.linalg.norm((cur_pts - p0).reshape(-1, 2), axis=1)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            key_pts, cur_pts = key_pts[ok], p1[ok]
            if len(cur_pts) >= 8:
                G, _ = cv2.findHomography(key_pts, cur_pts, cv2.RANSAC, 2.0)
                if G is not None:
                    C = G @ C_key
        Hs.append(H0 @ np.linalg.inv(C))
        # new keyframe when too many points got lost
        if cur_pts is None or len(cur_pts) < 150:
            C_key = C.copy()
            key_pts = cv2.goodFeaturesToTrack(gray, 600, 0.005, 12, mask=m, blockSize=7)
            cur_pts = key_pts.copy() if key_pts is not None else None
        prev = gray
        if fi % 100 == 0:
            print("frame", fi, 0 if cur_pts is None else len(cur_pts), "bg points", flush=True)
    np.save(a.out, np.array(Hs))
    print("saved", len(Hs), "homographies ->", a.out)


if __name__ == "__main__":
    main()
