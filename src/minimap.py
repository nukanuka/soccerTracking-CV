# projects each track's foot point to the pitch (meters), smooths it, draws the minimap
#   python src/minimap.py --input .../img1 --tracks results/tracks.csv --H results/H_per_frame.npy --out results/
# --H can be one 3x3 (static camera) or one per frame from camera_motion.py
import argparse, csv, os
from collections import defaultdict, deque
import cv2
import numpy as np

from video_io import frame_source
from homography import project
from pitch import PitchTemplate, PITCH_W, PITCH_H

COLORS = {"A": (255, 255, 255), "B": (40, 40, 220), "REF": (0, 220, 255)}


def get_H(Hs, fi):
    return Hs if Hs.ndim == 2 else Hs[min(fi, len(Hs) - 1)]


def project_tracks(tracks, Hs, window=7, max_step=0.6):
    # raw: foot point through H. smooth: moving average of the last few raw points
    # max_step (m/frame, about 15 m/s at 25 fps) throws out jumps that cant be real
    hist = defaultdict(lambda: deque(maxlen=window))
    out = []
    for r in tracks:
        f, tid = r["frame"], r["id"]
        px, py = project(get_H(Hs, f - 1), [[r["foot_x"], r["foot_y"]]])[0]
        # drop points that land way off the pitch
        if not (-3 < px < PITCH_W + 3 and -3 < py < PITCH_H + 3):
            continue
        h = hist[tid]
        if h and np.hypot(px - h[-1][0], py - h[-1][1]) > max_step * 3:
            continue
        h.append((px, py))
        sx, sy = np.mean(h, axis=0)
        out.append(dict(r, px=px, py=py, sx=sx, sy=sy))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--tracks", default="results/tracks.csv")
    ap.add_argument("--H", default="results/H_per_frame.npy")
    ap.add_argument("--out", default="results")
    ap.add_argument("--window", type=int, default=7)
    a = ap.parse_args()

    Hs = np.load(a.H)
    with open(a.tracks) as f:
        tracks = [dict(r, frame=int(r["frame"]), id=int(r["id"]), foot_x=float(r["foot_x"]),
                       foot_y=float(r["foot_y"])) for r in csv.DictReader(f)]
    pts = project_tracks(tracks, Hs, a.window)
    by_frame = defaultdict(list)
    for p in pts:
        by_frame[p["frame"]].append(p)

    T = PitchTemplate(scale=6)
    base = T.draw()
    writer = None
    for fi, fr in enumerate(frame_source(a.input)):
        mm = base.copy()
        for p in by_frame.get(fi + 1, []):
            col = COLORS.get(p["team"], (200, 200, 200))
            x, y = T.m2px([(p["sx"], p["sy"])])[0]
            cv2.circle(mm, (int(x), int(y)), 5, col, -1)
            cv2.circle(mm, (int(x), int(y)), 5, (0, 0, 0), 1)
            cv2.putText(mm, str(p["id"]), (int(x) + 6, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            bx, by = float(p["x"]), float(p["y"])
            cv2.rectangle(fr, (int(bx), int(by)), (int(bx + float(p["w"])), int(by + float(p["h"]))), col, 2)
        # broadcast frame on top, minimap underneath at the same width
        mm_big = cv2.resize(mm, (fr.shape[1], int(mm.shape[0] * fr.shape[1] / mm.shape[1])))
        vis = np.vstack([fr, mm_big])
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(a.out, "minimap.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     25, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
    writer.release()

    with open(os.path.join(a.out, "pitch_tracks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "team", "pitch_x", "pitch_y", "pitch_x_s", "pitch_y_s"])
        for p in pts:
            w.writerow([p["frame"], p["id"], p["team"], round(p["px"], 2), round(p["py"], 2),
                        round(p["sx"], 2), round(p["sy"], 2)])
    print(f"{len(pts)} pitch points -> {a.out}/pitch_tracks.csv, minimap.mp4")


if __name__ == "__main__":
    main()
