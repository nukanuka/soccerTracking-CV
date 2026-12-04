# runs the LK tracker on nihal's detections.csv and draws steady boxes
#   python src/run_tracking.py --input SoccerNet/tracking/test/SNMOT-116/img1 --dets results/detections.csv --out results/
import argparse, csv, os
from collections import defaultdict
import cv2

from video_io import frame_source
from pitch_mask import pitch_mask
from track_lk import LKTracker

COLORS = {"A": (255, 255, 255), "B": (40, 40, 220), "REF": (0, 220, 255)}


def load_dets(path):
    dets = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            b = (float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"]))
            dets[int(r["frame"])].append((b, r["team"]))
    return dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--dets", default="results/detections.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--max-lost", type=int, default=15)
    ap.add_argument("--min-hits", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dets = load_dets(a.dets)
    tracker = LKTracker(max_lost=a.max_lost, min_hits=a.min_hits, alpha=a.alpha)
    rows, writer = [], None
    for fi, fr in enumerate(frame_source(a.input)):
        if a.max_frames and fi >= a.max_frames:
            break
        grass, _ = pitch_mask(fr)
        shown = tracker.update(fr, dets.get(fi + 1, []), grass)  # csv frames start at 1
        vis = fr.copy()
        for t in shown:
            x, y, w, h = t.box()
            col = COLORS.get(t.team(), (200, 200, 200))
            cv2.rectangle(vis, (int(x), int(y)), (int(x + w), int(y + h)), col, 2)
            cv2.putText(vis, f"{t.id} {t.team()}", (int(x), int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            rows.append([fi + 1, t.id, round(x, 1), round(y, 1), round(w, 1), round(h, 1), t.team(),
                         round(x + w / 2, 1), round(y + h, 1), t.lost])
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(a.out, "tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     25, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        if fi % 50 == 0:
            print("frame", fi, len(shown), "tracks", flush=True)
    writer.release()

    with open(os.path.join(a.out, "tracks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "x", "y", "w", "h", "team", "foot_x", "foot_y", "lost"])
        w.writerows(rows)
    print(f"{len(rows)} track boxes, {tracker.next_id - 1} ids -> {a.out}/")


if __name__ == "__main__":
    main()
