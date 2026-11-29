"""Click pitch landmarks on the first frame to build anchors.json (needs a display; run on your laptop).

  python src/annotate_anchors.py --input clip.mp4 --out anchors.json
  python src/annotate_anchors.py --input clip.mp4 --out checkpoints.json     # held-out points for evaluation

For each landmark name printed in the terminal:
  left-click on it in the image  -> recorded
  press 's'                      -> skip (not visible)
  press 'q'                      -> finish and save
Pick >= 4 well-spread landmarks for anchors (more is better; RANSAC handles small click errors).
For checkpoints.json, click DIFFERENT landmarks than in anchors.json -- they measure projection RMSE.
"""
import argparse, json, os, sys
import cv2

sys.path.insert(0, os.path.dirname(__file__))
from pitch import LANDMARKS
from video_io import frame_source


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="anchors.json")
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()

    for i, fr in enumerate(frame_source(args.input)):
        if i == args.frame:
            break
    clicked, pts = [], {}
    win = "click landmark (s=skip, q=save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, lambda e, x, y, f, p: clicked.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)

    for name in LANDMARKS:
        print(f"-> {name}  {LANDMARKS[name]} m")
        clicked.clear()
        while True:
            vis = fr.copy()
            for n, (x, y) in pts.items():
                cv2.circle(vis, (x, y), 4, (0, 0, 255), -1)
                cv2.putText(vis, n, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(vis, f"click: {name}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(win, vis)
            k = cv2.waitKey(20) & 0xFF
            if clicked:
                pts[name] = [int(clicked[0][0]), int(clicked[0][1])]; break
            if k == ord("s"):
                break
            if k == ord("q"):
                return save(args, pts)
    save(args, pts)


def save(args, pts):
    with open(args.out, "w") as f:
        json.dump({"frame": args.frame, "points": pts}, f, indent=2)
    print(f"saved {len(pts)} points to {args.out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
