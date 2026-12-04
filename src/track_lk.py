# lucas-kanade tracker that keeps one steady box per player
# detections only snap the box back, LK carries it when HOG misses
import numpy as np
import cv2
from collections import Counter, deque
from detect import iou

LK = dict(winSize=(15, 15), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))


class Track:
    def __init__(self, tid, box, team):
        self.id = tid
        self.cx, self.cy = box[0] + box[2] / 2, box[1] + box[3] / 2
        self.ws, self.hs = deque([box[2]], maxlen=15), deque([box[3]], maxlen=15)
        self.w, self.h = box[2], box[3]
        self.teams = deque([team] if team else [], maxlen=25)  # recent team labels
        self.pts = None
        self.vx, self.vy = 0.0, 0.0
        self.hits, self.lost = 1, 0

    def box(self):
        return (self.cx - self.w / 2, self.cy - self.h / 2, self.w, self.h)

    def team(self):
        return Counter(self.teams).most_common(1)[0][0] if self.teams else ""


def overlap(a, b):
    # intersection over the smaller box, catches a small box sitting inside a big one
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / max(min(a[2] * a[3], b[2] * b[3]), 1e-6)


def find_points(gray, box, grass=None):
    # corners in the middle of the box, skip grass so we follow the player not the field
    x, y, w, h = box
    x0, y0 = int(max(x + 0.15 * w, 0)), int(max(y + 0.1 * h, 0))
    x1, y1 = int(min(x + 0.85 * w, gray.shape[1])), int(min(y + 0.9 * h, gray.shape[0]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    m = None
    if grass is not None:
        m = np.where(grass[y0:y1, x0:x1] > 0, 0, 255).astype(np.uint8)
    p = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], 20, 0.01, 2, mask=m, blockSize=3)
    if p is None:
        return None
    return (p + np.float32([x0, y0])).astype(np.float32)


class LKTracker:
    def __init__(self, iou_thr=0.3, max_lost=15, min_hits=5, alpha=0.4):
        self.iou_thr, self.max_lost, self.min_hits, self.alpha = iou_thr, max_lost, min_hits, alpha
        self.tracks, self.next_id, self.prev = [], 1, None

    def lk_step(self, gray):
        # move every track by the median flow of its points (forward-backward checked)
        for t in self.tracks:
            ok = False
            if self.prev is not None and t.pts is not None and len(t.pts) >= 3:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, t.pts, None, **LK)
                p0, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **LK)
                fb = np.linalg.norm((t.pts - p0).reshape(-1, 2), axis=1)
                good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
                if good.sum() >= 3:
                    d = np.median((p1 - t.pts).reshape(-1, 2)[good], axis=0)
                    t.vx, t.vy = float(d[0]), float(d[1])
                    t.pts = p1[good].reshape(-1, 1, 2)
                    ok = True
            if not ok:
                # not enough points, keep last velocity but slow it down
                t.vx, t.vy = 0.8 * t.vx, 0.8 * t.vy
                t.pts = None
            t.cx += t.vx
            t.cy += t.vy

    def update(self, frame, dets, grass=None):
        # dets: list of ((x,y,w,h), team)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.lk_step(gray)

        # greedy iou matching, best pairs first
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, (b, _) in enumerate(dets):
                s = iou(t.box(), b)
                if s >= self.iou_thr:
                    pairs.append((s, i, j))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for s, i, j in pairs:
            if i in used_t or j in used_d:
                continue
            used_t.add(i); used_d.add(j)
            t, (b, team) = self.tracks[i], dets[j]
            # ema on the center so it doesnt jump to every new detection
            a = self.alpha
            t.cx = (1 - a) * t.cx + a * (b[0] + b[2] / 2)
            t.cy = (1 - a) * t.cy + a * (b[1] + b[3] / 2)
            # box size = running median of recent detections
            t.ws.append(b[2]); t.hs.append(b[3])
            t.w, t.h = float(np.median(t.ws)), float(np.median(t.hs))
            if team:
                t.teams.append(team)
            t.hits += 1
            t.lost = 0
            t.pts = find_points(gray, t.box(), grass)

        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.lost += 1
                if t.pts is None or len(t.pts) < 5:
                    t.pts = find_points(gray, t.box(), grass)

        # new tracks for detections nobody matched (unless they sit on top of a track)
        for j, (b, team) in enumerate(dets):
            if j in used_d or any(overlap(t.box(), b) > 0.5 for t in self.tracks):
                continue
            t = Track(self.next_id, b, team)
            t.pts = find_points(gray, b, grass)
            self.tracks.append(t)
            self.next_id += 1

        # drop tracks that have been lost too long or left the frame
        H, W = gray.shape
        self.tracks = [t for t in self.tracks if t.lost <= self.max_lost
                       and -50 < t.cx < W + 50 and -50 < t.cy < H + 50]
        # merge duplicates: if two tracks overlap a lot keep the one seen more
        keep = []
        for t in sorted(self.tracks, key=lambda t: -t.hits):
            if all(overlap(t.box(), k.box()) < 0.7 for k in keep):
                keep.append(t)
        self.tracks = keep
        self.prev = gray
        # only show tracks seen a few times so one-frame false hits dont flash
        return [t for t in self.tracks if t.hits >= self.min_hits]
