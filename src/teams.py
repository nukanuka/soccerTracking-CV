"""[Nihal Patil] Team classification with K-means on jersey colors.

Step 1 (per player): crop the torso region of the box, drop grass pixels, run K-means (k=2)
        on the remaining pixels and keep the center of the LARGER cluster = dominant jersey color.
Step 2 (global): collect dominant colors from the first N frames, run K-means (k=3)
        -> Team A, Team B, Referee (smallest cluster = referee).
Then every new player is assigned to the nearest cluster center.
Colors are in Lab space, which is closer to perceptual distance than BGR.
"""
import cv2
import numpy as np

LABELS = ["A", "B", "REF"]


def jersey_color(frame, box, grass_mask, min_pixels=15):
    x, y, w, h = [int(round(v)) for v in box]
    H, W = frame.shape[:2]
    # torso: 15%-55% of height, central 60% of width
    x0, x1 = max(0, x + int(0.2 * w)), min(W, x + int(0.8 * w))
    y0, y1 = max(0, y + int(0.15 * h)), min(H, y + int(0.55 * h))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = frame[y0:y1, x0:x1]
    not_grass = grass_mask[y0:y1, x0:x1] == 0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[not_grass].astype(np.float32)
    if len(lab) < min_pixels:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lbl, centers = cv2.kmeans(lab, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lbl.ravel(), minlength=2)
    return centers[np.argmax(counts)]


class TeamClassifier:
    def __init__(self, k=3):
        self.k, self.centers, self.names = k, None, None

    def fit(self, colors):
        X = np.array([c for c in colors if c is not None], np.float32)
        if len(X) < self.k:
            raise ValueError("not enough player colors to fit K-means")
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.5)
        _, lbl, self.centers = cv2.kmeans(X, self.k, None, crit, 10, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(lbl.ravel(), minlength=self.k)
        order = np.argsort(counts)[::-1]          # biggest clusters = the two teams
        self.names = {}
        for rank, c in enumerate(order):
            self.names[c] = LABELS[rank] if rank < len(LABELS) else f"C{rank}"
        return self

    def predict(self, color):
        if color is None or self.centers is None:
            return None
        d = np.linalg.norm(self.centers - color, axis=1)
        return self.names[int(np.argmin(d))]

    def bgr_of(self, name):
        """Display color for the minimap = the cluster's actual jersey color."""
        for c, n in self.names.items():
            if n == name:
                lab = np.uint8([[self.centers[c]]])
                return tuple(int(v) for v in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)[0, 0])
        return (200, 200, 200)
