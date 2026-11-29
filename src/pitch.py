"""Shared pitch geometry: a 105 x 68 m FIFA pitch template and named landmarks.

Pitch coordinates are in METERS with origin at the top-left corner flag:
    x: 0 -> 105 along the length (left goal -> right goal)
    y: 0 -> 68  across the width (far touchline -> near touchline)
"""
import cv2
import numpy as np

PITCH_W, PITCH_H = 105.0, 68.0

# Landmarks you can click on in the video to compute the homography.
# Pick the ones that are visible in your clip (need >= 4, not all on one line).
LANDMARKS = {
    "corner_TL": (0, 0), "corner_TR": (105, 0),
    "corner_BL": (0, 68), "corner_BR": (105, 68),
    "half_top": (52.5, 0), "half_bottom": (52.5, 68), "center_spot": (52.5, 34),
    "circle_top": (52.5, 34 - 9.15), "circle_bottom": (52.5, 34 + 9.15),
    # left penalty box (18-yard box) and goal area (6-yard box)
    "Lpen_top_goalline": (0, 13.84), "Lpen_top_corner": (16.5, 13.84),
    "Lpen_bot_corner": (16.5, 54.16), "Lpen_bot_goalline": (0, 54.16),
    "Lgoal_top_goalline": (0, 24.84), "Lgoal_top_corner": (5.5, 24.84),
    "Lgoal_bot_corner": (5.5, 43.16), "Lgoal_bot_goalline": (0, 43.16),
    "Lpen_spot": (11, 34),
    # right side (mirror)
    "Rpen_top_goalline": (105, 13.84), "Rpen_top_corner": (88.5, 13.84),
    "Rpen_bot_corner": (88.5, 54.16), "Rpen_bot_goalline": (105, 54.16),
    "Rgoal_top_goalline": (105, 24.84), "Rgoal_top_corner": (99.5, 24.84),
    "Rgoal_bot_corner": (99.5, 43.16), "Rgoal_bot_goalline": (105, 43.16),
    "Rpen_spot": (94, 34),
}


class PitchTemplate:
    """Top-down 2D minimap. scale = pixels per meter, margin in meters."""

    def __init__(self, scale=6, margin=3):
        self.scale, self.margin = scale, margin
        self.w = int((PITCH_W + 2 * margin) * scale)
        self.h = int((PITCH_H + 2 * margin) * scale)

    def m2px(self, pts_m):
        pts = np.asarray(pts_m, dtype=np.float32).reshape(-1, 2)
        return (pts + self.margin) * self.scale

    def draw(self, grass=(40, 110, 40), line=(255, 255, 255), thickness=1):
        img = np.full((self.h, self.w, 3), grass, np.uint8)
        P = lambda x, y: tuple(int(v) for v in self.m2px([(x, y)])[0])
        s = self.scale
        cv2.rectangle(img, P(0, 0), P(105, 68), line, thickness)
        cv2.line(img, P(52.5, 0), P(52.5, 68), line, thickness)
        cv2.circle(img, P(52.5, 34), int(9.15 * s), line, thickness)
        cv2.circle(img, P(52.5, 34), 2, line, -1)
        for x0, sgn in ((0, 1), (105, -1)):
            cv2.rectangle(img, P(x0, 13.84), P(x0 + sgn * 16.5, 54.16), line, thickness)
            cv2.rectangle(img, P(x0, 24.84), P(x0 + sgn * 5.5, 43.16), line, thickness)
            cv2.circle(img, P(x0 + sgn * 11, 34), 2, line, -1)
        return img
