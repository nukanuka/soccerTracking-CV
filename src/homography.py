"""[Nihal] Homography from pitch anchor points.

compute_homography(): image points you clicked  <->  known pitch landmarks (meters)
Gives H (3x3) that maps IMAGE pixels -> PITCH meters (origin = top-left corner flag).

Hand-off to Nikil: he projects each player's foot point (bottom-center of the box) with
    project(H, feet)   -> (N, 2) pitch coordinates in meters
and draws them on the minimap (pitch.PitchTemplate.m2px converts meters -> minimap pixels).
Note: H is only valid while the camera doesn't move. Use a static-camera clip, or re-click
anchors on later frames (annotate_anchors.py --frame N) if the camera pans.
"""
import json
import cv2
import numpy as np
from pitch import LANDMARKS


def load_anchors(path):
    """anchors.json: {"frame": 0, "points": {"Lpen_top_corner": [x, y], ...}}"""
    with open(path) as f:
        d = json.load(f)
    names = list(d["points"].keys())
    img = np.array([d["points"][n] for n in names], np.float32)
    pitch = np.array([LANDMARKS[n] for n in names], np.float32)
    return img, pitch, d.get("frame", 0)


def compute_homography(img_pts, pitch_pts):
    if len(img_pts) < 4:
        raise ValueError("need at least 4 anchor points")
    method = cv2.RANSAC if len(img_pts) > 4 else 0
    H, _ = cv2.findHomography(img_pts, pitch_pts, method, 1.0)  # threshold in meters
    return H


def project(H, pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def reprojection_error(H, img_pts, pitch_pts):
    """Report this in your evaluation: mean error (meters) of the anchors themselves."""
    return float(np.mean(np.linalg.norm(project(H, img_pts) - pitch_pts, axis=1)))


def save_H(path, H):
    np.save(path, H)
