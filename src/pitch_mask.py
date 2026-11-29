"""[Nihal Patil] Dynamic pitch masking with HSV color thresholding.

Returns two masks:
  grass_mask : pixels that are grass-colored (players/lines are 0)
  field_mask : the whole playing area (filled hull of the largest grass region),
               so players standing ON the field are inside it but the crowd is not.
"""
import cv2
import numpy as np


def estimate_grass_hue(hsv, search=(30, 90)):
    """'Dynamic' part: find the dominant green hue of THIS frame from the hue histogram,
    so the threshold adapts to lighting / different stadiums."""
    h, s, v = cv2.split(hsv)
    valid = ((s > 50) & (v > 40)).astype(np.uint8)
    hist = cv2.calcHist([h], [0], valid, [180], [0, 180]).ravel()
    lo, hi = search
    return lo + int(np.argmax(hist[lo:hi]))


def pitch_mask(frame_bgr, hue_tol=12, s_min=40, v_min=40):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue = estimate_grass_hue(hsv)
    lower = np.array([max(hue - hue_tol, 0), s_min, v_min], np.uint8)
    upper = np.array([min(hue + hue_tol, 179), 255, 255], np.uint8)
    grass = cv2.inRange(hsv, lower, upper)

    # clean up noise
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grass_clean = cv2.morphologyEx(grass, cv2.MORPH_OPEN, k)

    # field = convex hull of the largest grass blob (fills in players and lines)
    field = np.zeros_like(grass)
    cnts, _ = cv2.findContours(grass_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        big = max(cnts, key=cv2.contourArea)
        cv2.fillConvexPoly(field, cv2.convexHull(big), 255)
    return grass, field
