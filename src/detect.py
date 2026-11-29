"""[Nihal Patil] Player detection: HOG + linear SVM (OpenCV's pedestrian detector) + our own NMS.

Note: in wide broadcast shots players are often only 30-60 px tall, smaller than
HOG's 64x128 window, so we UPSCALE the frame before running HOG. We also include a
classical fallback ("blob" detector: non-grass connected components inside the field
mask) because HOG alone misses many small players. You can compare both in your report.
"""
import cv2
import numpy as np


def iou(a, b):
    """a, b = (x, y, w, h)"""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def nms(boxes, scores, iou_thresh=0.4):
    """Greedy non-maximum suppression. boxes: list of (x,y,w,h). Returns kept indices."""
    order = list(np.argsort(scores)[::-1])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep


def _foot_in_field(box, field_mask):
    x, y, w, h = box
    fx, fy = int(x + w / 2), int(min(y + h - 1, field_mask.shape[0] - 1))
    return 0 <= fx < field_mask.shape[1] and field_mask[fy, fx] > 0


class HOGDetector:
    def __init__(self, upscale=2.0, hit_threshold=0.0, win_stride=(4, 4), scale=1.05):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.upscale, self.hit, self.stride, self.scale = upscale, hit_threshold, win_stride, scale

    def detect(self, frame, field_mask):
        big = cv2.resize(frame, None, fx=self.upscale, fy=self.upscale)
        rects, weights = self.hog.detectMultiScale(
            big, hitThreshold=self.hit, winStride=self.stride, padding=(8, 8), scale=self.scale)
        boxes, scores = [], []
        for (x, y, w, h), s in zip(rects, np.ravel(weights) if len(rects) else []):
            # HOG boxes include padding around the person; shrink a bit
            b = (x / self.upscale + w * 0.1 / self.upscale, y / self.upscale + h * 0.05 / self.upscale,
                 w * 0.8 / self.upscale, h * 0.9 / self.upscale)
            if _foot_in_field(b, field_mask):
                boxes.append(b); scores.append(float(s))
        keep = nms(boxes, scores) if boxes else []
        return [boxes[i] for i in keep], [scores[i] for i in keep]


class BlobDetector:
    """Non-grass pixels inside the field -> morphology -> connected components -> boxes."""

    def __init__(self, min_area=60, max_area=8000, min_aspect=0.9, max_aspect=4.5):
        self.min_area, self.max_area = min_area, max_area
        self.min_aspect, self.max_aspect = min_aspect, max_aspect

    def detect(self, frame, field_mask, grass_mask):
        fg = cv2.bitwise_and(cv2.bitwise_not(grass_mask), field_mask)
        # opening removes thin white pitch lines; closing joins a player's body parts
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)))
        n, _, stats, _ = cv2.connectedComponentsWithStats(fg)
        boxes, scores = [], []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            aspect = h / max(w, 1)
            fill = area / float(w * h)
            if self.min_area <= area <= self.max_area and self.min_aspect <= aspect <= self.max_aspect and fill > 0.3:
                boxes.append((float(x), float(y), float(w), float(h))); scores.append(float(area))
        return boxes, scores


class Detector:
    """mode: 'hog' | 'blob' | 'hybrid' (union of both, then NMS)."""

    def __init__(self, mode="hybrid", **hog_kw):
        self.mode = mode
        self.hog = HOGDetector(**hog_kw) if mode in ("hog", "hybrid") else None
        self.blob = BlobDetector() if mode in ("blob", "hybrid") else None

    def detect(self, frame, field_mask, grass_mask):
        boxes, scores = [], []
        if self.hog:
            b, s = self.hog.detect(frame, field_mask)
            boxes += b; scores += [x + 10 for x in s]  # prefer HOG boxes in NMS
        if self.blob:
            b, s = self.blob.detect(frame, field_mask, grass_mask)
            boxes += b; scores += [1.0] * len(b)
        if self.mode == "hybrid" and boxes:
            keep = nms(boxes, scores, 0.3)
            boxes = [boxes[i] for i in keep]
        return boxes
