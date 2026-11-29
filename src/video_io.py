"""Read frames from a video file OR a folder of images (SoccerNet clips come as img1/*.jpg)."""
import glob, os
import cv2


def frame_source(path):
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.jpg")) + glob.glob(os.path.join(path, "*.png")))
        for f in files:
            yield cv2.imread(f)
    else:
        cap = cv2.VideoCapture(path)
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            yield fr
        cap.release()
