"""Sample in source time. Seat 1 is always on the viewer's left."""

from pathlib import Path
import cv2
import numpy as np

RATE = 5
ROOT = Path(__file__).resolve().parent


def frames(path, rotation="cw", rate=RATE):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps < rate:
        raise ValueError(f"Cannot sample {path} at {rate} fps")
    n = tick = 0
    try:
        while cap.grab():
            if n >= round(tick * fps / rate):
                ok, f = cap.retrieve()
                if not ok:
                    raise IOError(f"Bad frame {n}")
                if f.shape[0] > f.shape[1]:
                    f = cv2.rotate(
                        f,
                        (
                            cv2.ROTATE_90_CLOCKWISE
                            if rotation == "cw"
                            else cv2.ROTATE_90_COUNTERCLOCKWISE
                        ),
                    )
                if abs(f.shape[1] / f.shape[0] - 16 / 9) > 0.06:
                    raise ValueError("Expected a landscape 16:9 view after rotation")
                yield tick / rate, f
                tick += 1
            n += 1
    finally:
        cap.release()


def sample(path, rotation):
    images = [
        cv2.resize(f, (256, 144), interpolation=cv2.INTER_AREA)
        for _, f in frames(path, rotation)
    ]
    if len(images) < RATE * 25:
        raise ValueError("Need at least 25 seconds including a normal opening.")
    return np.stack(images)
