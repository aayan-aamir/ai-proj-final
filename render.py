"""Offline playback. The renderer cannot change the CNN or the decoded path."""

import cv2
import numpy as np
from video import frames, RATE
from detector import START, events
from network import CLASSES
import imageio_ffmpeg as ff

BG = (28, 21, 14)
PANEL = (45, 35, 24)
LIGHT = (250, 247, 240)
MUTED = (194, 176, 149)
TEAL = (186, 220, 86)
AMBER = (65, 176, 255)
BLUE = (255, 183, 107)
FPS = 10


def label(img, text, x, y, scale=0.55, color=LIGHT, thick=1):
    cv2.putText(
        img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA
    )


def clock(t):
    return f"{int(t//60):02d}:{t%60:04.1f}"


def draw(frame, sec, title, rows):
    canvas = np.full((704, 960, 3), BG, np.uint8)
    canvas[56:596] = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR)
    label(canvas, "SEAT REVIEW", 22, 36, 0.72, TEAL, 2)
    label(canvas, title, 216, 36, 0.66, LIGHT, 2)
    label(canvas, "CNN + HMM   /   OFFLINE REPLAY", 416, 35, 0.50, MUTED)
    label(canvas, clock(sec), 828, 36, 0.68, LIGHT, 2)
    words = {
        "Turn": "Head turn",
        "Lean": "Leaning",
        "Reach": "Reaching",
        "Lowered": "Head lowered",
    }
    for seat in (1, 2):
        x = (seat - 1) * 480
        active = next((r for r in rows if r[0] == seat and r[2] <= sec < r[3]), None)
        tone = AMBER if active else BLUE if sec < START / RATE else TEAL
        caption = "Setting reference" if sec < START / RATE else "No alert"
        canvas[607:693, x + 10 : x + 470] = PANEL
        canvas[607:693, x + 10 : x + 15] = tone
        if active:
            caption = words[active[1]]
            cv2.rectangle(canvas, (x + 2, 58), (x + 477, 593), tone, 4)
            cv2.rectangle(canvas, (x + 16, 538), (x + 157, 579), tone, -1)
            cv2.circle(canvas, (x + 35, 558), 6, BG, -1, cv2.LINE_AA)
            label(canvas, "REVIEW", x + 51, 566, 0.69, BG, 2)
            label(canvas, f"{sec-active[2]:.1f} s", x + 335, 671, 0.87, tone, 2)
        label(canvas, f"SEAT {seat}", x + 31, 636, 0.51, MUTED, 1)
        label(canvas, caption, x + 30, 675, 0.88, tone, 2)
    return canvas


def render(path, rotation, out, title, outputs):
    writer = ff.write_frames(
        str(out),
        (960, 704),
        fps=FPS,
        codec="libx264",
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=1,
        output_params=[
            "-crf",
            "23",
            "-preset",
            "superfast",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    rows = events(outputs[0], outputs[2])
    count = 0
    try:
        for sec, f in frames(path, rotation, FPS):
            writer.send(draw(f, sec, title, rows))
            count += 1
    finally:
        writer.close()
    check = cv2.VideoCapture(str(out))
    try:
        if not check.isOpened() or int(check.get(cv2.CAP_PROP_FRAME_COUNT)) != count:
            raise IOError("Video export incomplete")
    finally:
        check.release()
