"""Run one recording offline in VS Code or a terminal."""

from pathlib import Path
from datetime import datetime
import csv
import argparse
import cv2
from video import RATE, ROOT, sample
from detector import analyse, events, load_model, START
from network import CLASSES
from render import render


def write_table(file, headers, rows):
    with file.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def save(out, outputs):
    p, votes, path, forward = outputs
    out.mkdir(exist_ok=True, parents=True)
    write_table(
        out / "events.csv", ["seat", "cnn_cue", "start_s", "end_s"], events(p, path)
    )
    write_table(
        out / "scores.csv",
        [
            "source_s",
            "seat",
            "phase",
            *CLASSES,
            "vote",
            "forward_review",
            "viterbi_review",
        ],
        (
            [
                i / RATE,
                s + 1,
                "reference" if i < START else "scored",
                *p[i, s].round(5),
                votes[i, s],
                round(forward[i, s], 6),
                path[i, s],
            ]
            for i in range(len(p))
            for s in range(2)
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument(
        "--rotate",
        choices=["cw", "ccw"],
        default="cw",
        help="Rotation for sideways files only",
    )
    ap.add_argument("--model", type=Path, default=ROOT / "model" / "seat.pt")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    cv2.setNumThreads(2)
    out = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    outputs = analyse(sample(a.video, a.rotate), load_model(a.model))
    save(out, outputs)
    print("Review intervals", events(outputs[0], outputs[2]), flush=True)
    if not a.no_video:
        render(a.video, a.rotate, out / "review.mp4", "REPLAY", outputs)
    print("Saved to", out.resolve())
