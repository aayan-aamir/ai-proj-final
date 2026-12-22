"""Analyse a full raw recording, save events and open a local replay."""

import argparse
from datetime import datetime
import json
import webbrowser
from render import render
import cv2
from video import ROOT, sample
from detector import load_model, analyse, events
from run import save


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("take", choices=["E-D2", "E-C"])
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument(
        "--mp4", action="store_true", help="Also export the complete annotated MP4"
    )
    args = ap.parse_args()
    name = args.take
    rotation = "cw" if name == "E-D2" else "ccw"
    cv2.setNumThreads(2)
    path = ROOT / "raw" / (name + ".mp4")
    print("1/3  Reading", path.name, "at five samples per second...", flush=True)
    images = sample(path, rotation)
    print(
        "2/3  Running SeatCNN and Viterbi on",
        len(images),
        "samples per seat...",
        flush=True,
    )
    result = analyse(images, load_model())
    rows = events(result[0], result[2])
    out = ROOT / "runs" / (name + datetime.now().strftime("-%Y%m%d-%H%M%S-%f"))
    save(out, result)
    for s, reason, start, end in rows:
        print(f"Seat {s}   {reason:<9} {start:6.1f} to {end:6.1f} seconds")
    template = (ROOT / "player.html").read_text(encoding="utf8")
    payload = dict(name=name, angle=90 if rotation == "cw" else -90, rows=rows)
    page = out / "review.html"
    page.write_text(template.replace("DATA_HERE", json.dumps(payload)), encoding="utf8")
    print("3/3  Saved", len(rows), "intervals.", page, flush=True)
    if args.mp4:
        dest = out / (name + "-Review.mp4")
        print("Exporting full recording...", flush=True)
        render(path, rotation, dest, name, result)
        print("Video saved", dest, flush=True)
    if not args.no_open:
        webbrowser.open(page.as_uri())


if __name__ == "__main__":
    main()
