"""Run a fixed model on a directory of raw MP4 files, then read labels for evaluation."""

from pathlib import Path
import argparse
from dataset import TRAIN, TEST, rotation, annotations
from detector import analyse, events, load_model
from video import sample, ROOT
from run import save, write_table
from score import metrics, match

HEADERS = [
    "take",
    "split",
    "method",
    "targets",
    "alerts",
    "matches",
    "unmatched",
    "missed",
    "outside_seat_s",
    "overlap_seat_s",
    "label_seat_s",
]


def report(name, outputs, out, training=TRAIN):
    p, votes, path, _ = outputs
    truth = list(annotations(name))
    alerts = events(p, path)
    pairs = match(truth, alerts)
    rows = []
    for j, alert in enumerate(alerts):
        if j in pairs:
            target = truth[pairs[j]]
            overlap = min(alert[3], target[3]) - max(alert[2], target[2])
            rows.append([*alert, *target[1:], round(overlap, 2)])
        else:
            rows.append([*alert, "extra", "", "", 0])
    for i, target in enumerate(truth):
        if i not in pairs.values():
            rows.append([target[0], "miss", "", "", *target[1:], 0])
    write_table(
        out / "audit.csv",
        [
            "seat",
            "prediction",
            "start_s",
            "end_s",
            "target",
            "target_start",
            "target_end",
            "overlap_s",
        ],
        rows,
    )
    return [
        [
            name,
            "fit" if name in training else "outside fit",
            method,
            *metrics(name, p, z),
        ]
        for method, z in [("CNN", votes), ("CNN+HMM", path)]
    ]


def evaluate(directory, output, model_path):
    model = load_model(model_path)
    output.mkdir(exist_ok=False, parents=True)
    rows = []
    for name in TRAIN + TEST:
        print("Processing", name, flush=True)
        data = sample(directory / (name + ".mp4"), rotation(name))
        outputs = analyse(data, model)
        save(output / name, outputs)
        rows.extend(report(name, outputs, output / name))
    write_table(output / "summary.csv", HEADERS, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--output", type=Path, default=Path("evaluation"))
    ap.add_argument("--model", type=Path, default=ROOT / "model" / "seat.pt")
    a = ap.parse_args()
    evaluate(a.directory, a.output, a.model)
