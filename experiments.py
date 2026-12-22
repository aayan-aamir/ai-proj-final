"""Compare the shipped pilot, blocked and final weights from the same video inputs."""

from pathlib import Path
import argparse
import numpy as np
from video import ROOT, RATE, sample
from dataset import TRAIN, TEST, rotation, annotations
from detector import analyse, events, load_model
from score import match
from evaluate import report, HEADERS
from run import save, write_table


def experiment(loader, out):
    models = {
        n: load_model(ROOT / "model" / (n + ".pt"))
        for n in ("seat", "pilot", "blocked")
    }
    final, pilot, blocked = [], [], []
    for name in TRAIN + TEST:
        data = loader(name)
        for key, model in models.items():
            outputs = analyse(data, model)
            if key == "blocked":
                if name in TRAIN and len(data) > 180 * RATE:
                    # Only evaluate complete targets beginning after the boundary.
                    targets = [row for row in annotations(name) if row[2] >= 180]
                    alerts = [
                        row for row in events(outputs[0], outputs[2]) if row[2] >= 180
                    ]
                    pairs = match(targets, alerts)
                    correct = sum(
                        {"Lean": "L", "Lowered": "U", "Reach": "R", "Turn": "T"}[
                            alerts[j][1]
                        ]
                        == targets[i][1]
                        for j, i in pairs.items()
                    )
                    blocked.append(
                        [name, len(targets), len(alerts), len(pairs), correct]
                    )
                continue
            sub = out / name if key == "seat" else out / "pilot" / name
            save(sub, outputs)
            if key == "seat":
                final.extend(report(name, outputs, sub))
            else:
                pilot.extend(report(name, outputs, sub, ("E-A", "E-D2", "E-E")))
    write_table(out / "summary.csv", HEADERS, final)
    write_table(out / "pilot" / "summary.csv", HEADERS, pilot)
    write_table(
        out / "after180.csv",
        ["take", "targets", "alerts", "matches", "correct_type"],
        blocked,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--out", type=Path, default=Path("experiments"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    experiment(lambda n: sample(a.directory / (n + ".mp4"), rotation(n)), a.out)
