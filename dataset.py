"""Source videos, rotation, and zero points for annotations only."""

import csv
import numpy as np
from video import RATE, ROOT

ZERO = {"E-A": 20.5, "E-B": 0.0, "E-C": 0.5, "E-D2": 2.9, "E-E": 0.9, "E-F": 1.0}
TRAIN = ("E-A", "E-D2", "E-E", "E-C")
TEST = ("E-B", "E-F")


def rotation(name):
    return "ccw" if name in ("E-A", "E-B", "E-C", "C1", "C3") else "cw"


def annotations(name):
    with (ROOT / "labels" / f"{name}.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["kind"] != "I":
                yield (
                    int(r["seat"]),
                    r["kind"],
                    float(r["t0"]) + ZERO[name],
                    float(r["t1"]) + ZERO[name],
                )


def targets(name, n):
    times = np.arange(n) / RATE
    labels = np.zeros((n, 2), int)
    keep = np.ones_like(labels, bool)
    for seat, kind, a, b in annotations(name):
        labels[(times >= a) & (times < b), seat - 1] = "NTLRU".index(kind)
        keep[(abs(times - a) < 1.5) | (abs(times - b) < 1.5), seat - 1] = False
    return labels, keep
