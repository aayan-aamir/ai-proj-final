"""Event-level, seat-specific metrics. This module is only used after inference."""

import numpy as np
from video import RATE
from dataset import annotations
from detector import events


def match(truth, alerts):
    # Maximum cardinality one-to-one assignment. Prefer longer overlaps.
    assigned = {}

    def visit(i, seen):
        seat, _, a, b = truth[i]
        order = sorted(
            range(len(alerts)),
            key=lambda j: min(b, alerts[j][3]) - max(a, alerts[j][2]),
            reverse=True,
        )
        for j in order:
            s, _, c, d = alerts[j]
            if s != seat or min(b, d) - max(a, c) < 1 - 1e-6 or j in seen:
                continue
            seen.add(j)
            if j not in assigned or visit(assigned[j], seen):
                assigned[j] = i
                return True
        return False

    for i in range(len(truth)):
        visit(i, set())
    return assigned


def metrics(name, p, path):
    truth = list(annotations(name))
    alerts = events(p, path)
    matches = match(truth, alerts)
    y = np.zeros_like(path)
    t = np.arange(len(y)) / RATE
    for seat, _, a, b in truth:
        y[(t >= a) & (t < b), seat - 1] = 1
    outside = round(float(((path == 1) & (y == 0)).sum() / RATE), 1)
    inside = round(float(((path == 1) & (y == 1)).sum() / RATE), 1)
    actual = round(float(y.sum() / RATE), 1)
    return [
        len(truth),
        len(alerts),
        len(matches),
        len(alerts) - len(matches),
        len(truth) - len(matches),
        outside,
        inside,
        actual,
    ]
