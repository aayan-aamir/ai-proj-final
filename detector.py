"""Runtime inference. No annotation files or action schedules are read."""

import numpy as np
import torch
from video import ROOT, RATE
from network import SeatCNN, inputs, predict, OPENING, CLASSES
from hmm import decode

START = RATE * OPENING


def load_model(path=ROOT / "model" / "seat.pt"):
    torch.set_num_threads(3)
    m = torch.load(path, map_location="cpu", weights_only=True)
    net = SeatCNN()
    net.load_state_dict(m["weights"])
    return net.eval(), m["transition"].numpy()


def states(p, transition):
    votes = (1 - p[:, :, 0] >= 0.5).astype(int)
    votes[:START] = 0
    path = np.zeros_like(votes)
    forward = np.zeros_like(votes, dtype=float)
    for seat in range(2):
        path[START:, seat], forward[START:, seat] = decode(
            votes[START:, seat], transition
        )
    return votes, path, forward


def events(p, path):
    alerts = []
    for seat in range(2):
        edges = np.diff(np.r_[0, path[:, seat], 0])
        for i, j in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            reason = CLASSES[1 + p[i:j, seat, 1:].mean(axis=0).argmax()]
            alerts.append((seat + 1, reason, i / RATE, j / RATE))
    return sorted(alerts, key=lambda row: row[2])


def analyse(frames, model):
    net, transition = model
    p = predict(net, inputs(frames))
    votes, path, forward = states(p, transition)
    return p, votes, path, forward
