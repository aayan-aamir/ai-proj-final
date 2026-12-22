"""Fit the final model or reproduce a comparison run. Exclude ambiguous frames near action boundaries."""

import argparse
import numpy as np
import torch
from torch.nn import functional as F
from video import RATE, sample
from dataset import TRAIN, targets, rotation
from network import SeatCNN, inputs, OPENING


def augment(x):
    n = len(x)
    theta = torch.eye(2, 3).repeat(n, 1, 1)
    scale = 0.92 + 0.16 * torch.rand(n)
    theta[:, 0, 0] = theta[:, 1, 1] = scale
    theta[:, :, 2] = 0.16 * torch.rand(n, 2) - 0.08
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return x * (0.78 + 0.44 * torch.rand(n, 1, 1, 1))


def fit(load, pilot=False):
    torch.manual_seed(42)
    torch.set_num_threads(3 if pilot else 2)
    xs, ys = [], []
    counts = np.ones((2, 2))
    takes = ("E-A", "E-D2", "E-E") if pilot else TRAIN
    for name in takes:
        x = inputs(load(name))
        y, keep = targets(name, len(x))
        keep[: OPENING * RATE] = False
        xs.append(x[keep])
        ys.append(y[keep])
        z = (y > 0).astype(int)
        np.add.at(counts, (z[:-1].flatten(), z[1:].flatten()), 1)
    x, y = torch.cat(xs), torch.from_numpy(np.concatenate(ys)).long()
    layout = torch.contiguous_format if pilot else torch.channels_last
    net = SeatCNN().to(memory_format=layout)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    weights = torch.bincount(y).float().rsqrt()
    print("Training counts", torch.bincount(y).tolist(), flush=True)
    for epoch in range(14 if pilot else 12):
        net.train()
        total = 0
        for idx in torch.randperm(len(y)).split(96):
            logits = net(augment(x[idx]).contiguous(memory_format=layout))
            loss = F.cross_entropy(logits, y[idx], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(epoch + 1, round(total / len(y), 4), flush=True)
    return dict(
        weights=net.state_dict(),
        transition=torch.tensor(counts / counts.sum(1, keepdims=True)),
    )


if __name__ == "__main__":
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--output", type=Path, default=Path("retrained.pt"))
    split = ap.add_mutually_exclusive_group()
    split.add_argument(
        "--pilot",
        action="store_true",
        help="Use the original three-take split and 14 epochs",
    )
    split.add_argument(
        "--blocked", action="store_true", help="Fit on first 180 seconds only"
    )
    a = ap.parse_args()

    def read(name):
        frames = sample(a.directory / (name + ".mp4"), rotation(name))
        return frames[: 180 * RATE] if a.blocked else frames

    model = fit(read, pilot=a.pilot)
    torch.save(model, a.output)
