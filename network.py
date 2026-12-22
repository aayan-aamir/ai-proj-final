"""A shared CNN for two seats. No scripts or filenames enter the model."""

import cv2
import numpy as np
import torch
from torch import nn
from video import RATE

CLASSES = ["Routine", "Turn", "Lean", "Reach", "Lowered"]
OPENING = 20


def inputs(frames):
    # Both students face the same virtual neighbour on the right after flipping.
    grey = np.stack(
        [
            cv2.resize(
                cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                (86, 48),
                interpolation=cv2.INTER_AREA,
            )
            for f in frames
        ]
    ).astype("float32")
    reference = np.median(grey[: OPENING * RATE], axis=0)
    diff = (grey - reference) / 64
    views = np.stack([diff[:, :, :48], diff[:, :, ::-1][:, :, :48]], axis=1)
    return torch.from_numpy(np.stack((views, abs(views)), axis=2))


class SeatCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False),
                nn.BatchNorm2d(o),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.layers = nn.Sequential(
            block(2, 12),
            block(12, 24),
            block(24, 32),
            nn.AdaptiveAvgPool2d((3, 3)),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(288, 5),
        )

    def forward(self, x):
        return self.layers(x)


@torch.inference_mode()
def predict(net, x):
    net.eval()
    p = torch.cat([net(batch).softmax(1) for batch in x.flatten(0, 1).split(128)])
    return p.numpy().reshape(len(x), 2, 5)
