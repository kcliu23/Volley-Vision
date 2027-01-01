"""Court-keypoint/line heatmap model: MobileNetV3-Small backbone (ImageNet pretrained) + a 3-step
deconv head, predicting training.court_kp.data.CHANNELS heatmaps at NET_IN / STRIDE resolution.
Only 66 labeled cameras exist (training.court_kp.data) - transfer learning from ImageNet
features, not a backbone trained from scratch, is the point; the head is the only new part."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class CourtKPNet(nn.Module):
    def __init__(self, n_channels: int, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features  # stride 32, 576 ch out
        self.head = nn.Sequential(
            nn.ConvTranspose2d(576, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, n_channels, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.head(self.backbone(x)))
