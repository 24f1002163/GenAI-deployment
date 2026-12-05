import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny


class ConvNeXtTinyFPN(nn.Module):

    def __init__(self, num_classes=4, fpn_channels=64):

        super().__init__()

        backbone = convnext_tiny(weights=None)
        self.features = backbone.features

        # Lateral projections
        self.lateral1 = nn.Conv2d(96, fpn_channels, 1)
        self.lateral2 = nn.Conv2d(192, fpn_channels, 1)
        self.lateral3 = nn.Conv2d(384, fpn_channels, 1)
        self.lateral4 = nn.Conv2d(768, fpn_channels, 1)

        # Smoothing layers
        self.smooth1 = nn.Conv2d(
            fpn_channels, fpn_channels, 3, padding=1
        )
        self.smooth2 = nn.Conv2d(
            fpn_channels, fpn_channels, 3, padding=1
        )
        self.smooth3 = nn.Conv2d(
            fpn_channels, fpn_channels, 3, padding=1
        )
        self.smooth4 = nn.Conv2d(
            fpn_channels, fpn_channels, 3, padding=1
        )

        # Segmentation head
        self.head = nn.Sequential(
            nn.Conv2d(
                fpn_channels, fpn_channels, 3, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, num_classes, 1)
        )

    def forward(self, x):

        input_size = x.shape[-2:]

        # Encoder
        c1 = self.features[1](self.features[0](x))
        c2 = self.features[3](self.features[2](c1))
        c3 = self.features[5](self.features[4](c2))
        c4 = self.features[7](self.features[6](c3))

        # FPN decoder
        p4 = self.lateral4(c4)

        p3 = self.lateral3(c3) + F.interpolate(
            p4, size=c3.shape[-2:], mode="nearest"
        )

        p2 = self.lateral2(c2) + F.interpolate(
            p3, size=c2.shape[-2:], mode="nearest"
        )

        p1 = self.lateral1(c1) + F.interpolate(
            p2, size=c1.shape[-2:], mode="nearest"
        )

        # Smoothing
        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        p2 = self.smooth2(p2)
        p1 = self.smooth1(p1)

        # Segmentation prediction
        logits = self.head(p1)

        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return logits