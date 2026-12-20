"""Inference architectures for the deployed checkpoints."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

class SmallCNN(nn.Module):
    """Provide a compact no-download baseline when pretrained weights are disabled."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.flatten(self.features(inputs), 1))

def _block(inputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
        nn.Conv2d(width, width, 3, padding=1, bias=False), nn.GroupNorm(1, width), nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    """Use a compact scratch encoder or a locally supplied ResNet-18 encoder."""

    def __init__(self, base: int, encoder: str = "scratch") -> None:
        super().__init__()
        self.encoder_name = encoder
        if encoder == "resnet18":
            self.encoder = resnet18(weights=None)
            self.encoder.fc = nn.Identity()
            widths = [64, 64, 128, 256, 512]
        elif encoder == "scratch":
            widths = [base * 2**level for level in range(5)]
            self.encoder = nn.ModuleList(_block(i, o) for i, o in zip([1, *widths], widths))
        else:
            raise ValueError(f"Unknown U-Net encoder {encoder}.")
        self.decoder = nn.ModuleList(_block(i + o, o) for i, o in zip(widths[:0:-1], widths[-2::-1]))
        self.head = nn.Conv2d(widths[0], 4, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.encoder_name == "resnet18":
            e = self.encoder
            first = e.relu(e.bn1(e.conv1(image.expand(-1, 3, -1, -1))))
            second = e.layer1(e.maxpool(first))
            third = e.layer2(second)
            fourth = e.layer3(third)
            features = [first, second, third, fourth, e.layer4(fourth)]
        else:
            features = []
            x = image
            for layer in self.encoder:
                x = layer(x)
                features.append(x)
                if len(features) < len(self.encoder):
                    x = F.max_pool2d(x, 2)
        x = features[-1]
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            x = layer(torch.cat((F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
        return F.interpolate(self.head(x), size=image.shape[-2:], mode="bilinear", align_corners=False)
