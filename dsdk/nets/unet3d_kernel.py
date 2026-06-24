import torch
import torch.nn as nn
from typing import Optional


class ConvBlock(nn.Module):
    """Two-layer 3D convolution block used in the U-Net."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the convolution block."""
        return self.net(x)


class UNet3DKernel(nn.Module):
    """Compact 3D U-Net for generating Deep-KEM kernel features."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        feat_ch: Optional[int] = None,
        base: int = 16,
    ) -> None:
        super().__init__()
        if feat_ch is not None:
            out_channels = feat_ch

        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)

        self.pool = nn.MaxPool3d(2)
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)

        self.dec2 = ConvBlock(base * 4, base * 2)
        self.dec1 = ConvBlock(base * 2, base)

        self.out = nn.Conv3d(base, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate kernel features from a 3D input volume."""
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        d2 = self.up(e3)
        d2 = self.dec2(d2)

        d1 = self.up(d2)
        d1 = self.dec1(d1)

        return self.out(d1)
