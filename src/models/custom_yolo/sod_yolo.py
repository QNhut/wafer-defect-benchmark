"""SOD-YOLO custom modules (Remote Sensing 2024: YOLOv8n + RFCBAM + BSSI-FPN + P2 Head).

Components:
    - RFCBAMConv: Receptive-Field Attention Convolution combined with CBAM (Channel + Spatial Attention).
    - C2f_RFCBAM: C2f module with RFCBAM-enhanced bottleneck for small defect feature amplification.
    - SPDConv: Space-to-Depth lossless downsampling preserving tiny defect pixels.
    - BSSI_Fusion: Bi-directional Spatial-Semantic Interaction multi-scale feature fusion for BSSI-FPN.
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv


class _ChannelAttention(nn.Module):
    """CBAM Channel Attention branch (deterministic CUDA-safe via amax/mean)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_p = x.mean(dim=(2, 3), keepdim=True)
        max_p = x.amax(dim=(2, 3), keepdim=True)
        att = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p))
        return x + self.gamma.to(dtype=x.dtype) * (x * att)


class _SpatialAttention(nn.Module):
    """CBAM Spatial Attention branch with residual preservation."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        att = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x + self.gamma.to(dtype=x.dtype) * (x * att)


class RFCBAMConv(nn.Module):
    """Receptive-Field Attention + CBAM Convolution (variance-preserving & residual-safe)."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        rf_dim = self.k * self.k

        # Receptive-field feature extraction & position-specific attention
        self.get_rf_feat = nn.Sequential(
            nn.Conv2d(self.c1, self.c1 * rf_dim, kernel_size=self.k, padding=self.k // 2, groups=self.c1, bias=False),
            nn.BatchNorm2d(self.c1 * rf_dim),
            nn.SiLU(inplace=True),
        )
        self.rf_attn = nn.Sequential(
            nn.AvgPool2d(kernel_size=self.k, stride=1, padding=self.k // 2),
            nn.Conv2d(self.c1, self.c1 * rf_dim, kernel_size=1, groups=self.c1, bias=False),
        )
        self.ca = _ChannelAttention(self.c1)
        self.sa = _SpatialAttention(kernel_size=7)

        # Collapse receptive-field map [B, C1, k*H, k*W] -> [B, C2, H/s, W/s]
        self.out_conv = Conv(self.c1, self.c2, k=self.k, s=self.k * self.s, p=0)
        self.add = self.c1 == self.c2 and self.s == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_cbam = self.sa(self.ca(x))

        rf_feat = self.get_rf_feat(x_cbam).reshape(b, c, self.k * self.k, h, w)
        # Multiply softmax weights by k*k so mean weight = 1.0 (prevents 9x activation shrinkage!)
        rf_w = F.softmax(self.rf_attn(x_cbam).reshape(b, c, self.k * self.k, h, w), dim=2) * float(self.k * self.k)
        weighted = (rf_feat * rf_w).reshape(b, c, self.k, self.k, h, w)
        rearranged = weighted.permute(0, 1, 4, 2, 5, 3).contiguous().reshape(b, c, h * self.k, w * self.k)
        out = self.out_conv(rearranged)
        return x + out if self.add else out


class _RFCBAM_Bottleneck(nn.Module):
    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = RFCBAMConv(c_, c2, k=3, s=1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_RFCBAM(nn.Module):
    """C2f block equipped with RFCBAM bottlenecks for small-object sensitivity."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(
            _RFCBAM_Bottleneck(self.c, self.c, shortcut=shortcut, e=1.0) for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPDConv(nn.Module):
    """Space-to-Depth lossless downsampling (2x) for preserving tiny defect spatial cues."""

    def __init__(self, c1: int, c2: int, k: int = 1):
        super().__init__()
        self.conv = Conv(c1 * 4, c2, k=k, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pad by 1 pixel on right/bottom if H or W is odd
        if x.shape[2] % 2 != 0 or x.shape[3] % 2 != 0:
            x = F.pad(x, (0, x.shape[3] % 2, 0, x.shape[2] % 2), mode="replicate")
        x_spd = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )
        return self.conv(x_spd)


class BSSI_Fusion(nn.Module):
    """Bi-directional Spatial-Semantic Interaction Fusion (BSSI-FPN).

    Takes a list of 2 or 3 multi-scale feature maps, aligns all inputs to the spatial resolution
    of the first input, applies learnable normalized fusion weights, and refines with 3x3 Conv.
    """

    def __init__(self, c_list: Sequence[int], c_out: int):
        super().__init__()
        self.c_list: List[int] = [int(c) for c in c_list]
        self.c_out = int(c_out)
        self.projs = nn.ModuleList(Conv(c_in, self.c_out, 1, 1) for c_in in self.c_list)
        self.weights = nn.Parameter(torch.ones(len(self.c_list), dtype=torch.float32))
        self.refine = Conv(self.c_out, self.c_out, 3, 1)

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        target_hw = xs[0].shape[2:]
        norm_w = F.softmax(self.weights, dim=0)
        fused = None
        for idx, (feat, proj) in enumerate(zip(xs, self.projs)):
            p = proj(feat)
            if p.shape[2:] != target_hw:
                p = F.interpolate(p, size=target_hw, mode="bilinear", align_corners=False)
            term = norm_w[idx].to(dtype=p.dtype) * p
            fused = term if fused is None else fused + term
        return self.refine(fused)
