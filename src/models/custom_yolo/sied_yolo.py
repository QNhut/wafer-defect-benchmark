"""SiED-YOLO custom modules (YOLOv8n backbone + Dual-Axis Attention + Dynamic Conv PAN-FPN).

Components:
    - DAA: Dual-Axis Attention (Horizontal & Vertical AdaptiveAvgPool2d -> Conv1d(k=7) -> GroupNorm(g=16) -> Sigmoid).
    - DynamicConv2d: Dynamic Convolution blending K parallel kernels via attention weights (AvgPool -> FC -> ReLU -> FC -> Softmax).
    - DyC_Bottleneck: Residual bottleneck built from DynamicConv2d.
    - DyC_C2f: CSP-style C2f neck module using DyC_Bottleneck.
"""

from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv


class DAA(nn.Module):
    """Dual-Axis Attention (DAA) for directional stripe/background suppression and micro-defect preservation."""

    def __init__(self, c1: int, k: int = 7, groups: int = 16):
        super().__init__()
        self.c1 = int(c1)
        self.k = int(k)
        num_groups = groups if self.c1 % groups == 0 else math.gcd(self.c1, groups)
        num_groups = max(1, num_groups)

        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv_h = nn.Conv1d(self.c1, self.c1, kernel_size=self.k, padding=self.k // 2, bias=False)
        self.conv_w = nn.Conv1d(self.c1, self.c1, kernel_size=self.k, padding=self.k // 2, bias=False)

        self.gn_h = nn.GroupNorm(num_groups=num_groups, num_channels=self.c1)
        self.gn_w = nn.GroupNorm(num_groups=num_groups, num_channels=self.c1)
        # Residual LayerScale: preserves 100% pretrained backbone signal at Epoch 0 instead of 0.25^4 attenuation
        self.gamma = nn.Parameter(torch.full((1, self.c1, 1, 1), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Horizontal axis (along H): [B, C, H, 1] -> [B, C, H]
        x_h = self.pool_h(x).squeeze(-1)
        att_h = torch.sigmoid(self.gn_h(self.conv_h(x_h))).unsqueeze(-1)  # [B, C, H, 1]

        # Vertical axis (along W): [B, C, 1, W] -> [B, C, W]
        x_w = self.pool_w(x).squeeze(-2)
        att_w = torch.sigmoid(self.gn_w(self.conv_w(x_w))).unsqueeze(-2)  # [B, C, 1, W]

        return x + self.gamma.to(dtype=x.dtype) * (x * att_h * att_w)


class DynamicConv2d(nn.Module):
    """Dynamic Convolution linearly combining K parallel kernels via input-dependent attention."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
        num_kernels: int = 4,
        reduction: int = 4,
        temperature: float = 1.0,
        act: bool = True,
    ):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.k = int(k)
        self.s = int(s)
        self.p = self.k // 2 if p is None else int(p)
        self.g = int(g)
        self.num_kernels = int(num_kernels)
        self.temperature = float(temperature)

        mid_c = max(self.c1 // reduction, 8)
        self.attn_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(self.c1, mid_c, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(mid_c, self.num_kernels, bias=True)

        # Store K kernels as 2D [K, C2 * (C1//g) * k * k] so PyTorch channels_last (4D-only) never fails
        self.weight = nn.Parameter(
            torch.empty(self.num_kernels, self.c2 * (self.c1 // self.g) * self.k * self.k)
        )
        self.bn = nn.BatchNorm2d(self.c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        w_view = self.weight.view(self.num_kernels, self.c2, self.c1 // self.g, self.k, self.k)
        for i in range(self.num_kernels):
            nn.init.kaiming_uniform_(w_view[i], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Attention weights: AvgPool -> FC -> ReLU -> FC -> Softmax
        pooled = self.attn_pool(x).flatten(1)  # [B, C1]
        attn = self.fc2(self.relu(self.fc1(pooled))) / max(self.temperature, 1e-6)
        attn = F.softmax(attn, dim=-1)  # [B, K]

        # Aggregate K kernels per sample (AMP FP16/BF16 & channels_last safe): [B * C2, C1//g, k, k]
        w_bank = self.weight.to(dtype=x.dtype)
        agg_weight = torch.mm(attn.to(dtype=x.dtype), w_bank).reshape(
            b * self.c2, self.c1 // self.g, self.k, self.k
        )
        x_grouped = x.contiguous().reshape(1, b * c, h, w)
        out = F.conv2d(
            x_grouped,
            agg_weight,
            bias=None,
            stride=self.s,
            padding=self.p,
            groups=b * self.g,
        )
        out = out.reshape(b, self.c2, out.shape[2], out.shape[3])
        return self.act(self.bn(out))


class DyC_Bottleneck(nn.Module):
    """Dynamic Convolution Bottleneck for SiED-YOLO Neck."""

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: Union[int, Tuple[int, int]] = (3, 3),
        e: float = 0.5,
        num_kernels: int = 4,
    ):
        super().__init__()
        k1, k2 = (k, k) if isinstance(k, int) else k
        c_ = int(c2 * e)
        self.cv1 = DynamicConv2d(c1, c_, k=k1, s=1, num_kernels=num_kernels)
        self.cv2 = DynamicConv2d(c_, c2, k=k2, s=1, g=g, num_kernels=num_kernels)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class DyC_C2f(nn.Module):
    """Dynamic Convolution Feature Pyramid C2f block replacing PAN-FPN C2f blocks."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
        num_kernels: int = 4,
    ):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1, 1)
        self.m = nn.ModuleList(
            DyC_Bottleneck(self.c, self.c, shortcut=shortcut, g=g, k=(3, 3), e=1.0, num_kernels=num_kernels)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
