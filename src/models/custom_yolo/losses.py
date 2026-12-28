"""Custom bounding-box losses for SiED-YOLO (Inner-IoU / Inner-CIoU) and custom YOLO models.

Attached cleanly at runtime via `attach_custom_loss()` without modifying Ultralytics library files.
"""

from __future__ import annotations

import math
import types
from typing import Optional

import torch
import torch.nn as nn
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist


def inner_bbox_iou(
    box1: torch.Tensor,
    box2: torch.Tensor,
    xywh: bool = False,
    ratio: float = 0.75,
    CIoU: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute Inner-IoU / Inner-CIoU between two sets of boxes.

    Reference:
        Zhang et al., "Inner-IoU: More Effective Intersection over Union Loss with Auxiliary Bounding Box" (2023).
        Used in SiED-YOLO to accelerate micro-defect regression with auxiliary boxes scaled by `ratio` in [0.5, 1.5].

    Formula:
        L_Inner-CIoU = L_CIoU + IoU - IoU_inner
        => inner_ciou = CIoU + (IoU_inner - IoU)
    """
    ratio = float(max(0.5, min(1.5, ratio)))
    orig_dtype = box1.dtype
    box1 = box1.float()
    box2 = box2.float()

    if xywh:
        b1_x, b1_y, b1_w, b1_h = box1.chunk(4, -1)
        b2_x, b2_y, b2_w, b2_h = box2.chunk(4, -1)
        b1_x1, b1_x2 = b1_x - b1_w / 2.0, b1_x + b1_w / 2.0
        b1_y1, b1_y2 = b1_y - b1_h / 2.0, b1_y + b1_h / 2.0
        b2_x1, b2_x2 = b2_x - b2_w / 2.0, b2_x + b2_w / 2.0
        b2_y1, b2_y2 = b2_y - b2_h / 2.0, b2_y + b2_h / 2.0
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        b1_w = (b1_x2 - b1_x1).clamp(min=eps)
        b1_h = (b1_y2 - b1_y1).clamp(min=eps)
        b2_w = (b2_x2 - b2_x1).clamp(min=eps)
        b2_h = (b2_y2 - b2_y1).clamp(min=eps)
        b1_x = (b1_x1 + b1_x2) * 0.5
        b1_y = (b1_y1 + b1_y2) * 0.5
        b2_x = (b2_x1 + b2_x2) * 0.5
        b2_y = (b2_y1 + b2_y2) * 0.5

    # Standard IoU
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)
    union = b1_w * b1_h + b2_w * b2_h - inter + eps
    iou = inter / union

    # Auxiliary inner boxes scaled by `ratio`
    half_w1, half_h1 = (b1_w * ratio) * 0.5, (b1_h * ratio) * 0.5
    half_w2, half_h2 = (b2_w * ratio) * 0.5, (b2_h * ratio) * 0.5

    in_b1_x1, in_b1_x2 = b1_x - half_w1, b1_x + half_w1
    in_b1_y1, in_b1_y2 = b1_y - half_h1, b1_y + half_h1
    in_b2_x1, in_b2_x2 = b2_x - half_w2, b2_x + half_w2
    in_b2_y1, in_b2_y2 = b2_y - half_h2, b2_y + half_h2

    inner_inter = (in_b1_x2.minimum(in_b2_x2) - in_b1_x1.maximum(in_b2_x1)).clamp_(0) * (
        in_b1_y2.minimum(in_b2_y2) - in_b1_y1.maximum(in_b2_y1)
    ).clamp_(0)
    inner_union = (b1_w * b1_h + b2_w * b2_h) * (ratio ** 2) - inner_inter + eps
    inner_iou = inner_inter / inner_union

    if not CIoU:
        return inner_iou.to(orig_dtype)

    # CIoU geometric penalty on original boxes
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)) * 0.25
    v = (4.0 / (math.pi ** 2)) * (torch.atan(b2_w / (b2_h + eps)) - torch.atan(b1_w / (b1_h + eps))).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + (1.0 + eps))
    ciou = iou - (rho2 / c2 + v * alpha)
    return (ciou + (inner_iou - iou)).to(orig_dtype)


class InnerIoUBboxLoss(BboxLoss):
    """Ultralytics-compatible BboxLoss using Inner-CIoU (or pure Inner-IoU)."""

    def __init__(self, reg_max: int = 16, ratio: float = 0.75, use_ciou: bool = True):
        super().__init__(reg_max=reg_max)
        self.ratio = float(ratio)
        self.use_ciou = bool(use_ciou)

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        *args,
        **kwargs,
    ):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        iou = inner_bbox_iou(
            pred_bboxes[fg_mask],
            target_bboxes[fg_mask],
            xywh=False,
            ratio=self.ratio,
            CIoU=self.use_ciou,
        )
        loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = (
                self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_iou, loss_dfl


class CustomDetectionLoss(v8DetectionLoss):
    """Detection loss supporting `inner_ciou`, `inner_iou`, or default `ciou`."""

    def __init__(
        self,
        model: nn.Module,
        loss_type: str = "inner_ciou",
        inner_iou_ratio: float = 0.75,
        tal_topk: int = 10,
    ):
        super().__init__(model, tal_topk=tal_topk)
        self.loss_type = str(loss_type).lower()
        self.inner_iou_ratio = float(inner_iou_ratio)
        m = model.model[-1]
        if self.loss_type in ("inner_ciou", "inner_iou"):
            self.bbox_loss = InnerIoUBboxLoss(
                reg_max=m.reg_max,
                ratio=self.inner_iou_ratio,
                use_ciou=(self.loss_type == "inner_ciou"),
            ).to(self.device)


class CustomCriterionFactory:
    """Top-level picklable callable replacing `DetectionModel.init_criterion` cleanly across torch.save/load."""

    def __init__(self, model: nn.Module, loss_type: str = "inner_ciou", inner_iou_ratio: float = 0.75):
        self.model = model
        self.loss_type = str(loss_type)
        self.inner_iou_ratio = float(inner_iou_ratio)

    def __call__(self):
        return CustomDetectionLoss(
            self.model,
            loss_type=self.loss_type,
            inner_iou_ratio=self.inner_iou_ratio,
        )


def attach_custom_loss(
    detection_model: nn.Module,
    loss_type: Optional[str] = None,
    inner_iou_ratio: Optional[float] = None,
) -> nn.Module:
    """Attach a picklable custom loss factory to an Ultralytics DetectionModel instance at runtime.

    Reads defaults from `detection_model.yaml` (e.g. `loss_type`, `inner_iou_ratio`) when not explicitly given.
    """
    yaml_cfg = getattr(detection_model, "yaml", {}) or {}
    resolved_type = (loss_type or yaml_cfg.get("loss_type") or "ciou").lower()
    resolved_ratio = float(
        inner_iou_ratio if inner_iou_ratio is not None else yaml_cfg.get("inner_iou_ratio", 0.75)
    )

    if resolved_type not in ("inner_ciou", "inner_iou"):
        return detection_model

    detection_model._custom_loss_cfg = {
        "loss_type": resolved_type,
        "inner_iou_ratio": resolved_ratio,
    }
    detection_model.init_criterion = CustomCriterionFactory(
        detection_model,
        loss_type=resolved_type,
        inner_iou_ratio=resolved_ratio,
    )
    return detection_model
