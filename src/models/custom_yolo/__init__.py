"""Custom YOLO architectures package (SiED-YOLO, SOD-YOLO, WaveMamba-YOLO)."""

from src.models.custom_yolo.losses import (
    CustomDetectionLoss,
    InnerIoUBboxLoss,
    attach_custom_loss,
    inner_bbox_iou,
)
from src.models.custom_yolo.registry import (
    CUSTOM_MODULES,
    build_custom_yolo,
    compute_model_stats,
    register_custom_modules,
)
from src.models.custom_yolo.runner import CustomYoloRunner
from src.models.custom_yolo.sied_yolo import DAA, DyC_Bottleneck, DyC_C2f, DynamicConv2d
from src.models.custom_yolo.sod_yolo import BSSI_Fusion, C2f_RFCBAM, RFCBAMConv, SPDConv
from src.models.custom_yolo.wavemamba_yolo import (
    CHDWT,
    GLaM,
    HaarDWT2d,
    LWGA,
    PMConv,
    SS2D,
    has_mamba_cuda_kernel,
)

__all__ = [
    "CUSTOM_MODULES",
    "register_custom_modules",
    "build_custom_yolo",
    "compute_model_stats",
    "CustomYoloRunner",
    "inner_bbox_iou",
    "InnerIoUBboxLoss",
    "CustomDetectionLoss",
    "attach_custom_loss",
    "DAA",
    "DynamicConv2d",
    "DyC_Bottleneck",
    "DyC_C2f",
    "RFCBAMConv",
    "C2f_RFCBAM",
    "SPDConv",
    "BSSI_Fusion",
    "HaarDWT2d",
    "CHDWT",
    "SS2D",
    "PMConv",
    "GLaM",
    "LWGA",
    "has_mamba_cuda_kernel",
]
