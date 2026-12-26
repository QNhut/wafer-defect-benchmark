"""Modular Explainable AI (XAI) package for Wafer Defect Benchmark."""

from src.xai.core import XAIResult, check_heatmap_valid, render_xai_panel
from src.xai.feature_space import plot_feature_space_for_experiment
from src.xai.rcnn_xai import RcnnXAIExplainer
from src.xai.rtdetr_xai import RtDetrXAIExplainer
from src.xai.runner import run_xai_for_experiment
from src.xai.yolo_xai import YoloXAIExplainer

__all__ = [
    "XAIResult",
    "YoloXAIExplainer",
    "RtDetrXAIExplainer",
    "RcnnXAIExplainer",
    "run_xai_for_experiment",
    "plot_feature_space_for_experiment",
    "check_heatmap_valid",
    "render_xai_panel",
]
