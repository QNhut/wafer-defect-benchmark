"""Core XAI computation and standardized visualization utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class XAIResult:
    """Standardized container for a single explained detection/instance."""

    model_name: str
    family: str
    task: str  # "detect" or "segment"
    image_path: Path
    image_rgb: np.ndarray
    pred_bbox_xyxy: np.ndarray  # [x1, y1, x2, y2] in original image coordinates
    pred_class_id: int
    pred_class_name: str
    pred_score: float
    det_index: int
    method_primary: str
    heatmap_primary: np.ndarray  # [H, W] float32 in [0, 1]
    target_layers: List[str]
    gt_boxes_xyxy: List[np.ndarray] = field(default_factory=list)
    gt_class_names: List[str] = field(default_factory=list)
    gt_masks: List[Optional[np.ndarray]] = field(default_factory=list)
    pred_mask: Optional[np.ndarray] = None  # [H, W] bool
    heatmap_mask: Optional[np.ndarray] = None  # [H, W] float32 in [0, 1] (for segmentation)
    heatmap_secondary: Optional[np.ndarray] = None  # [H, W] float32 in [0, 1]
    method_secondary: Optional[str] = None
    attention_points: Optional[np.ndarray] = None  # [K, 3] -> (x_px, y_px, weight) for RT-DETR
    feature_maps: Optional[np.ndarray] = None  # [K, h, w] float32 in [0, 1]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def normalize_cam(cam: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize a 2D heatmap to [0, 1] float32."""
    cam = np.asarray(cam, dtype=np.float32)
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
    cam = np.maximum(cam, 0.0)
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min < eps:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - c_min) / (c_max - c_min + eps)


def compute_gradcam_pp(activations: torch.Tensor, gradients: torch.Tensor, eps: float = 1e-12) -> np.ndarray:
    """Compute Grad-CAM++ for a single 4D feature map [1, C, H, W] and its gradient."""
    act = activations.detach().double()
    grad = gradients.detach().double()
    if act.ndim == 4:
        act = act[0]
    if grad.ndim == 4:
        grad = grad[0]

    grad_2 = grad.pow(2)
    grad_3 = grad.pow(3)
    sum_act_grad3 = (act * grad_3).sum(dim=(1, 2), keepdim=True)
    denom = 2.0 * grad_2 + sum_act_grad3
    denom = torch.where(denom.abs() > eps, denom, torch.full_like(denom, eps))
    alpha = grad_2 / denom

    pos_grad = F.relu(grad)
    weights = (alpha * pos_grad).sum(dim=(1, 2))

    # Graceful fallback to standard Grad-CAM if positive gradients are all zero
    if float(weights.abs().sum()) < eps:
        weights = grad.mean(dim=(1, 2))

    cam = (weights[:, None, None] * act).sum(dim=0)
    cam = F.relu(cam)
    cam_np = cam.float().cpu().numpy()

    # If ReLU(weighted sum) is empty (e.g., negative activations on some layers), use |grad| * ReLU(act)
    if float(cam_np.max()) < 1e-8:
        weights_abs = grad.abs().mean(dim=(1, 2))
        cam_np = F.relu((weights_abs[:, None, None] * F.relu(act)).sum(dim=0)).float().cpu().numpy()

    return normalize_cam(cam_np)


def compute_eigencam(activations: torch.Tensor) -> np.ndarray:
    """Compute EigenCAM (1st principal component across channel dimension), sign-aligned with mean energy."""
    act = activations.detach().float()
    if act.ndim == 4:
        act = act[0]
    c, h, w = act.shape
    mat = act.reshape(c, h * w).cpu().numpy()
    mat_centered = mat - mat.mean(axis=1, keepdims=True)
    try:
        u, _, _ = np.linalg.svd(mat_centered, full_matrices=False)
        proj = u[:, 0:1].T @ mat  # [1, H*W]
        cam = proj.reshape(h, w)
    except np.linalg.LinAlgError:
        cam = act.mean(dim=0).cpu().numpy()

    # Align sign with mean channel activation magnitude so bright = salient feature
    mean_energy = np.maximum(mat, 0.0).mean(axis=0).reshape(h, w)
    if np.corrcoef(cam.ravel(), mean_energy.ravel())[0, 1] < 0:
        cam = -cam
    return normalize_cam(cam)


def extract_top_feature_maps(activations: torch.Tensor, top_k: int = 4) -> np.ndarray:
    """Extract top-K highest-energy spatial channels normalized to [0, 1]."""
    act = activations.detach().float()
    if act.ndim == 4:
        act = act[0]
    energies = act.pow(2).mean(dim=(1, 2))
    k = min(top_k, act.shape[0])
    top_idx = torch.topk(energies, k=k).indices
    maps = [normalize_cam(F.relu(act[i]).cpu().numpy()) for i in top_idx]
    return np.stack(maps, axis=0)


def fuse_multiscale_cams(
    cams_and_weights: Sequence[Tuple[np.ndarray, float]],
    target_hw: Tuple[int, int],
) -> np.ndarray:
    """Fuse multi-scale CAMs weighted by gradient energy into target (H, W)."""
    th, tw = target_hw
    fused = np.zeros((th, tw), dtype=np.float32)
    total_w = 0.0
    for cam, weight in cams_and_weights:
        if cam is None or weight <= 0.0 or float(np.max(cam)) <= 1e-8:
            continue
        up = cv2.resize(cam.astype(np.float32), (tw, th), interpolation=cv2.INTER_LINEAR)
        fused += up * float(weight)
        total_w += float(weight)
    if total_w <= 0.0:
        return np.zeros((th, tw), dtype=np.float32)
    return normalize_cam(fused / total_w)


def unpad_letterbox_heatmap(
    cam_in: np.ndarray,
    orig_hw: Tuple[int, int],
    pad_left: int,
    pad_top: int,
    new_unpad_w: int,
    new_unpad_h: int,
) -> np.ndarray:
    """Crop letterbox padding from a model-input-sized CAM and resize to original (H, W)."""
    h_in, w_in = cam_in.shape[:2]
    y1 = max(0, min(pad_top, h_in - 1))
    y2 = max(y1 + 1, min(pad_top + new_unpad_h, h_in))
    x1 = max(0, min(pad_left, w_in - 1))
    x2 = max(x1 + 1, min(pad_left + new_unpad_w, w_in))
    cropped = cam_in[y1:y2, x1:x2]
    oh, ow = orig_hw
    return normalize_cam(cv2.resize(cropped.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR))


def apply_colormap_overlay(
    image_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.48,
    colormap: int = cv2.COLORMAP_JET,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (heatmap_rgb, overlay_rgb) uint8 arrays."""
    h, w = image_rgb.shape[:2]
    hm = heatmap
    if hm.shape[:2] != (h, w):
        hm = cv2.resize(hm.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm = normalize_cam(hm)
    hm_u8 = np.uint8(np.clip(hm * 255.0, 0, 255))
    hm_bgr = cv2.applyColorMap(hm_u8, colormap)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.clip(
        image_rgb.astype(np.float32) * (1.0 - alpha) + hm_rgb.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    return hm_rgb, overlay


def _draw_mask_overlay(img: np.ndarray, mask: Optional[np.ndarray], color: Tuple[int, int, int], alpha: float = 0.35) -> np.ndarray:
    out = img.copy()
    if mask is None or mask.shape[:2] != img.shape[:2] or not np.any(mask):
        return out
    col = np.array(color, dtype=np.float32)
    out[mask] = np.clip(out[mask].astype(np.float32) * (1.0 - alpha) + col * alpha, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2)
    return out


def _draw_box_and_label(
    img: np.ndarray,
    box_xyxy: Sequence[float],
    label: str,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = [int(round(float(v))) for v in box_xyxy]
    h, w = out.shape[:2]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(0, min(x2, w - 1)), max(0, min(y2, h - 1))
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    font_scale = max(0.42, min(0.7, w / 900.0))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    ty = max(th + 4, y1 - 4)
    cv2.rectangle(out, (x1, ty - th - 4), (min(w - 1, x1 + tw + 4), ty + 2), color, -1)
    cv2.putText(out, label, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def _draw_high_contrib_contour(overlay_rgb: np.ndarray, heatmap: np.ndarray, thr: float = 0.65) -> np.ndarray:
    """Draw contour around top contributing regions (heatmap >= thr)."""
    out = overlay_rgb.copy()
    h, w = out.shape[:2]
    hm = heatmap if heatmap.shape[:2] == (h, w) else cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    binary = (hm >= thr).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(out, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def check_heatmap_valid(heatmap: Optional[np.ndarray]) -> Dict[str, Any]:
    """Verify heatmap is non-empty, finite, and non-constant."""
    if heatmap is None:
        return {"valid": False, "reason": "heatmap is None"}
    arr = np.asarray(heatmap, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return {"valid": False, "reason": "empty or non-finite values"}
    vmin, vmax, vstd = float(arr.min()), float(arr.max()), float(arr.std())
    valid = (vmax - vmin > 1e-4) and (vstd > 1e-4)
    return {
        "valid": valid,
        "shape": tuple(arr.shape),
        "min": round(vmin, 5),
        "max": round(vmax, 5),
        "std": round(vstd, 5),
        "reason": "ok" if valid else "constant/blank heatmap",
    }


def model_weights_fingerprint(module: torch.nn.Module) -> float:
    """Compute a fast deterministic L2-sum fingerprint of all parameters to verify weights are unchanged."""
    total = 0.0
    with torch.no_grad():
        for p in module.parameters():
            total += float(p.detach().float().abs().sum().item())
    return total


def render_xai_panel(
    result: XAIResult,
    out_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """Render standardized XAI figure meeting all detection/segmentation visualization criteria."""
    img = result.image_rgb
    is_seg = result.task == "segment" and result.heatmap_mask is not None

    # Panel 1: Input + GT
    p_gt = img.copy()
    for gbox, gcls, gmask in zip(result.gt_boxes_xyxy, result.gt_class_names, result.gt_masks):
        if gmask is not None:
            p_gt = _draw_mask_overlay(p_gt, gmask, (0, 230, 80), alpha=0.35)
        p_gt = _draw_box_and_label(p_gt, gbox, f"GT: {gcls}", (0, 230, 80))

    # Panel 2: Prediction (selected detection/instance only)
    p_pred = img.copy()
    if result.pred_mask is not None:
        p_pred = _draw_mask_overlay(p_pred, result.pred_mask, (255, 70, 70), alpha=0.38)
    pred_lbl = f"{result.pred_class_name} ({result.pred_score:.2f})"
    p_pred = _draw_box_and_label(p_pred, result.pred_bbox_xyxy, pred_lbl, (255, 70, 70))

    # Panel 3 & 4: Primary XAI heatmap + Overlay with box & contributing-region contour
    hm_rgb, ov_primary = apply_colormap_overlay(img, result.heatmap_primary, alpha=0.48)
    ov_primary = _draw_high_contrib_contour(ov_primary, result.heatmap_primary, thr=0.65)
    ov_primary = _draw_box_and_label(ov_primary, result.pred_bbox_xyxy, pred_lbl, (255, 255, 0), thickness=2)

    panels: List[Tuple[str, np.ndarray, bool]] = [
        (f"1. Input + GT ({len(result.gt_boxes_xyxy)})", p_gt, False),
        (f"2. Prediction #{result.det_index}: {pred_lbl}", p_pred, False),
        (f"3. Heatmap ({result.method_primary})", hm_rgb, True),
        (f"4. Overlay + Top Region ({result.method_primary})", ov_primary, False),
    ]

    if is_seg and result.heatmap_mask is not None:
        _, ov_mask = apply_colormap_overlay(img, result.heatmap_mask, alpha=0.48)
        if result.pred_mask is not None:
            contours, _ = cv2.findContours(result.pred_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov_mask, contours, -1, (0, 255, 255), 2)
        ov_mask = _draw_box_and_label(ov_mask, result.pred_bbox_xyxy, "Mask Attribution", (0, 255, 255), thickness=1)
        panels.append(("5. Mask-Score Grad-CAM++ Overlay", ov_mask, False))
    elif result.heatmap_secondary is not None and result.method_secondary:
        _, ov_sec = apply_colormap_overlay(img, result.heatmap_secondary, alpha=0.48)
        ov_sec = _draw_box_and_label(ov_sec, result.pred_bbox_xyxy, pred_lbl, (255, 255, 0), thickness=2)
        if result.attention_points is not None and len(result.attention_points) > 0:
            # Draw top attended deformable sampling points for RT-DETR
            pts = result.attention_points
            order = np.argsort(pts[:, 2])[::-1][:40]
            w_max = float(pts[order, 2].max()) + 1e-8
            for idx in order:
                px, py, pw = int(round(pts[idx, 0])), int(round(pts[idx, 1])), float(pts[idx, 2]) / w_max
                if 0 <= px < ov_sec.shape[1] and 0 <= py < ov_sec.shape[0]:
                    r = max(2, int(round(2 + 4 * pw)))
                    cv2.circle(ov_sec, (px, py), r, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(ov_sec, (px, py), r, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append((f"5. {result.method_secondary}", ov_sec, False))

    n_cols = len(panels)
    fig, axes = plt.subplots(1, n_cols, figsize=(4.2 * n_cols, 4.6))
    if n_cols == 1:
        axes = [axes]

    for ax, (title, arr, is_hm) in zip(axes, panels):
        ax.imshow(arr)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    layers_str = ", ".join(result.target_layers[:4])
    fig.suptitle(
        f"[{result.model_name}] {result.image_path.name} | Task: {result.task.upper()} | "
        f"Explained: {result.pred_class_name} (conf={result.pred_score:.3f}) | Layers: {layers_str}",
        fontsize=10.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
