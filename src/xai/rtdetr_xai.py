"""XAI Explainer for Ultralytics RT-DETR-L (Multi-Scale Grad-CAM++ + Deformable Cross-Attention)."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import RTDETR

from src.xai.core import (
    XAIResult,
    check_heatmap_valid,
    compute_eigencam,
    compute_gradcam_pp,
    extract_top_feature_maps,
    fuse_multiscale_cams,
    model_weights_fingerprint,
    normalize_cam,
)


def _splat_deformable_attention(
    sampling_locs_norm: np.ndarray,
    attn_weights: np.ndarray,
    orig_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert normalized deformable sampling points [K, 2] + weights [K] into a smooth spatial heatmap and pixel coords."""
    oh, ow = orig_hw
    grid_h, grid_w = 160, 160
    canvas = np.zeros((grid_h, grid_w), dtype=np.float32)

    xs_norm = np.clip(sampling_locs_norm[:, 0], 0.0, 1.0)
    ys_norm = np.clip(sampling_locs_norm[:, 1], 0.0, 1.0)
    ws = np.maximum(attn_weights.astype(np.float32), 0.0)

    gx = np.clip((xs_norm * (grid_w - 1)).round().astype(int), 0, grid_w - 1)
    gy = np.clip((ys_norm * (grid_h - 1)).round().astype(int), 0, grid_h - 1)
    np.add.at(canvas, (gy, gx), ws)

    # Gaussian blur to convert weighted sampling impulses into a smooth spatial attention field
    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=4.5, sigmaY=4.5)
    heatmap = normalize_cam(cv2.resize(canvas, (ow, oh), interpolation=cv2.INTER_LINEAR))

    pts_px = np.stack([xs_norm * ow, ys_norm * oh, ws], axis=1).astype(np.float32)
    return heatmap, pts_px


def _extract_rtdetr_preds_tensor(raw_out, num_classes: int) -> torch.Tensor:
    """Recursively unwrap Ultralytics RT-DETR output to [1, Q, 4 + nc]."""
    cands: List[torch.Tensor] = []

    def _walk(obj):
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 3 and obj.shape[0] == 1 and obj.shape[2] == 4 + num_classes:
                cands.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)

    _walk(raw_out)
    if not cands:
        raise RuntimeError(f"Không tìm thấy tensor dự đoán [1, Q, {4 + num_classes}] trong output của RT-DETR.")
    return cands[0]


class RtDetrXAIExplainer:
    """Multi-Scale CCFM Grad-CAM++ + MSDeformAttn Cross-Attention Visualization for RT-DETR-L."""

    def __init__(self, weights_path: Path, model_name: str = "rtdetr_l_det", imgsz: int = 640, device: Optional[str] = None):
        self.weights_path = Path(weights_path)
        self.model_name = model_name
        self.imgsz = int(imgsz)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rtdetr = RTDETR(str(self.weights_path))
        self.net = self.rtdetr.model.to(self.device)
        self.net.eval()
        self.names: Dict[int, str] = dict(self.rtdetr.names)
        self.num_classes = len(self.names)

        head = self.net.model[-1]
        self.head_f: List[int] = list(head.f) if isinstance(head.f, (list, tuple)) else [int(head.f)]
        self.decoder_layers = list(head.decoder.layers) if hasattr(head, "decoder") else []

    def explain_image(
        self,
        image_path: Path,
        conf_thr: float = 0.25,
        max_detections: int = 1,
        gt_boxes_xyxy: Optional[List[np.ndarray]] = None,
        gt_class_names: Optional[List[str]] = None,
        gt_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[XAIResult]:
        """Explain top RT-DETR query detections individually using CCFM Grad-CAM++ & Deformable Cross-Attention."""
        image_path = Path(image_path)
        im_bgr = cv2.imread(str(image_path))
        if im_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        oh, ow = im_rgb.shape[:2]

        # RT-DETR uses direct resize to (imgsz, imgsz) without letterbox padding
        im_resized = cv2.resize(im_rgb, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
        x_base = torch.from_numpy(im_resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        x_base = x_base.to(self.device)

        fp_before = model_weights_fingerprint(self.net)
        orig_req_grad = {n: p.requires_grad for n, p in self.net.named_parameters()}

        results: List[XAIResult] = []
        try:
            for p in self.net.parameters():
                p.requires_grad_(True)
            self.net.eval()

            # Step 1: Forward pass without grad to identify top confident queries
            with torch.no_grad():
                raw_out = self.net(x_base)
            preds_raw = _extract_rtdetr_preds_tensor(raw_out, self.num_classes)  # [1, 300, 4 + nc]
            scores_all = preds_raw[0, :, 4 : 4 + self.num_classes]  # [300, nc]
            max_scores, cls_ids = scores_all.max(dim=-1)
            keep = torch.where(max_scores >= conf_thr)[0]
            if len(keep) == 0:
                return []
            order = torch.argsort(max_scores[keep], descending=True)
            selected_queries = keep[order][:max_detections].tolist()

            for det_i, q_idx in enumerate(selected_queries):
                det_conf = float(max_scores[q_idx].item())
                det_cls = int(cls_ids[q_idx].item())

                # Step 2: Differentiable forward pass hooking CCFM neck + last Deformable Cross-Attention layer
                acts: Dict[str, torch.Tensor] = {}
                attn_capture: Dict[str, np.ndarray] = {}
                hooks = []

                for idx in self.head_f:
                    key = f"model.{idx}"

                    def _mk_hook(k: str):
                        def _h(mod, inp, out):
                            if isinstance(out, torch.Tensor):
                                out.retain_grad()
                                acts[k] = out
                        return _h

                    hooks.append(self.net.model[idx].register_forward_hook(_mk_hook(key)))

                if self.decoder_layers:
                    last_cross_attn = self.decoder_layers[-1].cross_attn

                    def _cross_attn_pre_hook(mod, inp):
                        query, refer_bbox, _, value_shapes = inp[0], inp[1], inp[2], inp[3]
                        with torch.no_grad():
                            bs, len_q = query.shape[:2]
                            sampling_offsets = mod.sampling_offsets(query).view(
                                bs, len_q, mod.n_heads, mod.n_levels, mod.n_points, 2
                            )
                            attn_w = mod.attention_weights(query).view(
                                bs, len_q, mod.n_heads, mod.n_levels * mod.n_points
                            )
                            attn_w = F.softmax(attn_w, dim=-1).view(
                                bs, len_q, mod.n_heads, mod.n_levels, mod.n_points
                            )
                            num_pts = refer_bbox.shape[-1]
                            if num_pts == 2:
                                offset_norm = torch.as_tensor(
                                    value_shapes, dtype=query.dtype, device=query.device
                                ).flip(-1)
                                locs = refer_bbox[:, :, None, :, None, :] + sampling_offsets / offset_norm[
                                    None, None, None, :, None, :
                                ]
                            else:
                                locs = refer_bbox[:, :, None, :, None, :2] + (
                                    sampling_offsets / mod.n_points * refer_bbox[:, :, None, :, None, 2:] * 0.5
                                )
                            attn_capture["locs"] = locs[0, q_idx].reshape(-1, 2).detach().cpu().numpy()
                            attn_capture["weights"] = attn_w[0, q_idx].reshape(-1).detach().cpu().numpy()

                    hooks.append(last_cross_attn.register_forward_pre_hook(_cross_attn_pre_hook))

                x_in = x_base.clone().requires_grad_(True)
                out = self.net(x_in)
                for h in hooks:
                    h.remove()

                preds = _extract_rtdetr_preds_tensor(out, self.num_classes)  # [1, 300, 4 + nc]
                target_prob = preds[0, q_idx, 4 + det_cls]
                target_score = torch.logit(target_prob.clamp(1e-6, 1.0 - 1e-6))
                self.net.zero_grad(set_to_none=True)
                target_score.backward()

                # Multi-scale Grad-CAM++ across CCFM neck outputs
                cams_and_w = []
                active_layers = []
                primary_act = None
                max_ge = -1.0
                for idx in self.head_f:
                    key = f"model.{idx}"
                    act = acts.get(key)
                    if act is not None and act.grad is not None:
                        ge = float(act.grad.detach().abs().sum().item())
                        if ge > 1e-10:
                            cams_and_w.append((compute_gradcam_pp(act, act.grad), ge))
                            active_layers.append(f"{key}({act.shape[2]}x{act.shape[3]})")
                            if ge > max_ge:
                                max_ge = ge
                                primary_act = act

                heatmap_primary = fuse_multiscale_cams(cams_and_w, (oh, ow))

                # Deformable Cross-Attention map + sampling points for this exact query
                heatmap_attn = None
                attn_pts = None
                method_secondary = None
                if "locs" in attn_capture and "weights" in attn_capture:
                    heatmap_attn, attn_pts = _splat_deformable_attention(
                        attn_capture["locs"], attn_capture["weights"], (oh, ow)
                    )
                    method_secondary = "Deformable Cross-Attention (Query)"
                elif primary_act is not None:
                    heatmap_attn = normalize_cam(
                        cv2.resize(compute_eigencam(primary_act), (ow, oh), interpolation=cv2.INTER_LINEAR)
                    )
                    method_secondary = "EigenCAM (CCFM Neck)"

                feat_maps = extract_top_feature_maps(primary_act, top_k=4) if primary_act is not None else None

                # Convert normalized cxcywh -> original image xyxy
                cx, cy, bw, bh = preds[0, q_idx, :4].detach().cpu().numpy()
                box_orig = np.array(
                    [
                        np.clip((cx - bw / 2.0) * ow, 0, ow),
                        np.clip((cy - bh / 2.0) * oh, 0, oh),
                        np.clip((cx + bw / 2.0) * ow, 0, ow),
                        np.clip((cy + bh / 2.0) * oh, 0, oh),
                    ],
                    dtype=np.float32,
                )

                diag = {
                    "query_idx": q_idx,
                    "primary_cam_check": check_heatmap_valid(heatmap_primary),
                    "secondary_attn_check": check_heatmap_valid(heatmap_attn),
                    "num_sampling_points": int(len(attn_pts)) if attn_pts is not None else 0,
                    "device": str(self.device),
                }

                results.append(
                    XAIResult(
                        model_name=self.model_name,
                        family="rtdetr",
                        task="detect",
                        image_path=image_path,
                        image_rgb=im_rgb,
                        pred_bbox_xyxy=box_orig,
                        pred_class_id=det_cls + 1,
                        pred_class_name=self.names.get(det_cls, str(det_cls)),
                        pred_score=det_conf,
                        det_index=det_i + 1,
                        method_primary="Multi-Scale Grad-CAM++",
                        heatmap_primary=heatmap_primary,
                        target_layers=active_layers + ["decoder.layers[-1].cross_attn"],
                        gt_boxes_xyxy=gt_boxes_xyxy or [],
                        gt_class_names=gt_class_names or [],
                        gt_masks=gt_masks or [],
                        heatmap_secondary=heatmap_attn,
                        method_secondary=method_secondary,
                        attention_points=attn_pts,
                        feature_maps=feat_maps,
                        diagnostics=diag,
                    )
                )
        finally:
            self.net.zero_grad(set_to_none=True)
            for n, p in self.net.named_parameters():
                p.requires_grad_(orig_req_grad[n])
            self.net.eval()

        fp_after = model_weights_fingerprint(self.net)
        weights_unchanged = abs(fp_before - fp_after) < 1e-4
        for r in results:
            r.diagnostics["weights_unchanged"] = weights_unchanged

        return results
