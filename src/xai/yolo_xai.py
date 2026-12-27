"""XAI Explainer for Ultralytics YOLO (YOLOv11-Det/Seg, YOLOv8-Seg, YOLOv9-Seg)."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import batched_nms
from ultralytics import YOLO

from src.xai.core import (
    XAIResult,
    check_heatmap_valid,
    compute_eigencam,
    compute_gradcam_pp,
    extract_top_feature_maps,
    fuse_multiscale_cams,
    model_weights_fingerprint,
    normalize_cam,
    unpad_letterbox_heatmap,
)


def _letterbox_image(
    img_rgb: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[int, int], Tuple[int, int]]:
    """Exact square letterbox resize matching Ultralytics inference."""
    oh, ow = img_rgb.shape[:2]
    r = min(new_shape / oh, new_shape / ow)
    new_unpad_w, new_unpad_h = int(round(ow * r)), int(round(oh * r))
    dw = (new_shape - new_unpad_w) / 2.0
    dh = (new_shape - new_unpad_h) / 2.0

    resized = cv2.resize(img_rgb, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (left, top), (new_unpad_w, new_unpad_h)


def _xyxy_from_letterbox(
    box_xyxy: np.ndarray,
    r: float,
    pad_left: int,
    pad_top: int,
    orig_hw: Tuple[int, int],
) -> np.ndarray:
    oh, ow = orig_hw
    out = box_xyxy.copy().astype(np.float32)
    out[[0, 2]] = np.clip((out[[0, 2]] - pad_left) / r, 0, ow)
    out[[1, 3]] = np.clip((out[[1, 3]] - pad_top) / r, 0, oh)
    return out


def _extract_yolo_preds_tensor(raw_out, num_classes: int, task: str) -> torch.Tensor:
    """Recursively unwrap Ultralytics model output (8.0–8.4+, Detect/Segment/Dual) to the [1, C, N] prediction tensor."""
    cands: List[torch.Tensor] = []

    def _walk(obj):
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 3 and obj.shape[0] == 1 and obj.shape[1] >= 4 + num_classes and obj.shape[2] >= 100:
                cands.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)

    _walk(raw_out)
    if not cands:
        raise RuntimeError(f"Không tìm thấy tensor dự đoán [1, C, N] trong output của YOLO (type={type(raw_out)}).")

    expected_c = 4 + num_classes + (32 if task == "segment" else 0)
    for t in cands:
        if t.shape[1] == expected_c:
            return t
    # Fallback: largest channel count matching >= 4 + num_classes
    return max(cands, key=lambda t: (t.shape[1], t.shape[2]))


class YoloXAIExplainer:
    """Multi-scale Grad-CAM++ (Box Class & Instance Mask) + EigenCAM + C2PSA Attention for Ultralytics YOLO."""

    def __init__(self, weights_path: Path, model_name: str, task: str, imgsz: int = 640, device: Optional[str] = None):
        self.weights_path = Path(weights_path)
        self.model_name = model_name
        self.task = task
        self.imgsz = int(imgsz)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.yolo = YOLO(str(self.weights_path))
        self.net = self.yolo.model.to(self.device)
        self.net.eval()
        self.names: Dict[int, str] = dict(self.yolo.names)
        self.num_classes = len(self.names)

        head = self.net.model[-1]
        self.head_f: List[int] = list(head.f) if isinstance(head.f, (list, tuple)) else [int(head.f)]
        self.has_c2psa = any(m.__class__.__name__ == "C2PSA" for m in self.net.model)

    def _extract_c2psa_attention(self, x_tensor: torch.Tensor) -> Optional[np.ndarray]:
        """Extract 20x20 spatial self-attention map from YOLOv11 C2PSA Attention block if present."""
        attn_mod = None
        for mod in self.net.modules():
            if mod.__class__.__name__ == "Attention" and hasattr(mod, "qkv") and hasattr(mod, "num_heads"):
                attn_mod = mod
                break
        if attn_mod is None:
            return None

        captured: Dict[str, torch.Tensor] = {}

        def _pre_hook(mod, inp):
            feat = inp[0].detach()
            b, c, h, w = feat.shape
            n = h * w
            qkv = mod.qkv(feat)
            q, k, _ = qkv.view(b, mod.num_heads, mod.key_dim * 2 + mod.head_dim, n).split(
                [mod.key_dim, mod.key_dim, mod.head_dim], dim=2
            )
            attn = (q.transpose(-2, -1) @ k) * mod.scale
            attn = attn.softmax(dim=-1)  # [B, heads, N, N]
            # Average incoming attention per spatial token
            sal = attn.mean(dim=(1, 2)).view(b, h, w)[0]
            captured["map"] = sal

        h_hook = attn_mod.register_forward_pre_hook(_pre_hook)
        with torch.no_grad():
            _ = self.net(x_tensor)
        h_hook.remove()

        if "map" not in captured:
            return None
        return normalize_cam(captured["map"].cpu().numpy())

    def explain_image(
        self,
        image_path: Path,
        conf_thr: float = 0.25,
        iou_nms: float = 0.6,
        max_detections: int = 1,
        gt_boxes_xyxy: Optional[List[np.ndarray]] = None,
        gt_class_names: Optional[List[str]] = None,
        gt_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[XAIResult]:
        """Explain top detections individually using Multi-Scale Grad-CAM++ (+ Mask Grad-CAM++ for Seg)."""
        image_path = Path(image_path)
        im_bgr = cv2.imread(str(image_path))
        if im_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        orig_hw = im_rgb.shape[:2]

        padded, ratio, (pad_l, pad_t), (unpad_w, unpad_h) = _letterbox_image(im_rgb, self.imgsz)
        x_base = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        x_base = x_base.to(self.device)

        fp_before = model_weights_fingerprint(self.net)
        orig_req_grad = {n: p.requires_grad for n, p in self.net.named_parameters()}

        results: List[XAIResult] = []
        try:
            for p in self.net.parameters():
                p.requires_grad_(True)
            self.net.eval()

            # Step 1: Identify post-NMS detections and their exact pre-NMS anchor indices
            # (Uses torchvision.ops.batched_nms so it is 100% independent of Ultralytics internal API changes.)
            with torch.no_grad():
                raw_out = self.net(x_base)
            preds_raw = _extract_yolo_preds_tensor(raw_out, self.num_classes, self.task)  # [1, 4 + nc (+ nm), N]
            nm = max(0, int(preds_raw.shape[1]) - (4 + self.num_classes)) if self.task == "segment" else 0

            cls_scores_all = preds_raw[0, 4 : 4 + self.num_classes, :]  # [nc, 8400]
            max_scores_all, cls_ids_all = cls_scores_all.max(dim=0)  # [8400], [8400]
            cand_idx = torch.where(max_scores_all >= conf_thr)[0]
            if len(cand_idx) == 0:
                return []

            cx_all, cy_all, w_all, h_all = preds_raw[0, 0], preds_raw[0, 1], preds_raw[0, 2], preds_raw[0, 3]
            boxes_all = torch.stack(
                [cx_all - w_all / 2.0, cy_all - h_all / 2.0, cx_all + w_all / 2.0, cy_all + h_all / 2.0],
                dim=1,
            )  # [8400, 4]

            nms_keep = batched_nms(
                boxes_all[cand_idx],
                max_scores_all[cand_idx],
                cls_ids_all[cand_idx],
                iou_nms,
            )
            if len(nms_keep) == 0:
                return []
            selected_anchors = cand_idx[nms_keep[:max_detections]]

            for det_i, anchor_t in enumerate(selected_anchors):
                anchor_idx = int(anchor_t.item())
                det_box_640 = boxes_all[anchor_idx]
                det_conf = float(max_scores_all[anchor_idx].item())
                det_cls = int(cls_ids_all[anchor_idx].item())

                # Step 2: Differentiable forward pass hooking all neck outputs (+ proto for Seg)
                acts: Dict[str, torch.Tensor] = {}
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

                head = self.net.model[-1]
                if self.task == "segment" and hasattr(head, "proto"):
                    def _proto_hook(mod, inp, out):
                        if isinstance(out, torch.Tensor):
                            out.retain_grad()
                            acts["head.proto"] = out
                    hooks.append(head.proto.register_forward_hook(_proto_hook))

                x_in = x_base.clone().requires_grad_(True)
                out = self.net(x_in)
                for h in hooks:
                    h.remove()

                preds = _extract_yolo_preds_tensor(out, self.num_classes, self.task)  # [1, 4 + nc (+ nm), N]
                target_prob = preds[0, 4 + det_cls, anchor_idx]
                # Use pre-sigmoid logit to prevent sigmoid saturation on high-confidence detections
                target_score = torch.logit(target_prob.clamp(1e-6, 1.0 - 1e-6))

                self.net.zero_grad(set_to_none=True)
                target_score.backward(retain_graph=(self.task == "segment"))

                # Compute multi-scale Grad-CAM++ across all active neck layers
                cams_and_w = []
                active_layers = []
                primary_act = None
                max_grad_e = -1.0
                for idx in self.head_f:
                    key = f"model.{idx}"
                    act = acts.get(key)
                    if act is not None and act.grad is not None:
                        ge = float(act.grad.detach().abs().sum().item())
                        if ge > 1e-10:
                            cam_lvl = compute_gradcam_pp(act, act.grad)
                            cams_and_w.append((cam_lvl, ge))
                            active_layers.append(f"{key}({act.shape[2]}x{act.shape[3]})")
                            if ge > max_grad_e:
                                max_grad_e = ge
                                primary_act = act

                cam_640 = fuse_multiscale_cams(cams_and_w, (self.imgsz, self.imgsz))
                heatmap_primary = unpad_letterbox_heatmap(cam_640, orig_hw, pad_l, pad_t, unpad_w, unpad_h)

                # Secondary XAI: EigenCAM on the dominant active neck layer
                if primary_act is None:
                    primary_act = acts[f"model.{self.head_f[0]}"]
                eig_640 = cv2.resize(compute_eigencam(primary_act), (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
                heatmap_secondary = unpad_letterbox_heatmap(eig_640, orig_hw, pad_l, pad_t, unpad_w, unpad_h)
                method_secondary = "EigenCAM (Active Neck)"
                feat_maps = extract_top_feature_maps(primary_act, top_k=4)

                # For Instance Segmentation: compute predicted mask + Mask-Score Grad-CAM++
                pred_mask_orig = None
                heatmap_mask = None
                if self.task == "segment" and nm > 0 and "head.proto" in acts:
                    proto = acts["head.proto"]  # [1, 32, 160, 160]
                    mask_coeff = preds[0, 4 + self.num_classes : 4 + self.num_classes + nm, anchor_idx]  # [32]
                    ph, pw = proto.shape[2], proto.shape[3]
                    mask_logits = torch.einsum("c,chw->hw", mask_coeff, proto[0])  # [160, 160]
                    mask_probs = torch.sigmoid(mask_logits)

                    # Crop mask to predicted bbox in proto coordinates
                    sx, sy = pw / float(self.imgsz), ph / float(self.imgsz)
                    bx1 = max(0, int(torch.floor(det_box_640[0] * sx).item()))
                    by1 = max(0, int(torch.floor(det_box_640[1] * sy).item()))
                    bx2 = min(pw, max(bx1 + 1, int(torch.ceil(det_box_640[2] * sx).item())))
                    by2 = min(ph, max(by1 + 1, int(torch.ceil(det_box_640[3] * sy).item())))
                    box_crop = torch.zeros_like(mask_probs)
                    box_crop[by1:by2, bx1:bx2] = 1.0
                    cropped_probs = mask_probs * box_crop

                    # Clear gradients and backprop from predicted mask score
                    self.net.zero_grad(set_to_none=True)
                    for v in acts.values():
                        if v.grad is not None:
                            v.grad.zero_()

                    pos_sel = cropped_probs > 0.5
                    mask_target = cropped_probs[pos_sel].sum() if bool(pos_sel.any()) else cropped_probs.sum()
                    mask_target.backward()

                    mask_cams_w = []
                    if proto.grad is not None and float(proto.grad.abs().sum().item()) > 1e-10:
                        mask_cams_w.append((compute_gradcam_pp(proto, proto.grad), float(proto.grad.abs().sum().item())))
                    for idx in self.head_f:
                        act = acts.get(f"model.{idx}")
                        if act is not None and act.grad is not None:
                            ge = float(act.grad.detach().abs().sum().item())
                            if ge > 1e-10:
                                mask_cams_w.append((compute_gradcam_pp(act, act.grad), ge))

                    cam_mask_640 = fuse_multiscale_cams(mask_cams_w, (self.imgsz, self.imgsz))
                    heatmap_mask = unpad_letterbox_heatmap(cam_mask_640, orig_hw, pad_l, pad_t, unpad_w, unpad_h)

                    # Reconstruct full-resolution binary predicted mask
                    m_640 = cv2.resize(cropped_probs.detach().cpu().numpy(), (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
                    m_unpad = unpad_letterbox_heatmap(m_640, orig_hw, pad_l, pad_t, unpad_w, unpad_h)
                    pred_mask_orig = m_unpad > 0.5

                box_orig = _xyxy_from_letterbox(det_box_640.detach().cpu().numpy(), ratio, pad_l, pad_t, orig_hw)
                diag = {
                    "anchor_idx": anchor_idx,
                    "primary_cam_check": check_heatmap_valid(heatmap_primary),
                    "secondary_cam_check": check_heatmap_valid(heatmap_secondary),
                    "has_c2psa_attention": self.has_c2psa,
                    "device": str(self.device),
                }
                if heatmap_mask is not None:
                    diag["mask_cam_check"] = check_heatmap_valid(heatmap_mask)

                results.append(
                    XAIResult(
                        model_name=self.model_name,
                        family="yolo",
                        task=self.task,
                        image_path=image_path,
                        image_rgb=im_rgb,
                        pred_bbox_xyxy=box_orig,
                        pred_class_id=det_cls + 1,
                        pred_class_name=self.names.get(det_cls, str(det_cls)),
                        pred_score=det_conf,
                        det_index=det_i + 1,
                        method_primary="Multi-Scale Grad-CAM++",
                        heatmap_primary=heatmap_primary,
                        target_layers=active_layers or [f"model.{i}" for i in self.head_f],
                        gt_boxes_xyxy=gt_boxes_xyxy or [],
                        gt_class_names=gt_class_names or [],
                        gt_masks=gt_masks or [],
                        pred_mask=pred_mask_orig,
                        heatmap_mask=heatmap_mask,
                        heatmap_secondary=heatmap_secondary,
                        method_secondary=method_secondary,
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
