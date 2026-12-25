"""XAI Explainer for Torchvision Faster R-CNN & Mask R-CNN R50-FPNv2."""

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from src.models.rcnn_runner import _build_torchvision_rcnn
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


class RcnnXAIExplainer:
    """Multi-Scale FPN Grad-CAM++ (Box Class & Instance Mask) + EigenCAM for Faster/Mask R-CNN R50-FPNv2."""

    def __init__(
        self,
        weights_path: Path,
        model_name: str,
        arch: str,
        task: str,
        class_names: List[str],
        min_size: int = 640,
        max_size: int = 1024,
        anchor_sizes: Optional[List[List[int]]] = None,
        device: Optional[str] = None,
    ):
        self.weights_path = Path(weights_path)
        self.model_name = model_name
        self.arch = arch
        self.task = task
        self.class_names = list(class_names)  # 0-indexed list; R-CNN labels are 1-indexed (0=bg)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model = _build_torchvision_rcnn(
            arch=arch,
            num_classes_with_bg=len(self.class_names) + 1,
            pretrained=False,
            min_size=min_size,
            max_size=max_size,
            anchor_sizes=anchor_sizes,
        )
        self.model.load_state_dict(torch.load(self.weights_path, map_location=self.device))
        self.model.to(self.device).eval()

    def explain_image(
        self,
        image_path: Path,
        conf_thr: float = 0.25,
        max_detections: int = 1,
        gt_boxes_xyxy: Optional[List[np.ndarray]] = None,
        gt_class_names: Optional[List[str]] = None,
        gt_masks: Optional[List[Optional[np.ndarray]]] = None,
    ) -> List[XAIResult]:
        """Explain top R-CNN detections individually using Multi-Scale FPN Grad-CAM++ (+ Mask Grad-CAM++ for Mask R-CNN)."""
        image_path = Path(image_path)
        im_bgr = cv2.imread(str(image_path))
        if im_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        oh, ow = im_rgb.shape[:2]
        im_t_base = (torch.from_numpy(im_rgb).permute(2, 0, 1).float() / 255.0).to(self.device)

        fp_before = model_weights_fingerprint(self.model)
        orig_req_grad = {n: p.requires_grad for n, p in self.model.named_parameters()}

        results: List[XAIResult] = []
        try:
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.model.eval()

            # Step 1: Identify confident detections
            with torch.no_grad():
                out_init = self.model([im_t_base])[0]
            keep = torch.where(out_init["scores"] >= conf_thr)[0]
            if len(keep) == 0:
                return []
            num_to_explain = min(max_detections, len(keep))

            for det_i in range(num_to_explain):
                idx_det = int(keep[det_i].item())

                acts: Dict[str, torch.Tensor] = {}

                def _h_body(mod, inp, out):
                    if isinstance(out, torch.Tensor):
                        out.retain_grad()
                        acts["backbone.body.layer4"] = out

                def _h_fpn(mod, inp, out):
                    if isinstance(out, dict):
                        for k, v in out.items():
                            if isinstance(v, torch.Tensor):
                                v.retain_grad()
                                acts[f"fpn.{k}"] = v

                hooks = [
                    self.model.backbone.body.layer4.register_forward_hook(_h_body),
                    self.model.backbone.fpn.register_forward_hook(_h_fpn),
                ]
                has_mask_head = (
                    self.task == "segment"
                    and hasattr(self.model.roi_heads, "mask_head")
                    and self.model.roi_heads.mask_head is not None
                )
                if has_mask_head:
                    def _h_mask(mod, inp, out):
                        if isinstance(out, torch.Tensor):
                            out.retain_grad()
                            acts["roi_heads.mask_head"] = out
                    hooks.append(self.model.roi_heads.mask_head.register_forward_hook(_h_mask))

                im_in = im_t_base.clone().requires_grad_(True)
                out = self.model([im_in])[0]
                for h in hooks:
                    h.remove()

                if idx_det >= len(out["scores"]):
                    continue

                det_score = out["scores"][idx_det]
                det_label = int(out["labels"][idx_det].item())  # 1-indexed
                det_box = out["boxes"][idx_det].detach().cpu().numpy().astype(np.float32)
                cls_name = (
                    self.class_names[det_label - 1]
                    if 1 <= det_label <= len(self.class_names)
                    else str(det_label)
                )

                # Backward 1: Detection class score
                self.model.zero_grad(set_to_none=True)
                has_mask_out = has_mask_head and ("masks" in out) and (idx_det < len(out["masks"]))
                det_score.backward(retain_graph=has_mask_out)

                cams_and_w = []
                active_layers = []
                primary_act = None
                max_ge = -1.0
                # Prefer FPN levels (spatially aligned to RoIAlign); fallback/combine with backbone.body.layer4
                for key in ("fpn.0", "fpn.1", "fpn.2", "fpn.3", "backbone.body.layer4"):
                    act = acts.get(key)
                    if act is not None and act.grad is not None:
                        ge = float(act.grad.detach().abs().sum().item())
                        if ge > 1e-10:
                            cams_and_w.append((compute_gradcam_pp(act, act.grad), ge))
                            active_layers.append(f"{key}({act.shape[2]}x{act.shape[3]})")
                            if key.startswith("fpn.") and ge > max_ge:
                                max_ge = ge
                                primary_act = act

                heatmap_primary = fuse_multiscale_cams(cams_and_w, (oh, ow))

                # Secondary XAI: EigenCAM on dominant active FPN (or layer4)
                if primary_act is None:
                    primary_act = acts.get("backbone.body.layer4")
                heatmap_secondary = (
                    normalize_cam(cv2.resize(compute_eigencam(primary_act), (ow, oh), interpolation=cv2.INTER_LINEAR))
                    if primary_act is not None
                    else None
                )
                feat_maps = extract_top_feature_maps(primary_act, top_k=4) if primary_act is not None else None

                # Backward 2 (Mask R-CNN only): Instance Mask-Score Grad-CAM++
                pred_mask = None
                heatmap_mask = None
                if has_mask_out:
                    m_prob = out["masks"][idx_det, 0]  # [oh, ow]
                    pred_mask = (m_prob.detach().cpu().numpy() > 0.5)

                    self.model.zero_grad(set_to_none=True)
                    for v in acts.values():
                        if v.grad is not None:
                            v.grad.zero_()

                    pos_sel = m_prob > 0.5
                    mask_target = m_prob[pos_sel].sum() if bool(pos_sel.any()) else m_prob.sum()
                    if mask_target.requires_grad:
                        mask_target.backward()
                        mask_cams_w = []
                        for key in ("fpn.0", "fpn.1", "fpn.2", "fpn.3", "backbone.body.layer4"):
                            act = acts.get(key)
                            if act is not None and act.grad is not None:
                                ge = float(act.grad.detach().abs().sum().item())
                                if ge > 1e-10:
                                    mask_cams_w.append((compute_gradcam_pp(act, act.grad), ge))
                        heatmap_mask = fuse_multiscale_cams(mask_cams_w, (oh, ow))

                diag = {
                    "det_slot": idx_det,
                    "primary_cam_check": check_heatmap_valid(heatmap_primary),
                    "secondary_cam_check": check_heatmap_valid(heatmap_secondary),
                    "device": str(self.device),
                }
                if heatmap_mask is not None:
                    diag["mask_cam_check"] = check_heatmap_valid(heatmap_mask)

                results.append(
                    XAIResult(
                        model_name=self.model_name,
                        family="rcnn",
                        task=self.task,
                        image_path=image_path,
                        image_rgb=im_rgb,
                        pred_bbox_xyxy=det_box,
                        pred_class_id=det_label,
                        pred_class_name=cls_name,
                        pred_score=float(det_score.item()),
                        det_index=det_i + 1,
                        method_primary="Multi-Scale FPN Grad-CAM++",
                        heatmap_primary=heatmap_primary,
                        target_layers=active_layers or ["backbone.fpn", "backbone.body.layer4"],
                        gt_boxes_xyxy=gt_boxes_xyxy or [],
                        gt_class_names=gt_class_names or [],
                        gt_masks=gt_masks or [],
                        pred_mask=pred_mask,
                        heatmap_mask=heatmap_mask,
                        heatmap_secondary=heatmap_secondary,
                        method_secondary="EigenCAM (Active FPN)",
                        feature_maps=feat_maps,
                        diagnostics=diag,
                    )
                )
        finally:
            self.model.zero_grad(set_to_none=True)
            for n, p in self.model.named_parameters():
                p.requires_grad_(orig_req_grad[n])
            self.model.eval()

        fp_after = model_weights_fingerprint(self.model)
        weights_unchanged = abs(fp_before - fp_after) < 1e-4
        for r in results:
            r.diagnostics["weights_unchanged"] = weights_unchanged

        return results
