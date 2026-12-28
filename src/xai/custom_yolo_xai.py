"""XAI Explainer extension for custom YOLO architectures (SiED-YOLO, SOD-YOLO, WaveMamba-YOLO).

Inherits directly from `YoloXAIExplainer` and reuses all core CAM computation & panel rendering
from `src/xai/core.py`, adding architecture-aware `target_layers` selection:
    - SiED-YOLO: DAA (Dual-Axis Attention) & DyC_C2f (Dynamic Convolution Neck)
    - SOD-YOLO: P2/P3/P4/P5 Neck outputs & C2f_RFCBAM / BSSI_Fusion layers
    - WaveMamba-YOLO: CHDWT (Haar DWT) / GLaM (PMConv + SS2D) / LWGA layers
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from src.models.custom_yolo.registry import register_custom_modules
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.visualize import _decode_coco_mask
from src.xai.core import (
    XAIResult,
    check_heatmap_valid,
    compute_eigencam,
    compute_gradcam_pp,
    extract_top_feature_maps,
    fuse_multiscale_cams,
    model_weights_fingerprint,
    render_xai_panel,
    unpad_letterbox_heatmap,
)
from src.xai.runner import _resolve_model_meta, _select_diverse_samples
from src.xai.yolo_xai import (
    YoloXAIExplainer,
    _extract_yolo_preds_tensor,
    _letterbox_image,
    _xyxy_from_letterbox,
)

ARCH_DEFAULT_TARGET_TYPES: Dict[str, Tuple[str, ...]] = {
    "sied_yolo": ("DAA", "DyC_C2f"),
    "sod_yolo": ("C2f_RFCBAM", "BSSI_Fusion"),
    "wavemamba_yolo": ("CHDWT", "GLaM", "LWGA"),
}


def resolve_custom_target_indices(
    net: torch.nn.Module,
    model_name: str = "",
    target_layer_indices: Optional[Sequence[int]] = None,
    target_layer_types: Optional[Sequence[str]] = None,
) -> List[int]:
    """Resolve `net.model[idx]` layer indices for Grad-CAM++ hooking.

    Always includes the active Detect head inputs (`head.f`) plus matching architecture-specific
    custom layers (DAA/DyC_C2f for SiED-YOLO; P2/BSSI/RFCBAM for SOD-YOLO; CHDWT/GLaM/LWGA for WaveMamba).
    """
    if target_layer_indices is not None:
        return sorted({int(i) for i in target_layer_indices})

    head = net.model[-1]
    head_f = list(head.f) if isinstance(head.f, (list, tuple)) else [int(head.f)]
    selected = list(head_f)

    if target_layer_types is None:
        lname = model_name.lower()
        if "sied" in lname:
            target_layer_types = ARCH_DEFAULT_TARGET_TYPES["sied_yolo"]
        elif "sod" in lname:
            target_layer_types = ARCH_DEFAULT_TARGET_TYPES["sod_yolo"]
        elif "wave" in lname or "mamba" in lname:
            target_layer_types = ARCH_DEFAULT_TARGET_TYPES["wavemamba_yolo"]
        else:
            target_layer_types = ()

    type_set = set(target_layer_types)
    if type_set:
        for idx, mod in enumerate(net.model[:-1]):
            if mod.__class__.__name__ in type_set and idx not in selected:
                selected.append(idx)

    return sorted(selected)


class CustomYoloXAIExplainer(YoloXAIExplainer):
    """Multi-Scale Grad-CAM++ & EigenCAM explainer supporting SiED-YOLO, SOD-YOLO, and WaveMamba-YOLO."""

    def __init__(
        self,
        weights_path: Optional[Union[Path, str]] = None,
        model_name: str = "custom_yolo",
        task: str = "detect",
        imgsz: int = 640,
        device: Optional[str] = None,
        target_layer_indices: Optional[Sequence[int]] = None,
        target_layer_types: Optional[Sequence[str]] = None,
        yolo_instance: Optional[YOLO] = None,
        class_names: Optional[Sequence[str]] = None,
    ):
        register_custom_modules()
        self.weights_path = Path(weights_path) if weights_path is not None else Path("in_memory")
        self.model_name = model_name
        self.task = task
        self.imgsz = int(imgsz)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if yolo_instance is not None:
            self.yolo = yolo_instance
        elif weights_path is not None:
            self.yolo = YOLO(str(self.weights_path))
        else:
            raise ValueError("Cần cung cấp `weights_path` hoặc `yolo_instance`.")

        self.net = self.yolo.model.to(self.device)
        self.net.eval()

        if class_names is not None:
            self.names: Dict[int, str] = {i: n for i, n in enumerate(class_names)}
        elif getattr(self.yolo, "names", None):
            self.names = dict(self.yolo.names)
        else:
            nc = int(getattr(self.net.model[-1], "nc", 7))
            self.names = {i: f"class_{i}" for i in range(nc)}
        self.num_classes = len(self.names)

        head = self.net.model[-1]
        self.head_f: List[int] = list(head.f) if isinstance(head.f, (list, tuple)) else [int(head.f)]
        self.target_indices: List[int] = resolve_custom_target_indices(
            self.net,
            model_name=self.model_name,
            target_layer_indices=target_layer_indices,
            target_layer_types=target_layer_types,
        )
        self.has_c2psa = any(m.__class__.__name__ == "C2PSA" for m in self.net.model)

    def explain_image(
        self,
        image_path: Path,
        conf_thr: float = 0.25,
        iou_nms: float = 0.6,
        max_detections: int = 1,
        gt_boxes_xyxy: Optional[List[np.ndarray]] = None,
        gt_class_names: Optional[List[str]] = None,
        gt_masks: Optional[List[Optional[np.ndarray]]] = None,
        fallback_top1: bool = False,
    ) -> List[XAIResult]:
        """Explain top detections individually using Multi-Scale Grad-CAM++ + EigenCAM on custom target layers."""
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

            with torch.no_grad():
                raw_out = self.net(x_base)
            preds_raw = _extract_yolo_preds_tensor(raw_out, self.num_classes, self.task)
            cls_scores_all = preds_raw[0, 4 : 4 + self.num_classes, :]
            max_scores_all, cls_ids_all = cls_scores_all.max(dim=0)

            cx_all, cy_all, w_all, h_all = preds_raw[0, 0], preds_raw[0, 1], preds_raw[0, 2], preds_raw[0, 3]
            boxes_all = torch.stack(
                [cx_all - w_all / 2.0, cy_all - h_all / 2.0, cx_all + w_all / 2.0, cy_all + h_all / 2.0],
                dim=1,
            )

            cand_idx = torch.where(max_scores_all >= conf_thr)[0]
            if len(cand_idx) == 0:
                if not fallback_top1:
                    return []
                best_idx = int(torch.argmax(max_scores_all).item())
                selected_anchors = torch.tensor([best_idx], device=self.device)
            else:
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

                acts: Dict[str, torch.Tensor] = {}
                hooks = []
                for idx in self.target_indices:
                    mod = self.net.model[idx]
                    key = f"model.{idx}:{mod.__class__.__name__}"

                    def _mk_hook(k: str):
                        def _h(_mod, _inp, out):
                            if isinstance(out, torch.Tensor):
                                out.retain_grad()
                                acts[k] = out
                        return _h

                    hooks.append(mod.register_forward_hook(_mk_hook(key)))

                x_in = x_base.clone().requires_grad_(True)
                out = self.net(x_in)
                for h in hooks:
                    h.remove()

                preds = _extract_yolo_preds_tensor(out, self.num_classes, self.task)
                target_prob = preds[0, 4 + det_cls, anchor_idx]
                target_score = torch.logit(target_prob.clamp(1e-6, 1.0 - 1e-6))

                self.net.zero_grad(set_to_none=True)
                target_score.backward()

                cams_and_w = []
                active_layers = []
                primary_act = None
                max_grad_e = -1.0
                for idx in self.target_indices:
                    mod = self.net.model[idx]
                    key = f"model.{idx}:{mod.__class__.__name__}"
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

                if primary_act is None:
                    first_key = next(iter(acts.keys()))
                    primary_act = acts[first_key]
                eig_640 = cv2.resize(
                    compute_eigencam(primary_act), (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR
                )
                heatmap_secondary = unpad_letterbox_heatmap(eig_640, orig_hw, pad_l, pad_t, unpad_w, unpad_h)
                feat_maps = extract_top_feature_maps(primary_act, top_k=4)

                box_orig = _xyxy_from_letterbox(det_box_640.detach().cpu().numpy(), ratio, pad_l, pad_t, orig_hw)
                diag = {
                    "anchor_idx": anchor_idx,
                    "primary_cam_check": check_heatmap_valid(heatmap_primary),
                    "secondary_cam_check": check_heatmap_valid(heatmap_secondary),
                    "target_indices": self.target_indices,
                    "device": str(self.device),
                }

                results.append(
                    XAIResult(
                        model_name=self.model_name,
                        family="custom_yolo",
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
                        target_layers=active_layers or list(acts.keys()),
                        gt_boxes_xyxy=gt_boxes_xyxy or [],
                        gt_class_names=gt_class_names or [],
                        gt_masks=gt_masks or [],
                        heatmap_secondary=heatmap_secondary,
                        method_secondary="EigenCAM (Active Custom Layer)",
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


def run_custom_xai_for_experiment(
    run_dir: Path,
    clean_root: Path,
    split: str = "test",
    num_samples: int = 3,
    max_detections_per_image: int = 1,
    conf_thr: float = 0.25,
    target_layer_types: Optional[Sequence[str]] = None,
    target_layer_indices: Optional[Sequence[int]] = None,
    out_dir: Optional[Path] = None,
    show: bool = True,
    device: Optional[str] = None,
) -> List[XAIResult]:
    """Run XAI for a trained custom YOLO run (SiED-YOLO / SOD-YOLO / WaveMamba-YOLO) matching `run_xai_for_experiment`."""
    register_custom_modules()
    run_dir = Path(run_dir)
    clean_root = Path(clean_root)
    meta, ckpt = _resolve_model_meta(run_dir)
    model_name, task = meta["model"], meta["task"]

    gt_json_path = get_split_coco_json(clean_root, split)
    img_dir = get_split_images_dir(clean_root, split)
    coco_gt = json.loads(gt_json_path.read_text(encoding="utf-8"))
    cats = sorted(coco_gt["categories"], key=lambda c: c["id"])
    cat_map = {c["id"]: c["name"] for c in cats}

    gt_by_img = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    explainer = CustomYoloXAIExplainer(
        weights_path=ckpt,
        model_name=model_name,
        task=task,
        device=device,
        target_layer_indices=target_layer_indices,
        target_layer_types=target_layer_types,
    )

    pred_json = run_dir / f"preds_{split}_coco.json"
    selected_imgs = _select_diverse_samples(
        coco_gt=coco_gt,
        pred_json=pred_json if pred_json.is_file() else None,
        num_samples=num_samples,
        conf_thr=conf_thr,
    )

    print("=" * 72)
    print(f"[XAI] Model: {model_name} | Task: {task} | Ckpt: {ckpt.name}")
    print(f"[XAI] Target layer indices: {explainer.target_indices}")
    print("=" * 72)

    all_results: List[XAIResult] = []
    for info in selected_imgs:
        im_path = img_dir / info["file_name"]
        h, w = int(info["height"]), int(info["width"])
        anns = gt_by_img.get(info["id"], [])

        gt_boxes = [
            np.array([a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]], dtype=np.float32)
            for a in anns
        ]
        gt_cls = [cat_map.get(a["category_id"], str(a["category_id"])) for a in anns]
        gt_masks = [_decode_coco_mask(a.get("segmentation"), h, w) for a in anns]

        res_list = explainer.explain_image(
            image_path=im_path,
            conf_thr=conf_thr,
            max_detections=max_detections_per_image,
            gt_boxes_xyxy=gt_boxes,
            gt_class_names=gt_cls,
            gt_masks=gt_masks,
        )
        for res in res_list:
            save_path = None
            if out_dir is not None:
                save_path = Path(out_dir) / model_name / f"{im_path.stem}__det{res.det_index}.png"
            render_xai_panel(res, out_path=save_path, show=show)
            all_results.append(res)

            p_chk = res.diagnostics.get("primary_cam_check", {})
            w_ok = res.diagnostics.get("weights_unchanged", False)
            print(
                f"  - {im_path.name} | {res.pred_class_name} ({res.pred_score:.3f}) | "
                f"PrimaryCAM={p_chk.get('valid')} (std={p_chk.get('std')}) | "
                f"WeightsOK={w_ok} | Layers={res.target_layers}"
            )

    return all_results
