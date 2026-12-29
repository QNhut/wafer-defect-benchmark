"""High-level XAI runner for notebooks and audit scripts."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.visualize import _decode_coco_mask
from src.xai.core import XAIResult, render_xai_panel
from src.xai.rcnn_xai import RcnnXAIExplainer
from src.xai.rtdetr_xai import RtDetrXAIExplainer
from src.xai.yolo_xai import YoloXAIExplainer


def _resolve_model_meta(run_dir: Path) -> Tuple[dict, Path]:
    """Read model metadata and locate trained checkpoint (best.pt / best.pth) in run_dir."""
    run_dir = Path(run_dir)
    meta = {}
    for fname in ("metrics_test.json", "metrics_valid.json", "run_config.json"):
        p = run_dir / fname
        if p.is_file():
            meta = json.loads(p.read_text(encoding="utf-8"))
            break

    model_name = meta.get("model") or run_dir.name.split("__")[0]
    family = meta.get("family", "")
    task = meta.get("task", "")

    if not family:
        if "rfdetr" in model_name.lower():
            family = "rfdetr"
        elif "rtdetr" in model_name.lower():
            family = "rtdetr"
        elif "rcnn" in model_name.lower():
            family = "rcnn"
        else:
            family = "yolo"
    if not task:
        task = "segment" if ("seg" in model_name.lower() or "mask" in model_name.lower()) else "detect"

    ckpt = None
    for cand in (run_dir / "weights" / "best.pt", run_dir / "weights" / "best.pth"):
        if cand.is_file():
            ckpt = cand
            break
    if ckpt is None:
        raise FileNotFoundError(f"Không tìm thấy checkpoint best.pt / best.pth trong {run_dir / 'weights'}")

    return {"model": model_name, "family": family, "task": task}, ckpt


def _load_rcnn_cfg(model_name: str, repo_root: Path) -> dict:
    cfg_path = repo_root / "configs" / "models" / "rcnn" / f"{model_name}.yaml"
    if cfg_path.is_file():
        return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    arch = "maskrcnn_resnet50_fpn_v2" if "mask" in model_name.lower() else "fasterrcnn_resnet50_fpn_v2"
    return {
        "arch": arch,
        "min_size": 640,
        "max_size": 1024,
        "anchor_sizes": [[16], [32], [64], [128], [256]],
    }


def _select_diverse_samples(
    coco_gt: dict,
    pred_json: Optional[Path],
    num_samples: int = 3,
    conf_thr: float = 0.25,
) -> List[dict]:
    """Select diverse test images spanning distinct defect classes where the model has confident predictions."""
    gt_by_img = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    pred_max_conf: Dict[int, float] = {}
    if pred_json and pred_json.is_file():
        preds = json.loads(pred_json.read_text(encoding="utf-8"))
        for p in preds:
            iid = int(p["image_id"])
            sc = float(p.get("score", 0.0))
            if sc > pred_max_conf.get(iid, 0.0):
                pred_max_conf[iid] = sc

    # Group candidate images by primary GT class
    by_cat: Dict[int, List[dict]] = defaultdict(list)
    for info in coco_gt["images"]:
        anns = gt_by_img.get(info["id"], [])
        if not anns:
            continue
        if pred_max_conf and pred_max_conf.get(info["id"], 0.0) < conf_thr:
            continue
        primary_cat = int(anns[0]["category_id"])
        by_cat[primary_cat].append(info)

    # Sort each class's images by highest prediction confidence (or filename if no pred_json)
    for cid in by_cat:
        by_cat[cid].sort(
            key=lambda inf: (-pred_max_conf.get(inf["id"], 0.5), inf["file_name"])
        )

    selected: List[dict] = []
    used_ids = set()
    cat_order = sorted(by_cat.keys())
    idx_round = 0
    while len(selected) < num_samples and cat_order:
        added_any = False
        for cid in cat_order:
            if len(selected) >= num_samples:
                break
            cands = by_cat[cid]
            if idx_round < len(cands) and cands[idx_round]["id"] not in used_ids:
                selected.append(cands[idx_round])
                used_ids.add(cands[idx_round]["id"])
                added_any = True
        if not added_any:
            break
        idx_round += 1

    if not selected:
        selected = coco_gt["images"][:num_samples]
    return selected


def run_xai_for_experiment(
    run_dir: Path,
    clean_root: Path,
    split: str = "test",
    num_samples: int = 3,
    max_detections_per_image: int = 1,
    conf_thr: float = 0.25,
    out_dir: Optional[Path] = None,
    show: bool = True,
    device: Optional[str] = None,
) -> List[XAIResult]:
    """Run compatible XAI methods for a trained model run using its existing checkpoint and test split."""
    run_dir = Path(run_dir)
    clean_root = Path(clean_root)
    meta, ckpt = _resolve_model_meta(run_dir)
    model_name, family, task = meta["model"], meta["family"], meta["task"]

    gt_json_path = get_split_coco_json(clean_root, split)
    img_dir = get_split_images_dir(clean_root, split)
    coco_gt = json.loads(gt_json_path.read_text(encoding="utf-8"))
    cats = sorted(coco_gt["categories"], key=lambda c: c["id"])
    cat_map = {c["id"]: c["name"] for c in cats}
    class_names = [c["name"] for c in cats]

    gt_by_img = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    # Locate repo root for R-CNN YAML lookup
    repo_root = Path(__file__).resolve().parents[2]

    if family == "yolo":
        explainer = YoloXAIExplainer(weights_path=ckpt, model_name=model_name, task=task, device=device)
    elif family == "custom_yolo":
        from src.xai.custom_yolo_xai import CustomYoloXAIExplainer
        explainer = CustomYoloXAIExplainer(weights_path=ckpt, model_name=model_name, task=task, device=device)
    elif family == "rtdetr":
        explainer = RtDetrXAIExplainer(weights_path=ckpt, model_name=model_name, device=device)
    elif family == "rcnn":
        rcfg = _load_rcnn_cfg(model_name, repo_root)
        explainer = RcnnXAIExplainer(
            weights_path=ckpt,
            model_name=model_name,
            arch=rcfg.get("arch", "fasterrcnn_resnet50_fpn_v2"),
            task=task,
            class_names=class_names,
            min_size=int(rcfg.get("min_size", 640)),
            max_size=int(rcfg.get("max_size", 1024)),
            anchor_sizes=rcfg.get("anchor_sizes"),
            device=device,
        )
    elif family == "rfdetr":
        print(f"[SKIP XAI] {model_name}: family 'rfdetr' chưa bật XAI trong runner (chỉ chạy XAI cho YOLO/RT-DETR/R-CNN).")
        return []
    else:
        raise ValueError(f"Unsupported model family for XAI: {family}")

    pred_json = run_dir / f"preds_{split}_coco.json"
    selected_imgs = _select_diverse_samples(
        coco_gt=coco_gt,
        pred_json=pred_json if pred_json.is_file() else None,
        num_samples=num_samples,
        conf_thr=conf_thr,
    )

    print("=" * 72)
    print(f"[XAI] Model: {model_name} | Family: {family} | Task: {task} | Ckpt: {ckpt.name}")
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
            m_chk = res.diagnostics.get("mask_cam_check")
            m_str = f" | MaskCAM={m_chk.get('valid')} (std={m_chk.get('std')})" if m_chk else ""
            print(
                f"  - {im_path.name} | {res.pred_class_name} ({res.pred_score:.3f}) | "
                f"PrimaryCAM={p_chk.get('valid')} (std={p_chk.get('std')}){m_str} | "
                f"WeightsOK={w_ok} | Layers={res.target_layers}"
            )

    return all_results
