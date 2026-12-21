import contextlib
import io
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_coco_predictions(
    gt_json: Path,
    pred_json: Path,
    iou_type: str = "bbox",
    img_ids: Optional[List[int]] = None,
) -> dict:
    """Chấm điểm thống nhất bằng pycocotools cho mọi họ mô hình (overall + per-class AP)."""
    with open(pred_json, encoding="utf-8") as f:
        preds = json.load(f)

    coco_gt = COCO(str(gt_json))
    if not preds:
        return {"mAP50_95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "AR100": 0.0, "per_class_AP50": {}, "per_class_AP50_95": {}}

    if iou_type == "segm" and not any("segmentation" in p for p in preds):
        return {}

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = ev.stats
    precisions = ev.eval["precision"]  # [T, R, K, A, M]
    cat_ids = coco_gt.getCatIds()
    cats = coco_gt.loadCats(cat_ids)

    per_cls_50, per_cls_50_95 = {}, {}
    for k, cat in enumerate(cats):
        p_all = precisions[:, :, k, 0, -1]
        p_all = p_all[p_all > -1]
        per_cls_50_95[cat["name"]] = round(float(np.mean(p_all)) if p_all.size else 0.0, 4)

        p_50 = precisions[0, :, k, 0, -1]
        p_50 = p_50[p_50 > -1]
        per_cls_50[cat["name"]] = round(float(np.mean(p_50)) if p_50.size else 0.0, 4)

    return {
        "mAP50_95": round(float(stats[0]), 4),
        "mAP50": round(float(stats[1]), 4),
        "mAP75": round(float(stats[2]), 4),
        "AR100": round(float(stats[8]), 4),
        "per_class_AP50": per_cls_50,
        "per_class_AP50_95": per_cls_50_95,
    }
