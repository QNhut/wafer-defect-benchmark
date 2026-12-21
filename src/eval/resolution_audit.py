from pathlib import Path
from src.eval.coco_evaluator import evaluate_coco_predictions
from src.utils.io_coco_yolo import load_coco_json


def evaluate_by_resolution_groups(
    gt_json: Path,
    pred_json: Path,
    iou_type: str = "bbox",
) -> dict:
    """Tách điểm riêng giữa nhóm 224x224 và nhóm >224 để kiểm chứng chống shortcut PARTICLE."""
    coco_gt = load_coco_json(gt_json)
    ids_224 = [im["id"] for im in coco_gt["images"] if im["width"] == 224 and im["height"] == 224]
    ids_high = [im["id"] for im in coco_gt["images"] if not (im["width"] == 224 and im["height"] == 224)]

    out = {}
    if ids_224:
        out["res_224x224"] = evaluate_coco_predictions(gt_json, pred_json, iou_type=iou_type, img_ids=ids_224)
    if ids_high:
        out["res_gt_224"] = evaluate_coco_predictions(gt_json, pred_json, iou_type=iou_type, img_ids=ids_high)
    return out
