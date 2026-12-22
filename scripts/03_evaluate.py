import argparse
import json
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.coco_evaluator import evaluate_coco_predictions
from src.eval.resolution_audit import evaluate_by_resolution_groups
from src.models import build_runner
from src.utils.env_paths import find_clean_data_root, get_split_coco_json


def main():
    parser = argparse.ArgumentParser(description="Chấm điểm chuẩn COCO cho 1 run đã huấn luyện")
    parser.add_argument("--run", required=True, help="Thư mục thí nghiệm experiments/<run_name>")
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--data-root", default=None, help="Đường dẫn wafer_defect_clean_v3")
    parser.add_argument("--repredict", action="store_true", help="Chạy lại suy luận dù đã có preds JSON")
    args = parser.parse_args()

    run_dir = Path(args.run).resolve()
    with open(run_dir / "config_resolved.yaml", encoding="utf-8") as f:
        rcfg = yaml.safe_load(f)

    clean_root = find_clean_data_root(args.data_root or rcfg.get("clean_root"))
    model_cfg, aug_cfg, base_cfg = rcfg["model"], rcfg["aug"], rcfg["base"]

    runner = build_runner(model_cfg, aug_cfg, base_cfg, run_dir)
    w_candidates = list((run_dir / "weights").glob("best.*"))
    if not w_candidates:
        raise FileNotFoundError(f"Không thấy checkpoint best.* trong {run_dir / 'weights'}")
    weights_path = w_candidates[0]

    pred_json = run_dir / f"preds_{args.split}_coco.json"
    if args.repredict or not pred_json.is_file():
        runner.predict_coco(weights_path, clean_root, args.split, pred_json)

    gt_json = get_split_coco_json(clean_root, args.split)
    eff = runner.profile_efficiency(weights_path)
    metrics = {
        "run_name": rcfg["run_name"],
        "model": model_cfg["name"],
        "family": model_cfg["family"],
        "task": model_cfg["task"],
        "aug": aug_cfg["name"],
        "split": args.split,
        "efficiency": eff,
        "bbox": evaluate_coco_predictions(gt_json, pred_json, iou_type="bbox"),
        "bbox_by_res": evaluate_by_resolution_groups(gt_json, pred_json, iou_type="bbox"),
    }
    if model_cfg["task"] == "segment":
        metrics["segm"] = evaluate_coco_predictions(gt_json, pred_json, iou_type="segm")
        metrics["segm_by_res"] = evaluate_by_resolution_groups(gt_json, pred_json, iou_type="segm")

    out_path = run_dir / f"metrics_{args.split}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"[OK] Đã lưu kết quả tại: {out_path}")


if __name__ == "__main__":
    main()
