import argparse
import json
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.offline_builder import build_offline_augmented_dataset
from src.eval.coco_evaluator import evaluate_coco_predictions
from src.eval.resolution_audit import evaluate_by_resolution_groups
from src.models import build_runner
from src.utils.env_paths import find_clean_data_root, get_split_coco_json, resolve_work_roots
from src.utils.seed import seed_everything


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện đa họ mô hình (YOLO, RT-DETR, Faster/Mask R-CNN)")
    parser.add_argument("--model", required=True, help="configs/models/<family>/<model>.yaml")
    parser.add_argument("--aug", default="configs/aug/aug0_none.yaml", help="configs/aug/*.yaml")
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--data-root", default=None, help="Đường dẫn wafer_defect_clean_v3")
    parser.add_argument("--aug-root", default=None, help="Thư mục chứa tập tăng cường")
    parser.add_argument("--exp-root", default=None, help="Thư mục lưu thí nghiệm")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch (tiện test nhanh)")
    parser.add_argument("--batch", type=int, default=None, help="Ghi đè batch size")
    parser.add_argument("--patience", type=int, default=None, help="Ghi đè số epoch early stopping (patience)")
    parser.add_argument("--seed", type=int, default=None, help="Ghi đè random seed (mặc định lấy từ configs/base.yaml)")
    parser.add_argument("--stage-name", default=None, help="Ghi đè tên mốc dữ liệu trong run_name & metrics (vd: clean, aug1_geo_light)")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    with open(args.base, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(args.model, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    with open(args.aug, encoding="utf-8") as f:
        aug_cfg = yaml.safe_load(f)

    if args.epochs is not None:
        model_cfg["epochs"] = args.epochs
    if args.batch is not None:
        model_cfg["batch"] = args.batch
    if args.patience is not None:
        model_cfg["patience"] = args.patience
    if args.seed is not None:
        base_cfg["seed"] = int(args.seed)
    if args.stage_name:
        aug_cfg["name"] = str(args.stage_name).strip()

    seed = int(base_cfg.get("seed", 42))
    seed_everything(seed)

    clean_root = find_clean_data_root(args.data_root)
    aug_root, exp_root = resolve_work_roots(aug_root=args.aug_root, exp_root=args.exp_root)

    if aug_cfg.get("use_offline_aug", False):
        train_root = aug_root / aug_cfg["name"]
        if not (train_root / "annotations" / "instances_train.json").is_file():
            build_offline_augmented_dataset(clean_root, aug_cfg, train_root, seed=seed)
    else:
        train_root = clean_root

    imgsz = int(model_cfg.get("imgsz", base_cfg.get("imgsz", 640)))
    run_name = f"{model_cfg['name']}__{aug_cfg['name']}__{imgsz}__s{seed}"
    run_dir = exp_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        "run_name": run_name,
        "clean_root": str(clean_root),
        "train_root": str(train_root),
        "base": base_cfg,
        "model": model_cfg,
        "aug": aug_cfg,
    }
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=True)

    print(f"=== BẮT ĐẦU RUN: {run_name} ===")
    print(f"Clean data : {clean_root}")
    print(f"Train data : {train_root}")
    print(f"Output dir : {run_dir}")

    runner = build_runner(model_cfg, aug_cfg, base_cfg, run_dir)
    best_weights = runner.train(clean_root=clean_root, train_root=train_root)
    print(f"[OK] Lưu checkpoint tốt nhất tại: {best_weights}")

    if not args.skip_eval:
        eff = runner.profile_efficiency(best_weights)
        for split in ["valid", "test"]:
            pred_json = run_dir / f"preds_{split}_coco.json"
            runner.predict_coco(best_weights, clean_root, split, pred_json)
            gt_json = get_split_coco_json(clean_root, split)

            metrics = {
                "run_name": run_name,
                "model": model_cfg["name"],
                "family": model_cfg["family"],
                "task": model_cfg["task"],
                "aug": aug_cfg["name"],
                "seed": seed,
                "split": split,
                "efficiency": eff,
                "bbox": evaluate_coco_predictions(gt_json, pred_json, iou_type="bbox"),
                "bbox_by_res": evaluate_by_resolution_groups(gt_json, pred_json, iou_type="bbox"),
            }
            if model_cfg["task"] == "segment":
                metrics["segm"] = evaluate_coco_predictions(gt_json, pred_json, iou_type="segm")
                metrics["segm_by_res"] = evaluate_by_resolution_groups(gt_json, pred_json, iou_type="segm")

            with open(run_dir / f"metrics_{split}.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            segm_msg = ""
            if "segm" in metrics and metrics["segm"]:
                segm_msg = (
                    f" | segm mAP50={metrics['segm']['mAP50']:.4f}"
                    f" | segm mAP50:95={metrics['segm']['mAP50_95']:.4f}"
                )
            print(
                f"[{split.upper()}] bbox mAP50={metrics['bbox']['mAP50']:.4f} | "
                f"mAP50:95={metrics['bbox']['mAP50_95']:.4f}{segm_msg} | "
                f"SEZ BURNT AP50={metrics['bbox']['per_class_AP50'].get('SEZ BURNT', 0):.4f} | "
                f"FPS={eff['fps']}"
            )


if __name__ == "__main__":
    main()
