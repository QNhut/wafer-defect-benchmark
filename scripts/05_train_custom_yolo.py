"""CLI training & evaluation entry point for Custom YOLO models (SiED-YOLO, SOD-YOLO, WaveMamba-YOLO).

Mirrors `scripts/02_train.py` with default dataset mode `wafer_defect_capped_balanced`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.offline_builder import build_offline_augmented_dataset
from src.eval.coco_evaluator import evaluate_coco_predictions
from src.eval.resolution_audit import evaluate_by_resolution_groups
from src.models.custom_yolo import CustomYoloRunner, register_custom_modules
from src.utils.env_paths import find_clean_data_root, get_split_coco_json, resolve_work_roots
from src.utils.seed import seed_everything


def train_and_evaluate_custom_yolo(
    model_cfg_path: str | Path,
    aug_cfg_path: str | Path = "configs/aug/aug0_none.yaml",
    base_cfg_path: str | Path = "configs/base.yaml",
    data_root: str | None = None,
    dataset_hint: str = "wafer_defect_capped_balanced",
    aug_root: str | None = None,
    exp_root: str | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    patience: int | None = None,
    skip_eval: bool = False,
) -> Path:
    """Train and evaluate a custom YOLO architecture, returning the experiment `run_dir`."""
    register_custom_modules()

    with open(base_cfg_path, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(model_cfg_path, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    with open(aug_cfg_path, encoding="utf-8") as f:
        aug_cfg = yaml.safe_load(f)

    if epochs is not None:
        model_cfg["epochs"] = int(epochs)
    if batch is not None:
        model_cfg["batch"] = int(batch)
    if patience is not None:
        model_cfg["patience"] = int(patience)

    seed = int(base_cfg.get("seed", 42))
    seed_everything(seed)

    clean_root = find_clean_data_root(data_root, dataset_hint=dataset_hint)
    aug_dir, exp_dir = resolve_work_roots(aug_root=aug_root, exp_root=exp_root)

    if aug_cfg.get("use_offline_aug", False):
        train_root = aug_dir / aug_cfg["name"]
        if not (train_root / "annotations" / "instances_train.json").is_file():
            build_offline_augmented_dataset(clean_root, aug_cfg, train_root, seed=seed)
    else:
        train_root = clean_root

    imgsz = int(model_cfg.get("imgsz", base_cfg.get("imgsz", 640)))
    run_name = f"{model_cfg['name']}__{aug_cfg['name']}__{imgsz}__s{seed}"
    run_dir = exp_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    resolved_cfg = {
        "run_name": run_name,
        "dataset_mode": dataset_hint,
        "clean_root": str(clean_root),
        "train_root": str(train_root),
        "base": base_cfg,
        "model": model_cfg,
        "aug": aug_cfg,
    }
    with open(run_dir / "config_resolved.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=True)

    print(f"=== BẮT ĐẦU RUN (CUSTOM YOLO): {run_name} ===")
    print(f"Dataset    : {clean_root} (mode={dataset_hint})")
    print(f"Train data : {train_root}")
    print(f"Arch YAML  : {model_cfg.get('arch_yaml')}")
    print(f"Loss       : {model_cfg.get('loss_type', 'ciou')} (ratio={model_cfg.get('inner_iou_ratio', 'N/A')})")
    print(f"Output dir : {run_dir}")

    runner = CustomYoloRunner(model_cfg, aug_cfg, base_cfg, run_dir)
    best_weights = runner.train(clean_root=clean_root, train_root=train_root)
    print(f"[OK] Lưu checkpoint tốt nhất tại: {best_weights}")

    if not skip_eval:
        eff = runner.profile_efficiency(best_weights)
        for split in ("valid", "test"):
            u_eval = runner.evaluate_ultralytics(best_weights, clean_root, split=split)
            pred_json = run_dir / f"preds_{split}_coco.json"
            runner.predict_coco(best_weights, clean_root, split, pred_json)
            gt_json = get_split_coco_json(clean_root, split)

            metrics = {
                "run_name": run_name,
                "model": model_cfg["name"],
                "family": model_cfg["family"],
                "arch_family": model_cfg.get("arch_family", model_cfg["name"]),
                "task": model_cfg["task"],
                "aug": aug_cfg["name"],
                "dataset_mode": dataset_hint,
                "split": split,
                "efficiency": eff,
                "ultralytics": u_eval,
                "bbox": evaluate_coco_predictions(gt_json, pred_json, iou_type="bbox"),
                "bbox_by_res": evaluate_by_resolution_groups(gt_json, pred_json, iou_type="bbox"),
            }
            with open(run_dir / f"metrics_{split}.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            print(
                f"[{split.upper()}] P={u_eval['precision']:.4f} | R={u_eval['recall']:.4f} | "
                f"COCO mAP50={metrics['bbox']['mAP50']:.4f} | mAP50:95={metrics['bbox']['mAP50_95']:.4f} | "
                f"SEZ BURNT AP50={metrics['bbox']['per_class_AP50'].get('SEZ BURNT', 0):.4f} | "
                f"FPS={eff['fps']}"
            )

    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện & đánh giá SiED-YOLO / SOD-YOLO / WaveMamba-YOLO")
    parser.add_argument("--model", required=True, help="configs/models/custom_yolo/<model>.yaml")
    parser.add_argument("--aug", default="configs/aug/aug0_none.yaml", help="configs/aug/*.yaml")
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--data-root", default=None, help="Đường dẫn dataset (mặc định tự dò capped_balanced)")
    parser.add_argument("--dataset-hint", default="wafer_defect_capped_balanced")
    parser.add_argument("--aug-root", default=None)
    parser.add_argument("--exp-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    train_and_evaluate_custom_yolo(
        model_cfg_path=args.model,
        aug_cfg_path=args.aug,
        base_cfg_path=args.base,
        data_root=args.data_root,
        dataset_hint=args.dataset_hint,
        aug_root=args.aug_root,
        exp_root=args.exp_root,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        skip_eval=args.skip_eval,
    )


if __name__ == "__main__":
    main()
