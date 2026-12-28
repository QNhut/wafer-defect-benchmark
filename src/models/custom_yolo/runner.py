"""CustomYoloRunner: trains, evaluates, and profiles SiED-YOLO, SOD-YOLO, and WaveMamba-YOLO.

Inherits from `YoloRunner` (`BaseModelRunner`) so checkpoint layout (`weights/best.pt`, `weights/last.pt`),
COCO prediction JSONs, resolution audits, and experiment metadata are 100% identical to existing models.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

from src.models.base_runner import (
    build_ultralytics_aug_kwargs,
    is_clean_only_aug,
    ultralytics_no_albumentations,
)
from src.models.custom_yolo.losses import attach_custom_loss
from src.models.custom_yolo.registry import register_custom_modules
from src.models.yolo_runner import YoloRunner
from src.utils.io_coco_yolo import prepare_ultralytics_yaml


def _transfer_compatible_weights(model: YOLO, pretrained_path: str) -> int:
    """Optionally transfer shape-compatible weights from a base YOLO checkpoint (e.g., yolov8n.pt / yolo11n.pt)."""
    try:
        src_yolo = YOLO(pretrained_path)
        src_sd = src_yolo.model.state_dict()
        dst_sd = model.model.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        if matched:
            dst_sd.update(matched)
            model.model.load_state_dict(dst_sd, strict=False)
        return len(matched)
    except Exception as exc:
        print(f"[INFO] Bỏ qua chuyển trọng số từ '{pretrained_path}' (train từ đầu): {exc}")
        return 0


def _reattach_loss_callback(trainer, loss_type: Optional[str], inner_ratio: Optional[float]) -> None:
    model = getattr(trainer, "model", None)
    if isinstance(model, torch.nn.Module):
        attach_custom_loss(model, loss_type=loss_type, inner_iou_ratio=inner_ratio)


class CustomYoloRunner(YoloRunner):
    """Runner for custom YAML-defined YOLO architectures with custom losses."""

    def __init__(self, model_cfg: dict, aug_cfg: dict, base_cfg: dict, run_dir: Path):
        register_custom_modules()
        super().__init__(model_cfg, aug_cfg, base_cfg, run_dir)

    def _build_model(self) -> YOLO:
        register_custom_modules()
        arch_yaml = self.model_cfg.get("arch_yaml") or self.model_cfg["weights"]
        task = self.model_cfg.get("task", "detect")
        model = YOLO(str(arch_yaml), task=task)

        pretrained = self.model_cfg.get("pretrained_weights")
        if pretrained:
            n_loaded = _transfer_compatible_weights(model, str(pretrained))
            print(f"[INFO] Đã nạp {n_loaded} tensor tương thích từ {pretrained}.")

        loss_type = self.model_cfg.get("loss_type")
        inner_ratio = self.model_cfg.get("inner_iou_ratio")
        attach_custom_loss(model.model, loss_type=loss_type, inner_iou_ratio=inner_ratio)

        # Ensure custom loss remains attached inside Ultralytics DetectionTrainer (after setup_model)
        from functools import partial
        model.add_callback(
            "on_train_start",
            partial(_reattach_loss_callback, loss_type=loss_type, inner_ratio=inner_ratio),
        )
        return model

    def train(self, clean_root: Path, train_root: Path) -> Path:
        register_custom_modules()
        task = self.model_cfg.get("task", "detect")
        data_yaml = prepare_ultralytics_yaml(
            clean_root=clean_root,
            train_root=train_root,
            task=task,
            class_names=self.base_cfg["class_names"],
            work_dir=self.run_dir,
        )
        aug_kwargs = build_ultralytics_aug_kwargs(self.aug_cfg)
        disable_alb = is_clean_only_aug(self.aug_cfg) or not bool(
            self.aug_cfg.get("online_aug", {}).get("ultralytics_albumentations", True)
        )

        train_kwargs = dict(
            data=str(data_yaml),
            epochs=int(self.model_cfg.get("epochs", 150)),
            imgsz=int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640))),
            batch=int(self.model_cfg.get("batch", 32)),
            lr0=float(self.model_cfg.get("lr0", 0.0015)),
            optimizer=self.model_cfg.get("optimizer", "AdamW"),
            weight_decay=float(self.model_cfg.get("weight_decay", 0.0005)),
            warmup_epochs=float(self.model_cfg.get("warmup_epochs", 3.0)),
            cos_lr=bool(self.model_cfg.get("cos_lr", True)),
            cache=self.model_cfg.get("cache", False),
            patience=int(self.model_cfg.get("patience", 30)),
            workers=int(self.model_cfg.get("workers", 4)),
            seed=int(self.base_cfg.get("seed", 42)),
            project=str(self.run_dir),
            name="ultralytics_train",
            exist_ok=True,
            pretrained=False,
            device=self.model_cfg.get("device", 0 if torch.cuda.is_available() else "cpu"),
            **aug_kwargs,
        )

        model = self._build_model()
        with ultralytics_no_albumentations(disable_alb):
            model.train(**train_kwargs)

        best_src = self.run_dir / "ultralytics_train" / "weights" / "best.pt"
        last_src = self.run_dir / "ultralytics_train" / "weights" / "last.pt"
        best_dst = self.run_dir / "weights" / "best.pt"
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, best_dst)
        if last_src.is_file():
            shutil.copy2(last_src, self.run_dir / "weights" / "last.pt")
        return best_dst

    def evaluate_ultralytics(self, weights_path: Path, clean_root: Path, split: str = "test") -> dict:
        """Run Ultralytics native validation (Precision, Recall, mAP50, mAP50-95, PR curve, Confusion Matrix)."""
        register_custom_modules()
        task = self.model_cfg.get("task", "detect")
        imgsz = int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640)))
        data_yaml = prepare_ultralytics_yaml(
            clean_root=clean_root,
            train_root=clean_root,
            task=task,
            class_names=self.base_cfg["class_names"],
            work_dir=self.run_dir,
        )
        u_split = "val" if split in ("val", "valid") else "test"
        model = YOLO(str(weights_path))
        val_res = model.val(
            data=str(data_yaml),
            split=u_split,
            imgsz=imgsz,
            plots=True,
            project=str(self.run_dir),
            name=f"ultralytics_eval_{split}",
            exist_ok=True,
            verbose=False,
        )
        box = val_res.box
        per_class_ap50 = {}
        names = model.names
        if hasattr(box, "ap50") and box.ap50 is not None:
            for idx, ap_val in enumerate(box.ap50):
                per_class_ap50[names.get(idx, str(idx))] = round(float(ap_val), 4)
        return {
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "mAP50": round(float(box.map50), 4),
            "mAP50_95": round(float(box.map), 4),
            "per_class_AP50": per_class_ap50,
            "eval_dir": str(self.run_dir / f"ultralytics_eval_{split}"),
        }

    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        register_custom_modules()
        return super().predict_coco(weights_path, clean_root, split, out_json)

    def profile_efficiency(self, weights_path: Path) -> dict:
        register_custom_modules()
        return super().profile_efficiency(weights_path)
