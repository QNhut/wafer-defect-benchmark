"""CustomYoloRunner: trains, evaluates, and profiles SiED-YOLO, SOD-YOLO, and WaveMamba-YOLO.

Inherits from `YoloRunner` (`BaseModelRunner`) so checkpoint layout (`weights/best.pt`, `weights/last.pt`),
COCO prediction JSONs, resolution audits, and experiment metadata are 100% identical to existing models.
"""

from __future__ import annotations

from copy import deepcopy
from functools import partial
import shutil
from pathlib import Path
from typing import Dict, Optional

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

# Semantic backbone layer mappings from COCO-pretrained base YOLO -> custom architectures
_STAGE_LAYER_MAPS: Dict[str, Dict[int, int]] = {
    # yolov8n.pt (0..9) -> sied_yolo.yaml (DAA inserted at 3, 6, 9, 12)
    "sied_yolo": {
        0: 0, 1: 1, 2: 2, 3: 4, 4: 5, 5: 7, 6: 8, 7: 10, 8: 11, 9: 13,
        16: 20, 19: 23,
    },
    # yolov8n.pt (0..9) -> sod_yolo.yaml (backbone 0..9 aligned 1-to-1 with yolov8n)
    "sod_yolo": {i: i for i in range(10)},
    # yolo11n.pt (0..10) -> wavemamba_yolo.yaml (CHDWT at 1,3,6,9; LWGA at 5,8)
    "wavemamba_yolo": {
        0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 9, 8: 10, 9: 11, 10: 12,
    },
}


def transfer_pretrained_backbone(
    target_net: torch.nn.Module,
    pretrained_path: str,
    arch_family: str = "",
) -> int:
    """Transfer COCO-pretrained backbone/neck weights into a custom YOLO model using semantic stage mapping.

    Supports both direct layer-to-layer transfer (Conv, C2f, C3k2, SPPF, C2PSA) and mapping
    pretrained strided `Conv` (conv + bn) directly into `CHDWT.strided_branch` for WaveMamba-YOLO.
    """
    try:
        src_yolo = YOLO(str(pretrained_path))
        src_sd = src_yolo.model.state_dict()
        dst_sd = target_net.state_dict()
        matched: Dict[str, torch.Tensor] = {}

        layer_map = _STAGE_LAYER_MAPS.get(arch_family.lower(), {})
        if layer_map:
            for src_idx, dst_idx in layer_map.items():
                src_prefix = f"model.{src_idx}."
                dst_prefix = f"model.{dst_idx}."
                for k, v in src_sd.items():
                    if not k.startswith(src_prefix):
                        continue
                    suffix = k[len(src_prefix):]
                    # Direct match (Conv->Conv, C2f->C2f, C3k2->C3k2, SPPF->SPPF, C2PSA->C2PSA)
                    dst_k = dst_prefix + suffix
                    if dst_k in dst_sd and dst_sd[dst_k].shape == v.shape:
                        matched[dst_k] = v.to(device=dst_sd[dst_k].device, dtype=dst_sd[dst_k].dtype)
                        continue
                    # Special case: pretrained Conv(3x3, s=2) -> CHDWT.strided_branch (0=conv, 1=bn)
                    if suffix.startswith("conv."):
                        chdwt_k = dst_prefix + "strided_branch.0." + suffix[len("conv."):]
                        if chdwt_k in dst_sd and dst_sd[chdwt_k].shape == v.shape:
                            matched[chdwt_k] = v.to(device=dst_sd[chdwt_k].device, dtype=dst_sd[chdwt_k].dtype)
                    elif suffix.startswith("bn."):
                        chdwt_k = dst_prefix + "strided_branch.1." + suffix[len("bn."):]
                        if chdwt_k in dst_sd and dst_sd[chdwt_k].shape == v.shape:
                            matched[chdwt_k] = v.to(device=dst_sd[chdwt_k].device, dtype=dst_sd[chdwt_k].dtype)
        else:
            for k, v in src_sd.items():
                if k in dst_sd and dst_sd[k].shape == v.shape:
                    matched[k] = v.to(device=dst_sd[k].device, dtype=dst_sd[k].dtype)

        if matched:
            dst_sd.update(matched)
            target_net.load_state_dict(dst_sd, strict=False)
        print(
            f"[PRETRAINED] Đã chuyển {len(matched)}/{len(dst_sd)} tensor từ '{pretrained_path}' "
            f"vào '{arch_family or 'custom_yolo'}'."
        )
        return len(matched)
    except Exception as exc:
        print(f"[INFO] Bỏ qua chuyển trọng số từ '{pretrained_path}' (train từ đầu): {exc}")
        return 0


def _on_train_start_callback(
    trainer,
    loss_type: Optional[str],
    inner_ratio: Optional[float],
    pretrained_weights: Optional[str],
    arch_family: str,
) -> None:
    """Attach custom loss and transfer COCO-pretrained backbone weights AFTER Ultralytics setup_model()."""
    model = getattr(trainer, "model", None)
    if not isinstance(model, torch.nn.Module):
        return
    if pretrained_weights:
        transfer_pretrained_backbone(model, pretrained_weights, arch_family=arch_family)
        # Keep EMA weights synchronized with newly transferred pretrained backbone
        ema = getattr(trainer, "ema", None)
        if ema is not None and hasattr(ema, "ema") and isinstance(ema.ema, torch.nn.Module):
            ema.ema.load_state_dict(deepcopy(model.state_dict()), strict=False)
    attach_custom_loss(model, loss_type=loss_type, inner_iou_ratio=inner_ratio)


class CustomYoloRunner(YoloRunner):
    """Runner for custom YAML-defined YOLO architectures with custom losses & COCO backbone transfer."""

    def __init__(self, model_cfg: dict, aug_cfg: dict, base_cfg: dict, run_dir: Path):
        register_custom_modules()
        super().__init__(model_cfg, aug_cfg, base_cfg, run_dir)

    def _build_model(self) -> YOLO:
        register_custom_modules()
        arch_yaml = self.model_cfg.get("arch_yaml") or self.model_cfg["weights"]
        task = self.model_cfg.get("task", "detect")
        model = YOLO(str(arch_yaml), task=task)

        pretrained = self.model_cfg.get("pretrained_weights")
        arch_family = str(self.model_cfg.get("arch_family", ""))
        loss_type = self.model_cfg.get("loss_type")
        inner_ratio = self.model_cfg.get("inner_iou_ratio")

        attach_custom_loss(model.model, loss_type=loss_type, inner_iou_ratio=inner_ratio)

        # Apply BOTH pretrained transfer and custom loss inside on_train_start (after Ultralytics 8.4+ setup_model)
        model.add_callback(
            "on_train_start",
            partial(
                _on_train_start_callback,
                loss_type=loss_type,
                inner_ratio=inner_ratio,
                pretrained_weights=str(pretrained) if pretrained else None,
                arch_family=arch_family,
            ),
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
            lr0=float(self.model_cfg.get("lr0", 0.001)),
            optimizer=self.model_cfg.get("optimizer", "AdamW"),
            weight_decay=float(self.model_cfg.get("weight_decay", 0.0005)),
            warmup_epochs=float(self.model_cfg.get("warmup_epochs", 5.0)),
            cos_lr=bool(self.model_cfg.get("cos_lr", True)),
            cache=self.model_cfg.get("cache", False),
            patience=int(self.model_cfg.get("patience", 40)),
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
