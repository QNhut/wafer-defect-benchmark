import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import YOLOWorld

from src.eval.coco_evaluator import evaluate_coco_predictions
from src.eval.resolution_audit import evaluate_by_resolution_groups
from src.models.base_runner import (
    BaseModelRunner,
    build_ultralytics_aug_kwargs,
    is_clean_only_aug,
    ultralytics_no_albumentations,
)
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.io_coco_yolo import load_coco_json, prepare_ultralytics_yaml


class YoloWorldRunner(BaseModelRunner):
    """Runner cho họ Open-Vocabulary / Vision-Language (YOLO-World v2 trên Ultralytics)."""

    def _get_prompts(self):
        custom_prompts = self.model_cfg.get("text_prompts")
        if custom_prompts and len(custom_prompts) == len(self.base_cfg["class_names"]):
            return list(custom_prompts)
        return list(self.base_cfg["class_names"])

    def _load_model(self, weights_path: str) -> YOLOWorld:
        model = YOLOWorld(str(weights_path))
        model.set_classes(self._get_prompts())
        return model

    def train(self, clean_root: Path, train_root: Path) -> Path:
        # Tùy chọn đánh giá nhanh Zero-shot trước khi fine-tune để đối chứng khoa học
        if bool(self.model_cfg.get("eval_zeroshot_before_train", True)):
            zs_pred = self.run_dir / "preds_zeroshot_test_coco.json"
            self.predict_coco(Path(self.model_cfg["weights"]), clean_root, "test", zs_pred)
            gt_test = get_split_coco_json(clean_root, "test")
            zs_metrics = {
                "run_name": f"{self.run_dir.name}__zeroshot",
                "model": f"{self.model_cfg['name']}_zeroshot",
                "family": self.model_cfg["family"],
                "task": "detect",
                "aug": self.aug_cfg["name"],
                "seed": int(self.base_cfg.get("seed", 42)),
                "split": "test",
                "bbox": evaluate_coco_predictions(gt_test, zs_pred, iou_type="bbox"),
                "bbox_by_res": evaluate_by_resolution_groups(gt_test, zs_pred, iou_type="bbox"),
            }
            with open(self.run_dir / "metrics_zeroshot_test.json", "w", encoding="utf-8") as f:
                json.dump(zs_metrics, f, indent=2, ensure_ascii=False)
            print(
                f"[ZERO-SHOT TEST] bbox mAP50={zs_metrics['bbox']['mAP50']:.4f} | "
                f"mAP50:95={zs_metrics['bbox']['mAP50_95']:.4f}"
            )

        data_yaml = prepare_ultralytics_yaml(
            clean_root=clean_root,
            train_root=train_root,
            task="detect",
            class_names=self.base_cfg["class_names"],
            work_dir=self.run_dir,
        )
        aug_kwargs = build_ultralytics_aug_kwargs(self.aug_cfg)
        disable_alb = is_clean_only_aug(self.aug_cfg) or not bool(
            self.aug_cfg.get("online_aug", {}).get("ultralytics_albumentations", True)
        )

        model = self._load_model(self.model_cfg["weights"])
        with ultralytics_no_albumentations(disable_alb):
            model.train(
                data=str(data_yaml),
                epochs=int(self.model_cfg.get("epochs", 100)),
                imgsz=int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640))),
                batch=int(self.model_cfg.get("batch", 16)),
                lr0=float(self.model_cfg.get("lr0", 0.001)),
                optimizer=self.model_cfg.get("optimizer", "AdamW"),
                weight_decay=float(self.model_cfg.get("weight_decay", 0.0005)),
                warmup_epochs=float(self.model_cfg.get("warmup_epochs", 3.0)),
                cos_lr=bool(self.model_cfg.get("cos_lr", True)),
                cache=self.model_cfg.get("cache", False),
                patience=int(self.model_cfg.get("patience", 25)),
                workers=int(self.model_cfg.get("workers", 4)),
                seed=int(self.base_cfg.get("seed", 42)),
                project=str(self.run_dir),
                name="yoloworld_train",
                exist_ok=True,
                **aug_kwargs,
            )

        best_src = self.run_dir / "yoloworld_train" / "weights" / "best.pt"
        last_src = self.run_dir / "yoloworld_train" / "weights" / "last.pt"
        best_dst = self.run_dir / "weights" / "best.pt"
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, best_dst)
        if last_src.is_file():
            shutil.copy2(last_src, self.run_dir / "weights" / "last.pt")
        return best_dst

    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        imgsz = int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640)))
        ev_cfg = self.base_cfg.get("eval", {})
        coco_gt = load_coco_json(get_split_coco_json(clean_root, split))
        img_dir = get_split_images_dir(clean_root, split)
        model = self._load_model(str(weights_path))

        preds = []
        for info in tqdm(coco_gt["images"], desc=f"Predict {self.model_cfg['name']} ({split})"):
            res = model.predict(
                source=str(img_dir / info["file_name"]),
                imgsz=imgsz,
                conf=float(ev_cfg.get("conf_threshold", 0.001)),
                iou=float(ev_cfg.get("iou_nms", 0.6)),
                max_det=int(ev_cfg.get("max_det", 100)),
                verbose=False,
            )[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                preds.append({
                    "image_id": int(info["id"]),
                    "category_id": int(clss[i]) + 1,
                    "bbox": [
                        round(float(x1), 2),
                        round(float(y1), 2),
                        round(float(max(0.0, x2 - x1)), 2),
                        round(float(max(0.0, y2 - y1)), 2),
                    ],
                    "score": round(float(scores[i]), 5),
                })

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        return out_json

    def profile_efficiency(self, weights_path: Path) -> dict:
        imgsz = int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640)))
        model = self._load_model(str(weights_path))
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        size_mb = Path(weights_path).stat().st_size / (1024 ** 2)

        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(5):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        n_runs = 30
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return {
            "params_m": round(params_m, 3),
            "weights_mb": round(size_mb, 2),
            "fps": round(n_runs / max(dt, 1e-6), 2),
        }
