import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from ultralytics import RTDETR

from src.models.base_runner import (
    BaseModelRunner,
    build_ultralytics_aug_kwargs,
    is_clean_only_aug,
    ultralytics_no_albumentations,
)
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.io_coco_yolo import load_coco_json, prepare_ultralytics_yaml


class RtDetrRunner(BaseModelRunner):
    def train(self, clean_root: Path, train_root: Path) -> Path:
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
        deterministic = bool(self.model_cfg.get("deterministic", False))
        if not deterministic:
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True
            try:
                torch.use_deterministic_algorithms(False)
            except Exception:
                pass

        model = RTDETR(self.model_cfg["weights"])
        with ultralytics_no_albumentations(disable_alb):
            model.train(
                data=str(data_yaml),
                epochs=int(self.model_cfg.get("epochs", 80)),
                imgsz=int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640))),
                batch=int(self.model_cfg.get("batch", 16)),
                lr0=float(self.model_cfg.get("lr0", 0.0001)),
                optimizer=self.model_cfg.get("optimizer", "AdamW"),
                weight_decay=float(self.model_cfg.get("weight_decay", 0.001)),
                warmup_epochs=float(self.model_cfg.get("warmup_epochs", 5.0)),
                cos_lr=bool(self.model_cfg.get("cos_lr", True)),
                cache=self.model_cfg.get("cache", False),
                deterministic=deterministic,
                patience=int(self.model_cfg.get("patience", 20)),
                workers=int(self.model_cfg.get("workers", 4)),
                seed=int(self.base_cfg.get("seed", 42)),
                project=str(self.run_dir),
                name="rtdetr_train",
                exist_ok=True,
                **aug_kwargs,
            )

        best_src = self.run_dir / "rtdetr_train" / "weights" / "best.pt"
        last_src = self.run_dir / "rtdetr_train" / "weights" / "last.pt"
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
        model = RTDETR(str(weights_path))

        preds = []
        for info in tqdm(coco_gt["images"], desc=f"Predict {self.model_cfg['name']} ({split})"):
            res = model.predict(
                source=str(img_dir / info["file_name"]),
                imgsz=imgsz,
                conf=float(ev_cfg.get("conf_threshold", 0.001)),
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
                    "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(max(0.0, x2 - x1)), 2), round(float(max(0.0, y2 - y1)), 2)],
                    "score": round(float(scores[i]), 5),
                })

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        return out_json

    def profile_efficiency(self, weights_path: Path) -> dict:
        imgsz = int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640)))
        model = RTDETR(str(weights_path))
        params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
        size_mb = Path(weights_path).stat().st_size / (1024 ** 2)

        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(5):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 25
        for _ in range(n_runs):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        return {
            "params_m": round(params_m, 2),
            "size_mb": round(size_mb, 2),
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 1e-6), 1),
        }
