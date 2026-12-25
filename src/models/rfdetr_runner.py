import gc
import inspect
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

from src.models.base_runner import BaseModelRunner
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.io_coco_yolo import load_coco_json


def _encode_binary_mask_rle(bin_mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(bin_mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def _safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _prepare_rfdetr_coco_dir(clean_root: Path, train_root: Path, work_dir: Path) -> Path:
    """Tạo cấu trúc thư mục COCO chuẩn Roboflow cho RF-DETR (train/valid/test với _annotations.coco.json + symlink ảnh)."""
    ds_dir = work_dir / "rfdetr_dataset"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)

    split_roots = {
        "train": train_root,
        "valid": clean_root,
        "test": clean_root,
    }
    for sp, root in split_roots.items():
        sp_dir = ds_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        src_img_dir = get_split_images_dir(root, sp)
        src_json = get_split_coco_json(root, sp)

        coco = load_coco_json(src_json)
        # Chuẩn hóa category_id về 0..(K-1) liên tục theo chuẩn Roboflow COCO của RF-DETR
        # để tránh lỗi out-of-bounds (target == num_classes) ở classification head
        orig_cats = sorted(coco.get("categories", []), key=lambda c: int(c["id"]))
        old_to_new = {int(c["id"]): idx for idx, c in enumerate(orig_cats)}
        new_cats = [
            {
                "id": idx,
                "name": c["name"],
                "supercategory": c.get("supercategory") or "wafer_defect",
            }
            for idx, c in enumerate(orig_cats)
        ]
        new_anns = []
        for a in coco.get("annotations", []):
            cid = int(a["category_id"])
            if cid not in old_to_new:
                continue
            a_copy = dict(a)
            a_copy["category_id"] = old_to_new[cid]
            a_copy.setdefault("iscrowd", 0)
            new_anns.append(a_copy)

        coco["categories"] = new_cats
        coco["annotations"] = new_anns
        with open(sp_dir / "_annotations.coco.json", "w", encoding="utf-8") as f:
            json.dump(coco, f, ensure_ascii=False)

        for info in coco.get("images", []):
            src_im = src_img_dir / info["file_name"]
            if src_im.is_file():
                _safe_symlink(src_im, sp_dir / info["file_name"])

    return ds_dir


def _build_rfdetr_model(
    arch: str = "RFDETRSegLarge",
    weights_path: str = None,
    num_classes: int = None,
):
    try:
        import rfdetr
    except ImportError as exc:
        raise ImportError(
            "Chưa cài thư viện `rfdetr`. Hãy chạy: pip install -q rfdetr supervision"
        ) from exc

    cls = getattr(rfdetr, arch, None)
    if cls is None:
        raise ValueError(f"Không tìm thấy kiến trúc {arch} trong gói `rfdetr`.")

    init_kwargs = {}
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    if weights_path:
        if "pretrain_weights" in sig.parameters or has_var_kw:
            init_kwargs["pretrain_weights"] = str(weights_path)
        elif "weights" in sig.parameters:
            init_kwargs["weights"] = str(weights_path)
        if num_classes is not None and ("num_classes" in sig.parameters or has_var_kw):
            init_kwargs["num_classes"] = int(num_classes)

    return cls(**init_kwargs)


def _parse_rfdetr_log_to_history(out_dir: Path, history_path: Path) -> None:
    log_file = out_dir / "log.txt"
    if not log_file.is_file():
        return
    history = []
    for line in log_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ep = int(row.get("epoch", len(history))) + 1
        entry = {"epoch": ep}
        if "train_loss" in row:
            entry["train_loss"] = round(float(row["train_loss"]), 4)
        bbox_eval = row.get("test_coco_eval_bbox") or row.get("ema_test_coco_eval_bbox")
        if isinstance(bbox_eval, list) and len(bbox_eval) >= 2:
            entry["val_mAP50_95"] = round(float(bbox_eval[0]), 4)
            entry["val_mAP50"] = round(float(bbox_eval[1]), 4)
        segm_eval = row.get("test_coco_eval_masks") or row.get("ema_test_coco_eval_masks")
        if isinstance(segm_eval, list) and len(segm_eval) >= 2:
            entry["val_segm_mAP50_95"] = round(float(segm_eval[0]), 4)
            entry["val_segm_mAP50"] = round(float(segm_eval[1]), 4)
        history.append(entry)

    if history:
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


class RfDetrRunner(BaseModelRunner):
    def train(self, clean_root: Path, train_root: Path) -> Path:
        arch = self.model_cfg.get("arch", "RFDETRSegLarge")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass

        ds_dir = _prepare_rfdetr_coco_dir(clean_root, train_root, self.run_dir)
        out_dir = self.run_dir / "rfdetr_train"
        out_dir.mkdir(parents=True, exist_ok=True)

        model = _build_rfdetr_model(arch=arch)

        desired_kwargs = {
            "dataset_dir": str(ds_dir),
            "output_dir": str(out_dir),
            "epochs": int(self.model_cfg.get("epochs", 40)),
            "batch_size": int(self.model_cfg.get("batch", 2)),
            "grad_accum_steps": int(self.model_cfg.get("grad_accum_steps", 8)),
            "lr": float(self.model_cfg.get("lr", 1e-4)),
            "lr_encoder": float(self.model_cfg.get("lr_encoder", 1.5e-4)),
            "weight_decay": float(self.model_cfg.get("weight_decay", 1e-4)),
            "warmup_epochs": float(self.model_cfg.get("warmup_epochs", 2.0)),
            "gradient_checkpointing": bool(self.model_cfg.get("gradient_checkpointing", True)),
            "multi_scale": bool(self.model_cfg.get("multi_scale", False)),
            "checkpoint_interval": int(self.model_cfg.get("checkpoint_interval", 999)),
            "early_stopping": True,
            "early_stopping_patience": int(self.model_cfg.get("patience", 10)),
            "num_workers": int(self.model_cfg.get("workers", 2)),
            "tensorboard": False,
            "wandb": False,
        }
        if torch.cuda.is_available():
            desired_kwargs["device"] = "cuda:0"
        if self.model_cfg.get("resolution"):
            desired_kwargs["resolution"] = int(self.model_cfg["resolution"])

        # Lọc chặt theo Pydantic SegmentationTrainConfig / TrainConfig (rfdetr cấm extra fields!)
        allowed_fields = None
        try:
            from rfdetr import config as rf_cfg_mod
            cfg_cls = (
                getattr(rf_cfg_mod, "SegmentationTrainConfig", None)
                if self.model_cfg.get("task") == "segment"
                else getattr(rf_cfg_mod, "TrainConfig", None)
            ) or getattr(rf_cfg_mod, "TrainConfig", None)
            if cfg_cls is not None:
                fields = getattr(cfg_cls, "model_fields", None) or getattr(cfg_cls, "__fields__", None)
                if fields:
                    allowed_fields = set(fields.keys())
        except Exception:
            allowed_fields = None

        if allowed_fields is not None:
            dropped = sorted(k for k in desired_kwargs if k not in allowed_fields)
            if dropped:
                print(f"[RF-DETR] Bỏ qua tham số không có trong TrainConfig: {dropped}")
            train_kwargs = {k: v for k, v in desired_kwargs.items() if k in allowed_fields}
        else:
            sig = inspect.signature(model.train)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            train_kwargs = desired_kwargs if has_var_kw else {k: v for k, v in desired_kwargs.items() if k in sig.parameters}

        try:
            model.train(**train_kwargs)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if ds_dir.exists():
                shutil.rmtree(ds_dir, ignore_errors=True)

        _parse_rfdetr_log_to_history(out_dir, self.run_dir / "train_history.json")

        # Tìm checkpoint tốt nhất do RF-DETR xuất ra
        best_candidates = [
            out_dir / "checkpoint_best_total.pth",
            out_dir / "checkpoint_best_ema.pth",
            out_dir / "checkpoint_best_regular.pth",
            out_dir / "checkpoint.pth",
        ]
        best_src = next((p for p in best_candidates if p.is_file()), None)
        if best_src is None:
            all_pths = sorted(out_dir.glob("*.pth"))
            if not all_pths:
                raise FileNotFoundError(f"Không tìm thấy checkpoint .pth nào trong {out_dir}")
            best_src = all_pths[-1]

        best_dst = self.run_dir / "weights" / "best.pth"
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, best_dst)

        last_src = out_dir / "checkpoint.pth"
        if last_src.is_file() and last_src != best_src:
            shutil.copy2(last_src, self.run_dir / "weights" / "last.pth")

        return best_dst

    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        arch = self.model_cfg.get("arch", "RFDETRSegLarge")
        task = self.model_cfg.get("task", "segment")
        conf_thr = float(self.base_cfg.get("eval", {}).get("conf_threshold", 0.001))

        coco_gt = load_coco_json(get_split_coco_json(clean_root, split))
        img_dir = get_split_images_dir(clean_root, split)
        gt_cat_ids = sorted(int(c["id"]) for c in coco_gt["categories"])
        min_cat_id = gt_cat_ids[0] if gt_cat_ids else 1
        num_classes = len(gt_cat_ids) or int(self.base_cfg.get("num_classes", 7))

        model = _build_rfdetr_model(arch=arch, weights_path=str(weights_path), num_classes=num_classes)
        if hasattr(model, "optimize_for_inference"):
            try:
                model.optimize_for_inference()
            except Exception:
                pass

        preds = []
        for info in tqdm(coco_gt["images"], desc=f"Predict {self.model_cfg['name']} ({split})"):
            im_path = img_dir / info["file_name"]
            h, w = int(info["height"]), int(info["width"])
            pil_im = Image.open(im_path).convert("RGB")
            det = model.predict(pil_im, threshold=conf_thr)

            if det is None or det.xyxy is None or len(det.xyxy) == 0:
                continue

            xyxy = np.asarray(det.xyxy)
            scores = np.asarray(det.confidence) if det.confidence is not None else np.ones(len(xyxy))
            clss = np.asarray(det.class_id).astype(int) if det.class_id is not None else np.zeros(len(xyxy), dtype=int)
            masks_np = np.asarray(det.mask) if (task == "segment" and getattr(det, "mask", None) is not None) else None

            # Đồng bộ category_id (nếu model trả 0-indexed mà COCO GT là 1-indexed)
            need_shift = (min_cat_id == 1) and (int(clss.min()) == 0)

            for i in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[i]
                bw, bh = float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))
                cid = int(clss[i]) + (1 if need_shift else 0)
                if cid not in gt_cat_ids:
                    continue
                entry = {
                    "image_id": int(info["id"]),
                    "category_id": cid,
                    "bbox": [round(float(x1), 2), round(float(y1), 2), round(bw, 2), round(bh, 2)],
                    "score": round(float(scores[i]), 5),
                }
                if masks_np is not None:
                    m_raw = masks_np[i]
                    if m_raw.shape[0] != h or m_raw.shape[1] != w:
                        m = cv2.resize(m_raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
                    else:
                        m = m_raw > 0.5
                    entry["segmentation"] = _encode_binary_mask_rle(m)
                preds.append(entry)

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_json

    def profile_efficiency(self, weights_path: Path) -> dict:
        arch = self.model_cfg.get("arch", "RFDETRSegLarge")
        imgsz = int(self.model_cfg.get("imgsz", 504))
        num_classes = int(self.base_cfg.get("num_classes", 7))
        model = _build_rfdetr_model(arch=arch, weights_path=str(weights_path), num_classes=num_classes)

        inner_mod = getattr(getattr(model, "model", None), "model", None) or getattr(model, "model", None)
        params_m = (
            sum(p.numel() for p in inner_mod.parameters()) / 1e6
            if hasattr(inner_mod, "parameters")
            else 0.0
        )
        size_mb = Path(weights_path).stat().st_size / (1024 ** 2)

        dummy = Image.fromarray(np.zeros((imgsz, imgsz, 3), dtype=np.uint8))
        for _ in range(3):
            model.predict(dummy, threshold=0.25)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_runs = 20
        for _ in range(n_runs):
            model.predict(dummy, threshold=0.25)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "params_m": round(params_m, 2),
            "size_mb": round(size_mb, 2),
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 1e-6), 1),
        }
