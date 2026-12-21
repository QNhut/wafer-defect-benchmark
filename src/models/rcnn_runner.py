import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from pycocotools import mask as mask_utils
from tqdm import tqdm

from src.augment.online_dataset import WaferCocoDataset, rcnn_collate_fn
from src.models.base_runner import BaseModelRunner
from src.utils.io_coco_yolo import load_coco_json


def _build_torchvision_rcnn(arch: str, num_classes_with_bg: int, pretrained: bool = True):
    if arch == "fasterrcnn_resnet50_fpn_v2":
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes_with_bg)
        return model
    elif arch == "maskrcnn_resnet50_fpn_v2":
        weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights=weights)
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes_with_bg)
        in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, num_classes_with_bg)
        return model
    raise ValueError(f"Kiến trúc R-CNN chưa hỗ trợ: {arch}")


class RcnnRunner(BaseModelRunner):
    def train(self, clean_root: Path, train_root: Path) -> Path:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task = self.model_cfg.get("task", "segment")
        arch = self.model_cfg.get("arch", "maskrcnn_resnet50_fpn_v2")
        num_classes = int(self.base_cfg["num_classes"]) + 1  # +1 cho background (0)

        online_flag = bool(self.aug_cfg.get("online_aug", {}).get("d4_flip_rotate", False))
        ds_train = WaferCocoDataset(
            train_root / "images" / "train",
            train_root / "annotations" / "instances_train.json",
            task=task,
            online_aug=online_flag,
        )
        ds_val = WaferCocoDataset(
            clean_root / "images" / "valid",
            clean_root / "annotations" / "instances_valid.json",
            task=task,
            online_aug=False,
        )

        bs = int(self.model_cfg.get("batch", 4))
        nw = int(self.model_cfg.get("workers", 2))
        dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True, num_workers=nw, collate_fn=rcnn_collate_fn, pin_memory=True)
        dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=rcnn_collate_fn, pin_memory=True)

        model = _build_torchvision_rcnn(arch, num_classes, pretrained=bool(self.model_cfg.get("pretrained", True)))
        model.to(device)

        epochs = int(self.model_cfg.get("epochs", 40))
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=float(self.model_cfg.get("lr", 2e-4)),
            weight_decay=float(self.model_cfg.get("weight_decay", 1e-4)),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
        use_amp = bool(self.model_cfg.get("amp", True)) and device.type == "cuda"
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        best_val_loss = float("inf")
        patience = int(self.model_cfg.get("patience", 12))
        bad_epochs = 0
        best_path = self.run_dir / "weights" / "best.pth"
        last_path = self.run_dir / "weights" / "last.pth"
        best_path.parent.mkdir(parents=True, exist_ok=True)
        history = []

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            for imgs, targets in tqdm(dl_train, desc=f"Epoch {ep}/{epochs} [train]", leave=False):
                imgs = [im.to(device) for im in imgs]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    loss_dict = model(imgs, targets)
                    loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item())
            scheduler.step()
            tr_loss /= max(1, len(dl_train))

            val_loss = 0.0
            with torch.no_grad():
                for imgs, targets in dl_val:
                    imgs = [im.to(device) for im in imgs]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        loss_dict = model(imgs, targets)
                        loss = sum(loss_dict.values())
                    val_loss += float(loss.item())
            val_loss /= max(1, len(dl_val))
            history.append({"epoch": ep, "train_loss": round(tr_loss, 4), "val_loss": round(val_loss, 4)})
            print(f"[R-CNN] Epoch {ep:03d}/{epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")

            torch.save(model.state_dict(), last_path)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                bad_epochs = 0
                torch.save(model.state_dict(), best_path)
                print(f"[R-CNN] -> Cập nhật best checkpoint tại epoch {ep} (val_loss={best_val_loss:.4f})")
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"[R-CNN] Early stopping tại epoch {ep} (best val_loss={best_val_loss:.4f})")
                    break

        with open(self.run_dir / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        return best_path

    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task = self.model_cfg.get("task", "segment")
        arch = self.model_cfg.get("arch", "maskrcnn_resnet50_fpn_v2")
        num_classes = int(self.base_cfg["num_classes"]) + 1
        conf_thr = float(self.base_cfg.get("eval", {}).get("conf_threshold", 0.001))

        model = _build_torchvision_rcnn(arch, num_classes, pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device).eval()

        coco_gt = load_coco_json(clean_root / "annotations" / f"instances_{split}.json")
        img_dir = clean_root / "images" / split

        preds = []
        with torch.no_grad():
            for info in tqdm(coco_gt["images"], desc=f"Predict {self.model_cfg['name']} ({split})"):
                im = cv2.cvtColor(cv2.imread(str(img_dir / info["file_name"])), cv2.COLOR_BGR2RGB)
                im_t = (torch.from_numpy(im).permute(2, 0, 1).float() / 255.0).to(device)
                out = model([im_t])[0]

                boxes = out["boxes"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                labels = out["labels"].cpu().numpy().astype(int)
                masks = out["masks"].cpu().numpy() if ("masks" in out and task == "segment") else None

                for i in range(len(boxes)):
                    if scores[i] < conf_thr:
                        continue
                    x1, y1, x2, y2 = boxes[i]
                    entry = {
                        "image_id": int(info["id"]),
                        "category_id": int(labels[i]),
                        "bbox": [round(float(x1), 2), round(float(y1), 2), round(float(max(0.0, x2 - x1)), 2), round(float(max(0.0, y2 - y1)), 2)],
                        "score": round(float(scores[i]), 5),
                    }
                    if masks is not None:
                        m = (masks[i, 0] > 0.5).astype(np.uint8)
                        rle = mask_utils.encode(np.asfortranarray(m))
                        rle["counts"] = rle["counts"].decode("utf-8")
                        entry["segmentation"] = rle
                    preds.append(entry)

        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        return out_json

    def profile_efficiency(self, weights_path: Path) -> dict:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        arch = self.model_cfg.get("arch", "maskrcnn_resnet50_fpn_v2")
        imgsz = int(self.model_cfg.get("imgsz", self.base_cfg.get("imgsz", 640)))
        num_classes = int(self.base_cfg["num_classes"]) + 1

        model = _build_torchvision_rcnn(arch, num_classes, pretrained=False)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device).eval()

        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        size_mb = Path(weights_path).stat().st_size / (1024 ** 2)
        dummy = torch.zeros((3, imgsz, imgsz), device=device)

        with torch.no_grad():
            for _ in range(5):
                model([dummy])
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_runs = 20
            for _ in range(n_runs):
                model([dummy])
            if device.type == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        return {
            "params_m": round(params_m, 2),
            "size_mb": round(size_mb, 2),
            "latency_ms": round(ms, 2),
            "fps": round(1000.0 / max(ms, 1e-6), 1),
        }
