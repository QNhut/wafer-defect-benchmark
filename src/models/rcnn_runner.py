from functools import partial
import json
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.rpn import RPNHead
from pycocotools import mask as mask_utils
from tqdm import tqdm

from src.augment.online_dataset import WaferCocoDataset, rcnn_collate_fn
from src.eval.coco_evaluator import evaluate_coco_predictions
from src.models.base_runner import BaseModelRunner
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.utils.io_coco_yolo import load_coco_json


def _build_torchvision_rcnn(
    arch: str,
    num_classes_with_bg: int,
    pretrained: bool = True,
    min_size: int = 640,
    max_size: int = 1024,
    anchor_sizes: Optional[List[List[int]]] = None,
):
    if arch == "fasterrcnn_resnet50_fpn_v2":
        weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=weights,
            min_size=min_size,
            max_size=max_size,
        )
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes_with_bg)
    elif arch == "maskrcnn_resnet50_fpn_v2":
        weights = torchvision.models.detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(
            weights=weights,
            min_size=min_size,
            max_size=max_size,
        )
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes_with_bg)
        in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, num_classes_with_bg)
    elif arch == "retinanet_resnet50_fpn_v2":
        weights = torchvision.models.detection.RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.retinanet_resnet50_fpn_v2(
            weights=weights,
            min_size=min_size,
            max_size=max_size,
        )
        num_anchors = model.head.classification_head.num_anchors
        in_ch = model.backbone.out_channels
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels=in_ch,
            num_anchors=num_anchors,
            num_classes=num_classes_with_bg,
            norm_layer=partial(torch.nn.GroupNorm, 32),
        )
    elif arch == "fcos_resnet50_fpn":
        weights = torchvision.models.detection.FCOS_ResNet50_FPN_Weights.DEFAULT if pretrained else None
        model = torchvision.models.detection.fcos_resnet50_fpn(
            weights=weights,
            min_size=min_size,
            max_size=max_size,
        )
        num_anchors = model.head.classification_head.num_anchors
        in_ch = model.backbone.out_channels
        model.head = FCOSHead(
            in_channels=in_ch,
            num_anchors=num_anchors,
            num_classes=num_classes_with_bg,
        )
    else:
        raise ValueError(f"Kiến trúc Torchvision Detection chưa hỗ trợ: {arch}")

    # Tùy chỉnh FPN anchor_generator (chỉ áp dụng cho họ 2-stage R-CNN có RPN)
    if anchor_sizes and hasattr(model, "rpn"):
        sizes_tuple = tuple(tuple(int(s) for s in lvl) for lvl in anchor_sizes)
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(sizes_tuple)
        old_num_anchors = model.rpn.anchor_generator.num_anchors_per_location()[0]
        new_gen = AnchorGenerator(sizes=sizes_tuple, aspect_ratios=aspect_ratios)
        model.rpn.anchor_generator = new_gen
        new_num_anchors = new_gen.num_anchors_per_location()[0]
        if new_num_anchors != old_num_anchors:
            out_ch = model.backbone.out_channels
            model.rpn.head = RPNHead(out_ch, new_num_anchors, conv_depth=2)

    return model


class RcnnRunner(BaseModelRunner):
    def _build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        opt_name = str(self.model_cfg.get("optimizer", "AdamW")).strip().lower()
        if opt_name == "sgd":
            return torch.optim.SGD(
                params,
                lr=float(self.model_cfg.get("lr", 0.005)),
                momentum=float(self.model_cfg.get("momentum", 0.9)),
                weight_decay=float(self.model_cfg.get("weight_decay", 5e-4)),
            )
        return torch.optim.AdamW(
            params,
            lr=float(self.model_cfg.get("lr", 1e-4)),
            weight_decay=float(self.model_cfg.get("weight_decay", 1e-4)),
        )

    def _build_scheduler(self, optimizer: torch.optim.Optimizer, epochs: int):
        warmup_epochs = max(0, int(self.model_cfg.get("warmup_epochs", 3)))
        if warmup_epochs <= 0 or epochs <= warmup_epochs:
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - warmup_epochs),
            eta_min=float(self.model_cfg.get("min_lr", 1e-6)),
        )
        return torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    @torch.no_grad()
    def _eval_val_coco_bbox(
        self,
        model: torch.nn.Module,
        dl_val: DataLoader,
        gt_val_json: Path,
        device: torch.device,
        use_amp: bool,
        conf_thr: float = 0.001,
    ) -> dict:
        model.eval()
        preds = []
        for imgs, targets in dl_val:
            imgs_dev = [im.to(device) for im in imgs]
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(imgs_dev)
            for out, tgt in zip(outputs, targets):
                img_id = int(tgt["image_id"].item())
                boxes = out["boxes"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
                labels = out["labels"].detach().cpu().numpy().astype(int)
                for i in range(len(boxes)):
                    if scores[i] < conf_thr:
                        continue
                    x1, y1, x2, y2 = boxes[i]
                    preds.append({
                        "image_id": img_id,
                        "category_id": int(labels[i]),
                        "bbox": [
                            round(float(x1), 2),
                            round(float(y1), 2),
                            round(float(max(0.0, x2 - x1)), 2),
                            round(float(max(0.0, y2 - y1)), 2),
                        ],
                        "score": round(float(scores[i]), 5),
                    })

        tmp_pred = self.run_dir / "_val_preds_tmp.json"
        with open(tmp_pred, "w", encoding="utf-8") as f:
            json.dump(preds, f)
        return evaluate_coco_predictions(gt_val_json, tmp_pred, iou_type="bbox")

    def train(self, clean_root: Path, train_root: Path) -> Path:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task = self.model_cfg.get("task", "segment")
        arch = self.model_cfg.get("arch", "maskrcnn_resnet50_fpn_v2")
        num_classes = int(self.base_cfg["num_classes"]) + 1  # +1 cho background (0)

        online_flag = bool(self.aug_cfg.get("online_aug", {}).get("d4_flip_rotate", False))
        ds_train = WaferCocoDataset(
            get_split_images_dir(train_root, "train"),
            get_split_coco_json(train_root, "train"),
            task=task,
            online_aug=online_flag,
        )
        gt_val_json = get_split_coco_json(clean_root, "valid")
        ds_val = WaferCocoDataset(
            get_split_images_dir(clean_root, "valid"),
            gt_val_json,
            task="detect",  # Chỉ cần bbox + image_id để chấm val COCO mAP nhanh hơn
            online_aug=False,
        )

        bs = int(self.model_cfg.get("batch", 8))
        nw = int(self.model_cfg.get("workers", 4))
        dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True, num_workers=nw, collate_fn=rcnn_collate_fn, pin_memory=True)
        dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=rcnn_collate_fn, pin_memory=True)

        model = _build_torchvision_rcnn(
            arch=arch,
            num_classes_with_bg=num_classes,
            pretrained=bool(self.model_cfg.get("pretrained", True)),
            min_size=int(self.model_cfg.get("min_size", self.model_cfg.get("imgsz", 640))),
            max_size=int(self.model_cfg.get("max_size", 1024)),
            anchor_sizes=self.model_cfg.get("anchor_sizes"),
        )
        model.to(device)

        epochs = int(self.model_cfg.get("epochs", 38))
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer, epochs)
        grad_clip_norm = float(self.model_cfg.get("grad_clip_norm", 10.0))
        use_amp = bool(self.model_cfg.get("amp", True)) and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        metric_key = str(self.model_cfg.get("early_stop_metric", "mAP50"))
        eval_every = max(1, int(self.model_cfg.get("eval_every", 1)))
        patience = int(self.model_cfg.get("patience", 10))
        conf_thr = float(self.base_cfg.get("eval", {}).get("conf_threshold", 0.001))

        best_val_metric = -1.0
        bad_evals = 0
        best_path = self.run_dir / "weights" / "best.pth"
        last_path = self.run_dir / "weights" / "last.pth"
        best_path.parent.mkdir(parents=True, exist_ok=True)
        history = []

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss = 0.0
            cur_lr = optimizer.param_groups[0]["lr"]
            for imgs, targets in tqdm(dl_train, desc=f"Epoch {ep}/{epochs} [train]", leave=False):
                imgs = [im.to(device) for im in imgs]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss_dict = model(imgs, targets)
                    loss = sum(loss_dict.values())
                scaler.scale(loss).backward()
                if grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                tr_loss += float(loss.item())
            scheduler.step()
            tr_loss /= max(1, len(dl_train))

            torch.save(model.state_dict(), last_path)
            entry = {"epoch": ep, "lr": round(cur_lr, 7), "train_loss": round(tr_loss, 4)}

            if ep % eval_every == 0 or ep == epochs:
                val_stats = self._eval_val_coco_bbox(model, dl_val, gt_val_json, device, use_amp, conf_thr=conf_thr)
                val_map50 = float(val_stats.get("mAP50", 0.0))
                val_map50_95 = float(val_stats.get("mAP50_95", 0.0))
                val_sez = float(val_stats.get("per_class_AP50", {}).get("SEZ BURNT", 0.0))
                score = val_map50_95 if metric_key == "mAP50_95" else val_map50

                entry["val_mAP50"] = round(val_map50, 4)
                entry["val_mAP50_95"] = round(val_map50_95, 4)
                entry["val_SEZ_BURNT_AP50"] = round(val_sez, 4)
                print(
                    f"[R-CNN] Epoch {ep:03d}/{epochs} | lr={cur_lr:.2e} | train_loss={tr_loss:.4f} | "
                    f"val_mAP50={val_map50:.4f} | val_mAP50:95={val_map50_95:.4f} | val_SEZ={val_sez:.4f}"
                )

                if score > best_val_metric:
                    best_val_metric = score
                    bad_evals = 0
                    torch.save(model.state_dict(), best_path)
                    print(f"[R-CNN] -> Cập nhật best checkpoint tại epoch {ep} (val_{metric_key}={best_val_metric:.4f})")
                else:
                    bad_evals += 1
                    if bad_evals >= patience:
                        history.append(entry)
                        print(f"[R-CNN] Early stopping tại epoch {ep} (best val_{metric_key}={best_val_metric:.4f})")
                        break
            else:
                print(f"[R-CNN] Epoch {ep:03d}/{epochs} | lr={cur_lr:.2e} | train_loss={tr_loss:.4f}")

            history.append(entry)

        tmp_pred = self.run_dir / "_val_preds_tmp.json"
        if tmp_pred.is_file():
            tmp_pred.unlink()

        if not best_path.is_file() and last_path.is_file():
            torch.save(torch.load(last_path, map_location="cpu"), best_path)

        with open(self.run_dir / "train_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        return best_path

    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        task = self.model_cfg.get("task", "segment")
        arch = self.model_cfg.get("arch", "maskrcnn_resnet50_fpn_v2")
        num_classes = int(self.base_cfg["num_classes"]) + 1
        conf_thr = float(self.base_cfg.get("eval", {}).get("conf_threshold", 0.001))

        model = _build_torchvision_rcnn(
            arch=arch,
            num_classes_with_bg=num_classes,
            pretrained=False,
            min_size=int(self.model_cfg.get("min_size", self.model_cfg.get("imgsz", 640))),
            max_size=int(self.model_cfg.get("max_size", 1024)),
            anchor_sizes=self.model_cfg.get("anchor_sizes"),
        )
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device).eval()

        coco_gt = load_coco_json(get_split_coco_json(clean_root, split))
        img_dir = get_split_images_dir(clean_root, split)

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

        model = _build_torchvision_rcnn(
            arch=arch,
            num_classes_with_bg=num_classes,
            pretrained=False,
            min_size=int(self.model_cfg.get("min_size", imgsz)),
            max_size=int(self.model_cfg.get("max_size", 1024)),
            anchor_sizes=self.model_cfg.get("anchor_sizes"),
        )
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
