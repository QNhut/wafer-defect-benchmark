from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A

from src.augment.copypaste import coco_seg_to_mask
from src.utils.io_coco_yolo import load_coco_json


class WaferCocoDataset(Dataset):
    """PyTorch Dataset chuẩn COCO dùng cho Torchvision Faster R-CNN và Mask R-CNN."""

    def __init__(
        self,
        images_dir: Path,
        ann_json: Path,
        task: str = "segment",
        online_aug: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.task = task
        self.coco = load_coco_json(Path(ann_json))
        self.images = self.coco["images"]

        self.anns_by_img = defaultdict(list)
        for a in self.coco["annotations"]:
            self.anns_by_img[a["image_id"]].append(a)

        self.transform: Optional[A.Compose] = None
        if online_aug:
            self.transform = A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
                ],
                bbox_params=A.BboxParams(
                    format="pascal_voc",
                    label_fields=["labels"],
                    min_visibility=0.2,
                ),
            )

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        img_id = info["id"]
        im_path = self.images_dir / info["file_name"]
        im = cv2.imread(str(im_path))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]

        anns = self.anns_by_img.get(img_id, [])
        boxes, labels, masks = [], [], []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(a["category_id"]))  # 1..7 (0 là background trong Torchvision)
            if self.task == "segment":
                masks.append(coco_seg_to_mask(a["segmentation"], h, w))

        if self.transform is not None and boxes:
            if self.task == "segment":
                res = self.transform(image=im, bboxes=boxes, labels=labels, masks=masks)
                im, boxes, labels, masks = res["image"], list(res["bboxes"]), list(res["labels"]), list(res["masks"])
            else:
                res = self.transform(image=im, bboxes=boxes, labels=labels)
                im, boxes, labels = res["image"], list(res["bboxes"]), list(res["labels"])

        valid_boxes, valid_labels, valid_masks = [], [], []
        for i, b in enumerate(boxes):
            if b[2] - b[0] >= 1.0 and b[3] - b[1] >= 1.0:
                valid_boxes.append(b)
                valid_labels.append(labels[i])
                if self.task == "segment":
                    valid_masks.append(masks[i])

        im_tensor = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0

        if valid_boxes:
            boxes_t = torch.tensor(valid_boxes, dtype=torch.float32)
            labels_t = torch.tensor(valid_labels, dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([img_id], dtype=torch.int64),
            "area": area_t,
            "iscrowd": torch.zeros((len(valid_labels),), dtype=torch.int64),
        }

        if self.task == "segment":
            if valid_masks:
                target["masks"] = torch.from_numpy(np.stack(valid_masks, axis=0)).to(torch.uint8)
            else:
                target["masks"] = torch.zeros((0, im.shape[0], im.shape[1]), dtype=torch.uint8)

        return im_tensor, target


def rcnn_collate_fn(batch):
    return tuple(zip(*batch))
