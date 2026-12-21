import random
from typing import List, Tuple
import cv2
import numpy as np
import albumentations as A


def apply_d4_and_photometric(
    image: np.ndarray,
    masks: List[np.ndarray],
    d4_prob: float = 0.85,
    photometric_prob: float = 0.5,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Biến đổi đối xứng D4 (thân thiện với wafer) + ánh sáng/tương phản nhẹ trên mask nhị phân."""
    ops = []
    if random.random() < d4_prob:
        ops.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.75),
        ])
    if random.random() < photometric_prob:
        ops.append(
            A.RandomBrightnessContrast(brightness_limit=0.18, contrast_limit=0.18, p=0.8)
        )
    if not ops:
        return image, masks

    aug = A.Compose(ops)
    res = aug(image=image, masks=masks)
    return res["image"], res["masks"]


def apply_downscale_upscale(image: np.ndarray, min_scale: float = 0.35, max_scale: float = 0.55) -> np.ndarray:
    """Giả lập độ mờ/nội suy giống nhóm ảnh 224x224 để phá shortcut độ phân giải."""
    h, w = image.shape[:2]
    s = random.uniform(min_scale, max_scale)
    small = cv2.resize(image, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def crop_around_mask_highres(
    image: np.ndarray,
    masks: List[np.ndarray],
    crop_size: int = 640,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Cắt vùng crop_size x crop_size quanh vết lỗi cho các ảnh siêu lớn (vd 2048x1536)."""
    h, w = image.shape[:2]
    if h <= crop_size and w <= crop_size:
        return image, masks

    union_mask = np.clip(np.sum(masks, axis=0), 0, 1).astype(np.uint8)
    ys, xs = np.where(union_mask > 0)
    if len(xs) == 0:
        return image, masks

    cx = int(np.mean(xs)) + random.randint(-crop_size // 6, crop_size // 6)
    cy = int(np.mean(ys)) + random.randint(-crop_size // 6, crop_size // 6)
    cw, ch = min(crop_size, w), min(crop_size, h)
    x1 = max(0, min(w - cw, cx - cw // 2))
    y1 = max(0, min(h - ch, cy - ch // 2))

    crop_img = image[y1 : y1 + ch, x1 : x1 + cw].copy()
    crop_masks = [m[y1 : y1 + ch, x1 : x1 + cw].copy() for m in masks]
    return crop_img, crop_masks
