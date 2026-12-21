import random
from typing import List, Tuple
import cv2
import numpy as np


def mask_to_polygons_px(mask: np.ndarray, min_area_px: float = 16.0) -> List[np.ndarray]:
    """Trích xuất danh sách polygon pixel (N, 2) hợp lệ từ mask nhị phân."""
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polys = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        if cv2.contourArea(cnt) < min_area_px:
            continue
        polys.append(cnt.reshape(-1, 2).astype(np.float64))
    return polys


def coco_seg_to_mask(seg_list: List[List[float]], h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg_list:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def paste_instance_onto_background(
    bg_img: np.ndarray,
    bg_masks: List[np.ndarray],
    bg_classes: List[int],
    src_img: np.ndarray,
    src_mask: np.ndarray,
    src_cls: int,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    max_tries: int = 12,
) -> Tuple[np.ndarray, List[np.ndarray], List[int], bool]:
    """
    Cắt đối tượng lỗi từ src_img theo src_mask và dán mượt biên (Gaussian alpha blend)
    lên bg_img sao cho không đè quá nhiều lên lỗi đã có trên nền.
    """
    ys, xs = np.where(src_mask > 0)
    if len(xs) == 0:
        return bg_img, bg_masks, bg_classes, False

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    patch_img = src_img[y1:y2, x1:x2]
    patch_mask = src_mask[y1:y2, x1:x2]

    k_rot = random.randint(0, 3)
    if k_rot > 0:
        patch_img = np.rot90(patch_img, k_rot).copy()
        patch_mask = np.rot90(patch_mask, k_rot).copy()
    if random.random() < 0.5:
        patch_img = np.fliplr(patch_img).copy()
        patch_mask = np.fliplr(patch_mask).copy()

    bg_h, bg_w = bg_img.shape[:2]
    scale = random.uniform(*scale_range)
    ph = max(4, int(round(patch_img.shape[0] * scale)))
    pw = max(4, int(round(patch_img.shape[1] * scale)))
    if ph >= bg_h - 4 or pw >= bg_w - 4:
        fit = min((bg_h - 8) / max(ph, 1), (bg_w - 8) / max(pw, 1), 0.7)
        if fit <= 0.15:
            return bg_img, bg_masks, bg_classes, False
        ph, pw = max(4, int(ph * fit)), max(4, int(pw * fit))

    patch_img = cv2.resize(patch_img, (pw, ph), interpolation=cv2.INTER_LINEAR)
    patch_mask = (cv2.resize(patch_mask, (pw, ph), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    if patch_mask.sum() < 16:
        return bg_img, bg_masks, bg_classes, False

    occupied = np.clip(np.sum(bg_masks, axis=0), 0, 1).astype(np.uint8) if bg_masks else np.zeros((bg_h, bg_w), dtype=np.uint8)

    for _ in range(max_tries):
        px = random.randint(2, bg_w - pw - 2)
        py = random.randint(2, bg_h - ph - 2)
        overlap = (occupied[py : py + ph, px : px + pw] & patch_mask).sum() / float(patch_mask.sum())
        if overlap > 0.15:
            continue

        out_img = bg_img.copy()
        alpha = cv2.GaussianBlur(patch_mask.astype(np.float32), (3, 3), 0)[..., None]
        roi = out_img[py : py + ph, px : px + pw].astype(np.float32)
        blended = roi * (1.0 - alpha) + patch_img.astype(np.float32) * alpha
        out_img[py : py + ph, px : px + pw] = np.clip(blended, 0, 255).astype(np.uint8)

        new_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
        new_mask[py : py + ph, px : px + pw] = patch_mask
        updated_masks = [(m & (1 - new_mask)) for m in bg_masks]
        updated_masks.append(new_mask)
        updated_classes = list(bg_classes) + [src_cls]
        return out_img, updated_masks, updated_classes, True

    return bg_img, bg_masks, bg_classes, False
