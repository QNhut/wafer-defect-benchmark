import json
import os
import shutil
from pathlib import Path
from typing import List, Tuple
import numpy as np
import yaml
from shapely.geometry import Polygon

from src.utils.env_paths import get_split_images_dir, get_split_yolo_labels_dir


def ensure_ccw(ring: np.ndarray) -> np.ndarray:
    x, y = ring[:, 0], ring[:, 1]
    signed_area = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return ring if signed_area >= 0 else ring[::-1].copy()


def merge_rings(rings: List[np.ndarray]) -> np.ndarray:
    """Nối nhiều polygon mảnh (CCW) của cùng 1 instance thành 1 polygon cho YOLO-Seg."""
    rem = [ensure_ccw(r) for r in rings]
    merged = rem.pop(0)
    while rem:
        best = None
        for k, ring in enumerate(rem):
            d = ((merged[:, None, :] - ring[None, :, :]) ** 2).sum(-1)
            idx_min = int(d.argmin())
            dist2 = float(d.flat[idx_min])
            if best is None or dist2 < best[0]:
                i, j = np.unravel_index(idx_min, d.shape)
                best = (dist2, k, int(i), int(j))
        _, k, i, j = best
        ring = rem.pop(k)
        merged = np.vstack([merged[: i + 1], ring[j:], ring[: j + 1], merged[i:]])
    return np.clip(merged, 0.0, 1.0)


def load_coco_json(ann_path: Path) -> dict:
    with open(ann_path, encoding="utf-8") as f:
        return json.load(f)


def save_coco_json(data: dict, ann_path: Path) -> None:
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ann_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def polygons_px_to_yolo_lines(
    instances: List[Tuple[int, List[np.ndarray]]],
    w: int,
    h: int,
) -> Tuple[List[str], List[str]]:
    """Chuyển danh sách (cls_0idx, [ring_px,...]) -> dòng YOLO-Seg và YOLO-Det."""
    seg_lines, det_lines = [], []
    for cls_id, rings_px in instances:
        norm_rings = []
        for r in rings_px:
            if len(r) < 3:
                continue
            rn = np.column_stack([r[:, 0] / float(w), r[:, 1] / float(h)])
            rn = np.clip(rn, 0.0, 1.0)
            if Polygon(rn).area >= 1e-5:
                norm_rings.append(rn)
        if not norm_rings:
            continue

        all_pts = np.vstack(norm_rings)
        xmin, ymin = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
        xmax, ymax = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
        bw, bh = xmax - xmin, ymax - ymin
        if bw * w < 1.0 or bh * h < 1.0:
            continue

        xc = min(1.0, max(0.0, round(xmin + bw / 2.0, 6)))
        yc = min(1.0, max(0.0, round(ymin + bh / 2.0, 6)))
        bwr = min(1.0, max(1e-6, round(bw, 6)))
        bhr = min(1.0, max(1e-6, round(bh, 6)))
        det_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bwr:.6f} {bhr:.6f}")

        merged = merge_rings(norm_rings)
        coords_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in merged)
        seg_lines.append(f"{cls_id} {coords_str}")

    return seg_lines, det_lines


def _safe_link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    try:
        os.symlink(src.resolve(), dst, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def prepare_ultralytics_yaml(
    clean_root: Path,
    train_root: Path,
    task: str,
    class_names: List[str],
    work_dir: Path,
) -> Path:
    """
    Tạo workspace nhẹ dùng symlink cho Ultralytics (không copy ảnh, không ghi vào /kaggle/input):
    - task == 'segment': trỏ labels -> labels/
    - task == 'detect' : trỏ labels -> labels_bbox/
    - train lấy từ train_root (clean_v3 hoặc augmented), valid & test luôn lấy từ clean_v3!
    """
    view_dir = work_dir / f"ultralytics_view_{task}"
    (view_dir / "images").mkdir(parents=True, exist_ok=True)
    (view_dir / "labels").mkdir(parents=True, exist_ok=True)

    _safe_link_or_copy(get_split_images_dir(train_root, "train"), view_dir / "images" / "train")
    _safe_link_or_copy(get_split_yolo_labels_dir(train_root, "train", task=task), view_dir / "labels" / "train")

    for split in ["valid", "test"]:
        _safe_link_or_copy(get_split_images_dir(clean_root, split), view_dir / "images" / split)
        _safe_link_or_copy(get_split_yolo_labels_dir(clean_root, split, task=task), view_dir / "labels" / split)

    yaml_path = view_dir / "data_resolved.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "path": str(view_dir.resolve()),
                "train": "images/train",
                "val": "images/valid",
                "test": "images/test",
                "nc": len(class_names),
                "names": {i: n for i, n in enumerate(class_names)},
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )
    return yaml_path
