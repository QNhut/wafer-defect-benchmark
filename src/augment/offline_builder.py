import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import yaml
from shapely.geometry import Polygon
from tqdm import tqdm

from src.augment.copypaste import (
    coco_seg_to_mask,
    mask_to_polygons_px,
    paste_instance_onto_background,
)
from src.augment.transforms import (
    apply_d4_and_photometric,
    apply_downscale_upscale,
    crop_around_mask_highres,
)
from src.utils.io_coco_yolo import (
    load_coco_json,
    polygons_px_to_yolo_lines,
    save_coco_json,
)


def _load_sample(img_dir: Path, img_info: dict, anns: List[dict]):
    im = cv2.imread(str(img_dir / img_info["file_name"]))
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    masks, classes = [], []
    for a in anns:
        m = coco_seg_to_mask(a["segmentation"], h, w)
        if m.sum() >= 16:
            masks.append(m)
            classes.append(int(a["category_id"]) - 1)
    return im, masks, classes


def build_offline_augmented_dataset(
    clean_root: Path,
    aug_cfg: dict,
    out_dir: Path,
    seed: int = 42,
) -> Path:
    """
    Tạo tập train đã tăng cường tại out_dir (đồng bộ ảnh + YOLO-Seg + YOLO-Det + COCO JSON).
    valid & test KHÔNG bị chạm tới hay copy lặp — luôn trỏ trực tiếp về clean_root.
    """
    random.seed(seed)
    np.random.seed(seed)

    if not aug_cfg.get("use_offline_aug", False):
        print(f"[{aug_cfg['name']}] use_offline_aug=False -> dùng trực tiếp {clean_root}")
        return clean_root

    if out_dir.exists():
        shutil.rmtree(out_dir)

    im_out = out_dir / "images" / "train"
    seg_out = out_dir / "labels" / "train"
    det_out = out_dir / "labels_bbox" / "train"
    ann_out = out_dir / "annotations"
    for d in [im_out, seg_out, det_out, ann_out]:
        d.mkdir(parents=True, exist_ok=True)

    coco_clean = load_coco_json(clean_root / "annotations" / "instances_train.json")
    categories = coco_clean["categories"]
    id_to_name = {c["id"] - 1: c["name"] for c in categories}
    name_to_id = {c["name"]: c["id"] - 1 for c in categories}

    anns_by_img = defaultdict(list)
    for a in coco_clean["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    # 1) Copy toàn bộ tập train sạch sang out_dir làm gốc
    new_images = []
    new_anns = []
    next_img_id = 1
    next_ann_id = 1

    cls_to_img_infos: Dict[int, List[dict]] = defaultdict(list)
    highres_bg_infos: List[dict] = []
    non_particle_highres_infos: List[dict] = []
    oversized_infos: List[dict] = []

    src_im_dir = clean_root / "images" / "train"
    src_seg_dir = clean_root / "labels" / "train"
    src_det_dir = clean_root / "labels_bbox" / "train"

    for info in coco_clean["images"]:
        fname = info["file_name"]
        stem = Path(fname).stem
        shutil.copy2(src_im_dir / fname, im_out / fname)
        shutil.copy2(src_seg_dir / f"{stem}.txt", seg_out / f"{stem}.txt")
        shutil.copy2(src_det_dir / f"{stem}.txt", det_out / f"{stem}.txt")

        img_id = next_img_id
        next_img_id += 1
        new_images.append({
            "id": img_id, "file_name": fname,
            "width": int(info["width"]), "height": int(info["height"]),
        })

        present_cls = set()
        for a in anns_by_img[info["id"]]:
            a_copy = dict(a)
            a_copy["id"] = next_ann_id
            a_copy["image_id"] = img_id
            next_ann_id += 1
            new_anns.append(a_copy)
            present_cls.add(int(a["category_id"]) - 1)

        for c in present_cls:
            cls_to_img_infos[c].append(info)
        if info["width"] >= 600 and info["height"] >= 430:
            highres_bg_infos.append(info)
            if name_to_id.get("PARTICLE", -1) not in present_cls:
                non_particle_highres_infos.append(info)
        if max(info["width"], info["height"]) >= 1500:
            oversized_infos.append(info)

    def save_generated(stem: str, im_rgb: np.ndarray, masks: List[np.ndarray], classes: List[int]) -> bool:
        nonlocal next_img_id, next_ann_id
        h, w = im_rgb.shape[:2]
        instances_px = []
        coco_entries = []

        for cls_id, m in zip(classes, masks):
            polys = mask_to_polygons_px(m, min_area_px=16.0)
            if not polys:
                continue
            all_pts = np.vstack(polys)
            x1 = max(0.0, round(float(all_pts[:, 0].min()), 2))
            y1 = max(0.0, round(float(all_pts[:, 1].min()), 2))
            x2 = min(float(w), round(float(all_pts[:, 0].max()), 2))
            y2 = min(float(h), round(float(all_pts[:, 1].max()), 2))
            bw, bh = round(x2 - x1, 2), round(y2 - y1, 2)
            if bw < 2.0 or bh < 2.0:
                continue

            seg_px = [[round(float(v), 2) for v in p.reshape(-1)] for p in polys]
            area_px = sum(float(Polygon(p).area) for p in polys)
            if area_px <= 0:
                continue

            instances_px.append((cls_id, polys))
            coco_entries.append((cls_id, seg_px, round(area_px, 2), [x1, y1, bw, bh]))

        if not instances_px:
            return False

        seg_lines, det_lines = polygons_px_to_yolo_lines(instances_px, w, h)
        if len(seg_lines) != len(coco_entries):
            return False

        fname = f"{stem}.jpg"
        cv2.imwrite(str(im_out / fname), cv2.cvtColor(im_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        (seg_out / f"{stem}.txt").write_text("\n".join(seg_lines), encoding="utf-8")
        (det_out / f"{stem}.txt").write_text("\n".join(det_lines), encoding="utf-8")

        img_id = next_img_id
        next_img_id += 1
        new_images.append({"id": img_id, "file_name": fname, "width": int(w), "height": int(h)})
        for cls_id, seg_px, area_px, bbox_px in coco_entries:
            new_anns.append({
                "id": next_ann_id,
                "image_id": img_id,
                "category_id": int(cls_id) + 1,
                "segmentation": seg_px,
                "area": area_px,
                "bbox": bbox_px,
                "iscrowd": 0,
            })
            next_ann_id += 1
        return True

    off = aug_cfg.get("offline", {})
    d4_p = float(off.get("d4_prob", 0.85))
    ph_p = float(off.get("photometric_prob", 0.5))
    target_n = int(off.get("target_images_per_rare_class", 300))
    max_mult = int(off.get("max_aug_per_image", 4))
    cp_classes = set(off.get("copypaste_classes", []))

    gen_cnt = Counter()

    # 2) Crop quanh lỗi cho ảnh siêu lớn (vd 2048x1536 của SEZ BURNT)
    if off.get("enable_highres_crop_2048", True) and oversized_infos:
        for idx, info in enumerate(oversized_infos):
            im, masks, classes = _load_sample(src_im_dir, info, anns_by_img[info["id"]])
            for k in range(3):
                c_im, c_masks = crop_around_mask_highres(im, masks, crop_size=640)
                c_im, c_masks = apply_d4_and_photometric(c_im, c_masks, d4_p, ph_p)
                if save_generated(f"aug_hrcrop_{idx:03d}_{k}", c_im, c_masks, classes):
                    gen_cnt["highres_crop"] += 1

    # 3) Cân bằng lớp hiếm (D4 + Photometric + Copy-Paste nếu bật)
    for cls_id, infos in sorted(cls_to_img_infos.items()):
        cname = id_to_name[cls_id]
        cur_n = len(infos)
        if cur_n >= target_n:
            continue
        need = min(target_n - cur_n, cur_n * max_mult)
        use_cp = bool(off.get("enable_copypaste", False) and (cname in cp_classes))

        for i in tqdm(range(need), desc=f"Aug class {cname}", leave=False):
            src_info = random.choice(infos)
            im, masks, classes = _load_sample(src_im_dir, src_info, anns_by_img[src_info["id"]])
            if not masks:
                continue

            if use_cp and random.random() < 0.6 and highres_bg_infos:
                bg_info = random.choice(highres_bg_infos)
                bg_im, bg_masks, bg_classes = _load_sample(src_im_dir, bg_info, anns_by_img[bg_info["id"]])
                target_idxs = [j for j, c in enumerate(classes) if c == cls_id]
                if target_idxs:
                    j_pick = random.choice(target_idxs)
                    p_im, p_masks, p_cls, ok_paste = paste_instance_onto_background(
                        bg_im, bg_masks, bg_classes, im, masks[j_pick], cls_id
                    )
                    if ok_paste:
                        p_im, p_masks = apply_d4_and_photometric(p_im, p_masks, d4_p, ph_p)
                        if save_generated(f"aug_cp_c{cls_id}_{i:04d}", p_im, p_masks, p_cls):
                            gen_cnt[f"cp_{cname}"] += 1
                            continue

            aug_im, aug_masks = apply_d4_and_photometric(im, masks, d4_p, ph_p)
            if save_generated(f"aug_d4_c{cls_id}_{i:04d}", aug_im, aug_masks, classes):
                gen_cnt[f"d4_{cname}"] += 1

    # 4) Chống shortcut độ phân giải 224x224 cho PARTICLE
    if off.get("enable_anti_shortcut_224", False) and "PARTICLE" in name_to_id:
        p_id = name_to_id["PARTICLE"]
        p_infos = cls_to_img_infos.get(p_id, [])
        n_cross = int(off.get("particle_cross_res_samples", 200))
        for i in tqdm(range(n_cross), desc="Anti-shortcut PARTICLE->HighRes", leave=False):
            if not p_infos or not non_particle_highres_infos:
                break
            src_info = random.choice(p_infos)
            bg_info = random.choice(non_particle_highres_infos)
            im, masks, classes = _load_sample(src_im_dir, src_info, anns_by_img[src_info["id"]])
            bg_im, bg_masks, bg_classes = _load_sample(src_im_dir, bg_info, anns_by_img[bg_info["id"]])
            p_idxs = [j for j, c in enumerate(classes) if c == p_id]
            if not p_idxs:
                continue
            j_pick = random.choice(p_idxs)
            p_im, p_masks, p_cls, ok_paste = paste_instance_onto_background(
                bg_im, bg_masks, bg_classes, im, masks[j_pick], p_id, scale_range=(0.9, 1.8)
            )
            if ok_paste:
                p_im, p_masks = apply_d4_and_photometric(p_im, p_masks, d4_p, ph_p)
                if save_generated(f"aug_antishort_p_{i:04d}", p_im, p_masks, p_cls):
                    gen_cnt["particle_on_highres"] += 1

        n_down = int(off.get("downscale_non_particle_samples", 200))
        for i in tqdm(range(n_down), desc="Anti-shortcut Downscale Non-PARTICLE", leave=False):
            if not non_particle_highres_infos:
                break
            info = random.choice(non_particle_highres_infos)
            im, masks, classes = _load_sample(src_im_dir, info, anns_by_img[info["id"]])
            im_deg = apply_downscale_upscale(im)
            aug_im, aug_masks = apply_d4_and_photometric(im_deg, masks, d4_p, ph_p)
            if save_generated(f"aug_downscale_{i:04d}", aug_im, aug_masks, classes):
                gen_cnt["downscale_non_particle"] += 1

    # 5) Lưu COCO JSON mới + báo cáo
    coco_out = {
        "info": {
            "description": f"Augmented train set: {aug_cfg['name']} (from {clean_root.name})",
            "version": "1.0",
        },
        "licenses": [],
        "images": new_images,
        "annotations": new_anns,
        "categories": categories,
    }
    save_coco_json(coco_out, ann_out / "instances_train.json")

    with open(out_dir / "aug_summary.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(
            {
                "aug_name": aug_cfg["name"],
                "base_clean_root": str(clean_root),
                "total_train_images": len(new_images),
                "total_train_annotations": len(new_anns),
                "generated_breakdown": dict(gen_cnt),
            },
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"[OK] Xây xong tập tăng cường '{aug_cfg['name']}' tại {out_dir}")
    print(f"     Tổng train: {len(new_images)} ảnh | {len(new_anns)} annotations | Chi tiết sinh thêm: {dict(gen_cnt)}")
    return out_dir
