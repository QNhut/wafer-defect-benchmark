import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils

from src.utils.env_paths import get_split_coco_json, get_split_images_dir


def _decode_coco_mask(segm, h: int, w: int) -> Optional[np.ndarray]:
    if not segm:
        return None
    try:
        if isinstance(segm, list):
            rles = mask_utils.frPyObjects(segm, h, w)
            rle = mask_utils.merge(rles)
            return mask_utils.decode(rle).astype(bool)
        if isinstance(segm, dict) and "counts" in segm:
            rle = dict(segm)
            if isinstance(rle["counts"], list):
                rle = mask_utils.frPyObjects(rle, h, w)
            elif isinstance(rle["counts"], str):
                rle["counts"] = rle["counts"].encode("utf-8")
            m = mask_utils.decode(rle)
            if m.ndim == 3:
                m = m[:, :, 0]
            return m.astype(bool)
    except Exception:
        return None
    return None


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.35) -> None:
    if mask is None or mask.shape[:2] != img.shape[:2]:
        return
    if not np.any(mask):
        return
    overlay = np.array(color, dtype=np.float32)
    img[mask] = np.clip(img[mask].astype(np.float32) * (1.0 - alpha) + overlay * alpha, 0, 255).astype(np.uint8)


def _bbox_iou_xywh(box1: List[float], box2: List[float]) -> float:
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0.0:
        return 0.0
    union = max(0.0, w1) * max(0.0, h1) + max(0.0, w2) * max(0.0, h2) - inter
    return inter / max(union, 1e-9)


def draw_coco_comparison(
    img_path: Path,
    gt_anns: List[dict],
    pred_anns: List[dict],
    cat_map: Dict[int, str],
    score_thr: float = 0.25,
    out_path: Optional[Path] = None,
    suptitle: Optional[str] = None,
) -> None:
    im = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    im_gt, im_pr = im.copy(), im.copy()

    for a in gt_anns:
        m = _decode_coco_mask(a.get("segmentation"), h, w)
        if m is not None:
            _overlay_mask(im_gt, m, (0, 255, 0), alpha=0.32)
        x, y, bw, bh = [int(round(v)) for v in a["bbox"]]
        cv2.rectangle(im_gt, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(
            im_gt,
            cat_map.get(a["category_id"], str(a["category_id"])),
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    for a in pred_anns:
        if a.get("score", 1.0) < score_thr:
            continue
        m = _decode_coco_mask(a.get("segmentation"), h, w)
        if m is not None:
            _overlay_mask(im_pr, m, (255, 60, 60), alpha=0.35)
        x, y, bw, bh = [int(round(v)) for v in a["bbox"]]
        lbl = f"{cat_map.get(a['category_id'], str(a['category_id']))} {a['score']:.2f}"
        cv2.rectangle(im_pr, (x, y), (x + bw, y + bh), (255, 60, 60), 2)
        cv2.putText(
            im_pr,
            lbl,
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2,
        )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(im_gt)
    axes[0].set_title(f"Ground Truth ({len(gt_anns)} boxes)")
    kept_preds = [a for a in pred_anns if a.get("score", 1.0) >= score_thr]
    axes[1].imshow(im_pr)
    axes[1].set_title(f"Prediction ({len(kept_preds)} boxes, conf >= {score_thr})")
    for ax in axes:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="bold")
    plt.tight_layout()
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_training_curves(run_dir: Path, title_prefix: Optional[str] = None) -> None:
    """Vẽ biểu đồ quá trình huấn luyện (Loss / mAP) cho YOLO, RT-DETR và R-CNN."""
    run_dir = Path(run_dir)
    prefix = title_prefix or run_dir.name

    # 1. Ultralytics (YOLO / RT-DETR)
    csv_candidates = [
        run_dir / "ultralytics_train" / "results.csv",
        run_dir / "rtdetr_train" / "results.csv",
    ]
    for csv_path in csv_candidates:
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            df.columns = [c.strip() for c in df.columns]
            ep = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            loss_cols = [c for c in df.columns if "loss" in c.lower()]
            for c in loss_cols[:6]:
                axes[0].plot(ep, df[c], label=c)
            axes[0].set_title(f"{prefix} — Training/Val Losses")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend(fontsize=8)

            map_cols = [c for c in df.columns if "map" in c.lower()]
            best_ep = None
            for c in map_cols:
                axes[1].plot(ep, df[c], label=c)
            if map_cols:
                primary = next((c for c in map_cols if "50-95(B)" in c or "50-95" in c), map_cols[0])
                best_idx = int(df[primary].idxmax())
                best_ep = int(ep.iloc[best_idx])
                best_val = float(df[primary].iloc[best_idx])
                axes[1].axvline(best_ep, color="red", linestyle="--", alpha=0.6, label=f"Best ep={best_ep} ({best_val:.3f})")
            axes[1].set_title(f"{prefix} — Validation mAP")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("mAP")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(fontsize=8)
            plt.tight_layout()
            plt.show()
            return

    # 2. Torchvision R-CNN (train_history.json)
    hist_path = run_dir / "train_history.json"
    if hist_path.is_file():
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        if not hist:
            return
        df = pd.DataFrame(hist)

        if "val_mAP50" in df.columns and df["val_mAP50"].notna().any():
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
            axes[0].plot(df["epoch"], df["train_loss"], marker="o", markersize=3, label="Train Loss")
            axes[0].set_title(f"{prefix} — Training Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss")
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()

            val_df = df.dropna(subset=["val_mAP50"])
            axes[1].plot(val_df["epoch"], val_df["val_mAP50"], marker="o", markersize=3, label="Val BBox mAP@50")
            if "val_mAP50_95" in val_df.columns and val_df["val_mAP50_95"].notna().any():
                axes[1].plot(val_df["epoch"], val_df["val_mAP50_95"], marker="s", markersize=3, label="Val BBox mAP@50:95")
            best_idx = int(val_df["val_mAP50"].idxmax())
            best_ep = int(val_df.loc[best_idx, "epoch"])
            best_val = float(val_df.loc[best_idx, "val_mAP50"])
            axes[1].axvline(best_ep, color="red", linestyle="--", alpha=0.7, label=f"Best checkpoint ep={best_ep} (mAP50={best_val:.4f})")
            axes[1].set_title(f"{prefix} — Validation COCO mAP (Early Stopping)")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("mAP")
            axes[1].grid(True, alpha=0.3)
            axes[1].legend(fontsize=8.5)
            plt.tight_layout()
            plt.show()
            return

        best_idx = int(df["val_loss"].idxmin())
        best_ep = int(df.loc[best_idx, "epoch"])
        best_val = float(df.loc[best_idx, "val_loss"])

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(df["epoch"], df["train_loss"], marker="o", markersize=3, label="Train Loss")
        ax.plot(df["epoch"], df["val_loss"], marker="s", markersize=3, label="Val Loss")
        ax.axvline(best_ep, color="red", linestyle="--", alpha=0.7, label=f"Best checkpoint ep={best_ep} (val={best_val:.4f})")
        ax.set_title(f"{prefix} — Train vs Val Loss (Early Stopping)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show()
        return

    print(f"[INFO] Không tìm thấy log training (results.csv / train_history.json) trong {run_dir}")


def compute_confusion_matrix(
    gt_json: Path,
    pred_json: Path,
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
) -> Tuple[np.ndarray, List[str], List[dict]]:
    """Tính ma trận nhầm lẫn cho object detection (gồm lớp Background ở cuối) và thống kê lỗi từng ảnh."""
    with open(gt_json, encoding="utf-8") as f:
        coco_gt = json.load(f)
    with open(pred_json, encoding="utf-8") as f:
        preds = json.load(f)

    cats = sorted(coco_gt["categories"], key=lambda c: c["id"])
    cat_ids = [c["id"] for c in cats]
    cat_to_idx = {cid: i for i, cid in enumerate(cat_ids)}
    labels = [c["name"] for c in cats] + ["Background"]
    bg_idx = len(cats)
    cm = np.zeros((bg_idx + 1, bg_idx + 1), dtype=int)

    gt_by_img = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)

    pr_by_img = defaultdict(list)
    for p in preds:
        if p.get("score", 0.0) >= conf_thr:
            pr_by_img[p["image_id"]].append(p)

    per_image_errors = []
    for info in coco_gt["images"]:
        img_id = info["id"]
        gts = gt_by_img.get(img_id, [])
        prs = sorted(pr_by_img.get(img_id, []), key=lambda x: x.get("score", 0.0), reverse=True)

        matched_gt = set()
        tp = 0
        fp = 0
        miscls = 0
        fp_classes = []

        for p in prs:
            best_iou = 0.0
            best_j = -1
            for j, g in enumerate(gts):
                if j in matched_gt:
                    continue
                iou = _bbox_iou_xywh(p["bbox"], g["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j

            p_idx = cat_to_idx.get(p["category_id"], bg_idx)
            if best_iou >= iou_thr and best_j >= 0:
                matched_gt.add(best_j)
                g_idx = cat_to_idx.get(gts[best_j]["category_id"], bg_idx)
                cm[g_idx, p_idx] += 1
                if g_idx == p_idx:
                    tp += 1
                else:
                    miscls += 1
                    fp += 1
                    fp_classes.append(f"{labels[g_idx]}->{labels[p_idx]}")
            else:
                cm[bg_idx, p_idx] += 1
                fp += 1
                fp_classes.append(f"BG->{labels[p_idx]}")

        fn = 0
        fn_classes = []
        for j, g in enumerate(gts):
            if j not in matched_gt:
                g_idx = cat_to_idx.get(g["category_id"], bg_idx)
                cm[g_idx, bg_idx] += 1
                fn += 1
                fn_classes.append(labels[g_idx])

        per_image_errors.append({
            "image_id": img_id,
            "file_name": info["file_name"],
            "width": info["width"],
            "height": info["height"],
            "n_gt": len(gts),
            "n_pred": len(prs),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "miscls": miscls,
            "error_score": fn * 2 + fp + miscls,
            "fn_classes": fn_classes,
            "fp_classes": fp_classes,
        })

    return cm, labels, per_image_errors


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], title: str = "Confusion Matrix") -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.maximum(row_sums, 1), where=row_sums > 0)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, mat, fmt, sub_title in [
        (axes[0], cm, "d", f"{title} (Counts)"),
        (axes[1], cm_norm, ".2f", f"{title} (Row-Normalized)"),
    ]:
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        ax.set_title(sub_title)

        thresh = mat.max() / 2.0 if mat.max() > 0 else 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val > 0:
                    ax.text(
                        j, i, format(val, fmt),
                        ha="center", va="center",
                        color="white" if val > thresh else "black",
                        fontsize=7.5,
                    )
    plt.tight_layout()
    plt.show()


def plot_model_comparison(
    exp_dirs: Union[Path, str, Sequence[Union[Path, str]]],
    split: str = "test",
    clean_root: Optional[Union[Path, str]] = None,
    conf_thr: float = 0.25,
    iou_thr: float = 0.50,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Vẽ biểu đồ & trả về bảng so sánh tổng hợp (gồm mAP, AR@100, Recall/Precision/F1) + per-class AP@50."""
    if isinstance(exp_dirs, (str, Path)):
        roots = [Path(exp_dirs)]
    else:
        roots = [Path(p) for p in exp_dirs if p]

    by_run: Dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for mp in sorted(root.rglob(f"metrics_{split}.json")):
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                key = meta.get("run_name") or mp.parent.name
            except Exception:
                key = mp.parent.name
            by_run[key] = mp

    gt_path = get_split_coco_json(Path(clean_root), split) if clean_root else None
    has_gt = bool(gt_path and gt_path.is_file())

    rows = []
    per_cls_rows = []
    for mp in [by_run[k] for k in sorted(by_run.keys())]:
        m = json.loads(mp.read_text(encoding="utf-8"))
        bb = m.get("bbox", {})
        sg = m.get("segm", {})
        eff = m.get("efficiency", {})
        res_bb = m.get("bbox_by_res", {})

        recall_val = np.nan
        prec_val = np.nan
        f1_val = np.nan
        pred_path = mp.parent / f"preds_{split}_coco.json"
        if has_gt and pred_path.is_file():
            _, _, img_errors = compute_confusion_matrix(gt_path, pred_path, conf_thr=conf_thr, iou_thr=iou_thr)
            tp = sum(e["tp"] for e in img_errors)
            fn = sum(e["fn"] for e in img_errors)
            fp = sum(e["fp"] for e in img_errors)
            prec_val = tp / max(1, tp + fp)
            recall_val = tp / max(1, tp + fn)
            f1_val = (2.0 * prec_val * recall_val) / max(1e-9, prec_val + recall_val)

        rows.append({
            "run_name": m["run_name"],
            "model": m["model"],
            "family": m["family"],
            "task": m["task"],
            "bbox_mAP50": bb.get("mAP50", 0.0),
            "bbox_mAP50_95": bb.get("mAP50_95", 0.0),
            "bbox_mAP75": bb.get("mAP75", 0.0),
            "bbox_AR100": bb.get("AR100", 0.0),
            "Recall": round(float(recall_val), 4) if not np.isnan(recall_val) else np.nan,
            "Precision": round(float(prec_val), 4) if not np.isnan(prec_val) else np.nan,
            "F1": round(float(f1_val), 4) if not np.isnan(f1_val) else np.nan,
            "segm_mAP50": sg.get("mAP50", np.nan),
            "segm_mAP50_95": sg.get("mAP50_95", np.nan),
            "segm_AR100": sg.get("AR100", np.nan),
            "mAP50_224": res_bb.get("res_224x224", {}).get("mAP50", np.nan),
            "mAP50_gt224": res_bb.get("res_gt_224", {}).get("mAP50", np.nan),
            "params_M": eff.get("params_m", np.nan),
            "size_MB": eff.get("size_mb", np.nan),
            "FPS": eff.get("fps", np.nan),
        })
        cls_row = {"model": m["model"]}
        cls_row.update(bb.get("per_class_AP50", {}))
        per_cls_rows.append(cls_row)

    if not rows:
        print(f"[INFO] Chưa tìm thấy metrics_{split}.json trong {exp_dirs}")
        return pd.DataFrame(), pd.DataFrame()

    df = pd.DataFrame(rows).sort_values("bbox_mAP50_95", ascending=False).reset_index(drop=True)
    df_cls = pd.DataFrame(per_cls_rows).set_index("model").reindex(df["model"])

    # Biểu đồ 1: mAP & Recall tổng quan + Speed vs Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(df))
    has_recall = df["Recall"].notna().any()
    w = 0.22
    axes[0].bar(x - 1.5 * w, df["bbox_mAP50"], width=w, label="BBox mAP@50")
    axes[0].bar(x - 0.5 * w, df["bbox_mAP50_95"], width=w, label="BBox mAP@50:95")
    axes[0].bar(x + 0.5 * w, df["bbox_AR100"], width=w, label="BBox AR@100 (Recall)")
    if has_recall:
        axes[0].bar(x + 1.5 * w, df["Recall"].fillna(0), width=w, label=f"Recall@{conf_thr}")
    elif df["segm_mAP50_95"].notna().any():
        axes[0].bar(x + 1.5 * w, df["segm_mAP50_95"].fillna(0), width=w, label="Segm mAP@50:95")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["model"], rotation=20, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"So sánh mAP & Recall giữa các mô hình ({split})")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    sizes = df["params_M"].fillna(10).clip(lower=3) * 12
    axes[1].scatter(df["FPS"], df["bbox_mAP50_95"], s=sizes, alpha=0.8)
    for _, r in df.iterrows():
        axes[1].annotate(
            f"{r['model']}\n({r['params_M']:.1f}M)",
            (r["FPS"], r["bbox_mAP50_95"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    axes[1].set_xlabel("Tốc độ suy luận (FPS)")
    axes[1].set_ylabel("BBox mAP@50:95")
    axes[1].set_title("Đánh đổi Tốc độ (FPS) vs Độ chính xác (mAP@50:95)")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Biểu đồ 2: Heatmap AP@50 theo từng lớp lỗi
    if not df_cls.empty:
        fig, ax = plt.subplots(figsize=(max(9, len(df_cls.columns) * 1.2), max(3.5, len(df_cls) * 0.75)))
        vals = df_cls.fillna(0).values
        im = ax.imshow(vals, cmap="YlGnBu", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
        ax.set_xticks(np.arange(len(df_cls.columns)))
        ax.set_yticks(np.arange(len(df_cls.index)))
        ax.set_xticklabels(df_cls.columns, rotation=30, ha="right")
        ax.set_yticklabels(df_cls.index)
        ax.set_title(f"BBox AP@50 theo từng lớp lỗi ({split})")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                ax.text(
                    j, i, f"{vals[i, j]:.3f}",
                    ha="center", va="center",
                    color="white" if vals[i, j] > 0.55 else "black",
                    fontsize=8.5,
                )
        plt.tight_layout()
        plt.show()

    return df, df_cls


def plot_segmentation_comparison(
    exp_dirs: Union[Path, str, Sequence[Union[Path, str]]],
    split: str = "test",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """So sánh chuyên biệt cho các mô hình Instance Segmentation (Mask): bảng tổng hợp, biểu đồ & heatmap Mask AP@50 từng lớp."""
    if isinstance(exp_dirs, (str, Path)):
        roots = [Path(exp_dirs)]
    else:
        roots = [Path(p) for p in exp_dirs if p]

    by_run: Dict[str, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for mp in sorted(root.rglob(f"metrics_{split}.json")):
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                if meta.get("task") != "segment" or not meta.get("segm"):
                    continue
                key = meta.get("run_name") or mp.parent.name
            except Exception:
                continue
            by_run[key] = mp

    rows = []
    per_cls_rows = []
    for mp in [by_run[k] for k in sorted(by_run.keys())]:
        m = json.loads(mp.read_text(encoding="utf-8"))
        bb = m.get("bbox", {})
        sg = m.get("segm", {})
        eff = m.get("efficiency", {})
        res_sg = m.get("segm_by_res", {})
        rows.append({
            "run_name": m["run_name"],
            "model": m["model"],
            "family": m["family"],
            "segm_mAP50": sg.get("mAP50", 0.0),
            "segm_mAP50_95": sg.get("mAP50_95", 0.0),
            "segm_mAP75": sg.get("mAP75", 0.0),
            "segm_AR100": sg.get("AR100", 0.0),
            "bbox_mAP50": bb.get("mAP50", 0.0),
            "bbox_mAP50_95": bb.get("mAP50_95", 0.0),
            "segm_mAP50_224": res_sg.get("res_224x224", {}).get("mAP50", np.nan),
            "segm_mAP50_gt224": res_sg.get("res_gt_224", {}).get("mAP50", np.nan),
            "params_M": eff.get("params_m", np.nan),
            "FPS": eff.get("fps", np.nan),
        })
        cls_row = {"model": m["model"]}
        cls_row.update(sg.get("per_class_AP50", {}))
        per_cls_rows.append(cls_row)

    if not rows:
        print(f"[INFO] Chưa tìm thấy mô hình segmentation (có trường 'segm') trên split '{split}'.")
        return pd.DataFrame(), pd.DataFrame()

    df_seg = pd.DataFrame(rows).sort_values("segm_mAP50_95", ascending=False).reset_index(drop=True)
    df_seg_cls = pd.DataFrame(per_cls_rows).set_index("model").reindex(df_seg["model"])

    # Biểu đồ 1: So sánh Mask mAP50, Mask mAP50:95, Mask AR@100 (Recall) & BBox mAP50:95
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    x = np.arange(len(df_seg))
    w = 0.21
    axes[0].bar(x - 1.5 * w, df_seg["segm_mAP50"], width=w, label="Mask mAP@50")
    axes[0].bar(x - 0.5 * w, df_seg["segm_mAP50_95"], width=w, label="Mask mAP@50:95")
    axes[0].bar(x + 0.5 * w, df_seg["segm_AR100"], width=w, label="Mask AR@100 (Recall)")
    axes[0].bar(x + 1.5 * w, df_seg["bbox_mAP50_95"], width=w, label="BBox mAP@50:95")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_seg["model"], rotation=20, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Score")
    axes[0].set_title(f"So sánh Instance Segmentation (Mask mAP & Recall) — {split}")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5)

    sizes = df_seg["params_M"].fillna(10).clip(lower=3) * 12
    axes[1].scatter(df_seg["FPS"], df_seg["segm_mAP50_95"], s=sizes, alpha=0.85, color="darkorange")
    for _, r in df_seg.iterrows():
        axes[1].annotate(
            f"{r['model']}\n({r['params_M']:.1f}M)",
            (r["FPS"], r["segm_mAP50_95"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
        )
    axes[1].set_xlabel("Tốc độ suy luận (FPS)")
    axes[1].set_ylabel("Mask mAP@50:95")
    axes[1].set_title("Đánh đổi Tốc độ (FPS) vs Mask mAP@50:95")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # Biểu đồ 2: Heatmap Mask AP@50 từng lớp
    if not df_seg_cls.empty:
        fig, ax = plt.subplots(figsize=(max(9, len(df_seg_cls.columns) * 1.2), max(3.5, len(df_seg_cls) * 0.75)))
        vals = df_seg_cls.fillna(0).values
        im = ax.imshow(vals, cmap="YlOrRd", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
        ax.set_xticks(np.arange(len(df_seg_cls.columns)))
        ax.set_yticks(np.arange(len(df_seg_cls.index)))
        ax.set_xticklabels(df_seg_cls.columns, rotation=30, ha="right")
        ax.set_yticklabels(df_seg_cls.index)
        ax.set_title(f"Mask (Segm) AP@50 theo từng lớp lỗi ({split})")
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                ax.text(
                    j, i, f"{vals[i, j]:.3f}",
                    ha="center", va="center",
                    color="white" if vals[i, j] > 0.55 else "black",
                    fontsize=8.5,
                )
        plt.tight_layout()
        plt.show()

    return df_seg, df_seg_cls


def analyze_model_run(
    run_dir: Path,
    clean_root: Optional[Path] = None,
    split: str = "test",
    conf_thr: float = 0.25,
    iou_thr: float = 0.5,
    top_k_errors: int = 4,
) -> None:
    """Phân tích chuyên sâu 1 model: nhận xét tự động, training curves, confusion matrix và ảnh lỗi bắt kém nhất."""
    run_dir = Path(run_dir)
    metrics_path = run_dir / f"metrics_{split}.json"
    pred_path = run_dir / f"preds_{split}_coco.json"
    gt_path = get_split_coco_json(Path(clean_root), split) if clean_root else None
    has_gt = bool(gt_path and gt_path.is_file() and pred_path.is_file())

    if not metrics_path.is_file():
        print(f"[SKIP] Thiếu {metrics_path.name} trong {run_dir}")
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    model_name = metrics["model"]
    bb = metrics["bbox"]
    per_cls = bb.get("per_class_AP50", {})
    res_bb = metrics.get("bbox_by_res", {})

    print("=" * 72)
    print(f"PHÂN TÍCH CHI TIẾT MÔ HÌNH: {model_name} ({run_dir.name}) | Split: {split}")
    print("=" * 72)
    print(
        f"- BBox mAP@50 = {bb['mAP50']:.4f} | mAP@50:95 = {bb['mAP50_95']:.4f} | "
        f"AR@100 = {bb['AR100']:.4f} | FPS = {metrics.get('efficiency', {}).get('fps', 'N/A')}"
    )
    if "segm" in metrics and metrics["segm"]:
        sg = metrics["segm"]
        print(f"- Segm mAP@50 = {sg['mAP50']:.4f} | Segm mAP@50:95 = {sg['mAP50_95']:.4f}")
    if per_cls:
        sorted_cls = sorted(per_cls.items(), key=lambda kv: kv[1])
        weakest = ", ".join(f"{k} ({v:.3f})" for k, v in sorted_cls[:3])
        strongest = ", ".join(f"{k} ({v:.3f})" for k, v in sorted_cls[-2:][::-1])
        print(f"- Lớp bắt TỐT nhất (BBox AP@50): {strongest}")
        print(f"- Lớp bắt KÉM nhất (BBox AP@50): {weakest}")
    if res_bb:
        m224 = res_bb.get("res_224x224", {}).get("mAP50", None)
        mgt = res_bb.get("res_gt_224", {}).get("mAP50", None)
        if m224 is not None and mgt is not None:
            print(f"- Kiểm toán độ phân giải: ảnh 224x224 mAP@50={m224:.4f} vs ảnh >224 mAP@50={mgt:.4f}")

    # 1. Biểu đồ quá trình huấn luyện (luôn chạy được kể cả khi chưa có bộ ảnh local)
    plot_training_curves(run_dir, title_prefix=model_name)

    if not has_gt:
        print(
            "[INFO] Bỏ qua Ma trận nhầm lẫn & ảnh lỗi vì chưa tìm thấy dataset gốc (data/clean_v3). "
            "Hãy điền DATA_ROOT ở Cell 1 hoặc giải nén wafer_defect_clean_v3 vào data/clean_v3/ để xem thêm."
        )
        return

    cm, labels, img_errors = compute_confusion_matrix(gt_path, pred_path, conf_thr=conf_thr, iou_thr=iou_thr)
    total_tp = sum(e["tp"] for e in img_errors)
    total_fn = sum(e["fn"] for e in img_errors)
    total_fp = sum(e["fp"] for e in img_errors)
    prec = total_tp / max(1, total_tp + total_fp)
    rec = total_tp / max(1, total_tp + total_fn)

    n_cls = len(labels) - 1
    conf_pairs = []
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                conf_pairs.append((int(cm[i, j]), labels[i], labels[j]))
    conf_pairs.sort(reverse=True)

    print(
        f"- Tại ngưỡng conf>={conf_thr}, IoU>={iou_thr}: "
        f"TP={total_tp}, FN(bỏ sót)={total_fn}, FP(báo giả/nhầm lớp)={total_fp} "
        f"| Precision={prec:.3f}, Recall={rec:.3f}"
    )
    if conf_pairs:
        top_conf = "; ".join(f"{gt_l} -> {pr_l} ({cnt} lần)" for cnt, gt_l, pr_l in conf_pairs[:3])
        print(f"- Cặp lớp hay bị nhầm nhất: {top_conf}")
    else:
        print("- Cặp lớp hay bị nhầm: Không có nhầm lẫn chéo giữa các lớp ở ngưỡng hiện tại (lỗi chủ yếu là FN/FP với Background).")

    # 2. Ma trận nhầm lẫn
    plot_confusion_matrix(cm, labels, title=f"{model_name} ({split})")

    # 3. Hiển thị top-K ảnh bắt kém nhất (FN / FP cao nhất)
    worst = [e for e in sorted(img_errors, key=lambda x: x["error_score"], reverse=True) if e["error_score"] > 0][:top_k_errors]
    if not worst:
        print(f"[OK] Không có ảnh lỗi nào ở ngưỡng conf>={conf_thr}, IoU>={iou_thr}.")
        return

    with open(gt_path, encoding="utf-8") as f:
        coco_gt = json.load(f)
    with open(pred_path, encoding="utf-8") as f:
        preds = json.load(f)

    cat_map = {c["id"]: c["name"] for c in coco_gt["categories"]}
    gt_by_img = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    pr_by_img = defaultdict(list)
    for p in preds:
        pr_by_img[p["image_id"]].append(p)

    print(f"\nTop {len(worst)} ảnh bắt chưa tốt của {model_name} (GT xanh lá vs Dự đoán đỏ):")
    img_dir = get_split_images_dir(Path(clean_root), split)
    for idx, err in enumerate(worst, 1):
        fn_str = ", ".join(err["fn_classes"][:4]) if err["fn_classes"] else "Không"
        fp_str = ", ".join(err["fp_classes"][:4]) if err["fp_classes"] else "Không"
        suptitle = (
            f"[{idx}] {err['file_name']} ({err['width']}x{err['height']}) | "
            f"TP={err['tp']}, FN={err['fn']} (Bỏ sót: {fn_str}) | FP={err['fp']} (Sai/Nhầm: {fp_str})"
        )
        draw_coco_comparison(
            img_path=img_dir / err["file_name"],
            gt_anns=gt_by_img[err["image_id"]],
            pred_anns=pr_by_img[err["image_id"]],
            cat_map=cat_map,
            score_thr=conf_thr,
            suptitle=suptitle,
        )
