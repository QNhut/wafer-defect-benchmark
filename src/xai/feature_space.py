"""2D Feature Space Visualization (PCA & t-SNE per class, with optional multi-epoch evolution)."""

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from ultralytics import RTDETR, YOLO

from src.models.rcnn_runner import _build_torchvision_rcnn
from src.utils.env_paths import get_split_coco_json, get_split_images_dir
from src.xai.runner import _load_rcnn_cfg, _resolve_model_meta
from src.xai.yolo_xai import _letterbox_image


def _discover_epoch_checkpoints(run_dir: Path, max_epochs: int = 5) -> List[Tuple[str, Path]]:
    """Find epoch checkpoints (if saved during training) + best checkpoint in chronological order."""
    run_dir = Path(run_dir)
    search_dirs = [
        run_dir / "weights",
        run_dir / "ultralytics_train" / "weights",
        run_dir / "rtdetr_train" / "weights",
    ]
    epoch_ckpts: Dict[int, Path] = {}
    best_ckpt: Optional[Path] = None

    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.pt")) + sorted(d.glob("*.pth")):
            name = p.name.lower()
            m = re.match(r"epoch[_\-]?(\d+)\.(pt|pth)$", name)
            if m:
                ep = int(m.group(1))
                epoch_ckpts.setdefault(ep, p)
            elif name in ("best.pt", "best.pth") and best_ckpt is None:
                best_ckpt = p

    ordered: List[Tuple[str, Path]] = []
    if epoch_ckpts:
        eps = sorted(epoch_ckpts.keys())
        if len(eps) > max_epochs - 1:
            idxs = np.linspace(0, len(eps) - 1, max_epochs - 1).round().astype(int)
            eps = sorted(set(eps[i] for i in idxs))
        for ep in eps:
            ordered.append((f"Epoch {ep}", epoch_ckpts[ep]))

    if best_ckpt is not None:
        ordered.append(("Best Checkpoint", best_ckpt))
    return ordered


def _roi_avg_pool_feature(
    feat_chw: torch.Tensor,
    x1_norm: float,
    y1_norm: float,
    x2_norm: float,
    y2_norm: float,
) -> np.ndarray:
    """Average-pool a [C, H, W] feature map over a normalized [0, 1] bounding box and L2-normalize."""
    _, fh, fw = feat_chw.shape
    ix1 = max(0, min(fw - 1, int(np.floor(x1_norm * fw))))
    iy1 = max(0, min(fh - 1, int(np.floor(y1_norm * fh))))
    ix2 = max(ix1 + 1, min(fw, int(np.ceil(x2_norm * fw))))
    iy2 = max(iy1 + 1, min(fh, int(np.ceil(y2_norm * fh))))
    vec = feat_chw[:, iy1:iy2, ix1:ix2].mean(dim=(1, 2)).detach().float().cpu().numpy()
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _select_stratified_images(coco_gt: dict, max_images: int = 200) -> Tuple[List[dict], Dict[int, List[dict]]]:
    """Select images stratified across all defect classes so rare classes (e.g., SEZ BURNT) are always included."""
    gt_by_img: Dict[int, List[dict]] = defaultdict(list)
    for a in coco_gt["annotations"]:
        gt_by_img[int(a["image_id"])].append(a)

    if max_images <= 0 or len(coco_gt["images"]) <= max_images:
        imgs = [inf for inf in coco_gt["images"] if gt_by_img.get(int(inf["id"]))]
        return imgs, gt_by_img

    by_cat: Dict[int, List[dict]] = defaultdict(list)
    for inf in coco_gt["images"]:
        anns = gt_by_img.get(int(inf["id"]), [])
        if not anns:
            continue
        by_cat[int(anns[0]["category_id"])].append(inf)

    selected: List[dict] = []
    used = set()
    cat_order = sorted(by_cat.keys())
    rnd = 0
    while len(selected) < max_images:
        added = False
        for cid in cat_order:
            if len(selected) >= max_images:
                break
            cands = by_cat[cid]
            if rnd < len(cands) and int(cands[rnd]["id"]) not in used:
                selected.append(cands[rnd])
                used.add(int(cands[rnd]["id"]))
                added = True
        if not added:
            break
        rnd += 1
    return selected, gt_by_img


def _extract_embeddings_single_ckpt(
    ckpt_path: Path,
    family: str,
    model_name: str,
    images: List[dict],
    gt_by_img: Dict[int, List[dict]],
    img_dir: Path,
    class_names: List[str],
    device: torch.device,
    imgsz: int = 640,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract multi-scale RoI-pooled neck embeddings for every GT defect instance."""
    embeddings: List[np.ndarray] = []
    labels: List[int] = []

    if family in ("yolo", "custom_yolo", "rtdetr"):
        if family == "custom_yolo":
            from src.models.custom_yolo.registry import register_custom_modules
            register_custom_modules()
        wrapper = YOLO(str(ckpt_path)) if family in ("yolo", "custom_yolo") else RTDETR(str(ckpt_path))
        net = wrapper.model.to(device).eval()
        head = net.model[-1]
        head_f = list(head.f) if isinstance(head.f, (list, tuple)) else [int(head.f)]
        acts: Dict[int, torch.Tensor] = {}
        hooks = []
        for idx in head_f:
            def _mk(k: int):
                def _h(mod, inp, out):
                    if isinstance(out, torch.Tensor):
                        acts[k] = out[0].detach()
                return _h
            hooks.append(net.model[idx].register_forward_hook(_mk(idx)))

        try:
            with torch.no_grad():
                for info in images:
                    im_bgr = cv2.imread(str(img_dir / info["file_name"]))
                    if im_bgr is None:
                        continue
                    im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
                    oh, ow = im_rgb.shape[:2]

                    if family in ("yolo", "custom_yolo"):
                        padded, ratio, (pad_l, pad_t), _ = _letterbox_image(im_rgb, imgsz)
                        x = torch.from_numpy(padded).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    else:
                        resized = cv2.resize(im_rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
                        x = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                        ratio, pad_l, pad_t = 1.0, 0, 0

                    acts.clear()
                    _ = net(x)
                    if not acts:
                        continue

                    for ann in gt_by_img.get(int(info["id"]), []):
                        bx, by, bw, bh = ann["bbox"]
                        if family in ("yolo", "custom_yolo"):
                            x1n = (bx * ratio + pad_l) / imgsz
                            y1n = (by * ratio + pad_t) / imgsz
                            x2n = ((bx + bw) * ratio + pad_l) / imgsz
                            y2n = ((by + bh) * ratio + pad_t) / imgsz
                        else:
                            x1n, y1n = bx / max(ow, 1), by / max(oh, 1)
                            x2n, y2n = (bx + bw) / max(ow, 1), (by + bh) / max(oh, 1)

                        vecs = [_roi_avg_pool_feature(acts[k], x1n, y1n, x2n, y2n) for k in head_f if k in acts]
                        if vecs:
                            embeddings.append(np.concatenate(vecs, axis=0))
                            labels.append(int(ann["category_id"]))
        finally:
            for h in hooks:
                h.remove()
            del wrapper, net
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elif family == "rcnn":
        repo_root = Path(__file__).resolve().parents[2]
        rcfg = _load_rcnn_cfg(model_name, repo_root)
        model = _build_torchvision_rcnn(
            arch=rcfg.get("arch", "fasterrcnn_resnet50_fpn_v2"),
            num_classes_with_bg=len(class_names) + 1,
            pretrained=False,
            min_size=int(rcfg.get("min_size", 640)),
            max_size=int(rcfg.get("max_size", 1024)),
            anchor_sizes=rcfg.get("anchor_sizes"),
        )
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        model.to(device).eval()

        fpn_acts: Dict[str, torch.Tensor] = {}

        def _h_fpn(mod, inp, out):
            if isinstance(out, dict):
                for k in ("0", "1", "2", "3"):
                    if k in out and isinstance(out[k], torch.Tensor):
                        fpn_acts[k] = out[k][0].detach()

        h = model.backbone.fpn.register_forward_hook(_h_fpn)
        try:
            with torch.no_grad():
                for info in images:
                    im_bgr = cv2.imread(str(img_dir / info["file_name"]))
                    if im_bgr is None:
                        continue
                    im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
                    oh, ow = im_rgb.shape[:2]
                    im_t = (torch.from_numpy(im_rgb).permute(2, 0, 1).float() / 255.0).to(device)

                    fpn_acts.clear()
                    _ = model([im_t])
                    if not fpn_acts:
                        continue

                    for ann in gt_by_img.get(int(info["id"]), []):
                        bx, by, bw, bh = ann["bbox"]
                        x1n, y1n = bx / max(ow, 1), by / max(oh, 1)
                        x2n, y2n = (bx + bw) / max(ow, 1), (by + bh) / max(oh, 1)
                        vecs = [
                            _roi_avg_pool_feature(fpn_acts[k], x1n, y1n, x2n, y2n)
                            for k in ("0", "1", "2", "3")
                            if k in fpn_acts
                        ]
                        if vecs:
                            embeddings.append(np.concatenate(vecs, axis=0))
                            labels.append(int(ann["category_id"]))
        finally:
            h.remove()
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if not embeddings:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=int)
    return np.stack(embeddings, axis=0).astype(np.float32), np.asarray(labels, dtype=int)


def _project_2d(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float], float]:
    """Return (coords_pca, coords_tsne, pca_var_ratio, sil_tsne)."""
    X_std = StandardScaler().fit_transform(X)
    n_samples = X_std.shape[0]

    pca_2d = PCA(n_components=2, random_state=42)
    coords_pca = pca_2d.fit_transform(X_std)
    var_ratio = (float(pca_2d.explained_variance_ratio_[0]), float(pca_2d.explained_variance_ratio_[1]))

    # Pre-reduce to <=50 dims before t-SNE for speed and stability
    n_pre = min(50, X_std.shape[1], max(2, n_samples - 1))
    X_pre = PCA(n_components=n_pre, random_state=42).fit_transform(X_std) if X_std.shape[1] > n_pre else X_std
    perp = float(min(30, max(5, (n_samples - 1) // 3)))
    tsne = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=42)
    coords_tsne = tsne.fit_transform(X_pre)
    return coords_pca, coords_tsne, var_ratio, X_std


def _scatter_by_class(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: np.ndarray,
    cat_map: Dict[int, str],
    colors: Dict[int, tuple],
    title: str,
    xlabel: str,
    ylabel: str,
    show_legend: bool = True,
) -> None:
    for cid in sorted(cat_map.keys()):
        mask = labels == cid
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        pts = coords[mask]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=26,
            alpha=0.75,
            color=colors[cid],
            edgecolors="white",
            linewidths=0.35,
            label=f"{cat_map[cid]} ({cnt})",
        )
        # Class centroid marker
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        ax.scatter(
            [cx],
            [cy],
            s=130,
            marker="*",
            color=colors[cid],
            edgecolors="black",
            linewidths=0.9,
            zorder=5,
        )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25)
    if show_legend:
        ax.legend(fontsize=7.8, loc="best", framealpha=0.88)


def plot_feature_space_for_experiment(
    run_dir: Path,
    clean_root: Path,
    split: str = "test",
    max_images: int = 200,
    out_dir: Optional[Path] = None,
    show: bool = True,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """
    Vẽ bản đồ không gian đặc trưng từng chấm (PCA & t-SNE) theo từng class lỗi wafer.
    Nếu `weights/` có nhiều checkpoint theo epoch (`epoch*.pt` + `best.pt`), tự động vẽ tiến hóa theo từng epoch.
    """
    run_dir = Path(run_dir)
    clean_root = Path(clean_root)
    meta, _ = _resolve_model_meta(run_dir)
    model_name, family, task = meta["model"], meta["family"], meta["task"]

    if family == "rfdetr":
        print(f"[SKIP Feature Space] {model_name}: family 'rfdetr' chưa hỗ trợ hook FPN trong feature_space.")
        return {}

    ckpts = _discover_epoch_checkpoints(run_dir)
    if not ckpts:
        raise FileNotFoundError(f"Không tìm thấy checkpoint nào trong {run_dir / 'weights'}")

    gt_json_path = get_split_coco_json(clean_root, split)
    img_dir = get_split_images_dir(clean_root, split)
    coco_gt = json.loads(gt_json_path.read_text(encoding="utf-8"))
    cats = sorted(coco_gt["categories"], key=lambda c: int(c["id"]))
    cat_map = {int(c["id"]): c["name"] for c in cats}
    class_names = [c["name"] for c in cats]

    cmap = plt.get_cmap("tab10")
    colors = {cid: cmap(i % 10) for i, cid in enumerate(sorted(cat_map.keys()))}

    images, gt_by_img = _select_stratified_images(coco_gt, max_images=max_images)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    print("=" * 72)
    print(
        f"[FEATURE SPACE] Model: {model_name} ({family}/{task}) | "
        f"Split: {split} ({len(images)} ảnh) | Checkpoints: {[lbl for lbl, _ in ckpts]}"
    )
    print("=" * 72)

    stats = {"model": model_name, "family": family, "checkpoints": []}

    if len(ckpts) == 1:
        lbl, ckpt_path = ckpts[0]
        X, y = _extract_embeddings_single_ckpt(
            ckpt_path=ckpt_path,
            family=family,
            model_name=model_name,
            images=images,
            gt_by_img=gt_by_img,
            img_dir=img_dir,
            class_names=class_names,
            device=dev,
        )
        if len(X) < 10 or len(set(y.tolist())) < 2:
            print(f"[SKIP] Quá ít mẫu hợp lệ ({len(X)}) để vẽ t-SNE/PCA.")
            return stats

        coords_pca, coords_tsne, (v1, v2), X_std = _project_2d(X)
        sil_feat = float(silhouette_score(X_std, y))
        sil_tsne = float(silhouette_score(coords_tsne, y))

        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
        _scatter_by_class(
            axes[0],
            coords_pca,
            y,
            cat_map,
            colors,
            title=f"PCA 2D Feature Space ({lbl}) | Sil(feat)={sil_feat:.3f}",
            xlabel=f"PC1 ({v1 * 100:.1f}% var)",
            ylabel=f"PC2 ({v2 * 100:.1f}% var)",
            show_legend=True,
        )
        _scatter_by_class(
            axes[1],
            coords_tsne,
            y,
            cat_map,
            colors,
            title=f"t-SNE 2D Feature Space ({lbl}) | Sil(2D)={sil_tsne:.3f}",
            xlabel="t-SNE Dim 1",
            ylabel="t-SNE Dim 2",
            show_legend=True,
        )
        fig.suptitle(
            f"[{model_name}] Bản đồ không gian đặc trưng theo từng lớp lỗi ({len(X)} đối tượng, split={split}) — ★ = Tâm cụm lớp",
            fontsize=11.5,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])

        stats["checkpoints"].append({
            "label": lbl,
            "num_instances": int(len(X)),
            "feat_dim": int(X.shape[1]),
            "silhouette_feat": round(sil_feat, 4),
            "silhouette_tsne": round(sil_tsne, 4),
        })
        print(
            f"  - {lbl}: {len(X)} instances (dim={X.shape[1]}) | "
            f"Silhouette(feat)={sil_feat:.4f} | Silhouette(t-SNE)={sil_tsne:.4f}"
        )
    else:
        n_ckpts = len(ckpts)
        fig, axes = plt.subplots(1, n_ckpts, figsize=(5.4 * n_ckpts, 5.4))
        if n_ckpts == 1:
            axes = [axes]
        for idx_c, (lbl, ckpt_path) in enumerate(ckpts):
            X, y = _extract_embeddings_single_ckpt(
                ckpt_path=ckpt_path,
                family=family,
                model_name=model_name,
                images=images,
                gt_by_img=gt_by_img,
                img_dir=img_dir,
                class_names=class_names,
                device=dev,
            )
            if len(X) < 10 or len(set(y.tolist())) < 2:
                axes[idx_c].axis("off")
                continue
            _, coords_tsne, _, X_std = _project_2d(X)
            sil_feat = float(silhouette_score(X_std, y))
            sil_tsne = float(silhouette_score(coords_tsne, y))
            _scatter_by_class(
                axes[idx_c],
                coords_tsne,
                y,
                cat_map,
                colors,
                title=f"{lbl} | Sil(2D)={sil_tsne:.3f}",
                xlabel="t-SNE Dim 1",
                ylabel="t-SNE Dim 2",
                show_legend=(idx_c == n_ckpts - 1),
            )
            stats["checkpoints"].append({
                "label": lbl,
                "num_instances": int(len(X)),
                "feat_dim": int(X.shape[1]),
                "silhouette_feat": round(sil_feat, 4),
                "silhouette_tsne": round(sil_tsne, 4),
            })
            print(
                f"  - {lbl}: {len(X)} instances (dim={X.shape[1]}) | "
                f"Silhouette(feat)={sil_feat:.4f} | Silhouette(t-SNE)={sil_tsne:.4f}"
            )
        fig.suptitle(
            f"[{model_name}] Tiến hóa không gian đặc trưng (t-SNE) qua các Epoch — ★ = Tâm cụm lớp",
            fontsize=11.5,
            fontweight="bold",
        )
        plt.tight_layout(rect=[0, 0, 1, 0.93])

    if out_dir is not None:
        save_path = Path(out_dir) / model_name / f"feature_space_tsne_pca_{split}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        stats["saved_png"] = str(save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return stats
