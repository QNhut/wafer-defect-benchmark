import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import yaml

from src.utils.env_paths import (
    find_clean_data_root,
    get_split_coco_json,
    get_split_images_dir,
    resolve_work_roots,
)

CLEAN_ONLY_AUG_CFG = "configs/aug/aug0_none.yaml"

DEFAULT_REQUIRED_PKGS = {
    "ultralytics": "ultralytics",
    "albumentations": "albumentations",
    "pycocotools": "pycocotools",
    "shapely": "shapely>=2.0",
    "tabulate": "tabulate",
}


def ensure_packages(required_pkgs: Optional[Dict[str, str]] = None) -> None:
    """Chỉ pip install các gói còn thiếu để tiết kiệm thời gian khi chạy lại."""
    pkgs = required_pkgs or DEFAULT_REQUIRED_PKGS
    missing = [spec for mod, spec in pkgs.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Đang cài các gói còn thiếu:", missing)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-input", *missing],
            check=True,
        )
        print("[OK] Đã cài xong thư viện.")
    else:
        print("[OK] Tất cả thư viện cần thiết đã sẵn sàng.")


def setup_kaggle_paths(
    data_root: str = "",
    exp_root: Optional[str] = None,
    aug_cfg_path: str = CLEAN_ONLY_AUG_CFG,
    dataset_hint: Optional[str] = None,
    check_gpu: bool = True,
) -> Dict[str, str]:
    """Xác thực đường dẫn dataset (hỗ trợ cả clean_v3 lẫn bộ tăng cường v3), cố định env và in báo cáo GPU/Disk."""
    for k in ("CLEAN_DATA_ROOT", "EXPERIMENTS_ROOT"):
        os.environ.pop(k, None)

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    aug_name = Path(aug_cfg_path).stem
    default_exp_name = "experiments_clean" if aug_name == "aug0_none" else f"experiments_{aug_name}"
    exp_target = exp_root or str(work_dir / default_exp_name)

    clean_path = find_clean_data_root(data_root or None, dataset_hint=dataset_hint)
    _, exp_path = resolve_work_roots(exp_root=exp_target)

    clean_str = str(clean_path)
    exp_str = str(exp_path)
    os.environ["CLEAN_DATA_ROOT"] = clean_str
    os.environ["EXPERIMENTS_ROOT"] = exp_str

    split_counts = {}
    for sp in ("train", "valid", "test"):
        img_dir = get_split_images_dir(clean_path, sp)
        ann_file = get_split_coco_json(clean_path, sp)
        assert img_dir.is_dir(), f"Thiếu thư mục ảnh: {img_dir}"
        assert ann_file.is_file(), f"Thiếu file annotation: {ann_file}"
        split_counts[sp] = sum(1 for f in img_dir.iterdir() if f.is_file())

    gpu_info = "CPU (Notebook tổng hợp)"
    if check_gpu:
        import torch
        if torch.cuda.is_available():
            gpu_info = (
                f"{torch.cuda.get_device_name(0)} ({torch.cuda.device_count()}x, "
                f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB)"
            )
        else:
            gpu_info = "CPU (CẢNH BÁO: Chưa bật GPU Accelerator!)"

    free_gb = shutil.disk_usage(work_dir).free / 1024**3
    print("=" * 68)
    print("GPU           :", gpu_info)
    print(f"Disk trống    : {free_gb:.1f} GB ({work_dir})")
    print("Dataset root  :", clean_str)
    print("Số ảnh splits :", split_counts)
    print("Chế độ data   :", aug_cfg_path)
    print("Exp output    :", exp_str)
    print("=" * 68)

    return {
        "CLEAN_DATA_ROOT": clean_str,
        "EXPERIMENTS_ROOT": exp_str,
        "WORK_DIR": str(work_dir),
    }


def cleanup_run_artifacts(run_dir: Path, keep_last_ckpt: bool = False) -> None:
    """Dọn thư mục tạm trung gian để output Kaggle nhẹ, dễ gắn làm Input cho Notebook 05."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return

    for tmp_pattern in ("ultralytics_view_*", "rfdetr_dataset"):
        for tmp_dir in run_dir.glob(tmp_pattern):
            if tmp_dir.is_dir():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    for sub_name in ("ultralytics_train", "rtdetr_train", "yoloworld_train"):
        sub_dir = run_dir / sub_name
        if not sub_dir.is_dir():
            continue
        w_dir = sub_dir / "weights"
        if w_dir.is_dir():
            shutil.rmtree(w_dir, ignore_errors=True)

    # Với RF-DETR, giữ lại log.txt & train_history.json, xóa bản checkpoint .pth trùng lặp trong rfdetr_train/
    rf_dir = run_dir / "rfdetr_train"
    if rf_dir.is_dir():
        for pth in rf_dir.glob("*.pth"):
            try:
                pth.unlink()
            except OSError:
                pass

    if not keep_last_ckpt:
        for last_file in (run_dir / "weights").glob("last.*"):
            try:
                last_file.unlink()
            except OSError:
                pass


def train_dataset_model(
    model_cfg_path: str,
    aug_cfg_path: str = CLEAN_ONLY_AUG_CFG,
    clean_data_root: Optional[str] = None,
    experiments_root: Optional[str] = None,
    epochs: Optional[int] = None,
    patience: Optional[int] = None,
    batch: Optional[int] = None,
    seed: Optional[int] = None,
    stage_name: Optional[str] = None,
    skip_if_done: bool = True,
    cleanup_temp: bool = True,
    keep_last_ckpt: bool = False,
) -> Path:
    """Huấn luyện & đánh giá chuẩn COCO 1 mô hình trên bất kỳ bộ dữ liệu nào (clean hoặc prebuilt augmented)."""
    import torch

    clean_root = clean_data_root or os.environ.get("CLEAN_DATA_ROOT")
    exp_root = experiments_root or os.environ.get("EXPERIMENTS_ROOT")
    if not clean_root or not exp_root:
        raise RuntimeError("Chưa thiết lập CLEAN_DATA_ROOT / EXPERIMENTS_ROOT. Hãy chạy Cell 1 trước.")

    with open("configs/base.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(model_cfg_path, encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)
    with open(aug_cfg_path, encoding="utf-8") as f:
        acfg = yaml.safe_load(f)

    imgsz = int(mcfg.get("imgsz", base_cfg.get("imgsz", 640)))
    resolved_seed = int(seed if seed is not None else base_cfg.get("seed", 42))
    resolved_aug_name = str(stage_name).strip() if stage_name else acfg["name"]
    run_name = f"{mcfg['name']}__{resolved_aug_name}__{imgsz}__s{resolved_seed}"
    run_dir = Path(exp_root) / run_name

    if skip_if_done and (run_dir / "metrics_test.json").is_file():
        print(f"[SKIP] {run_name} đã hoàn tất đánh giá (tìm thấy metrics_test.json).")
        return run_dir

    cmd = [
        sys.executable,
        "scripts/02_train.py",
        "--model", model_cfg_path,
        "--aug", aug_cfg_path,
        "--data-root", clean_root,
        "--exp-root", exp_root,
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if patience is not None:
        cmd.extend(["--patience", str(patience)])
    if batch is not None:
        cmd.extend(["--batch", str(batch)])
    if seed is not None:
        cmd.extend(["--seed", str(resolved_seed)])
    if stage_name:
        cmd.extend(["--stage-name", resolved_aug_name])

    print("\n" + "=" * 72)
    print(">> Running:", " ".join(cmd))
    print("=" * 72)
    try:
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cleanup_temp:
        cleanup_run_artifacts(run_dir, keep_last_ckpt=keep_last_ckpt)

    ckpts = sorted((run_dir / "weights").glob("*.*")) if (run_dir / "weights").is_dir() else []
    print(f"[DONE] {run_name} | Checkpoints giữ lại: {[c.name for c in ckpts]}")
    return run_dir


def train_clean_model(
    model_cfg_path: str,
    clean_data_root: Optional[str] = None,
    experiments_root: Optional[str] = None,
    epochs: Optional[int] = None,
    patience: Optional[int] = None,
    batch: Optional[int] = None,
    skip_if_done: bool = True,
    cleanup_temp: bool = True,
    keep_last_ckpt: bool = False,
) -> Path:
    """Wrapper tương thích ngược cho bộ notebook aug0_clean."""
    return train_dataset_model(
        model_cfg_path=model_cfg_path,
        aug_cfg_path=CLEAN_ONLY_AUG_CFG,
        clean_data_root=clean_data_root,
        experiments_root=experiments_root,
        epochs=epochs,
        patience=patience,
        batch=batch,
        skip_if_done=skip_if_done,
        cleanup_temp=cleanup_temp,
        keep_last_ckpt=keep_last_ckpt,
    )


def discover_experiment_runs(
    exp_roots: Union[Path, str, Sequence[Union[Path, str]]],
    split: str = "test",
) -> List[Path]:
    """Quét 1 hoặc nhiều thư mục (kể cả Kaggle Notebook Outputs trong /kaggle/input) để gom các run chứa metrics_{split}.json."""
    if isinstance(exp_roots, (str, Path)):
        roots = [Path(exp_roots)]
    else:
        roots = [Path(r) for r in exp_roots if r]

    found_by_name: Dict[str, Path] = {}
    target_file = f"metrics_{split}.json"

    for root in roots:
        if not root.is_dir():
            continue
        for mp in sorted(root.rglob(target_file)):
            rdir = mp.parent
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                key = meta.get("run_name") or rdir.name
            except Exception:
                key = rdir.name
            found_by_name[key] = rdir.resolve()

    return [found_by_name[k] for k in sorted(found_by_name.keys())]
