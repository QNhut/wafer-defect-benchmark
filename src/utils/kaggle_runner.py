import gc
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import yaml

from src.utils.env_paths import find_clean_data_root, resolve_work_roots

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
    check_gpu: bool = True,
) -> Dict[str, str]:
    """Xác thực đường dẫn data clean, cố định biến môi trường và in báo cáo GPU/Disk/Dataset."""
    for k in ("CLEAN_DATA_ROOT", "EXPERIMENTS_ROOT"):
        os.environ.pop(k, None)

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
    exp_target = exp_root or str(work_dir / "experiments_clean")

    clean_path = find_clean_data_root(data_root or None)
    _, exp_path = resolve_work_roots(exp_root=exp_target)

    clean_str = str(clean_path)
    exp_str = str(exp_path)
    os.environ["CLEAN_DATA_ROOT"] = clean_str
    os.environ["EXPERIMENTS_ROOT"] = exp_str

    split_counts = {}
    for sp in ("train", "valid", "test"):
        img_dir = clean_path / "images" / sp
        ann_file = clean_path / "annotations" / f"instances_{sp}.json"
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
    print("Clean dataset :", clean_str)
    print("Số ảnh splits :", split_counts)
    print("Chế độ data   : CLEAN ONLY (", CLEAN_ONLY_AUG_CFG, ")")
    print("Exp output    :", exp_str)
    print("=" * 68)

    return {
        "CLEAN_DATA_ROOT": clean_str,
        "EXPERIMENTS_ROOT": exp_str,
        "WORK_DIR": str(work_dir),
    }


def cleanup_run_artifacts(run_dir: Path, keep_last_ckpt: bool = False) -> None:
    """Dọn thư mục tạm trung gian để output Kaggle nhẹ, dễ gắn làm Input cho Notebook 04."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        return

    # Xóa ultralytics_view_* (chỉ chứa symlink & cache .npy tạm)
    for view_dir in run_dir.glob("ultralytics_view_*"):
        if view_dir.is_dir():
            shutil.rmtree(view_dir, ignore_errors=True)

    # Giữ lại results.csv từ ultralytics_train / rtdetr_train, xóa bản weights trùng lặp bên trong
    for sub_name in ("ultralytics_train", "rtdetr_train"):
        sub_dir = run_dir / sub_name
        if not sub_dir.is_dir():
            continue
        w_dir = sub_dir / "weights"
        if w_dir.is_dir():
            shutil.rmtree(w_dir, ignore_errors=True)

    if not keep_last_ckpt:
        for last_file in (run_dir / "weights").glob("last.*"):
            try:
                last_file.unlink()
            except OSError:
                pass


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
    """Huấn luyện & đánh giá chuẩn COCO 1 mô hình trên data CLEAN (aug0_none.yaml)."""
    import torch

    clean_root = clean_data_root or os.environ.get("CLEAN_DATA_ROOT")
    exp_root = experiments_root or os.environ.get("EXPERIMENTS_ROOT")
    if not clean_root or not exp_root:
        raise RuntimeError("Chưa thiết lập CLEAN_DATA_ROOT / EXPERIMENTS_ROOT. Hãy chạy Cell 1 trước.")

    with open("configs/base.yaml", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(model_cfg_path, encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)

    imgsz = int(mcfg.get("imgsz", base_cfg.get("imgsz", 640)))
    seed = int(base_cfg.get("seed", 42))
    run_name = f"{mcfg['name']}__aug0_none__{imgsz}__s{seed}"
    run_dir = Path(exp_root) / run_name

    if skip_if_done and (run_dir / "metrics_test.json").is_file():
        print(f"[SKIP] {run_name} đã hoàn tất đánh giá (tìm thấy metrics_test.json).")
        return run_dir

    cmd = [
        sys.executable,
        "scripts/02_train.py",
        "--model", model_cfg_path,
        "--aug", CLEAN_ONLY_AUG_CFG,
        "--data-root", clean_root,
        "--exp-root", exp_root,
    ]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    if patience is not None:
        cmd.extend(["--patience", str(patience)])
    if batch is not None:
        cmd.extend(["--batch", str(batch)])

    print("\n" + "=" * 72)
    print(">> Running:", " ".join(cmd))
    print("=" * 72)
    try:
        subprocess.run(cmd, check=True)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cleanup_temp:
        cleanup_run_artifacts(run_dir, keep_last_ckpt=keep_last_ckpt)

    ckpts = sorted((run_dir / "weights").glob("*.*")) if (run_dir / "weights").is_dir() else []
    print(f"[DONE] {run_name} | Checkpoints giữ lại: {[c.name for c in ckpts]}")
    return run_dir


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
