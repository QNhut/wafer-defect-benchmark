from collections import deque
import os
from pathlib import Path
from typing import Optional, Tuple
import zipfile
import yaml

_SKIP_SEARCH_DIRS = {
    "images",
    "labels",
    "labels_bbox",
    "annotations",
    "train",
    "valid",
    "test",
    "coco",
    "yolo_det",
    "yolo_seg",
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    "__MACOSX",
}


def detect_environment() -> str:
    if Path("/kaggle/working").exists():
        return "kaggle"
    if Path("/content").exists() and "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return "local"


def get_split_images_dir(root: Path, split: str) -> Path:
    """Hỗ trợ cả 2 cấu trúc: clean_v3 (images/<split>) và bộ tăng cường v3 (<split>/images)."""
    root = Path(root)
    c1 = root / "images" / split
    if c1.is_dir():
        return c1
    c2 = root / split / "images"
    if c2.is_dir():
        return c2
    return c1


def get_split_coco_json(root: Path, split: str) -> Path:
    """Hỗ trợ cả 2 cấu trúc: clean_v3 (annotations/instances_<split>.json) và bộ tăng cường v3 (coco/annotations/...)."""
    root = Path(root)
    c1 = root / "annotations" / f"instances_{split}.json"
    if c1.is_file():
        return c1
    c2 = root / "coco" / "annotations" / f"instances_{split}.json"
    if c2.is_file():
        return c2
    return c1


def get_split_yolo_labels_dir(root: Path, split: str, task: str = "segment") -> Path:
    """Hỗ trợ cả 2 cấu trúc nhãn YOLO-Seg và YOLO-Det."""
    root = Path(root)
    if task == "detect":
        for c in (
            root / "labels_bbox" / split,
            root / "yolo_det" / split / "labels",
            root / "yolo_det" / "labels" / split,
        ):
            if c.is_dir():
                return c
        return root / "labels_bbox" / split
    for c in (
        root / "labels" / split,
        root / split / "labels",
        root / "yolo_seg" / split / "labels",
    ):
        if c.is_dir():
            return c
    return root / "labels" / split


def _is_valid_clean_dir(p: Path) -> bool:
    return (
        p.is_dir()
        and get_split_images_dir(p, "train").is_dir()
        and get_split_coco_json(p, "train").is_file()
    )


def _hint_matches_name(dir_name: str, dataset_hint: str) -> bool:
    """So khớp tên thư mục với dataset_hint (hỗ trợ cả dạng đầy đủ lẫn rút gọn như capped_balanced)."""
    d_norm = dir_name.lower().replace("-", "_")
    h_norm = dataset_hint.lower().replace("-", "_")
    if h_norm in d_norm:
        return True
    # Hỗ trợ alias như wafer_defect_clean_capped_balanced -> wafer_defect_capped_balanced
    h_short = h_norm.replace("wafer_defect_clean_", "").replace("wafer_defect_", "")
    return bool(h_short) and h_short in d_norm


def _find_valid_clean_dir_under(
    root: Path,
    max_depth: int = 5,
    dataset_hint: Optional[str] = None,
) -> Optional[Path]:
    """BFS tìm thư mục dataset hợp lệ bên dưới `root` (ưu tiên khớp dataset_hint nếu có)."""
    if not root.is_dir():
        return None

    first_valid: Optional[Path] = None
    queue = deque([(root, 0)])
    while queue:
        cur, depth = queue.popleft()
        if _is_valid_clean_dir(cur):
            resolved = cur.resolve()
            if not dataset_hint or _hint_matches_name(cur.name, dataset_hint):
                return resolved
            if first_valid is None:
                first_valid = resolved
            continue
        if depth >= max_depth:
            continue
        try:
            children = sorted(cur.iterdir())
        except OSError:
            continue
        for sub in children:
            if sub.is_dir() and sub.name not in _SKIP_SEARCH_DIRS:
                queue.append((sub, depth + 1))
    return None if dataset_hint else first_valid


def _load_paths_cfg(paths_cfg_path: str) -> dict:
    cfg_path = Path(paths_cfg_path)
    if not cfg_path.is_file():
        repo_cfg = Path(__file__).resolve().parents[2] / paths_cfg_path
        if repo_cfg.is_file():
            cfg_path = repo_cfg
    if cfg_path.is_file():
        with open(cfg_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _format_kaggle_input_hint(kaggle_in: Path) -> str:
    if not kaggle_in.is_dir():
        return ""
    found_dirs = []
    try:
        for p in sorted(kaggle_in.iterdir()):
            if p.is_dir():
                found_dirs.append(str(p))
                if p.name == "datasets":
                    for owner in sorted(p.iterdir()):
                        if owner.is_dir():
                            for ds in sorted(owner.iterdir()):
                                if ds.is_dir():
                                    found_dirs.append(str(ds))
    except OSError:
        pass
    if not found_dirs:
        return " (Thư mục /kaggle/input đang trống — hãy kiểm tra đã Add Input dataset chưa)."
    preview = ", ".join(found_dirs[:8])
    return f" Các thư mục hiện có trong /kaggle/input: [{preview}]."


def find_clean_data_root(
    explicit_root: Optional[str] = None,
    paths_cfg_path: str = "configs/paths.yaml",
    dataset_hint: Optional[str] = None,
) -> Path:
    # 1. Ưu tiên tham số truyền trực tiếp (--data-root hoặc explicit_root)
    if explicit_root and str(explicit_root).strip():
        p = Path(str(explicit_root).strip()).expanduser().resolve()
        if p.is_file() and p.suffix.lower() == ".zip":
            extract_target = p.parent
            found = _find_valid_clean_dir_under(extract_target, max_depth=3, dataset_hint=dataset_hint)
            if not found:
                with zipfile.ZipFile(p, "r") as zf:
                    zf.extractall(extract_target)
                found = _find_valid_clean_dir_under(extract_target, max_depth=3, dataset_hint=dataset_hint)
            if found:
                return found
        found = _find_valid_clean_dir_under(p, max_depth=4, dataset_hint=dataset_hint)
        if not found and dataset_hint:
            found = _find_valid_clean_dir_under(p, max_depth=4)
        if found:
            return found
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu hợp lệ (cần có images/train và "
            f"annotations/instances_train.json, hint={dataset_hint}) tại: {p}"
        )

    # 2. Ưu tiên biến môi trường (được thiết lập từ Cell 1 của notebook hoặc shell)
    env_root = (
        os.environ.get("CLEAN_DATA_ROOT")
        or os.environ.get("WAFER_CLEAN_DATA_ROOT")
        or ""
    ).strip()
    if env_root:
        p = Path(env_root).expanduser().resolve()
        found = _find_valid_clean_dir_under(p, max_depth=4, dataset_hint=dataset_hint)
        if not found and dataset_hint:
            found = _find_valid_clean_dir_under(p, max_depth=4)
        if found:
            return found
        raise FileNotFoundError(
            f"Biến môi trường CLEAN_DATA_ROOT={p} không chứa dữ liệu hợp lệ "
            "(cần có images/train và annotations/instances_train.json)."
        )

    # 3. Đọc cấu hình từ configs/paths.yaml
    cfg = _load_paths_cfg(paths_cfg_path)
    if cfg.get("clean_data_root"):
        p = Path(str(cfg["clean_data_root"]).strip()).expanduser().resolve()
        found = _find_valid_clean_dir_under(p, max_depth=4, dataset_hint=dataset_hint)
        if found:
            return found

    # 4. Kiểm tra các vị trí mặc định ở Local / Colab
    if dataset_hint:
        # 4a. Kiểm tra data/clean/ (hỗ trợ cả thư mục đã giải nén và file .zip như Dataset_wafer_defect.zip)
        clean_local = Path("data/clean")
        if clean_local.is_dir():
            found = _find_valid_clean_dir_under(clean_local, max_depth=3, dataset_hint=dataset_hint)
            if found:
                return found
            for z in sorted(clean_local.glob("*.zip")):
                extract_dir = clean_local / z.stem
                if not extract_dir.exists():
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(z, "r") as zf:
                        zf.extractall(extract_dir)
                found = _find_valid_clean_dir_under(extract_dir, max_depth=3, dataset_hint=dataset_hint)
                if found:
                    return found

        # 4b. Kiểm tra data/augmented/
        aug_local = Path("data/augmented")
        if aug_local.is_dir():
            for p in sorted(aug_local.iterdir()):
                if p.is_dir() and _hint_matches_name(p.name, dataset_hint):
                    found = _find_valid_clean_dir_under(p, max_depth=3)
                    if found:
                        return found
            for z in sorted(aug_local.glob("*.zip")):
                if _hint_matches_name(z.name, dataset_hint):
                    extract_dir = aug_local / z.stem
                    extract_dir.mkdir(parents=True, exist_ok=True)
                    with zipfile.ZipFile(z, "r") as zf:
                        zf.extractall(extract_dir)
                    found = _find_valid_clean_dir_under(extract_dir, max_depth=3)
                    if found:
                        return found

    local_candidates = [
        Path("data/clean"),
        Path("data/clean_v3"),
        Path("data/wafer_defect_clean_v3"),
        Path("/content/wafer_defect_clean_v3"),
    ]
    for c in local_candidates:
        found = _find_valid_clean_dir_under(c, max_depth=3, dataset_hint=dataset_hint)
        if found:
            return found

    # 5. Tự động dò trong /kaggle/input (hỗ trợ cả /kaggle/input/<slug> và /kaggle/input/datasets/<owner>/<slug>/...)
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        if dataset_hint:
            found = _find_valid_clean_dir_under(kaggle_in, max_depth=6, dataset_hint=dataset_hint)
            if found:
                return found

        for hint in cfg.get("kaggle_dataset_hints", []):
            found = _find_valid_clean_dir_under(kaggle_in / hint, max_depth=4, dataset_hint=dataset_hint)
            if found:
                return found

        found = _find_valid_clean_dir_under(kaggle_in, max_depth=6)
        if found:
            return found

    kaggle_hint = _format_kaggle_input_hint(kaggle_in)
    raise FileNotFoundError(
        "Không tìm thấy thư mục wafer_defect_clean_v3 hợp lệ "
        "(cần có images/train và annotations/instances_train.json). "
        "Hãy thiết lập DATA_ROOT ở Cell 1 / biến môi trường CLEAN_DATA_ROOT, "
        "hoặc truyền --data-root /kaggle/input/<ten-dataset>/wafer_defect_clean_v3, "
        f"hoặc giải nén vào data/clean_v3/.{kaggle_hint}"
    )


def resolve_work_roots(
    aug_root: Optional[str] = None,
    exp_root: Optional[str] = None,
) -> Tuple[Path, Path]:
    env = detect_environment()
    if env == "kaggle":
        default_aug = Path("/kaggle/working/data/augmented")
        default_exp = Path("/kaggle/working/experiments")
    else:
        default_aug = Path("data/augmented")
        default_exp = Path("experiments")

    aug_val = (aug_root or os.environ.get("AUG_DATA_ROOT") or "").strip()
    exp_val = (exp_root or os.environ.get("EXPERIMENTS_ROOT") or "").strip()

    a_dir = Path(aug_val).expanduser().resolve() if aug_val else default_aug.resolve()
    e_dir = Path(exp_val).expanduser().resolve() if exp_val else default_exp.resolve()
    a_dir.mkdir(parents=True, exist_ok=True)
    e_dir.mkdir(parents=True, exist_ok=True)
    return a_dir, e_dir
