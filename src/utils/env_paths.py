import os
from pathlib import Path
from typing import Optional, Tuple
import yaml


def detect_environment() -> str:
    if Path("/kaggle/working").exists():
        return "kaggle"
    if Path("/content").exists() and "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    return "local"


def _is_valid_clean_dir(p: Path) -> bool:
    return (
        p.is_dir()
        and (p / "images" / "train").is_dir()
        and (p / "annotations" / "instances_train.json").is_file()
    )


def find_clean_data_root(
    explicit_root: Optional[str] = None,
    paths_cfg_path: str = "configs/paths.yaml",
) -> Path:
    if explicit_root:
        p = Path(explicit_root).expanduser().resolve()
        if _is_valid_clean_dir(p):
            return p
        for sub in p.iterdir():
            if sub.is_dir() and _is_valid_clean_dir(sub):
                return sub
        raise FileNotFoundError(f"Không tìm thấy dữ liệu clean_v3 hợp lệ tại: {p}")

    cfg = {}
    if Path(paths_cfg_path).is_file():
        with open(paths_cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    if cfg.get("clean_data_root"):
        p = Path(cfg["clean_data_root"]).expanduser().resolve()
        if _is_valid_clean_dir(p):
            return p

    candidates = [
        Path("data/clean_v3"),
        Path("data/wafer_defect_clean_v3"),
        Path("/content/wafer_defect_clean_v3"),
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        # Kaggle Dataset mounts under /kaggle/input/datasets/<owner>/<dataset-slug>.
        candidates.extend(
            [
                kaggle_in
                / "datasets"
                / "quocnhut"
                / "wafer-defect-clean-v3"
                / "wafer_defect_clean_v3",
                kaggle_in
                / "datasets"
                / "quocnhut"
                / "wafer-defect-clean-v3",
            ]
        )
        for hint in cfg.get("kaggle_dataset_hints", []):
            candidates.append(kaggle_in / hint)
            candidates.append(kaggle_in / hint / "wafer_defect_clean_v3")
        for p in sorted(kaggle_in.glob("*")):
            candidates.append(p)
            candidates.append(p / "wafer_defect_clean_v3")

    for c in candidates:
        if _is_valid_clean_dir(c):
            return c.resolve()

    raise FileNotFoundError(
        "Không tìm thấy thư mục wafer_defect_clean_v3. "
        "Hãy truyền --data-root /kaggle/input/<ten-dataset>/wafer_defect_clean_v3 "
        "hoặc giải nén vào data/clean_v3/."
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

    a_dir = Path(aug_root).expanduser().resolve() if aug_root else default_aug.resolve()
    e_dir = Path(exp_root).expanduser().resolve() if exp_root else default_exp.resolve()
    a_dir.mkdir(parents=True, exist_ok=True)
    e_dir.mkdir(parents=True, exist_ok=True)
    return a_dir, e_dir
