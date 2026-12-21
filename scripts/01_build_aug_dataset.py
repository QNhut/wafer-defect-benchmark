import argparse
import sys
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.augment.offline_builder import build_offline_augmented_dataset
from src.utils.env_paths import find_clean_data_root, resolve_work_roots


def main():
    parser = argparse.ArgumentParser(description="Tạo bộ dữ liệu train tăng cường offline (YOLO + COCO)")
    parser.add_argument("--aug", required=True, help="Đường dẫn tới file configs/aug/*.yaml")
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--data-root", default=None, help="Đường dẫn tới wafer_defect_clean_v3")
    parser.add_argument("--aug-root", default=None, help="Thư mục lưu dataset tăng cường")
    args = parser.parse_args()

    with open(args.base, encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    with open(args.aug, encoding="utf-8") as f:
        aug_cfg = yaml.safe_load(f)

    clean_root = find_clean_data_root(args.data_root)
    aug_root, _ = resolve_work_roots(aug_root=args.aug_root)
    out_dir = aug_root / aug_cfg["name"]

    build_offline_augmented_dataset(
        clean_root=clean_root,
        aug_cfg=aug_cfg,
        out_dir=out_dir,
        seed=int(base_cfg.get("seed", 42)),
    )


if __name__ == "__main__":
    main()
