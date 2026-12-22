from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path


def is_clean_only_aug(aug_cfg: dict) -> bool:
    return bool(aug_cfg.get("disable_all_aug", False)) or aug_cfg.get("name") == "aug0_none"


def build_ultralytics_aug_kwargs(aug_cfg: dict) -> dict:
    """Trả về đầy đủ tham số augmentation cho Ultralytics; ép toàn bộ về 0/None ở chế độ Clean Only."""
    if is_clean_only_aug(aug_cfg):
        return {
            "hsv_h": 0.0,
            "hsv_s": 0.0,
            "hsv_v": 0.0,
            "degrees": 0.0,
            "translate": 0.0,
            "scale": 0.0,
            "shear": 0.0,
            "perspective": 0.0,
            "flipud": 0.0,
            "fliplr": 0.0,
            "bgr": 0.0,
            "mosaic": 0.0,
            "mixup": 0.0,
            "copy_paste": 0.0,
            "erasing": 0.0,
            "auto_augment": None,
            "close_mosaic": 0,
        }

    online = aug_cfg.get("online_aug", {})
    d4 = bool(online.get("d4_flip_rotate", False))
    photo = bool(online.get("photometric", False))
    return {
        "hsv_h": float(online.get("ultralytics_hsv_h", 0.015 if photo else 0.0)),
        "hsv_s": float(online.get("ultralytics_hsv_s", 0.4 if photo else 0.0)),
        "hsv_v": float(online.get("ultralytics_hsv_v", 0.3 if photo else 0.0)),
        "degrees": float(online.get("ultralytics_degrees", 0.0)),
        "translate": float(online.get("ultralytics_translate", 0.1 if d4 else 0.0)),
        "scale": float(online.get("ultralytics_scale", 0.25 if d4 else 0.0)),
        "shear": float(online.get("ultralytics_shear", 0.0)),
        "perspective": float(online.get("ultralytics_perspective", 0.0)),
        "flipud": 0.5 if d4 else 0.0,
        "fliplr": 0.5 if d4 else 0.0,
        "bgr": float(online.get("ultralytics_bgr", 0.0)),
        "mosaic": float(online.get("ultralytics_mosaic", 0.0)),
        "mixup": float(online.get("ultralytics_mixup", 0.0)),
        "copy_paste": float(online.get("ultralytics_copy_paste", 0.0)),
        "erasing": float(online.get("ultralytics_erasing", 0.0)),
        "auto_augment": online.get("ultralytics_auto_augment", None),
        "close_mosaic": int(online.get("ultralytics_close_mosaic", 0)),
    }


@contextmanager
def ultralytics_no_albumentations(disable: bool):
    """Tắt hoàn toàn pipeline Albumentations mặc định (Blur/MedianBlur/ToGray/CLAHE) của Ultralytics."""
    if not disable:
        yield
        return

    try:
        from ultralytics.data import augment as u_aug
    except Exception:
        yield
        return

    alb_cls = getattr(u_aug, "Albumentations", None)
    if alb_cls is None:
        yield
        return

    orig_init = alb_cls.__init__

    def _noop_init(self, p=1.0, *args, **kwargs):
        self.p = 0.0
        self.transform = None
        self.contains_spatial = False

    alb_cls.__init__ = _noop_init
    try:
        yield
    finally:
        alb_cls.__init__ = orig_init


class BaseModelRunner(ABC):
    def __init__(self, model_cfg: dict, aug_cfg: dict, base_cfg: dict, run_dir: Path):
        self.model_cfg = model_cfg
        self.aug_cfg = aug_cfg
        self.base_cfg = base_cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def train(self, clean_root: Path, train_root: Path) -> Path:
        """Huấn luyện model và trả về đường dẫn tới checkpoint best."""

    @abstractmethod
    def predict_coco(self, weights_path: Path, clean_root: Path, split: str, out_json: Path) -> Path:
        """Chạy suy luận trên valid/test của clean_root và xuất MS COCO predictions JSON."""

    @abstractmethod
    def profile_efficiency(self, weights_path: Path) -> dict:
        """Đo params_m, size_mb, latency_ms, fps."""
