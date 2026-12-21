from abc import ABC, abstractmethod
from pathlib import Path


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
