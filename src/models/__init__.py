from src.models.yolo_runner import YoloRunner
from src.models.rtdetr_runner import RtDetrRunner
from src.models.rfdetr_runner import RfDetrRunner
from src.models.rcnn_runner import RcnnRunner

RUNNER_REGISTRY = {
    "yolo": YoloRunner,
    "rtdetr": RtDetrRunner,
    "rfdetr": RfDetrRunner,
    "rcnn": RcnnRunner,
}


def build_runner(model_cfg: dict, aug_cfg: dict, base_cfg: dict, run_dir):
    fam = model_cfg["family"].lower()
    if fam not in RUNNER_REGISTRY:
        raise ValueError(f"Họ model chưa hỗ trợ: {fam}. Hợp lệ: {list(RUNNER_REGISTRY)}")
    return RUNNER_REGISTRY[fam](model_cfg, aug_cfg, base_cfg, run_dir)
