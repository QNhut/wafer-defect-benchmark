"""Quick smoke test for SiED-YOLO, SOD-YOLO, and WaveMamba-YOLO.

Verifies for all 3 architectures before full training:
    1. YAML model instantiation via `register_custom_modules()` + `build_custom_yolo()`.
    2. Params / GFLOPs calculation and forward pass on a dummy tensor.
    3. Forward + backward pass with custom loss (Inner-CIoU for SiED-YOLO; CIoU for SOD-YOLO & WaveMamba)
       verifying finite loss and non-zero gradients across custom layers.
    4. Checkpoint save/reload round-trip (`torch.save` -> `YOLO(ckpt_path)`).
    5. XAI (`CustomYoloXAIExplainer`) on a real sample image from `wafer_defect_capped_balanced/images/test/`,
       verifying valid Grad-CAM++ & EigenCAM heatmaps, target_layers hooks, and `weights_unchanged=True`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.custom_yolo import (
    build_custom_yolo,
    compute_model_stats,
    register_custom_modules,
)
from src.utils.env_paths import find_clean_data_root, get_split_images_dir
from src.xai.core import render_xai_panel
from src.xai.custom_yolo_xai import CustomYoloXAIExplainer

DEFAULT_MODEL_CONFIGS = [
    "configs/models/custom_yolo/sied_yolo_det.yaml",
    "configs/models/custom_yolo/sod_yolo_det.yaml",
    "configs/models/custom_yolo/wavemamba_yolo_det.yaml",
]


def _make_dummy_batch(imgsz: int, device: torch.device) -> dict:
    """Create a synthetic Ultralytics detection training batch (batch_size=2, 2 boxes per image)."""
    return {
        "img": torch.rand(2, 3, imgsz, imgsz, device=device),
        "batch_idx": torch.tensor([0.0, 0.0, 1.0, 1.0], device=device),
        "cls": torch.tensor([[0.0], [2.0], [5.0], [6.0]], device=device),
        "bboxes": torch.tensor(
            [
                [0.50, 0.50, 0.12, 0.12],
                [0.25, 0.30, 0.08, 0.08],
                [0.65, 0.45, 0.18, 0.10],
                [0.40, 0.70, 0.10, 0.10],
            ],
            device=device,
        ),
    }


def _find_sample_image(dataset_hint: str = "wafer_defect_capped_balanced") -> Path:
    clean_root = find_clean_data_root(dataset_hint=dataset_hint)
    test_dir = get_split_images_dir(clean_root, "test")
    imgs = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not imgs:
        raise FileNotFoundError(f"Không tìm thấy ảnh test trong {test_dir}")
    return imgs[0]


def test_single_model(
    cfg_path: str,
    sample_image: Path,
    imgsz: int = 320,
    device_str: str | None = None,
    save_xai_dir: Path | None = None,
) -> dict:
    with open(cfg_path, encoding="utf-8") as f:
        mcfg = yaml.safe_load(f)

    name = mcfg["name"]
    arch_yaml = mcfg["arch_yaml"]
    loss_type = mcfg.get("loss_type", "ciou")
    inner_ratio = mcfg.get("inner_iou_ratio", 0.75)
    dev = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    print("\n" + "=" * 78)
    print(f"[SMOKE TEST] {name} | YAML={arch_yaml} | loss={loss_type} | device={dev}")
    print("=" * 78)

    # 1. Build from YAML & compute stats
    yolo = build_custom_yolo(arch_yaml, loss_type=loss_type, inner_iou_ratio=inner_ratio)
    stats = compute_model_stats(yolo, imgsz=imgsz, device=str(dev))
    print(
        f"  [1/4] Build & Forward OK | Params={stats['params_m']:.3f}M | "
        f"GFLOPs@{imgsz}={stats['gflops']} | Out={stats['output_shape']}"
    )

    # 2. Forward + Backward with custom loss
    net = yolo.model.to(dev)
    net.train()
    net.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    criterion = net.init_criterion()
    batch = _make_dummy_batch(imgsz=imgsz, device=dev)

    preds = net(batch["img"])
    loss_vec, loss_items = criterion(preds, batch)
    loss_total = loss_vec.sum()
    assert torch.isfinite(loss_total), f"Loss is not finite: {loss_total}"

    net.zero_grad(set_to_none=True)
    loss_total.backward()

    grad_nonzero = sum(1 for p in net.parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0.0)
    total_params_tensors = sum(1 for p in net.parameters() if p.requires_grad)
    assert grad_nonzero > 0, "No gradients flowed through the model!"
    print(
        f"  [2/4] Backward & Loss OK | criterion={criterion.__class__.__name__} "
        f"(bbox_loss={criterion.bbox_loss.__class__.__name__}) | "
        f"loss_total={float(loss_total.item()):.4f} | grad_tensors={grad_nonzero}/{total_params_tensors}"
    )

    # 3. Verify custom layers present + checkpoint pickle/deepcopy/fuse round-trip + AMP autocast
    expected_types = mcfg.get("xai_target_types", [])
    present_types = {m.__class__.__name__ for m in net.model}
    missing = [t for t in expected_types if t not in present_types]
    assert not missing, f"Missing expected custom layer types: {missing}"

    # Verify pickling (torch.save) & reload (what Ultralytics does at end of every epoch on Kaggle!)
    from copy import deepcopy
    from ultralytics import YOLO as _YOLO

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_ckpt = Path(tf.name)
    try:
        ckpt_copy = deepcopy(net).cpu().eval()
        torch.save({"model": ckpt_copy, "epoch": 0}, tmp_ckpt)
        reloaded = _YOLO(str(tmp_ckpt))
        reloaded.model.fuse()
        # Verify channels_last (NHWC) + AMP autocast forward (exact Ultralytics 8.4+ CUDA path!)
        reloaded.model = reloaded.model.to(device=dev, memory_format=torch.channels_last)
        amp_dtype = torch.float16 if dev.type == "cuda" else torch.bfloat16
        x_nhwc = torch.randn(1, 3, imgsz, imgsz, device=dev).to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype):
            _ = reloaded.model(x_nhwc)
    finally:
        tmp_ckpt.unlink(missing_ok=True)
    print(f"  [3/4] Custom Layers + Pickle/Save/Reload + Fuse + channels_last + AMP Verified: {expected_types}")

    # 4. XAI smoke test on a real wafer test image
    net.eval()
    explainer = CustomYoloXAIExplainer(
        yolo_instance=yolo,
        model_name=name,
        task=mcfg.get("task", "detect"),
        imgsz=imgsz,
        device=str(dev),
        target_layer_types=expected_types,
    )
    xai_results = explainer.explain_image(
        image_path=sample_image,
        conf_thr=0.01,
        max_detections=1,
        fallback_top1=True,
    )
    assert len(xai_results) == 1, f"Expected 1 XAIResult, got {len(xai_results)}"
    res = xai_results[0]
    assert res.diagnostics.get("weights_unchanged") is True, "XAI modified model weights!"
    assert res.heatmap_primary.shape == res.image_rgb.shape[:2], "Heatmap shape mismatch!"
    assert res.heatmap_secondary is not None and res.heatmap_secondary.shape == res.image_rgb.shape[:2]

    if save_xai_dir is not None:
        out_png = save_xai_dir / f"smoke_xai_{name}.png"
        render_xai_panel(res, out_path=out_png, show=False)

    print(
        f"  [4/4] XAI OK | img={sample_image.name} | layers={len(res.target_layers)} "
        f"({res.target_layers[:3]}...) | weights_unchanged={res.diagnostics['weights_unchanged']}"
    )
    return {
        "model": name,
        "params_m": stats["params_m"],
        "gflops": stats["gflops"],
        "loss_total": round(float(loss_total.item()), 4),
        "xai_layers": res.target_layers,
        "status": "PASS",
    }


def main():
    parser = argparse.ArgumentParser(description="Smoke test SiED-YOLO, SOD-YOLO, and WaveMamba-YOLO")
    parser.add_argument("--imgsz", type=int, default=320, help="Resolution for fast smoke test (default 320)")
    parser.add_argument("--device", default=None, help="cpu / cuda / mps (auto if omitted)")
    parser.add_argument("--dataset-hint", default="wafer_defect_capped_balanced")
    parser.add_argument("--save-xai-dir", default=None, help="Optional directory to save smoke-test XAI PNGs")
    args = parser.parse_args()

    register_custom_modules(verbose=True)
    sample_image = _find_sample_image(dataset_hint=args.dataset_hint)
    print(f"[INFO] Ảnh test mẫu (capped_balanced): {sample_image}")

    save_dir = Path(args.save_xai_dir) if args.save_xai_dir else Path(tempfile.mkdtemp(prefix="smoke_xai_"))
    save_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for cfg in DEFAULT_MODEL_CONFIGS:
        summary.append(
            test_single_model(
                cfg_path=cfg,
                sample_image=sample_image,
                imgsz=args.imgsz,
                device_str=args.device,
                save_xai_dir=save_dir,
            )
        )

    print("\n" + "=" * 78)
    print("[SUMMARY] ALL 3 CUSTOM YOLO MODELS PASSED SMOKE TEST!")
    for item in summary:
        print(
            f"  - {item['model']:<22} | Params={item['params_m']:>6.3f}M | "
            f"GFLOPs={item['gflops']:>6} | Loss={item['loss_total']:>7.4f} | {item['status']}"
        )
    print(f"Smoke XAI panels saved to: {save_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
