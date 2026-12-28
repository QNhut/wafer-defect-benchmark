"""Runtime registry for custom YOLO modules (SiED-YOLO, SOD-YOLO, WaveMamba-YOLO).

Injects custom classes into `ultralytics.nn.tasks` and wraps `parse_model` cleanly at runtime
without modifying any files inside the installed `ultralytics` package.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import ultralytics.nn.modules as u_modules
import ultralytics.nn.tasks as u_tasks
from ultralytics import YOLO
from ultralytics.nn.tasks import LOGGER, colorstr, make_divisible

from src.models.custom_yolo.losses import CustomCriterionFactory, attach_custom_loss
from src.models.custom_yolo.sied_yolo import DAA, DyC_Bottleneck, DyC_C2f, DynamicConv2d
from src.models.custom_yolo.sod_yolo import BSSI_Fusion, C2f_RFCBAM, RFCBAMConv, SPDConv
from src.models.custom_yolo.wavemamba_yolo import CHDWT, GLaM, HaarDWT2d, LWGA, PMConv, SS2D

CUSTOM_MODULES = {
    # SiED-YOLO
    "DAA": DAA,
    "DynamicConv2d": DynamicConv2d,
    "DyC_Bottleneck": DyC_Bottleneck,
    "DyC_C2f": DyC_C2f,
    # SOD-YOLO
    "RFCBAMConv": RFCBAMConv,
    "C2f_RFCBAM": C2f_RFCBAM,
    "SPDConv": SPDConv,
    "BSSI_Fusion": BSSI_Fusion,
    # WaveMamba-YOLO
    "HaarDWT2d": HaarDWT2d,
    "CHDWT": CHDWT,
    "SS2D": SS2D,
    "PMConv": PMConv,
    "GLaM": GLaM,
    "LWGA": LWGA,
}

# Categorization for clean YAML channel & repeat parsing
_SAME_CH_MODULES = frozenset({DAA, LWGA})
_CH_CHANGE_MODULES = frozenset({RFCBAMConv, SPDConv, CHDWT, PMConv})
_CH_CHANGE_REPEAT_MODULES = frozenset({DyC_C2f, C2f_RFCBAM, GLaM})
_MULTI_INPUT_FUSION_MODULES = frozenset({BSSI_Fusion})

_REGISTERED = False
_ORIG_PARSE_MODEL = None


def _uses_custom_modules(d: dict) -> bool:
    for section in ("backbone", "head"):
        for layer in d.get(section, []):
            if len(layer) >= 3 and isinstance(layer[2], str) and layer[2] in CUSTOM_MODULES:
                return True
    return False


def _patched_parse_model(d: dict, ch: int, verbose: bool = True):
    """Drop-in wrapper around Ultralytics `parse_model` adding support for custom YOLO modules."""
    if not _uses_custom_modules(d):
        return _ORIG_PARSE_MODEL(d, ch, verbose=verbose)

    legacy = True
    max_channels = float("inf")
    nc, act, scales = (d.get(x) for x in ("nc", "activation", "scales"))
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = tuple(scales.keys())[0]
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        u_tasks.Conv.default_act = eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")

    ch_list = [ch]
    layers, save, c2 = [], [], ch_list[-1]

    # Standard Ultralytics base & repeat module sets
    base_modules = frozenset(
        m
        for name in (
            "Classify", "Conv", "ConvTranspose", "GhostConv", "Bottleneck", "GhostBottleneck",
            "SPP", "SPPF", "C2fPSA", "C2PSA", "DWConv", "Focus", "BottleneckCSP", "C1", "C2",
            "C2f", "C3k2", "RepNCSPELAN4", "ELAN1", "ADown", "AConv", "SPPELAN", "C2fAttn",
            "C3", "C3TR", "C3Ghost", "DWConvTranspose2d", "C3x", "RepC3", "PSA", "SCDown",
            "C2fCIB", "A2C2f",
        )
        if (m := getattr(u_tasks, name, None)) is not None
    ) | frozenset({torch.nn.ConvTranspose2d})

    repeat_modules = frozenset(
        m
        for name in (
            "BottleneckCSP", "C1", "C2", "C2f", "C3k2", "C2fAttn", "C3", "C3TR",
            "C3Ghost", "C3x", "RepC3", "C2fPSA", "C2fCIB", "C2PSA", "A2C2f",
        )
        if (m := getattr(u_tasks, name, None)) is not None
    )

    detect_modules = frozenset(
        m
        for name in (
            "Detect", "WorldDetect", "YOLOEDetect", "Segment", "YOLOESegment",
            "Pose", "OBB", "ImagePoolingAttn", "v10Detect",
        )
        if (m := getattr(u_tasks, name, None)) is not None
    )

    for i, (f, n, m_name, args) in enumerate(d["backbone"] + d["head"]):
        args = list(args)
        if isinstance(m_name, str):
            if "nn." in m_name:
                m = getattr(torch.nn, m_name[3:])
            elif "torchvision.ops." in m_name:
                m = getattr(__import__("torchvision").ops, m_name[16:])
            elif m_name in CUSTOM_MODULES:
                m = CUSTOM_MODULES[m_name]
            else:
                m = getattr(u_tasks, m_name)
        else:
            m = m_name

        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError, SyntaxError):
                    args[j] = nc if a == "nc" else ast.literal_eval(a)

        n = n_ = max(round(n * depth), 1) if n > 1 else n

        kwargs = {}
        # --- Custom module dispatch ---
        if m in _SAME_CH_MODULES:
            c1 = ch_list[f]
            c2 = c1
            args = [c1, *args]
        elif m in _CH_CHANGE_MODULES:
            c1 = ch_list[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, *args[1:]]
        elif m in _CH_CHANGE_REPEAT_MODULES:
            c1 = ch_list[f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c1, c2, n, *args[1:]]
            n = 1
        elif m in _MULTI_INPUT_FUSION_MODULES:
            c_in_list = [ch_list[x] for x in f]
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c_in_list, c2, *args[1:]]
        # --- Standard Ultralytics dispatch ---
        elif m in base_modules:
            c1, c2 = ch_list[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is getattr(u_tasks, "C2fAttn", None):
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is getattr(u_tasks, "C3k2", None):
                legacy = False
                if scale in ("m", "l", "x"):
                    args[3] = True
            if m is getattr(u_tasks, "A2C2f", None):
                legacy = False
                if scale in ("l", "x"):
                    args.extend((True, 1.2))
            if m is getattr(u_tasks, "C2fCIB", None):
                legacy = False
        elif m is getattr(u_tasks, "Concat", None):
            c2 = sum(ch_list[x] for x in f)
        elif m in detect_modules:
            ch_in = [ch_list[x] for x in f]
            if m in {getattr(u_tasks, "Segment", None), getattr(u_tasks, "YOLOESegment", None)}:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
            if m in {
                getattr(u_tasks, k, None)
                for k in ("Detect", "YOLOEDetect", "Segment", "YOLOESegment", "Pose", "OBB")
            }:
                m.legacy = legacy
            # Compatible with both Ultralytics 8.3 Detect(nc, ch) and 8.4+ Detect(nc, reg_max=16, end2end=False, ch=())
            sig = inspect.signature(m.__init__)
            if "ch" in sig.parameters:
                kwargs["ch"] = ch_in
                if "reg_max" in sig.parameters and "reg_max" in d and len(args) < 2:
                    kwargs["reg_max"] = d["reg_max"]
                if "end2end" in sig.parameters and "end2end" in d and len(args) < 3:
                    kwargs["end2end"] = d["end2end"]
            else:
                args.append(ch_in)
        else:
            c2 = ch_list[f]

        m_ = nn.Sequential(*(m(*args, **kwargs) for _ in range(n))) if n > 1 else m(*args, **kwargs)
        t = str(m)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            LOGGER.info(f"{i:>3}{str(f):>20}{n_:>3}{m_.np:10.0f}  {t:<45}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch_list = []
        ch_list.append(c2)

    return nn.Sequential(*layers), sorted(save)


def register_custom_modules(verbose: bool = False) -> Dict[str, type]:
    """Idempotently register all custom YOLO modules into Ultralytics runtime."""
    global _REGISTERED, _ORIG_PARSE_MODEL

    for name, cls in CUSTOM_MODULES.items():
        setattr(u_tasks, name, cls)
        setattr(u_modules, name, cls)

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([*CUSTOM_MODULES.values(), CustomCriterionFactory])

    if not _REGISTERED:
        _ORIG_PARSE_MODEL = u_tasks.parse_model
        u_tasks.parse_model = _patched_parse_model
        _REGISTERED = True

    if verbose:
        print(f"[OK] Đã đăng ký {len(CUSTOM_MODULES)} custom modules: {list(CUSTOM_MODULES.keys())}")
    return dict(CUSTOM_MODULES)


def build_custom_yolo(
    arch_yaml: str | Path,
    loss_type: Optional[str] = None,
    inner_iou_ratio: Optional[float] = None,
    task: str = "detect",
) -> YOLO:
    """Register custom modules, build a YOLO model from `.yaml`, and attach custom loss if configured."""
    register_custom_modules()
    yolo = YOLO(str(arch_yaml), task=task)
    attach_custom_loss(yolo.model, loss_type=loss_type, inner_iou_ratio=inner_iou_ratio)
    return yolo


def compute_model_stats(yolo_or_model, imgsz: int = 640, device: Optional[str] = None) -> dict:
    """Compute exact parameter count, GFLOPs, and run a dummy forward pass sanity check."""
    net = yolo_or_model.model if hasattr(yolo_or_model, "model") and isinstance(yolo_or_model.model, nn.Module) else yolo_or_model
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    net = net.to(dev)
    net.eval()

    params = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)

    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = round(float(get_flops(net, imgsz=imgsz)), 3)
    except Exception:
        gflops = -1.0

    x = torch.randn(1, 3, imgsz, imgsz, device=dev)
    with torch.no_grad():
        out = net(x)

    def _first_tensor_shape(obj):
        if isinstance(obj, torch.Tensor):
            return tuple(obj.shape)
        if isinstance(obj, (list, tuple)):
            for item in obj:
                res = _first_tensor_shape(item)
                if res is not None:
                    return res
        if isinstance(obj, dict):
            for v in obj.values():
                res = _first_tensor_shape(v)
                if res is not None:
                    return res
        return None

    pred_shape = _first_tensor_shape(out)

    return {
        "params": int(params),
        "params_m": round(params / 1e6, 3),
        "trainable_params": int(trainable),
        "gflops": gflops,
        "dummy_input_shape": (1, 3, imgsz, imgsz),
        "output_shape": pred_shape,
        "device": str(dev),
    }
