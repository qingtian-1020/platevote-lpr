"""导出当前 YOLO Pose 检测模型到独立实验目录（不覆盖原始权重）。

用法:
  python experiments/phase6/export_yolo_onnx.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DET_FAST_HW, YOLO_WEIGHTS  # noqa: E402
from src.detector import _YoloWrap  # noqa: E402

OUT_DIR = ROOT / "experiments" / "phase6" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_wrap():
    from ultralytics import YOLO
    yolo = YOLO(str(YOLO_WEIGHTS))
    net = yolo.model.eval()
    head = net.model[-1] if hasattr(net, "model") and len(net.model) else None
    if head is not None:
        head.export = True
    H, W = DET_FAST_HW
    dummy = torch.zeros((1, 3, H, W), dtype=torch.float32)
    wrap = _YoloWrap(net).eval()
    with torch.inference_mode():
        out = wrap(dummy)
    print("output shape", tuple(out.shape), "max", float(out.abs().max()))
    return wrap, dummy, tuple(out.shape)


def export_one(wrap, dummy, path, half=False):
    t0 = time.perf_counter()
    model = wrap.half() if half else wrap.float()
    x = dummy.half() if half else dummy.float()
    torch.onnx.export(
        model,
        x,
        str(path),
        opset_version=17,
        input_names=["images"],
        output_names=["output"],
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"exported {path.name} half={half} in {time.perf_counter()-t0:.2f}s size={path.stat().st_size}")
    return path


def main() -> int:
    try:
        wrap, dummy, shape = build_wrap()
    except Exception as exc:
        print("BUILD_FAIL", type(exc).__name__, exc)
        return 1
    results = {}
    try:
        results["fp32"] = str(export_one(wrap, dummy, OUT_DIR / "yolo11_pose_fp32.onnx", half=False))
    except Exception as exc:
        print("EXPORT_FP32_FAIL", type(exc).__name__, exc)
    # 注意：half 导出后 wrap 的 dtype 变化，重新构建更稳妥
    try:
        wrap2, dummy2, _ = build_wrap()
        results["fp16"] = str(export_one(wrap2, dummy2, OUT_DIR / "yolo11_pose_fp16.onnx", half=True))
    except Exception as exc:
        print("EXPORT_FP16_FAIL", type(exc).__name__, exc)
    print("results", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())