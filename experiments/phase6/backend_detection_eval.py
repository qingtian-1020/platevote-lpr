"""检测后端对比：400 张检测可用性、相对原 YOLO 的框 IoU 与同步前向微基准。"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase6.benchmark_phase6 import WARMUP_IDS, load_rows, read_bgr  # noqa: E402
from experiments.phase6.detector_backends import (  # noqa: E402
    MODELS_DIR,
    OnnxYoloDetector,
    TorchHalfDetector,
)
from experiments.phase6.benchmark_phase6 import percentile  # noqa: E402
from src.detector import PlateDetector  # noqa: E402


def bbox_iou(a, b) -> float:
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    x1 = max(float(a[0]), float(b[0])); y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2])); y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    bb = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = aa + bb - inter
    return inter / denom if denom > 0 else 0.0


def microbench(det, img, kind: str, runs: int = 30) -> dict:
    det.detect(img, allow_retry=False)
    torch.cuda.synchronize()
    if kind == "current":
        det._prepare_input(img)
        torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            det._graph.replay()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    elif kind == "torch_fp16":
        with torch.inference_mode():
            det._prepare_input(img)
            torch.cuda.synchronize()
            times = []
            for _ in range(runs):
                t0 = time.perf_counter()
                det._graph.replay()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
    else:
        inp = det._to_tensor(img)
        det.session.run([det.output_name], {det.input_name: inp})
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            det.session.run([det.output_name], {det.input_name: inp})
            times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "forward_mean_ms": round(statistics.mean(times), 4),
        "forward_p50_ms": round(percentile(times, 50), 4),
        "forward_p95_ms": round(percentile(times, 95), 4),
        "runs": runs,
    }


def main() -> int:
    rows = load_rows()
    sample_row = next(r for r in rows if r.get("id") == "v074")
    sample = read_bgr(ROOT / "dataset" / sample_row["rel_path"].strip())
    backends = []
    ref_boxes: dict[str, list[float] | None] = {}
    results = []
    specs = [
        ("current_fp32_graph", "current", lambda: PlateDetector()),
        ("torch_fp16_graph", "torch_fp16", lambda: TorchHalfDetector()),
        ("onnx_fp32", "onnx_fp32", lambda: OnnxYoloDetector(MODELS_DIR / "yolo11_pose_fp32.onnx", half=False)),
        ("onnx_fp16", "onnx_fp16", lambda: OnnxYoloDetector(MODELS_DIR / "yolo11_pose_fp16.onnx", half=True)),
    ]
    for name, kind, factory in specs:
        print("backend", name, flush=True)
        det = factory()
        det.load()
        det.warmup(sample, runs=3)
        torch.cuda.synchronize()
        micro = microbench(det, sample, kind)
        detect_times = []
        detected = 0
        boxes = {}
        fallback_counts = {}
        for row in rows:
            img = read_bgr(ROOT / "dataset" / row["rel_path"].strip())
            t0 = time.perf_counter()
            res = det.detect(img, allow_retry=True)
            detect_times.append((time.perf_counter() - t0) * 1000.0)
            dets = res.get("detections") or []
            boxes[row["id"]] = list(dets[0]["bbox"]) if dets and dets[0].get("bbox") else None
            if dets:
                detected += 1
            fm = res.get("fallback_mode") or "none"
            fallback_counts[fm] = fallback_counts.get(fm, 0) + 1
        if name == "current_fp32_graph":
            ref_boxes = boxes
        ious = []
        both = 0
        ref_det = 0
        missing_ref = 0
        for row in rows:
            rid = row["id"]
            rb = ref_boxes.get(rid)
            cb = boxes.get(rid)
            if rb:
                ref_det += 1
                if cb:
                    both += 1
                    ious.append(bbox_iou(rb, cb))
                else:
                    missing_ref += 1
        # 参数/FLOPs 参考（同一网络结构）
        params = 9_715_447
        flops = None
        try:
            from ultralytics.utils.torch_utils import get_flops
            if hasattr(det, "model") and det.model is not None:
                base = getattr(det.model, "model", det.model)
                flops = float(get_flops(base, imgsz=640))
        except Exception:
            flops = None
        res_item = {
            "name": name,
            "kind": kind,
            "params": params,
            "flops_gflops_at_640": flops,
            "model_file_bytes": (
                (MODELS_DIR / "yolo11_pose_fp32.onnx").stat().st_size if name == "onnx_fp32"
                else (MODELS_DIR / "yolo11_pose_fp16.onnx").stat().st_size if name == "onnx_fp16"
                else (ROOT / "models" / "yolov11-pose.pt").stat().st_size
            ),
            **micro,
            "detect_400_mean_ms": round(statistics.mean(detect_times), 4),
            "detect_400_p50_ms": round(percentile(detect_times, 50), 4),
            "detect_400_p95_ms": round(percentile(detect_times, 95), 4),
            "detected_images": detected,
            "detection_rate": round(detected / len(rows), 4),
            "fallback_counts": fallback_counts,
            "relative_recall_vs_current": round(both / ref_det, 4) if ref_det else None,
            "missing_vs_current": missing_ref,
            "mean_iou_vs_current": round(statistics.mean(ious), 4) if ious else None,
            "min_iou_vs_current": round(min(ious), 4) if ious else None,
        }
        print(json.dumps(res_item, ensure_ascii=False), flush=True)
        results.append(res_item)
        try:
            det.close() if hasattr(det, "close") else None
        except Exception:
            pass
        del det
        torch.cuda.empty_cache()

    out = {"sample": "v074_c2_tilt.jpg", "n_images": len(rows), "backends": results,
           "tensorrt_available": False,
           "tensorrt_note": "onnxruntime 列有 TensorrtExecutionProvider，但缺少 cublas64_12.dll/TensorRT libraries，初始化回退 CPU；系统无 trtexec。"}
    path = ROOT / "experiments" / "phase6" / "backend_detection_eval.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())