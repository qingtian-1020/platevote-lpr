"""尝试对 YOLO ONNX 做 INT8 量化（仅实验，不覆盖原始权重）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import cv2  # noqa: E402

MODELS = ROOT / "experiments" / "phase6" / "models"
SOURCE = MODELS / "yolo11_pose_fp32.onnx"
INFERRED = MODELS / "yolo11_pose_fp32_inferred.onnx"
DYNAMIC = MODELS / "yolo11_pose_int8_dynamic.onnx"
STATIC = MODELS / "yolo11_pose_int8_static.onnx"


class CalibReader:
    def __init__(self, paths, shape=(1, 3, 480, 288)):
        self.paths = paths
        self.shape = shape
        _, _, h, w = shape
        self._lb = cv2.resize  # 简化：直接 resize 作为校准输入（仅量化校准用）

    def __iter__(self):
        for p in self.paths:
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = cv2.resize(img, (self.shape[3], self.shape[2]))
            x = img[:, :, ::-1].transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0
            yield {"images": np.ascontiguousarray(x)}

    def get_next(self):
        if not hasattr(self, "_it"):
            self._it = iter(self)
        try:
            return next(self._it)
        except StopIteration:
            return None


def main():
    import os
    os.chdir(MODELS)
    report = {"source": str(SOURCE), "preprocess": None, "dynamic": None, "static": None}
    model_in = SOURCE
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
        quant_pre_process(str(SOURCE), str(INFERRED), skip_optimization=False)
        model_in = INFERRED
        report["preprocess"] = {"ok": True, "output": str(INFERRED), "bytes": INFERRED.stat().st_size}
    except Exception as exc:
        report["preprocess"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(str(model_in), str(DYNAMIC), weight_type=QuantType.QUInt8)
        report["dynamic"] = {"ok": True, "output": str(DYNAMIC), "bytes": DYNAMIC.stat().st_size}
    except Exception as exc:
        report["dynamic"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        from onnxruntime.quantization import quantize_static, CalibrationDataReader
        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(CalibReader(paths[:20]))
            def get_next(self):
                try:
                    return next(self.it)
                except StopIteration:
                    return None
        # 读取数据集前 20 张用于校准
        import csv
        with open(ROOT / "dataset" / "annotations" / "ground_truth.csv", encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        paths = [ROOT / "dataset" / r["rel_path"].strip() for r in rows[:20]]
        quantize_static(
            str(model_in), str(STATIC), Reader(),
            quant_format=__import__("onnxruntime.quantization", fromlist=["QuantFormat"]).QuantFormat.QDQ,
        )
        report["static"] = {"ok": True, "output": str(STATIC), "bytes": STATIC.stat().st_size}
    except Exception as exc:
        report["static"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    out = ROOT / "experiments" / "phase6" / "int8_quantization_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()