"""阶段六检测器推理后端实验类（不修改 src 正式代码）：
- OnnxYoloDetector：ONNX Runtime CUDA（FP32 / FP16）
- TorchHalfDetector：PyTorch FP16 traced + CUDA Graph
检测前处理/后处理与 PlateDetector 快速路径一致，便于完整端到端对比。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src import detector as detector_mod
from src.config import (
    DET_CONF,
    DET_FALLBACK_CONF,
    DET_FAST_HW,
    DET_IOU,
    DET_MAX_DET,
    YOLO_WEIGHTS,
)
from src.detector import (
    PlateDetector,
    _LetterboxBuffer,
    _YoloWrap,
    _nms_boxes_numpy,
    _sync,
    build_detections,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"


def decode_predictions(
    p_np: np.ndarray,
    image: np.ndarray,
    hw: tuple[int, int],
    iou: float,
    max_det: int,
    conf: float,
    t0: float,
) -> tuple[list[dict], float]:
    """与 PlateDetector._fast_decode 等价的 NumPy 解码（单类别 Pose 输出）。"""
    H, W = hw
    h0, w0 = int(image.shape[0]), int(image.shape[1])
    gain = min(H / h0, W / w0)
    new_h = max(round(h0 * gain), 1)
    new_w = max(round(w0 * gain), 1)
    gx = new_w / w0
    gy = new_h / h0
    pad_x = round((W - new_w) / 2 - 0.1)
    pad_y = round((H - new_h) / 2 - 0.1)
    # p_np 可能带 batch 维
    p = p_np[0] if p_np.ndim == 3 else p_np
    scores = p[4]
    idx_np = np.flatnonzero(scores > conf)
    if idx_np.size == 0:
        return [], (time.perf_counter() - t0) * 1000.0
    if idx_np.size > 30000:
        idx_np = idx_np[np.argsort(-scores[idx_np], kind="stable")[:30000]]
    box = p[:4, idx_np]
    sc = scores[idx_np]
    kp = p[5:, idx_np]
    xyxy = np.empty((idx_np.size, 4), dtype=np.float32)
    xyxy[:, 0] = box[0] - box[2] * 0.5
    xyxy[:, 1] = box[1] - box[3] * 0.5
    xyxy[:, 2] = box[0] + box[2] * 0.5
    xyxy[:, 3] = box[1] + box[3] * 0.5
    keep = _nms_boxes_numpy(xyxy, sc, float(iou), int(max_det))
    detections: list[dict] = []
    if keep.size:
        arr = np.concatenate((xyxy[keep], sc[keep, None], kp[:, keep].T), axis=1).astype(np.float32, copy=False)
        boxes = arr[:, :4].copy()
        boxes[:, 0] = (boxes[:, 0] - pad_x) / gx
        boxes[:, 2] = (boxes[:, 2] - pad_x) / gx
        boxes[:, 1] = (boxes[:, 1] - pad_y) / gy
        boxes[:, 3] = (boxes[:, 3] - pad_y) / gy
        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, w0)
        boxes[:, 2] = np.clip(boxes[:, 2], 0.0, w0)
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, h0)
        boxes[:, 3] = np.clip(boxes[:, 3], 0.0, h0)
        kpts = arr[:, 5:].reshape(-1, 4, 3).copy()
        kpts[:, :, 0] = np.clip((kpts[:, :, 0] - pad_x) / gx, 0.0, w0)
        kpts[:, :, 1] = np.clip((kpts[:, :, 1] - pad_y) / gy, 0.0, h0)
        detections = build_detections(boxes, arr[:, 4], kpts[:, :, :2], kpts[:, :, 2])
        detections.sort(key=lambda x: x["confidence"], reverse=True)
    return detections, (time.perf_counter() - t0) * 1000.0


class OnnxYoloDetector:
    """ONNX Runtime CUDA 检测器（FP32/FP16 ONNX），接口兼容 PlateDetector.detect/warmup/load。"""

    def __init__(self, onnx_path: str | Path, *, half: bool = False, device: str = "cuda",
                 conf: float = DET_CONF, iou: float = DET_IOU,
                 max_det: int = DET_MAX_DET, fallback_conf: float | None = DET_FALLBACK_CONF):
        self.model_path = Path(onnx_path)
        self.half = bool(half)
        self.device = device
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.fallback_conf = float(fallback_conf) if fallback_conf is not None else None
        self._fast_hw = tuple(int(v) for v in DET_FAST_HW)
        self._lb = _LetterboxBuffer(self._fast_hw)
        self.session = None
        self.input_name = "images"
        self.output_name = "output"
        self.load_info: dict[str, Any] = {}

    def load(self):
        if self.session is not None:
            return self.session
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers: list[Any] = []
        if str(self.device).startswith("cuda"):
            providers.append(("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kSameAsRequested"}))
        providers.append("CPUExecutionProvider")
        self.session = ort.InferenceSession(str(self.model_path), sess_options=so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.load_info = {
            "model_path": str(self.model_path),
            "backend": "onnxruntime",
            "providers": self.session.get_providers(),
            "half": self.half,
            "fast_mode": "ort_" + ("fp16" if self.half else "fp32"),
            "fast_hw": list(self._fast_hw),
        }
        return self.session

    def _to_tensor(self, image: np.ndarray) -> np.ndarray:
        lb = self._lb(image)
        arr = lb[:, :, ::-1].transpose(2, 0, 1)[None, ...]  # BGR->RGB, HWC->CHW, NCHW
        if self.half:
            return np.ascontiguousarray(arr.astype(np.float16) / np.float16(255.0))
        return np.ascontiguousarray(arr.astype(np.float32) / np.float32(255.0))

    def detect(self, image: np.ndarray, *, allow_retry: bool = True) -> dict:
        if self.session is None:
            self.load()
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("输入图像为空或类型非法")
        t0 = time.perf_counter()
        inp = self._to_tensor(image)
        out = self.session.run([self.output_name], {self.input_name: inp})[0]
        p_np = np.asarray(out, dtype=np.float32)
        detections, elapsed_ms = decode_predictions(
            p_np, image, self._fast_hw, self.iou, self.max_det, self.conf, t0
        )
        for det in detections:
            det["source"] = "yolo_fast"
        candidates = list(detections)
        fallback = False
        fallback_conf = None
        fallback_mode = None
        if not detections and allow_retry and self.fallback_conf and self.fallback_conf > 0:
            detections, elapsed_ms = decode_predictions(
                p_np, image, self._fast_hw, self.iou, self.max_det, self.fallback_conf, t0
            )
            if detections:
                for det in detections:
                    det["source"] = "low_conf"
                candidates = list(detections)
                fallback = True
                fallback_conf = float(self.fallback_conf)
                fallback_mode = "low_conf"
        if not detections:
            detections = []
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections[:1] if detections else [],
            "candidates": candidates,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
            "fallback_mode": fallback_mode,
        }

    def warmup(self, image: np.ndarray | None = None, runs: int = 3) -> None:
        if self.session is None:
            self.load()
        if image is None:
            image = np.full((720, 1280, 3), 96, dtype=np.uint8)
        for _ in range(max(1, int(runs))):
            self.detect(image, allow_retry=True)


class TorchHalfDetector:
    """PyTorch FP16 traced + CUDA Graph 检测器，用于与当前 FP32 CUDA Graph 对比。"""

    def __init__(self, model_path=None, *, device: str = "cuda",
                 conf: float = DET_CONF, iou: float = DET_IOU,
                 max_det: int = DET_MAX_DET, fallback_conf: float | None = DET_FALLBACK_CONF):
        self.model_path = Path(model_path) if model_path is not None else Path(YOLO_WEIGHTS)
        self.device = device
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.fallback_conf = float(fallback_conf) if fallback_conf is not None else None
        self._fast_hw = tuple(int(v) for v in DET_FAST_HW)
        self._lb = _LetterboxBuffer(self._fast_hw)
        self._graph = None
        self._graph_in = None
        self._graph_out = None
        self._fast_mode = "fp16_graph"
        self.load_info: dict[str, Any] = {}
        self.model = None

    def load(self):
        if self.model is not None:
            return self.model
        from ultralytics import YOLO
        from src.config import CV2_NUM_THREADS
        try:
            import cv2
            cv2.setNumThreads(int(CV2_NUM_THREADS))
        except Exception:
            pass
        yolo = YOLO(str(self.model_path))
        net = yolo.model.eval().half().to(self.device)
        head = net.model[-1] if hasattr(net, "model") and len(net.model) else None
        if head is not None:
            head.export = True
        H, W = self._fast_hw
        dummy = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float16)
        wrap = _YoloWrap(net).eval().to(self.device)
        with torch.inference_mode():
            ref = wrap(dummy)
            traced = torch.jit.trace(wrap, dummy, strict=False)
            traced = torch.jit.freeze(traced)
            traced = torch.jit.optimize_for_inference(traced)
            for _ in range(3):
                traced(dummy)
            torch.cuda.synchronize()
            static_in = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float16)
            static_in.copy_(dummy)
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    traced(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph):
                static_out = traced(static_in)
            graph.replay()
            torch.cuda.synchronize()
        self.model = yolo
        self._graph = graph
        self._graph_in = static_in
        self._graph_out = static_out
        self.load_info = {
            "model_path": str(self.model_path),
            "backend": "torch_fp16_graph",
            "fast_mode": self._fast_mode,
            "half": True,
            "fast_hw": list(self._fast_hw),
            "providers": ["cuda"],
        }
        return yolo

    def _prepare_input(self, image: np.ndarray) -> None:
        lb = self._lb(image)
        u8 = torch.from_numpy(lb).to(self.device, non_blocking=True)
        dst = self._graph_in[0]
        dst.copy_(u8.permute(2, 0, 1).flip(0).to(torch.float16))
        dst.div_(torch.tensor(255.0, device=self.device, dtype=torch.float16))

    def detect(self, image: np.ndarray, *, allow_retry: bool = True) -> dict:
        if self._graph is None:
            self.load()
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("输入图像为空或类型非法")
        t0 = time.perf_counter()
        with torch.inference_mode():
            self._prepare_input(image)
            self._graph.replay()
            pred = self._graph_out
            p_np = pred.float().cpu().numpy()
        detections, _ = decode_predictions(
            p_np, image, self._fast_hw, self.iou, self.max_det, self.conf, t0
        )
        for det in detections:
            det["source"] = "yolo_fast"
        candidates = list(detections)
        fallback = False
        fallback_conf = None
        fallback_mode = None
        if not detections and allow_retry and self.fallback_conf and self.fallback_conf > 0:
            detections, _ = decode_predictions(
                p_np, image, self._fast_hw, self.iou, self.max_det, self.fallback_conf, t0
            )
            if detections:
                for det in detections:
                    det["source"] = "low_conf"
                candidates = list(detections)
                fallback = True
                fallback_conf = float(self.fallback_conf)
                fallback_mode = "low_conf"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections[:1] if detections else [],
            "candidates": candidates,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
            "fallback_mode": fallback_mode,
        }

    def warmup(self, image: np.ndarray | None = None, runs: int = 3) -> None:
        if self._graph is None:
            self.load()
        if image is None:
            image = np.full((720, 1280, 3), 96, dtype=np.uint8)
        for _ in range(max(1, int(runs))):
            self.detect(image, allow_retry=True)


def make_backend(name: str) -> Any:
    if name == "current":
        return None
    if name == "onnx_fp32":
        return OnnxYoloDetector(MODELS_DIR / "yolo11_pose_fp32.onnx", half=False)
    if name == "onnx_fp16":
        return OnnxYoloDetector(MODELS_DIR / "yolo11_pose_fp16.onnx", half=True)
    if name == "torch_fp16":
        return TorchHalfDetector()
    raise ValueError(f"未知后端 {name}")