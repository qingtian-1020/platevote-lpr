"""YOLOv11-Pose 车牌检测与四角点定位模块。

功能：
    - 加载一次 YOLOv11-Pose 权重，复用推理（避免原 demo 每次调用重复加载）
    - 输入 BGR 车辆图像，输出车牌检测框、四角点关键点、检测置信度、检测耗时
    - 支持多候选检测（按置信度降序）；角点统一排序为 [左上, 右上, 右下, 左下]
    - 自动选择 GPU/CPU，GPU 计时做 CUDA 同步
    - 预热接口

模型来源：`models/yolov11-pose.pt`（原仓库 `inference/weights/yolov11-pose.pt`）。
注意：必须使用带关键点输出的 Pose 权重，不能替换为普通 YOLO 检测权重。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.config import DET_CONF, DET_IMGSZ, DET_IOU, DET_MAX_DET, YOLO_WEIGHTS
from src.perspective import sort_corners


def _resolve_device(device: str = "auto") -> str:
    """把 'auto' 解析为 ultralytics 可接受设备字符串。"""
    if device is None or str(device).lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class PlateDetector:
    """YOLOv11-Pose 车牌检测器。"""

    def __init__(self, model_path=None, device: str = "auto",
                 conf: float = DET_CONF, iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, max_det: int = DET_MAX_DET):
        self.model_path = Path(model_path) if model_path is not None else Path(YOLO_WEIGHTS)
        self.device = _resolve_device(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)
        self.model = None
        self.load_info: dict = {}

    # ── 加载 ─────────────────────────────────────────
    def load(self):
        """加载 YOLO 权重（幂等）。"""
        if self.model is not None:
            return self.model
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLOv11-Pose 权重不存在：{self.model_path}")
        from ultralytics import YOLO  # 延迟导入，加快无模型场景（如单测纯逻辑）的启动

        self.model = YOLO(str(self.model_path))
        names = getattr(self.model, "names", None)
        kpt_shape = None
        try:
            kpt_shape = list(self.model.model.kpt_shape)  # 例如 [4, 3]
        except Exception:  # pragma: no cover - 仅用于信息展示
            pass
        self.load_info = {
            "model_path": str(self.model_path),
            "device": self.device,
            "names": names,
            "kpt_shape": kpt_shape,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
        }
        return self.model

    # ── 检测 ─────────────────────────────────────────
    def detect(self, image: np.ndarray) -> dict:
        """对 BGR 车辆图执行检测。

        返回:
            {"detections": [
                 {"bbox": [x1, y1, x2, y2],
                  "keypoints": [[x, y] × 4],        # 已排序 TL, TR, BR, BL
                  "raw_keypoints": [[x, y] × 4],    # 模型原始顺序
                  "keypoint_confidences": [float × 4] | None,
                  "confidence": float},
                 ...
             ],
             "elapsed_ms": float,
             "image_shape": [h, w]}
        """
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("输入图像为空或类型非法")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"输入图像应为 BGR 三通道，实际 shape={image.shape}")
        if self.model is None:
            self.load()

        img = np.ascontiguousarray(image)
        t0 = time.perf_counter()
        _sync(self.device)
        results = self.model.predict(
            source=img,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        _sync(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: list[dict] = []
        if results and len(results) > 0:
            r = results[0]
            boxes = getattr(r, "boxes", None)
            kpts_obj = getattr(r, "keypoints", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                raw_kpts = None
                kpt_confs = None
                if kpts_obj is not None:
                    try:
                        raw_kpts = kpts_obj.xy.detach().cpu().numpy()
                    except Exception:  # pragma: no cover
                        raw_kpts = None
                    try:
                        kc = kpts_obj.conf
                        kpt_confs = kc.detach().cpu().numpy() if kc is not None else None
                    except Exception:  # pragma: no cover
                        kpt_confs = None
                for i in range(len(xyxy)):
                    bbox = [float(v) for v in xyxy[i][:4]]
                    keypoints = None
                    raw = None
                    kconf = None
                    if raw_kpts is not None and i < len(raw_kpts) and len(raw_kpts[i]) >= 4:
                        raw = [[float(p[0]), float(p[1])] for p in raw_kpts[i][:4]]
                        try:
                            keypoints = [[float(p[0]), float(p[1])] for p in sort_corners(raw)]
                        except ValueError:
                            keypoints = None
                        if kpt_confs is not None and i < len(kpt_confs):
                            kconf = [float(v) for v in kpt_confs[i][:4]]
                    detections.append({
                        "bbox": bbox,
                        "keypoints": keypoints,
                        "raw_keypoints": raw,
                        "keypoint_confidences": kconf,
                        "confidence": float(confs[i]),
                    })
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return {
            "detections": detections,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
        }

    def warmup(self, image: np.ndarray | None = None, runs: int = 3) -> None:
        """预热检测模型（默认使用合成图，避免依赖数据集）。"""
        if self.model is None:
            self.load()
        if image is None:
            image = np.full((720, 1280, 3), 96, dtype=np.uint8)
        for _ in range(max(1, int(runs))):
            self.detect(image)


def detect(image: np.ndarray, detector: PlateDetector | None = None, **kwargs) -> dict:
    """便捷函数：用给定或新建的检测器执行一次检测。"""
    if detector is None:
        detector = PlateDetector(**kwargs)
        detector.load()
    return detector.detect(image)


__all__ = ["PlateDetector", "detect", "sort_corners"]
