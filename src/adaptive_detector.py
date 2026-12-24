"""阶段 F：AdaptivePlateDetector —— 多地区分级自适应检测器（新模块，不修改既有 B/C 默认行为）。

设计原则:
  - 优先执行单模型快速检测（YOLO11n Detect, 640, conf=0.25）。常规图片只走这一级。
  - 仅当快速检测无有效结果时，按序升级：
      1) 960 高分辨率检测（conf=0.10）
      2) 定向旋转 ±15° 检测（conf=0.30）
      3) 有限困难候选搜索（中心/上/下 3 个放大裁剪，conf=0.10）
  - 返回结构与 src.detector.PlateDetector.detect 兼容（bbox/keypoints=四角框/confidence/source），
    可直接替换 pipeline.detector 使用；不会把"检测成功"当作 OCR 正确。
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from src.config import DET_CONF, DET_IOU, DET_MAX_DET


def _det_to_list(r, image_shape) -> list[dict]:
    out = []
    h, w = image_shape[:2]
    boxes = getattr(r, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return out
    xyxy = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = [float(v) for v in xyxy[i][:4]]
        x1, x2 = max(0.0, min(w, x1)), max(0.0, min(w, x2))
        y1, y2 = max(0.0, min(h, y1)), max(0.0, min(h, y2))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        bbox = [x1, y1, x2, y2]
        out.append({
            "bbox": bbox,
            "keypoints": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            "raw_keypoints": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            "keypoint_confidences": None,
            "confidence": float(confs[i]),
        })
    out.sort(key=lambda d: d["confidence"], reverse=True)
    return out


class AdaptivePlateDetector:
    """分级自适应检测器（仅新增，不改默认 B/C 生产配置与原始权重）。"""

    def __init__(self, weights: str | Path, device: str = "auto", conf: float = DET_CONF,
                 iou: float = DET_IOU, max_det: int = DET_MAX_DET):
        self.weights = Path(weights)
        self.device = device if device != "auto" else ("cuda:0" if self._cuda() else "cpu")
        self.conf = float(conf)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.model = None
        self.load_info: dict = {}
        self._warmed = False

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def load(self):
        if self.model is not None:
            return self.model
        from ultralytics import YOLO
        self.model = YOLO(str(self.weights))
        self.load_info = {
            "weights": str(self.weights), "device": self.device, "task": self.model.task,
            "tiers": ["fast_640", "high_res_960", "rotate_pm15", "hard_crops_3"], "conf": self.conf,
            "names": dict(getattr(self.model, "names", {}) or {}),
            "fast_mode": "adaptive_predict", "fast_hw": [640, 640], "half": False,
        }
        return self.model

    def warmup(self, image: np.ndarray | None = None, runs: int = 2) -> None:
        if self.model is None:
            self.load()
        if image is None:
            image = np.full((480, 640, 3), 96, dtype=np.uint8)
        for _ in range(max(1, runs)):
            self.model.predict(image, imgsz=640, conf=self.conf, iou=self.iou, max_det=self.max_det,
                               device=self.device, verbose=False)
        self._warmed = True

    def _predict(self, image: np.ndarray, imgsz: int, conf: float) -> list[dict]:
        r = self.model.predict(np.ascontiguousarray(image), imgsz=int(imgsz), conf=float(conf),
                               iou=self.iou, max_det=self.max_det, device=self.device, verbose=False)[0]
        return _det_to_list(r, image.shape)

    @staticmethod
    def _map_bbox(bbox, sx: float, sy: float, ox: float, oy: float, w: int, h: int) -> list[float]:
        return [max(0.0, min(w, bbox[0] / sx + ox)), max(0.0, min(h, bbox[1] / sy + oy)),
                max(0.0, min(w, bbox[2] / sx + ox)), max(0.0, min(h, bbox[3] / sy + oy))]

    def detect(self, image: np.ndarray, *, allow_retry: bool = True) -> dict:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("输入图像为空或类型非法")
        if self.model is None:
            self.load()
        h, w = image.shape[:2]
        t0 = time.perf_counter()
        tiers = []

        # Tier 1：单模型快速检测（常规唯一路径）
        dets = self._predict(image, 640, self.conf)
        for d in dets:
            d["source"] = "adaptive_fast_640"
        tiers.append({"tier": "fast_640", "n": len(dets)})
        fallback_mode = None
        fallback_conf = None

        if not dets and allow_retry:
            # Tier 2：960 高分辨率
            dets = self._predict(image, 960, 0.10)
            for d in dets:
                d["source"] = "adaptive_high_res_960"
            fallback_mode, fallback_conf = "high_res_960", 0.10
            tiers.append({"tier": "high_res_960", "n": len(dets)})
        if not dets and allow_retry:
            # Tier 3：±15° 定向旋转
            cand = []
            for angle in (15.0, -15.0):
                M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
                rot = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                inv = cv2.invertAffineTransform(M)
                for d in self._predict(rot, 640, 0.30):
                    x1, y1, x2, y2 = d["bbox"]
                    pts = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float64) @ inv.T
                    xs, ys = pts[:, 0], pts[:, 1]
                    nb = [float(np.clip(xs.min(), 0, w)), float(np.clip(ys.min(), 0, h)),
                          float(np.clip(xs.max(), 0, w)), float(np.clip(ys.max(), 0, h))]
                    if nb[2] - nb[0] >= 4 and nb[3] - nb[1] >= 4:
                        cand.append({"bbox": nb, "keypoints": None, "raw_keypoints": None,
                                     "keypoint_confidences": None, "confidence": d["confidence"],
                                     "source": f"adaptive_rotate_{angle:+.0f}"})
            cand.sort(key=lambda x: x["confidence"], reverse=True)
            if cand:
                dets = cand
            fallback_mode, fallback_conf = "rotate_pm15", 0.30
            tiers.append({"tier": "rotate_pm15", "n": len(cand)})
        if not dets and allow_retry:
            # Tier 4：有限困难候选搜索（3 个放大裁剪，仅失败路径）
            regions = [(0.15, 0.15, 0.85, 0.85), (0.0, 0.0, 1.0, 0.62), (0.0, 0.38, 1.0, 1.0)]
            cand = []
            for (rx1, ry1, rx2, ry2) in regions:
                x1, y1, x2, y2 = int(rx1 * w), int(ry1 * h), int(rx2 * w), int(ry2 * h)
                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                sx, sy = (x2 - x1) / max(1, crop.shape[1]), (y2 - y1) / max(1, crop.shape[0])
                # 若裁剪靠边尺寸变化，sx/sy 仍为 1（crop 坐标即原图偏移）
                sx = sy = 1.0
                for d in self._predict(crop, 640, 0.10):
                    nb = self._map_bbox(d["bbox"], sx, sy, x1, y1, w, h)
                    cand.append({"bbox": nb, "keypoints": None, "raw_keypoints": None,
                                 "keypoint_confidences": None, "confidence": d["confidence"],
                                 "source": "adaptive_hard_crop"})
            cand.sort(key=lambda x: x["confidence"], reverse=True)
            if cand:
                dets = cand
            fallback_mode, fallback_conf = "hard_crop", 0.10
            tiers.append({"tier": "hard_crops_3", "n": len(cand)})

        elapsed = (time.perf_counter() - t0) * 1000.0
        primary = dets if fallback_mode is None else dets[:1]
        return {
            "detections": primary,
            "candidates": dets,
            "elapsed_ms": elapsed,
            "image_shape": [int(h), int(w)],
            "fallback": fallback_mode is not None,
            "fallback_conf": fallback_conf,
            "fallback_mode": fallback_mode,
            "tier": fallback_mode or "fast_640",
            "tiers": tiers,
        }