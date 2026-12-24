"""Phase 6 实验用 Shadow 配置（不修改 src 正式代码）。

通过运行时 monkeypatch 在独立进程中构造 E0-E6 配置。
主要开关：扫描兜底、legacy、高分辨率重试、旋转重试、增强、几何处理、
以及 E6 的最简高速路径（bbox 直裁 + 跳过质量分析）。
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch

import src.config as config_mod
import src.detector as detector_mod
import src.perspective as perspective_mod
import src.pipeline as pipeline_mod
from src.detector import PlateDetector
from src.pipeline import PlateRecognitionPipeline

# E0 是当前正式功能全开；E1-E6 按任务书配置逐项关闭。
CONFIGS: dict[str, dict[str, Any]] = {
    "E0": dict(scan=True, high_res=True, rotate=True, enhance=True, geometry="full", direct_bbox=False, skip_quality=False),
    "E1": dict(scan=False, high_res=True, rotate=True, enhance=True, geometry="full", direct_bbox=False, skip_quality=False),
    "E2": dict(scan=False, high_res=False, rotate=True, enhance=True, geometry="full", direct_bbox=False, skip_quality=False),
    "E3": dict(scan=False, high_res=False, rotate=False, enhance=True, geometry="full", direct_bbox=False, skip_quality=False),
    "E4": dict(scan=False, high_res=False, rotate=False, enhance=False, geometry="full", direct_bbox=False, skip_quality=False),
    "E5": dict(scan=False, high_res=False, rotate=False, enhance=False, geometry="reduced", direct_bbox=False, skip_quality=False),
    # E6 = E5 + 真正跳过原图/车牌质量分析（保留 upscale=1 透视路径）
    "E6": dict(scan=False, high_res=False, rotate=False, enhance=False, geometry="reduced", direct_bbox=False, skip_quality=True),
    # 额外对照：E4Q 保留完整透视几何、关闭增强、跳过质量分析；E6D 为 bbox 直裁极端版
    "E4Q": dict(scan=False, high_res=False, rotate=False, enhance=False, geometry="full", direct_bbox=False, skip_quality=True),
    "E6D": dict(scan=False, high_res=False, rotate=False, enhance=False, geometry="minimal", direct_bbox=True, skip_quality=True),
}

_ORIG = {}


def _patch(name: str, obj: Any) -> None:
    if name not in _ORIG:
        _ORIG[name] = obj


def _make_retry(high_res: bool, rotate: bool):
    """按开关构造 _retry_for_missing_detection 的 shadow 版本。"""
    if high_res and rotate:
        return _ORIG["retry"]

    def _retry(self: PlateDetector, image: np.ndarray):
        candidates: list[tuple[dict, float, str]] = []
        if high_res:
            high_conf = float(config_mod.DET_RETRY_CONF)
            high_mode = f"high_res_{int(config_mod.DET_RETRY_IMGSZ)}"
            for det in self._predict_detections(image, config_mod.DET_RETRY_IMGSZ, high_conf):
                det["source"] = high_mode
                candidates.append((det, high_conf, high_mode))
        if rotate:
            h, w = image.shape[:2]
            rot_conf = float(config_mod.DET_RETRY_ROTATE_CONF)
            for angle in config_mod.DET_RETRY_ROTATE_ANGLES:
                matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
                rotated = cv2.warpAffine(
                    image, matrix, (w, h),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                inv_matrix = cv2.invertAffineTransform(matrix)
                rot_mode = f"rotate_{angle:+.0f}"
                for det in self._predict_detections(rotated, config_mod.DET_RETRY_ROTATE_IMGSZ, rot_conf):
                    mapped = self._map_detection_from_rotated(det, inv_matrix, w, h)
                    if mapped is not None:
                        mapped["source"] = rot_mode
                        candidates.append((mapped, rot_conf, rot_mode))
        if not candidates:
            return [], None, None
        candidates.sort(key=lambda item: item[0]["confidence"], reverse=True)
        return [c[0] for c in candidates], candidates[0][1], candidates[0][2]

    return _retry


def _direct_bbox_crop(image: np.ndarray, keypoints=None, bbox=None, *args, **kwargs):
    """E6 最简高速路径：用检测 bbox 直接裁剪并 resize，不做角点透视。"""
    if bbox is None or len(bbox) < 4:
        return None, {"method": "direct_bbox", "warnings": [], "error": "缺少 bbox"}
    h, w = image.shape[:2]
    x1 = int(np.clip(round(float(bbox[0])), 0, max(0, w - 1)))
    y1 = int(np.clip(round(float(bbox[1])), 0, max(0, h - 1)))
    x2 = int(np.clip(round(float(bbox[2])), 0, w))
    y2 = int(np.clip(round(float(bbox[3])), 0, h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None, {"method": "direct_bbox", "warnings": [], "error": f"bbox 过小: {[x1, y1, x2, y2]}"}
    crop = image[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if (crop.shape[1] > config_mod.RECTIFY_W or crop.shape[0] > config_mod.RECTIFY_H) else cv2.INTER_LINEAR
    rect = cv2.resize(crop, (config_mod.RECTIFY_W, config_mod.RECTIFY_H), interpolation=interp)
    return rect, {
        "method": "direct_bbox",
        "warnings": [],
        "error": None,
        "input_size": [int(w), int(h)],
        "output_size": [int(config_mod.RECTIFY_W), int(config_mod.RECTIFY_H)],
        "source_bbox": [x1, y1, x2, y2],
    }


def apply_config(name: str) -> dict[str, Any]:
    """应用指定 E0-E6 shadow 配置，返回配置字典。"""
    if name not in CONFIGS:
        raise ValueError(f"未知配置 {name}; 可选 {list(CONFIGS)}")
    cfg = dict(CONFIGS[name])

    _patch("retry", PlateDetector._retry_for_missing_detection)
    _patch("scan", PlateRecognitionPipeline._scan_plate_with_intl)
    _patch("rectify_with_fallback", pipeline_mod.rectify_with_fallback)
    _patch("rectify_plate", pipeline_mod.rectify_plate)
    _patch("analyze_quality", pipeline_mod.analyze_quality)
    _patch("quality_input_image", pipeline_mod._quality_input_image)
    _patch("tilt_dual", pipeline_mod.TILT_DUAL_GEOMETRY)

    # 扫描/legacy
    if not cfg["scan"]:
        def _no_scan(self, image):
            return None
        PlateRecognitionPipeline._scan_plate_with_intl = _no_scan

    # 高分辨率/旋转重试
    PlateDetector._retry_for_missing_detection = _make_retry(
        cfg["high_res"], cfg["rotate"]
    )

    # 几何处理
    if cfg["geometry"] == "reduced":
        _orig_rwf = _ORIG["rectify_with_fallback"]

        def _rwf_upscale1(image, keypoints, bbox=None, *args, **kwargs):
            kwargs["upscale"] = 1
            return _orig_rwf(image, keypoints, bbox, *args, **kwargs)

        _orig_rp = _ORIG["rectify_plate"]

        def _rp_upscale1(image, keypoints, *args, **kwargs):
            kwargs["upscale"] = 1
            return _orig_rp(image, keypoints, *args, **kwargs)

        pipeline_mod.rectify_with_fallback = _rwf_upscale1
        pipeline_mod.rectify_plate = _rp_upscale1
        pipeline_mod.TILT_DUAL_GEOMETRY = False
    elif cfg["geometry"] == "minimal":
        _orig_rwf = _ORIG["rectify_with_fallback"]

        def _rwf_direct(image, keypoints, bbox=None, *args, **kwargs):
            return _direct_bbox_crop(image, keypoints, bbox, *args, **kwargs)

        _orig_rp = _ORIG["rectify_plate"]

        def _rp_direct(image, keypoints, *args, **kwargs):
            return _direct_bbox_crop(image, None, list(kwargs.get("bbox")) if kwargs.get("bbox") else None)

        pipeline_mod.rectify_with_fallback = _rwf_direct
        pipeline_mod.rectify_plate = _rp_direct
        pipeline_mod.TILT_DUAL_GEOMETRY = False

    if cfg["skip_quality"]:
        # 注意：pipeline 调用 analyze_quality(_quality_input_image(img))，参数先求值；
        # 仅替换 analyze_quality 不能跳过 _quality_input_image 的大图缩放。两处都要替换。
        pipeline_mod._quality_input_image = lambda _img: None
        pipeline_mod.analyze_quality = lambda _img: None

    return cfg


def restore_config() -> None:
    """恢复被 patch 的符号（同进程多配置时使用；基准脚本一般一进程一配置）。"""
    if "retry" in _ORIG:
        PlateDetector._retry_for_missing_detection = _ORIG["retry"]
    if "scan" in _ORIG:
        PlateRecognitionPipeline._scan_plate_with_intl = _ORIG["scan"]
    if "rectify_with_fallback" in _ORIG:
        pipeline_mod.rectify_with_fallback = _ORIG["rectify_with_fallback"]
    if "rectify_plate" in _ORIG:
        pipeline_mod.rectify_plate = _ORIG["rectify_plate"]
    if "analyze_quality" in _ORIG:
        pipeline_mod.analyze_quality = _ORIG["analyze_quality"]
    if "quality_input_image" in _ORIG:
        pipeline_mod._quality_input_image = _ORIG["quality_input_image"]
    if "tilt_dual" in _ORIG:
        pipeline_mod.TILT_DUAL_GEOMETRY = _ORIG["tilt_dual"]