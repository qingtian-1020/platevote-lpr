"""阶段六 A/B/C 三套独立推理配置与入口（保留 C 版完整功能为对照/回滚基准）。

- C 版（profile="C"）：原 `PlateRecognitionPipeline`，全功能（扫描/legacy/高分辨率重试/
  旋转重试/质量分析/自适应增强/完整几何），行为与阶段五正式代码一致。
- B 版（profile="B"）：平衡版 = E4Q；保留低置信度回退、完整透视几何与倾斜双几何，
  关闭 recognition_scan/legacy、高分辨率重试、旋转重试、自适应增强，并跳过质量分析。
- A 版（profile="A"）：极限速度版 = E6；在 B 版基础上去掉倾斜双几何、透视放大
  改为 upscale=1，其余同 B。

三套配置各自是独立类与独立入口，不混用大量运行时条件分支；原始权重、GT 与数据只读。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.config import DET_CONF, DET_IMGSZ, DET_IOU, INTL_LPR_WEIGHTS, LPR_WEIGHTS, YOLO_WEIGHTS
from src.detector import PlateDetector
from src.perspective import rectify_plate, rectify_with_fallback
from src.pipeline import PlateRecognitionPipeline, _summary


class FastPlateDetector(PlateDetector):
    """阶段六 A/B 版检测器：保留 CUDA Graph/低置信度回退，但禁用高分辨率/旋转重试。"""

    def _retry_for_missing_detection(self, image):
        return [], None, None


class _FastProfilePipeline(PlateRecognitionPipeline):
    """A/B 共用基类：关闭扫描、原图/车牌质量分析、增强；不改变识别与校验规则。"""

    PROFILE = "?"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None,
                 tilt_dual_geometry=None):
        from src.config import RECOGNIZER_CHANNEL_ORDER
        channel_order = RECOGNIZER_CHANNEL_ORDER if channel_order is None else channel_order
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            enable_enhancement=False, enhancement_mode="none",
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path,
            skip_quality=True, tilt_dual_geometry=tilt_dual_geometry,
        )
        # 替换为禁用高分辨率/旋转重试的检测器，复用同一权重路径与参数。
        self.detector = FastPlateDetector(
            model_path=self.yolo_path, device=device,
            conf=det_conf, iou=det_iou, imgsz=imgsz,
        )
        if auto_warmup:
            self.load()
            self.warmup()

    def _resolve_mode(self, enable_enhancement, enhancement_mode) -> str:
        """A/B 版固定不增强；增强在阶段六消融中已被证明无收益且拖慢延迟。"""
        return "none"

    def _scan_plate_with_intl(self, image):
        """A/B 版关闭 recognition_scan 与 legacy 扫描兜底。"""
        return None


class ProfileAPipeline(_FastProfilePipeline):
    """A 版：极限速度（E6），目标已解码图像进入 pipeline 的端到端 P95≤10ms。"""

    PROFILE = "A"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None):
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path, tilt_dual_geometry=False,
        )
        if auto_warmup:
            self.load()
            self.warmup()

    def _rectify_with_fallback(self, image, keypoints, bbox, corner_check=None):
        return rectify_with_fallback(image, keypoints, bbox, corner_check=corner_check, upscale=1)

    def _rectify_plate(self, image, keypoints):
        return rectify_plate(image, keypoints, upscale=1)


class ProfileBPipeline(_FastProfilePipeline):
    """B 版：平衡（E4Q），保留完整透视几何、倾斜双几何与低置信度回退。"""

    PROFILE = "B"

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order=None, intl_lpr_path=None):
        super().__init__(
            yolo_path=yolo_path, lpr_path=lpr_path, device=device,
            det_conf=det_conf, det_iou=det_iou, imgsz=imgsz,
            auto_warmup=False, channel_order=channel_order,
            intl_lpr_path=intl_lpr_path, tilt_dual_geometry=True,
        )
        if auto_warmup:
            self.load()
            self.warmup()


class ProfileCPipeline(PlateRecognitionPipeline):
    """C 版：原始完整功能对照版（与阶段五正式代码逐项一致）。"""

    PROFILE = "C"


PROFILES: dict[str, dict[str, Any]] = {
    "A": {
        "name": "极限速度版",
        "class": ProfileAPipeline,
        "experiment_equivalent": "E6",
        "description": "关闭 recognition_scan/legacy/高分辨率重试/旋转重试/增强/质量分析；精简透视几何为 upscale=1 并关闭倾斜双几何。保留 YOLO 快速检测+低置信度回退、透视矫正、LPRNet、CTC、格式校验。",
        "disabled": ["recognition_scan", "legacy_scan", "high_res_retry", "rotate_retry",
                     "enhancement", "image_quality_analysis", "tilt_dual_geometry",
                     "perspective_upscale_3"],
    },
    "B": {
        "name": "平衡版",
        "class": ProfileBPipeline,
        "experiment_equivalent": "E4Q",
        "description": "关闭 recognition_scan/legacy/高分辨率重试/旋转重试/增强/质量分析；保留完整透视几何、倾斜双几何与低置信度回退。",
        "disabled": ["recognition_scan", "legacy_scan", "high_res_retry", "rotate_retry",
                     "enhancement", "image_quality_analysis"],
    },
    "C": {
        "name": "完整功能对照版",
        "class": ProfileCPipeline,
        "experiment_equivalent": "E0",
        "description": "保留阶段五全部识别功能，作为准确率/性能对照与回滚基准。",
        "disabled": [],
    },
}

_PIPELINES: dict[str, PlateRecognitionPipeline] = {}


def normalize_profile(profile: str) -> str:
    key = str(profile or "C").strip().upper()
    if key not in PROFILES:
        raise ValueError(f"未知 profile: {profile!r}；可选 {sorted(PROFILES)}")
    return key


def create_pipeline(profile: str = "C", *, auto_warmup: bool = False, **kwargs) -> PlateRecognitionPipeline:
    """创建独立配置的推理流水线（不缓存）。"""
    key = normalize_profile(profile)
    cls = PROFILES[key]["class"]
    return cls(auto_warmup=auto_warmup, **kwargs)


def get_profile_pipeline(profile: str = "C", *, auto_warmup: bool = True, **kwargs) -> PlateRecognitionPipeline:
    """按 profile 获取进程级缓存流水线；A/B/C 各自独立实例，互不覆盖。"""
    key = normalize_profile(profile)
    if key not in _PIPELINES:
        _PIPELINES[key] = create_pipeline(key, auto_warmup=auto_warmup, **kwargs)
    else:
        if auto_warmup and not _PIPELINES[key]._warmed:
            _PIPELINES[key].load()
            _PIPELINES[key].warmup()
    return _PIPELINES[key]


def close_profile_pipelines() -> None:
    """关闭并清空全部 profile 缓存流水线。"""
    for p in list(_PIPELINES.values()):
        try:
            p.close()
        except Exception:
            pass
    _PIPELINES.clear()


def recognize_vehicle_profile(image, *, profile: str = "A", **kwargs) -> dict:
    """独立推理入口：按 profile 选择 A/B/C 流水线并识别单张图片。"""
    key = normalize_profile(profile)
    pipeline = get_profile_pipeline(key)
    result = pipeline.recognize_vehicle(image, **kwargs)
    result["profile"] = key
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段六 A/B/C 推理入口")
    ap.add_argument("--profile", default="C", choices=sorted(PROFILES))
    ap.add_argument("--image", required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    pipeline = get_profile_pipeline(args.profile)
    result = pipeline.recognize_vehicle(args.image, return_images=False)
    result["profile"] = normalize_profile(args.profile)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    else:
        print(json.dumps(_summary(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())