"""阶段 F：多地区自适应检测流水线（新增模块，不修改默认 B/C 或生产权重）。

仅将 ProfileB 的检测器替换为 AdaptivePlateDetector；LPRNet（大陆+国际）、透视矫正、
车牌校验、地区判定与结果结构全部沿用原 pipeline。默认入口/GUI 未被改动，需显式调用：
    from src.phase7_multiregion import AdaptiveProfilePipeline
    pipe = AdaptiveProfilePipeline(detector_weights="models/multiregion/yolo11n_multiregion_best.pt")
    res = pipe.recognize_vehicle("xxx.jpg")
"""
from __future__ import annotations

from pathlib import Path

from src.adaptive_detector import AdaptivePlateDetector
from src.phase6_profiles import ProfileBPipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTIVE_WEIGHTS = ROOT / "models" / "multiregion" / "yolo11n_multiregion_best.pt"


class AdaptiveProfilePipeline(ProfileBPipeline):
    """B 版功能保持 + 分级自适应检测器（仅在快速检测无结果时才升级重试）。"""

    PROFILE = "B+adaptive"

    def __init__(self, detector_weights=None, auto_warmup: bool = False, **kwargs):
        weights = Path(detector_weights) if detector_weights else DEFAULT_ADAPTIVE_WEIGHTS
        super().__init__(auto_warmup=False, **kwargs)
        self.detector_weights = weights
        self.detector = AdaptivePlateDetector(weights, device=kwargs.get("device", "auto"),
                                              conf=kwargs.get("det_conf", 0.25), iou=kwargs.get("det_iou", 0.45))
        if auto_warmup:
            self.load()
            self.warmup()