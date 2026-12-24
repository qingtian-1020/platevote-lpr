"""统一车牌识别流水线（Pipeline）。

流程（对应工作流「统一接口」要求）：
    原始图像
      → 质量分析（原图，创新一：image_quality.analyze_quality）
      → YOLOv11-Pose 检测（detector.PlateDetector）：检测框 + 四角点 + 检测置信度 + 检测耗时
      → 透视矫正（perspective.rectify_with_fallback）：440×140 矫正车牌图 + 透视耗时
      → 车牌质量分析 + 质量感知自适应增强（image_enhancement，可按开关/模式关闭或切换为固定增强）
      → LPRNet 字符识别（recognizer.LPRRecognizer，沿用原字符映射/blank/CTC 解码）
      → 车牌校验与可信度评分（plate_validator.validate_plate，创新二/三）
      → 统一返回 dict（全部字段见 docs/architecture_contract.md §2）

约束：
    - 模型只加载一次；`get_pipeline()` 提供进程级缓存单例，供 GUI / 实验脚本复用。
    - 所有耗时用 `time.perf_counter()` 测量；GPU 计时在模型模块内部做 `torch.cuda.synchronize()`。
    - `total_inference_time_ms` = 检测 + 透视 + 增强 + 识别（核心推理链路），不含质量分析、
      读图、画图与写盘；各分项耗时单独给出，质量分析耗时记入 `quality_time_ms`。
    - 路径读写统一走 `visualize.imread_bgr / imwrite_bgr`，兼容中文路径。
    - 单张失败不抛异常：返回 `status="failed"` 且 `error` 说明原因，便于批量任务继续。

阶段六版本关系（代码审阅/答辩常问）：
    - 本类 ``PlateRecognitionPipeline`` 保持阶段五**完整功能**（C 版）：扫描/legacy、
      高分辨率/旋转重试、质量分析、自适应增强、完整几何全部保留；``get_pipeline()``
      也保持该完整行为，避免破坏旧脚本、实验复现与逐图对照。
    - 面向桌面端/日常演示的默认入口在 ``src/phase6_profiles.py``（默认 B 平衡版）：
      关闭扫描/legacy、高分辨率/旋转重试、自适应增强与原图/车牌质量分析，保留完整
      透视几何、倾斜双几何与 low_conf 回退；A 版仅进一步精简几何，C 版就是本类。
    - 本文件只通过默认关闭的可插拔参数/钩子（``skip_quality``、``tilt_dual_geometry``、
      ``_rectify_with_fallback``、``_rectify_plate``、``_scan_plate_with_intl``）支持
      子类覆写，不在核心链路堆叠运行时 if，也不改变 C 版默认输出。
    - 计时口径：``core E2E`` 从已解码图像进入 ``recognize_vehicle`` 到返回结果，
      不含磁盘读图；质量分析即使放后台线程也在返回前 join，不把未完成任务算作 0ms。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime
import math
import threading
from pathlib import Path

import cv2
import numpy as np

from src.config import (
    CROP_PASSTHROUGH_MAX_HEIGHT,
    CROP_PASSTHROUGH_MIN_ASPECT,
    CROP_PASSTHROUGH_PROBE_MAX_BBOX_RATIO,
    DET_CONF,
    DET_IMGSZ,
    DET_IOU,
    INTL_CHARS,
    INTL_LPR_WEIGHTS,
    LPR_WEIGHTS,
    QUALITY_IMAGE_MAX_PIXELS,
    RECTIFY_H,
    RECTIFY_W,
    RECOGNIZER_CHANNEL_ORDER,
    RESULTS_DIR,
    SCAN_ACCEPT_MIN_CONF,
    SCAN_BASELINE_BATCH_SIZE,
    SCAN_BASELINE_LEGACY_BATCH_SIZE,
    SCAN_BATCH_SIZE,
    SCAN_DEDUP_IOU,
    SCAN_LEGACY_BATCH_SIZE,
    SCAN_MIN_CONF,
    SCAN_MIN_TEXT_SUPPORT,
    SCAN_REFINE_TOP_COARSE,
    SCAN_STRATEGY,
    SCAN_TOP_K,
    SCAN_WORK_MAX_SIDE,
    TILT_DUAL_GEOMETRY,
    YOLO_WEIGHTS,
)
from src.detector import PlateDetector
from src.detection_quality import evaluate_detection_candidates, summarize_detection_quality
from src.image_enhancement import adaptive_enhance, legacy_fixed_enhance
from src.image_quality import analyze_quality
from src.perspective import (
    rectify_plate,
    rectify_with_fallback,
    rectprior_quad,
    tilt_rect_trigger,
    validate_corners,
)
from src.plate_region import (
    assess_plate_style,
    classify_region,
    normalize_text,
    repair_overlong_mainland_text,
    validate_region_format,
)
from src.plate_validator import validate_detection, validate_plate
from src.recognizer import LPRRecognizer, greedy_decode
from src.scan_candidates import (
    bbox_iou,
    box_allowed,
    box_metrics,
    compute_geometry_score,
    compute_text_support,
    generate_coarse_windows,
    generate_fine_windows,
    select_coarse_seeds,
    select_topk_candidates,
    text_is_plausible,
)
from src.visualize import draw_overlay, imread_bgr, imwrite_bgr, make_enhancement_compare

ENHANCEMENT_MODES = ("none", "adaptive", "legacy_fixed")


def _scan_ocr_batch_size(*, legacy: bool = False) -> int:
    """扫描 OCR 批大小；baseline 策略恢复旧值，便于独立回退与对比。"""
    strategy = str(SCAN_STRATEGY or "baseline").strip().lower()
    if strategy == "baseline":
        return int(SCAN_BASELINE_LEGACY_BATCH_SIZE if legacy else SCAN_BASELINE_BATCH_SIZE)
    return max(1, int(SCAN_LEGACY_BATCH_SIZE if legacy else SCAN_BATCH_SIZE))


def is_plate_crop_image(image) -> bool:
    """按尺寸/宽高比自动判定输入是否“车牌裁剪图”（P1–P5 整图即车牌）。

    规则（见 config.CROP_PASSTHROUGH_* 注释，基于数据集实测标定）：
    图像高 <= 240 像素 且 宽/高 >= 1.8。
    - 数据集车牌裁剪图：h=85–184、宽高比 2.3–3.5 → 命中；
    - 车辆图：C1/C2/C3/C6 1160×720（竖图）、C4 1280×719–879（h>240）、C7 高 300–600
      → 均不命中。
    也可在 ``recognize_vehicle(..., plate_crop=True/False)`` 中显式覆盖。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0 or image.ndim < 2:
        return False
    h, w = int(image.shape[0]), int(image.shape[1])
    if h <= 0 or w <= 0:
        return False
    return h <= CROP_PASSTHROUGH_MAX_HEIGHT and (w / float(h)) >= CROP_PASSTHROUGH_MIN_ASPECT


def _quality_input_image(image: np.ndarray) -> np.ndarray:
    """原图质量分析的输入：像素数超过 ``QUALITY_IMAGE_MAX_PIXELS`` 时先 INTER_AREA 缩到上限附近。

    720×1160（C1/C2/C5/C6 标定分辨率，0.84MP）及以下（P1–P5、C7）不缩放，质量指标与阈值口径
    不变；仅 C3/C4 的 12–24MP 大图被缩小，避免质量分析占 50–120ms（缩小到与标定分辨率同量级）。
    """
    if image is None or not isinstance(image, np.ndarray) or image.ndim < 2:
        return image
    h, w = int(image.shape[0]), int(image.shape[1])
    if h <= 0 or w <= 0 or h * w <= QUALITY_IMAGE_MAX_PIXELS:
        return image
    scale = math.sqrt(QUALITY_IMAGE_MAX_PIXELS / float(h * w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _fail_result(plate_text: str = "") -> dict:
    """统一返回结构的初始模板（所有字段都存在）。"""
    return {
        "image_path": None,
        "input_mode": "vehicle",
        "plate_crop": False,
        "source_mode": "detected",
        "original_image": None,
        "bbox": None,
        "keypoints": None,
        "rectified_image": None,
        "cropped_plate": None,
        "enhanced_image": None,
        "plate_text": plate_text,
        "confidence": 0.0,
        "confidence_source": "none",
        "char_confidences": [],
        "raw_plate_text": plate_text,
        "raw_char_confidences": [],
        "region_decision": None,
        "detection_confidence": None,
        "trust_score": 0.0,
        "status": "failed",
        "region": "unknown",
        "region_supported": False,
        "plate_type": "未知",
        "plate_type_cn": "未知",
        "format_valid": False,
        "issues": [],
        "warnings": [],
        "needs_review": True,
        "suggestion": "",
        "quality": None,
        "plate_quality": None,
        "plate_style": None,
        "postprocess": None,
        "enhancement": {
            "mode": "none", "applied": False, "methods": [], "params": {},
            "elapsed_ms": 0.0, "before_quality": None, "after_quality": None,
            "note": "未执行增强",
        },
        "enhancement_mode": "none",
        "detection_time_ms": 0.0,
        "detection_fallback": False,
        "detection_fallback_conf": None,
        "detection_fallback_mode": None,
        "perspective_time_ms": 0.0,
        "enhancement_time_ms": 0.0,
        "recognition_time_ms": 0.0,
        "quality_time_ms": 0.0,
        "total_inference_time_ms": 0.0,
        "wall_time_ms": 0.0,
        "detections": [],
        "region_hint": None,
        "error": None,
        "saved_paths": {},
        "logits": None,
        "detection_validation": None,
        "detection_quality": None,
        "detection_candidates": [],
        "detection_scan": None,
        "detection_source": None,
        "rectification": None,
        "dual_geometry": None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def _unknown_region_decision(final_region: str | None) -> dict:
    """校验模块异常/未返回追踪信息时的统一兜底地区追踪记录（不猜测规则 ID）。"""
    return {
        "source": "unknown",
        "text_region": None,
        "final_region": final_region or "unknown",
        "matched_rule": None,
        "reason": "校验模块未返回判定追踪信息",
    }


_REGION_DECISION_REQUIRED_KEYS = ("source", "text_region", "final_region", "matched_rule", "reason")


def _region_decision_from_trace(trace: object, final_region: str | None) -> dict:
    """采用校验模块的完整追踪记录；缺失或字段不完整时统一 unknown 兜底。

    完整的真实追踪记录原样保留，仅把 ``final_region`` 对齐 pipeline 的最终 region，
    不会无故替换为 unknown。
    """
    if (
        not isinstance(trace, dict)
        or any(key not in trace for key in _REGION_DECISION_REQUIRED_KEYS)
        or not isinstance(trace.get("source"), str)
        or not trace["source"].strip()
    ):
        return _unknown_region_decision(final_region)
    return {
        "source": trace["source"],
        "text_region": trace["text_region"],
        "final_region": final_region or "unknown",
        "matched_rule": trace["matched_rule"],
        "reason": trace["reason"],
    }


def _core_stage_sum(result: dict) -> float:
    """核心推理链路耗时 = 检测 + 透视 + 增强 + 识别（不含原图质量、读图、画图与写盘）。

    成功与失败分支统一用同一公式，保证 ``total_inference_time_ms`` 口径一致；
    未执行到的阶段其分项为 0。端到端耗时见 ``wall_time_ms``。
    """
    return float(
        result.get("detection_time_ms", 0.0) + result.get("perspective_time_ms", 0.0)
        + result.get("enhancement_time_ms", 0.0) + result.get("recognition_time_ms", 0.0)
    )


class PlateRecognitionPipeline:
    """YOLOv11-Pose + 透视矫正 + 质量感知增强 + LPRNet + 校验 的统一流水线。"""

    def __init__(self, yolo_path=None, lpr_path=None, device: str = "auto",
                 enable_enhancement: bool = True, enhancement_mode: str = "adaptive",
                 det_conf: float = DET_CONF, det_iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, auto_warmup: bool = True,
                 channel_order: str = RECOGNIZER_CHANNEL_ORDER,
                 intl_lpr_path=None,
                 skip_quality: bool = False,
                 tilt_dual_geometry: bool | None = None):
        """初始化完整功能流水线（C 版默认行为保持不变）。

        阶段六新增的两个可插拔参数（默认值均保持 C 版行为）：
        - ``skip_quality``：默认 False，会启动原图质量后台线程并分析矫正车牌质量；
          A/B 传 True 时跳过 ``_quality_input_image`` 与 ``analyze_quality``，
          结果中 ``quality`` / ``plate_quality`` 为 None、``quality_time_ms=0``。
          这属于明确关闭的功能，不是识别失败；下游校验按 quality=None 兼容处理。
        - ``tilt_dual_geometry``：默认 None 读取 ``config.TILT_DUAL_GEOMETRY``（True）；
          C/B 保留倾斜车牌双几何候选，A 显式传 False 跳过备选几何与第二次识别。
        增强开关 ``enable_enhancement`` / ``enhancement_mode`` 在 C 版默认开启
        adaptive；A/B 子类在构造时显式关闭，避免把版本差异散落到运行时判断。
        """
        if enhancement_mode not in ENHANCEMENT_MODES:
            raise ValueError(f"enhancement_mode 必须是 {ENHANCEMENT_MODES} 之一，实际 {enhancement_mode!r}")
        self.yolo_path = Path(yolo_path) if yolo_path is not None else Path(YOLO_WEIGHTS)
        self.lpr_path = Path(lpr_path) if lpr_path is not None else Path(LPR_WEIGHTS)
        self.intl_lpr_path = Path(intl_lpr_path) if intl_lpr_path is not None else Path(INTL_LPR_WEIGHTS)
        self.device = device
        self.enable_enhancement = bool(enable_enhancement)
        self.enhancement_mode = enhancement_mode
        # 阶段六可插拔性能配置：默认值保持 C 版行为（False/True），A/B 的差异由
        # src.phase6_profiles.py 的独立子类覆写；这样 C 版仍可逐图回滚对照，
        # 旧脚本通过 get_pipeline() 拿到的结果也与阶段五一致。
        self.skip_quality = bool(skip_quality)
        self.tilt_dual_geometry = (
            bool(TILT_DUAL_GEOMETRY) if tilt_dual_geometry is None else bool(tilt_dual_geometry)
        )
        self.detector = PlateDetector(model_path=self.yolo_path, device=device,
                                      conf=det_conf, iou=det_iou, imgsz=imgsz)
        self.recognizer = LPRRecognizer(model_path=self.lpr_path, device=device,
                                        channel_order=channel_order)
        # 非大陆识别模型（港澳/外国）；权重不存在时自动停用，不影响大陆路径
        self.intl_recognizer: LPRRecognizer | None = None
        if self.intl_lpr_path.is_file():
            self.intl_recognizer = LPRRecognizer(
                model_path=self.intl_lpr_path, device=device,
                channel_order=channel_order, chars=INTL_CHARS,
            )
        self._loaded = False
        self._warmed = False
        self.load_info: dict = {}
        if auto_warmup:
            self.load()
            self.warmup()

    # ══════════════════════════════════════════════
    # 生命周期
    # ══════════════════════════════════════════════
    def load(self) -> None:
        """加载两个模型（幂等）；权重/结构不匹配时抛出明确异常。"""
        if self._loaded:
            return
        self.detector.load()
        det_info = dict(self.detector.load_info)
        lpr_info = self.recognizer.load()
        intl_info = self.intl_recognizer.load() if self.intl_recognizer is not None else None
        self.load_info = {
            "device": self.detector.device,
            "yolo": {k: v for k, v in det_info.items() if k != "names"} | {"names": det_info.get("names")},
            "lpr": {k: v for k, v in lpr_info.items() if k != "checkpoint_keys"},
            "lpr_intl": ({k: v for k, v in intl_info.items() if k != "checkpoint_keys"}
                         if intl_info is not None else None),
        }
        self._loaded = True

    def warmup(self, runs: int = 3) -> None:
        """预热检测与识别模型（默认 3 次；基准测试前建议 ≥20 次）。

        cuDNN 首次构建卷积执行计划时，若共享 GPU 正被其他进程占用，偶发
        ``CUDNN_STATUS_INTERNAL_ERROR`` / ``GET was unable to find an engine``（瞬时错误，
        重试即可恢复）。这里对每轮预热最多重试 3 次（每次先清理显存缓存），仍失败才抛出
        带明确原因的 RuntimeError。
        """
        if not self._loaded:
            self.load()
        synthetic_vehicle = np.full((720, 1280, 3), 96, dtype=np.uint8)
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                self.detector.warmup(synthetic_vehicle, runs=runs)
                self.recognizer.warmup(runs=runs)
                if self.intl_recognizer is not None:
                    self.intl_recognizer.warmup(runs=runs)
                # 自适应增强预热：OpenCV 首次 cvtColor(BGR→Lab) 惰性初始化约 20ms（实测 v047
                # 首张需增强图 enh=21ms），这里用偏暗合成车牌图把 adaptive 路径走通 2 次。
                try:
                    dark = np.full((RECTIFY_H, RECTIFY_W, 3), 80, dtype=np.uint8)
                    pq = analyze_quality(dark)
                    for _ in range(2):
                        self._enhance(dark, pq, "adaptive")
                except Exception:  # pragma: no cover - 预热失败不影响功能
                    pass
                self._warmed = True
                return
            except Exception as exc:  # noqa: BLE001 - 记录后重试
                last_err = exc
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                time.sleep(0.5)
        raise RuntimeError(
            f"模型预热失败（cuDNN/显卡资源竞争，已重试 3 次）：{last_err}"
        ) from last_err

    def close(self) -> None:
        """释放模型与显存。"""
        try:
            self.detector.model = None
        except Exception:
            pass
        try:
            self.recognizer.model = None
        except Exception:
            pass
        try:
            if self.intl_recognizer is not None:
                self.intl_recognizer.model = None
        except Exception:
            pass
        self._loaded = False
        self._warmed = False
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ══════════════════════════════════════════════
    # 内部工具
    # ══════════════════════════════════════════════
    def _resolve_mode(self, enable_enhancement, enhancement_mode) -> str:
        """根据调用参数与流水线默认值解析增强模式。"""
        if enhancement_mode is not None:
            if enhancement_mode not in ENHANCEMENT_MODES:
                raise ValueError(f"enhancement_mode 必须是 {ENHANCEMENT_MODES} 之一，实际 {enhancement_mode!r}")
            mode = enhancement_mode
            if enable_enhancement is False:
                mode = "none"
        elif enable_enhancement is None:
            mode = self.enhancement_mode if self.enable_enhancement else "none"
        elif enable_enhancement is False:
            mode = "none"
        else:  # enable_enhancement is True
            mode = self.enhancement_mode or "adaptive"
        if mode not in ENHANCEMENT_MODES:
            mode = "adaptive"
        return mode

    # ── 几何矫正钩子（阶段六）────────────────────────────────
    # C/B 使用 perspective 默认参数（完整透视 + upscale=3）；A 子类覆写为 upscale=1。
    # 保留两个钩子是为了让速度配置差异集中在 phase6_profiles 子类中，避免在透视/
    # 裁剪调用点散落配置判断；透视变换本身在 A 版也保留（实验 E6D 的 bbox 直裁
    # 整牌只有 54.96%，证明角点透视几何不可省）。
    def _rectify_with_fallback(self, image, keypoints, bbox, corner_check=None):
        return rectify_with_fallback(image, keypoints, bbox, corner_check=corner_check)

    def _rectify_plate(self, image, keypoints):
        return rectify_plate(image, keypoints)

    # ── 非大陆候选定位（YOLO 失败的兜底）──────────────────────
    def _scan_plate_with_intl_legacy(self, image: np.ndarray):
        """保留旧版单候选滑窗作为低分辨率图片的兜底候选（便于向后兼容）。

        旧版在低分辨率小图上曾稳定找回 v272/v275 的完整框；这里把它作为
        TopK 之外的“legacy”候选保留，边界改为越界丢弃（不夹紧），且不再
        伪造 detection confidence（固定 None，只保留 scan_confidence）。
        """
        intl_recognizer = getattr(self, "intl_recognizer", None)
        if intl_recognizer is None or image is None or image.size == 0:
            return None
        t0 = time.perf_counter()
        h0, w0 = image.shape[:2]
        scale = min(1.0, 520.0 / max(h0, w0))
        if scale < 1.0:
            work = cv2.resize(
                image,
                (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = image
        h, w = work.shape[:2]

        def score_windows(boxes: list[tuple[int, int, int, int]]) -> list[dict]:
            if not boxes:
                return []
            scored = []
            batch_size = _scan_ocr_batch_size(legacy=True)
            for start in range(0, len(boxes), batch_size):
                chunk = boxes[start:start + batch_size]
                patches = [work[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk]
                try:
                    arrs = intl_recognizer.infer_batch(patches)
                except Exception:
                    return scored
                for arr, box in zip(arrs, chunk):
                    d = greedy_decode(arr, chars=INTL_CHARS)
                    text = str(d.get("plate_text", ""))
                    conf = float(d.get("confidence", 0.0))
                    n = len(text)
                    if n < 3 or n > 11 or conf < 0.35:
                        continue
                    score = conf * (0.70 + 0.03 * min(n, 11))
                    scored.append({"score": score, "text": text, "conf": conf, "box": box})
            return scored

        coarse_boxes = []
        for wf in (0.16, 0.21, 0.27, 0.34, 0.42):
            for ar in (2.6, 3.4, 4.3, 5.2):
                bw = int(w * wf)
                bh = int(bw / ar)
                if bw < 28 or bh < 8:
                    continue
                sx = max(6, int(bw * 0.60))
                sy = max(4, int(bh * 0.65))
                y_start = int(h * 0.22)
                y_end = max(y_start, h - bh)
                x_end = max(1, w - bw)
                for y in range(y_start, y_end + 1, sy):
                    for x in range(0, x_end + 1, sx):
                        coarse_boxes.append((x, y, x + bw, y + bh))
        coarse = score_windows(coarse_boxes)
        if not coarse:
            return None
        coarse.sort(key=lambda d: d["score"], reverse=True)
        fine_boxes = []
        seen = set()
        for item in coarse[:3]:
            x1, y1, x2, y2 = item["box"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            bw, bh = x2 - x1, y2 - y1
            for wf in (1.0, 1.22, 1.5):
                for af in (0.85, 1.0, 1.2):
                    nbw = int(bw * wf)
                    nbh = int(nbw / max(1.0, (bw / max(1.0, bh)) * af))
                    for dx in (-0.28, -0.14, 0.0, 0.14, 0.28):
                        for dy in (-0.20, 0.0, 0.20):
                            nx = int(round(cx + dx * bw - nbw / 2.0))
                            ny = int(round(cy + dy * bh - nbh / 2.0))
                            if nx < 0 or ny < 0 or nx + nbw > w or ny + nbh > h:
                                continue  # 越界直接丢弃，不夹紧
                            if nbw < 24 or nbh < 7:
                                continue
                            key = (nx, ny, nx + nbw, ny + nbh)
                            if key not in seen:
                                seen.add(key)
                                fine_boxes.append(key)
        fine = score_windows(fine_boxes)
        candidates = coarse[:2] + fine
        if not candidates:
            return None
        candidates.sort(key=lambda d: d["score"], reverse=True)
        best = candidates[0]
        if best["score"] < 0.55:
            return None

        bx1, by1, bx2, by2 = best["box"]
        bw_scan = bx2 - bx1
        bh_scan = by2 - by1
        margin_sets = (
            (0.0, 0.0, 0.0, 0.0),
            (0.0, 0.04, 0.0, 0.0),
            (0.01, 0.06, 0.02, 0.02),
            (0.02, 0.10, 0.06, 0.06),
            (0.05, 0.05, 0.08, 0.08),
            (0.0, 0.06, 0.0, 0.06),
        )
        variant_boxes = []
        for ml, mr, mt, mb in margin_sets:
            vx1 = int(round(bx1 - bw_scan * ml))
            vy1 = int(round(by1 - bh_scan * mt))
            vx2 = int(round(bx2 + bw_scan * mr))
            vy2 = int(round(by2 + bh_scan * mb))
            if vx1 < 0 or vy1 < 0 or vx2 > w or vy2 > h:
                continue  # 越界直接丢弃，不夹紧
            if vx2 - vx1 >= 12 and vy2 - vy1 >= 5:
                variant_boxes.append((vx1, vy1, vx2, vy2))
        variant_scored = score_windows(variant_boxes)
        if variant_scored:
            variant_scored.sort(key=lambda d: d["score"], reverse=True)
            if variant_scored[0]["score"] >= best["score"] - 0.02:
                best = variant_scored[0]

        bx1, by1, bx2, by2 = best["box"]
        x1 = max(0, min(w0, int(round(bx1 / scale))))
        y1 = max(0, min(h0, int(round(by1 / scale))))
        x2 = max(0, min(w0, int(round(bx2 / scale))))
        y2 = max(0, min(h0, int(round(by2 / scale))))
        if x2 - x1 < 12 or y2 - y1 < 5:
            return None
        kps = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        det = {
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "keypoints": kps,
            "raw_keypoints": kps,
            "keypoint_confidences": [0.55, 0.55, 0.55, 0.55],
            "confidence": None,
            "detection_source": "recognition_scan",
            "scan_text": best["text"],
            "scan_confidence": round(float(best["conf"]), 4),
            "scan_stage": "legacy",
            "source": "recognition_scan",
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return det, elapsed_ms, len(coarse_boxes) + len(fine_boxes)

    def _scan_plate_with_intl(self, image: np.ndarray):
        """在 YOLO 无检出时，用非大陆识别模型做由识别置信度驱动的多尺度滑窗定位。

        第一阶段（滑窗候选生成）：
        - 粗扫采用多尺度小窗口（覆盖远距离/小尺寸车牌），并按 E1 的 scan 几何门做预筛；
        - 细化同时包含缩小/原尺度/小幅放大，越界框直接丢弃，不做坐标夹紧；
        - 按“识别置信度 × 几何合理性”排序并全局去重后返回 TopK（不是单个 Top1）；
        - 候选的 ``confidence`` 固定为 None：scan 没有真实的检测置信度，识别置信度放在
          ``scan_confidence``，排序分放在 ``scan_rank_score``，两者不混用。

        返回 ``(candidates, elapsed_ms, stats)``；识别器不可用时返回 None。
        """
        intl_recognizer = getattr(self, "intl_recognizer", None)
        if intl_recognizer is None or image is None or image.size == 0:
            return None
        t0 = time.perf_counter()
        h0, w0 = image.shape[:2]
        scale = min(1.0, float(SCAN_WORK_MAX_SIDE) / max(h0, w0))
        if scale < 1.0:
            work = cv2.resize(
                image,
                (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = image
        h, w = work.shape[:2]
        stats: dict = {
            "work_size": [int(w), int(h)],
            "scale": round(float(scale), 6),
            "coarse_window_count": 0,
            "fine_window_count": 0,
            "scored_count": 0,
            "top_k": int(SCAN_TOP_K),
            "selected_count": 0,
            "discarded_count": 0,
            "ranked_candidates": [],
        }

        def score_windows(entries: list[dict]) -> list[dict]:
            if not entries:
                return []
            scored: list[dict] = []
            batch_size = _scan_ocr_batch_size(legacy=False)
            for start in range(0, len(entries), batch_size):
                chunk = entries[start:start + batch_size]
                patches = [work[y1:y2, x1:x2] for x1, y1, x2, y2 in (e["bbox"] for e in chunk)]
                try:
                    arrs = intl_recognizer.infer_batch(patches)
                except Exception:
                    continue
                for arr, entry in zip(arrs, chunk):
                    d = greedy_decode(arr, chars=INTL_CHARS)
                    text = str(d.get("plate_text", ""))
                    conf = float(d.get("confidence", 0.0))
                    n = len(text)
                    if n < 3 or n > 11 or conf < float(SCAN_MIN_CONF):
                        continue
                    box = tuple(int(v) for v in entry["bbox"])
                    geom = box_metrics(box, w, h)
                    geo_score = compute_geometry_score(box, w, h)
                    # 文本长度只作为小幅完整度因子（与识别置信度、几何分综合），
                    # 不再单纯因为文本更长就压过置信度/几何质量。
                    completeness = min(1.0, float(n) / 8.0)
                    text_factor = 0.85 + 0.15 * completeness
                    rank_score = float(conf) * float(geo_score) * float(text_factor)
                    scored.append(
                        {
                            **entry,
                            "bbox": box,
                            "scan_text": text,
                            "scan_confidence": round(float(conf), 4),
                            "scan_rank_score": round(float(rank_score), 4),
                            "scan_geometry_score": float(geo_score),
                            "scan_geometry": geom,
                        }
                    )
            return scored

        def to_original_box(box) -> list[int]:
            x1, y1, x2, y2 = [int(v) for v in box[:4]]
            ox1 = max(0, min(w0, int(round(x1 / scale))))
            oy1 = max(0, min(h0, int(round(y1 / scale))))
            ox2 = max(0, min(w0, int(round(x2 / scale))))
            oy2 = max(0, min(h0, int(round(y2 / scale))))
            return [ox1, oy1, ox2, oy2]

        coarse_windows = generate_coarse_windows(w, h)
        stats["coarse_window_count"] = len(coarse_windows)
        coarse_scored = score_windows(coarse_windows)
        if not coarse_scored:
            stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return [], stats["elapsed_ms"], stats

        coarse_sorted = sorted(
            coarse_scored,
            key=lambda c: (
                -float(c.get("scan_rank_score") or 0.0),
                -float(c.get("scan_confidence") or 0.0),
                tuple(c.get("bbox", (0, 0, 0, 0))),
            ),
        )
        seeds = select_coarse_seeds(
            [c for c in coarse_sorted if text_is_plausible(c.get("scan_text"))],
            top_n=int(SCAN_REFINE_TOP_COARSE),
        )
        fine_windows = generate_fine_windows(seeds, w, h)
        stats["fine_window_count"] = len(fine_windows)
        fine_scored = score_windows(fine_windows)
        all_scored = list(coarse_scored) + list(fine_scored)

        # 第一阶段只使用粗扫 + 缩小/原尺度细化；边界余量留给 E1 判定，不再做额外扩展。
        stats["margin_window_count"] = 0
        stats["scored_count"] = len(all_scored)

        selected, discarded = select_topk_candidates(
            all_scored,
            k=int(SCAN_TOP_K),
            iou_threshold=float(SCAN_DEDUP_IOU),
        )

        # 全部通过置信度过滤的候选都保留原始排名与去重原因（供诊断/追溯）。
        ranked_summaries: list[dict] = []
        for item in sorted(selected + discarded, key=lambda c: int(c.get("scan_rank") or 10**9)):
            ranked_summaries.append(
                {
                    "rank": item.get("scan_rank"),
                    "stage": item.get("stage"),
                    "bbox_work": [int(v) for v in item["bbox"]],
                    "bbox_orig": to_original_box(item["bbox"]),
                    "coarse_bbox_orig": to_original_box(item.get("coarse_bbox") or item["bbox"]),
                    "scan_text": item.get("scan_text"),
                    "scan_confidence": item.get("scan_confidence"),
                    "scan_rank_score": item.get("scan_rank_score"),
                    "scan_geometry_score": item.get("scan_geometry_score"),
                    "scan_support_count": item.get("scan_support_count"),
                    "scan_geometry": item.get("scan_geometry"),
                    "dedup_reason": item.get("dedup_reason"),
                    "duplicate_of": item.get("duplicate_of"),
                    "selected": item in selected,
                }
            )
        stats["ranked_candidates"] = ranked_summaries
        stats["discarded_count"] = len(discarded)

        detections: list[dict] = []
        for item in selected:
            bbox = to_original_box(item["bbox"])
            x1, y1, x2, y2 = [float(v) for v in bbox]
            if x2 <= x1 or y2 <= y1:
                continue
            kps = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            geo = dict(item.get("scan_geometry") or {})
            geo.update(
                {
                    "bbox_orig": bbox,
                    "coarse_bbox_orig": to_original_box(item.get("coarse_bbox") or item["bbox"]),
                }
            )
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "keypoints": kps,
                    "raw_keypoints": kps,
                    "keypoint_confidences": [0.55, 0.55, 0.55, 0.55],
                    # 关键：scan 没有真实的检测置信度，不能拿 LPRNet 置信度冒充 detection confidence。
                    "confidence": None,
                    "detection_source": "recognition_scan",
                    "source": "recognition_scan",
                    "scan_text": item.get("scan_text"),
                    "scan_confidence": round(float(item.get("scan_confidence", 0.0)), 4),
                    "scan_rank": item.get("scan_rank"),
                    "scan_rank_score": float(item.get("scan_rank_score", 0.0)),
                    "scan_geometry_score": float(item.get("scan_geometry_score", 0.0)),
                    "scan_support_count": int(item.get("scan_support_count", 0)),
                    "scan_stage": item.get("stage"),
                    "scan_coarse_bbox": to_original_box(item.get("coarse_bbox") or item["bbox"]),
                    "scan_refined_bbox": bbox,
                    "scan_geometry": geo,
                }
            )

        stats["selected_count"] = len(detections)

        # 向后兼容旧版小图兜底候选：低分辨率图片或新候选为空时，保留旧版单候选
        # （仍经过同一套 E1，且 confidence=None，不伪造检测置信度）。
        if (not detections) or max(h0, w0) <= 720:
            legacy = self._scan_plate_with_intl_legacy(image)
            if legacy is not None:
                legacy_det, legacy_ms, legacy_windows = legacy
                stats["legacy_elapsed_ms"] = round(float(legacy_ms), 3)
                stats["legacy_window_count"] = int(legacy_windows)
                stats["legacy_candidate"] = {
                    "bbox": list(legacy_det.get("bbox") or []),
                    "scan_text": legacy_det.get("scan_text"),
                    "scan_confidence": legacy_det.get("scan_confidence"),
                }
                lbox = legacy_det.get("bbox")
                kept_new: list[dict] = []
                skipped_new: list[dict] = []
                for det in detections:
                    if lbox is not None and bbox_iou(lbox, det.get("bbox")) >= float(SCAN_DEDUP_IOU):
                        skipped_new.append(
                            {
                                "bbox": list(det.get("bbox") or []),
                                "scan_text": det.get("scan_text"),
                                "scan_confidence": det.get("scan_confidence"),
                                "dedup_reason": "legacy_overlap",
                            }
                        )
                        continue
                    kept_new.append(det)
                if skipped_new:
                    stats["legacy_overlap_skipped"] = skipped_new
                detections = [legacy_det] + kept_new
                stats["selected_count"] = len(detections)

        stats["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return detections, stats["elapsed_ms"], stats

    # ── 多地区识别分派 ─────────────────────────────────────
    def _recognize_best(self, cropped: np.ndarray, raw_bgr: np.ndarray, hint_used,
                        *, plate_style: dict | None = None):
        """在自动/显式地区提示下选择大陆或非大陆识别分支。

        大陆路径完全复用原 ``LPRRecognizer``；非大陆权重缺失时严格退回大陆单模型。
        返回 ``(rec, branch)``，branch 为 ``"mainland"`` 或 ``"intl"``。

        ``plate_style`` 可由调用方预先计算一次后透传（同一张矫正车牌的底版样式
        在后续 7.6 后处理与 validate_plate 中还要使用，避免重复 HSV 统计）。
        """
        mainland = self.recognizer.recognize(cropped, raw_bgr=raw_bgr)
        m_branch = "mainland"
        intl_recognizer = getattr(self, "intl_recognizer", None)
        if intl_recognizer is None:
            return mainland, m_branch
        hint = hint_used or "auto"
        if hint in ("hongkong", "macau", "foreign"):
            intl = intl_recognizer.recognize(cropped, raw_bgr=raw_bgr)
            intl["recognition_time_ms"] = float(mainland.get("recognition_time_ms", 0.0)) + float(
                intl.get("recognition_time_ms", 0.0))
            return intl, "intl"
        if hint == "mainland":
            return mainland, m_branch

        # auto：先保证大陆结果，再与境外模型比较；仅在证据明显偏向境外时切换
        # 提前计算底版样式（后续后处理也要用），并复用原「大陆可信蓝/绿样式」的
        # 强保护结论：此时无需再跑境外模型，结果与原先跑后丢弃完全一致。
        style = plate_style if isinstance(plate_style, dict) else None
        if style is None:
            try:
                style = assess_plate_style(raw_bgr)
            except Exception:
                style = {}
        mainland_style = style.get("reliable") is True and style.get("mainland_style") is True
        non_mainland_style = style.get("reliable") is True and style.get("mainland_style") is False
        style_name = str(style.get("style") or "")
        m_text = str(mainland.get("plate_text", ""))
        if mainland_style and m_text:
            try:
                m_region_early = classify_region(m_text, hint="auto")
            except Exception:
                m_region_early = None
            if m_region_early is not None and m_region_early.get("region") == "mainland":
                return mainland, m_branch
        intl = intl_recognizer.recognize(cropped, raw_bgr=raw_bgr)
        total_ms = float(mainland.get("recognition_time_ms", 0.0)) + float(
            intl.get("recognition_time_ms", 0.0))
        mainland["recognition_time_ms"] = total_ms
        intl["recognition_time_ms"] = total_ms
        i_text = str(intl.get("plate_text", ""))
        m_conf = float(mainland.get("confidence", 0.0))
        i_conf = float(intl.get("confidence", 0.0))
        try:
            m_region = classify_region(m_text, hint="auto")
            m_fmt = validate_region_format(m_text, "mainland")
            m_ok = bool(m_text) and m_region.get("region") == "mainland" and bool(m_fmt.get("format_valid"))
        except Exception:
            m_ok = False

        if not i_text or len(i_text) < 3 or i_conf < 0.40:
            return mainland, m_branch
        # 大陆蓝/绿底版且大陆文本以省简称开头：强保护（含 8 位多识 1 位待修复的情况），
        # 避免境外模型抢走大陆车主结果
        if mainland_style and m_text and m_region.get("region") == "mainland":
            return mainland, m_branch
        # 白/黑底版基本可确认非大陆民用牌，境外候选略占优即可切换；黄牌大陆也有，
        # 因此黄底仍要求境外候选有明显优势（避免误伤大陆大型车黄牌）。
        if non_mainland_style and style_name in ("white", "black") and i_conf >= max(0.55, m_conf - 0.01):
            return intl, "intl"
        if non_mainland_style and style_name == "yellow" and i_conf >= max(0.60, m_conf + 0.05):
            return intl, "intl"
        # 大陆结果本身格式不合法（常见于把境外牌硬读成 7/8 位大陆文本），
        # 境外候选只要置信度接近且足够高，就切换到境外分支
        if not m_ok and i_conf >= max(0.55, m_conf - 0.02):
            return intl, "intl"
        # 大陆结果很确信且格式合法时，境外结果需有显著优势
        if m_ok and m_conf >= 0.82 and i_conf < m_conf + 0.025:
            return mainland, m_branch
        if i_conf >= m_conf + 0.025 and i_conf >= 0.70:
            return intl, "intl"
        return mainland, m_branch

    @staticmethod
    def _load_input(image) -> tuple[np.ndarray, str | None]:
        """把 str/Path/ndarray 统一加载为 BGR ndarray；返回 (image, image_path)。"""
        if isinstance(image, (str, os.PathLike)):
            path = str(image)
            img = imread_bgr(path)
            return img, path
        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("输入图像为空数组")
            if image.ndim == 2:
                img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.ndim == 3 and image.shape[2] == 3:
                img = image
            elif image.ndim == 3 and image.shape[2] == 4:
                img = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                raise ValueError(f"输入图像形状不支持：{image.shape}")
            if img.dtype != np.uint8:
                img = np.clip(img, 0, 255).astype(np.uint8)
            return img, None
        raise TypeError(f"image 必须是路径或 BGR ndarray，实际类型 {type(image).__name__}")

    def _finalize_failed(self, result: dict, message: str, *, detection=None,
                         quality=None, region_hint=None, plate_bgr=None,
                         plate_quality=None, source_mode: str | None = None) -> dict:
        """用 validate_plate 生成一致的失败字段，并记录 error。

        ``detection`` 为 validate_plate 约定的检测信息
        ``{"bbox", "keypoints", "confidence", "image_shape"}``；未跑检测时传 None。
        ``source_mode`` 缺省取 ``result["source_mode"]``（裁剪图直通时为 crop_passthrough）。
        """
        result["error"] = message
        if source_mode is None:
            source_mode = result.get("source_mode") or "detected"
        region_decision_out: dict = {}
        try:
            val = validate_plate(
                "",
                hint=region_hint,
                detection_confidence=result.get("detection_confidence"),
                recognition_score=0.0,
                char_scores=[],
                quality=quality,
                detection=detection,
                plate_bgr=plate_bgr,
                plate_quality=plate_quality,
                source_mode=source_mode,
                region_decision_out=region_decision_out,
            )
            result["status"] = "failed"
            result["region"] = val.get("region", "unknown")
            result["region_decision"] = _region_decision_from_trace(
                region_decision_out, result.get("region")
            )
            result["region_supported"] = bool(val.get("region_supported", False))
            result["plate_type"] = val.get("plate_type", "未知")
            result["plate_type_cn"] = val.get("plate_type_cn", val.get("plate_type", "未知"))
            result["format_valid"] = bool(val.get("format_valid", False))
            result["trust_score"] = float(val.get("trust_score", 0.0) or 0.0)
            result["needs_review"] = True
            result["suggestion"] = val.get("suggestion", "")
            issues = list(val.get("issues") or [])
            if message and message not in issues:
                issues.insert(0, message)
            result["issues"] = issues
            warnings = list(val.get("warnings") or [])
            result["warnings"] = warnings
        except Exception as exc:  # 校验模块异常不应吞掉原始错误
            result["issues"] = [message, f"校验模块异常：{exc}"]
            result["warnings"] = []
        # 兜底：无论校验正常返回但未写追踪/字段不完整、还是校验模块抛异常，失败路径
        # 都必须有完整 region_decision，且 final_region 与 result["region"] 一致。
        result["region_decision"] = _region_decision_from_trace(
            result.get("region_decision"), result.get("region")
        )
        result["plate_text"] = ""
        result["raw_plate_text"] = ""
        result["confidence"] = 0.0
        result["confidence_source"] = "none"
        result["char_confidences"] = []
        result["raw_char_confidences"] = []
        return result

    def _enhance(self, rectified: np.ndarray, plate_quality, mode: str):
        """执行增强；异常或空输出时回退到矫正图，不中断流程。

        返回 (cropped_plate, enhanced_image|None, enhancement_info, elapsed_ms, fallback_warning|None)
        """
        info = {
            "mode": mode, "applied": False, "methods": [], "params": {},
            "elapsed_ms": 0.0, "before_quality": plate_quality, "after_quality": None,
            "note": "",
        }
        if mode == "none":
            info["note"] = "未启用增强，直接使用透视矫正图"
            return rectified, None, info, 0.0, None
        t0 = time.perf_counter()
        try:
            if mode == "adaptive":
                enh, enh_info = adaptive_enhance(rectified, quality=plate_quality)
            else:
                enh, enh_info = legacy_fixed_enhance(rectified)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not isinstance(enh_info, dict):
                enh_info = {}
            info.update(enh_info)
            info["mode"] = mode
            info["elapsed_ms"] = elapsed_ms
            if enh is None or not isinstance(enh, np.ndarray) or enh.size == 0 or enh.shape[:2] != rectified.shape[:2]:
                info["applied"] = False
                info["note"] = "增强输出为空或尺寸异常，已回退至矫正图"
                info["fallback"] = True
                return rectified, None, info, elapsed_ms, "增强输出为空或尺寸异常，已回退至透视矫正图"
            applied = bool(info.get("applied", True))
            if not applied:
                info["applied"] = False
                info["after_quality"] = plate_quality
                return rectified, None, info, elapsed_ms, None
            info["applied"] = True
            info["after_quality"] = info.get("after_quality") or analyze_quality(enh)
            return enh, enh, info, elapsed_ms, None
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            info.update({
                "applied": False, "elapsed_ms": elapsed_ms, "fallback": True,
                "note": f"增强异常，已回退至矫正图：{exc}",
            })
            return rectified, None, info, elapsed_ms, f"增强异常，已回退至透视矫正图：{exc}"

    def _save_outputs(self, result: dict, save_dir, stem: str = "result") -> dict:
        """保存结果图与元数据；返回 saved_paths（失败项不写入）。"""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, str] = {}

        def _try_save(key: str, filename: str, image):
            if image is None:
                return
            try:
                paths[key] = imwrite_bgr(save_dir / filename, image)
            except Exception as exc:  # 写盘失败不应导致识别结果丢失
                result.setdefault("warnings", []).append(f"保存 {filename} 失败：{exc}")

        original = result.get("original_image")
        rectified = result.get("rectified_image")
        enhanced = result.get("enhanced_image")
        _try_save("original", "original.jpg", original)
        if original is not None and result.get("bbox") is not None:
            try:
                annotated = draw_overlay(
                    original,
                    bbox=result.get("bbox"),
                    keypoints=result.get("keypoints"),
                    detections=result.get("detections"),
                    plate_text=result.get("plate_text") or None,
                )
                _try_save("annotated", "yolo_annotated.jpg", annotated)
            except Exception as exc:
                result.setdefault("warnings", []).append(f"绘制标注图失败：{exc}")
        _try_save("rectified", "rectified_plate.jpg", rectified)
        _try_save("enhanced", "enhanced_plate.jpg", enhanced)
        _try_save("cropped", "cropped_plate.jpg", result.get("cropped_plate"))
        if rectified is not None and enhanced is not None:
            try:
                compare = make_enhancement_compare(rectified, enhanced)
                _try_save("enhanced_compare", "enhancement_compare.jpg", compare)
            except Exception as exc:
                result.setdefault("warnings", []).append(f"生成增强对比图失败：{exc}")

        # 元数据（便于复现/报告引用；不含 ndarray）
        meta = {
            k: v for k, v in result.items()
            if k not in ("original_image", "rectified_image", "cropped_plate", "enhanced_image", "logits")
        }
        try:
            meta_path = save_dir / "result_meta.json"
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            paths["metadata"] = str(meta_path)
        except Exception:
            pass
        return paths

    # ══════════════════════════════════════════════
    # 主入口
    # ══════════════════════════════════════════════
    def recognize_vehicle(self, image, *, enable_enhancement=None, enhancement_mode=None,
                          region_hint: str | None = None, save_dir=None,
                          save_prediction: bool = False, return_images: bool = True,
                          plate_crop: bool | None = None) -> dict:
        """识别单张车辆图像（或车牌裁剪图），返回统一结果 dict（见模块 docstring 与契约 §2）。

        除结果字段外，额外写入 ``wall_time_ms``：本次调用完整端到端耗时（含读图、原图质量分析、
        检测/矫正/增强/识别、校验与保存），便于 GUI 与基准区分「推理耗时 total_inference_time_ms」
        与「端到端耗时 wall_time_ms」。
        """
        t_wall = time.perf_counter()
        result = self._recognize_vehicle_impl(
            image,
            enable_enhancement=enable_enhancement,
            enhancement_mode=enhancement_mode,
            region_hint=region_hint,
            save_dir=save_dir,
            save_prediction=save_prediction,
            return_images=return_images,
            plate_crop=plate_crop,
        )
        result["wall_time_ms"] = (time.perf_counter() - t_wall) * 1000.0
        return result

    def _recognize_vehicle_impl(self, image, *, enable_enhancement=None, enhancement_mode=None,
                                region_hint: str | None = None, save_dir=None,
                                save_prediction: bool = False, return_images: bool = True,
                                plate_crop: bool | None = None) -> dict:
        """recognize_vehicle 的实现体（不含端到端 wall 计时包装）。

        ``plate_crop``：``None``（默认）按图像尺寸自动判定是否车牌裁剪图
        （见 ``is_plate_crop_image``：高<=240 且宽/高>=1.8 → 直通模式跳过 YOLO 检测，
        原图直接缩放到 440×140 后进入质量分析/增强/LPRNet）；``True``/``False`` 显式指定。
        结果新增 ``input_mode``（"vehicle"/"crop_passthrough"）、``plate_crop``、``source_mode``。
        """
        t_all = time.perf_counter()
        if not self._loaded:
            self.load()

        result = _fail_result()
        result["recognizer_branch"] = "mainland"
        result["region_hint"] = region_hint if region_hint not in (None, "", "auto") else None
        hint_used = result["region_hint"]

        # 1) 读图
        try:
            img, image_path = self._load_input(image)
        except Exception as exc:
            result["image_path"] = str(image) if isinstance(image, (str, os.PathLike)) else None
            return self._finalize_failed(result, f"读取图片失败：{exc}")
        result["image_path"] = image_path
        result["original_image"] = img
        stem = Path(image_path).stem if image_path else "image"

        # 2) 原图质量分析（创新一；不参与 total_inference_time_ms，单独计时）
        #    C 版放到后台线程与检测/矫正/增强/识别重叠执行，并在线程返回前 join，保证
        #    core E2E 包含真实等待时间；A/B 版 skip_quality=True 时不创建线程、不调用
        #    _quality_input_image/analyze_quality，quality=None 且 quality_time_ms=0。
        q_state: dict = {"quality": None, "ms": 0.0, "error": None}
        q_thread = None

        def _run_quality() -> None:
            t0 = time.perf_counter()
            try:
                q_state["quality"] = analyze_quality(_quality_input_image(img))
            except Exception as exc:  # pragma: no cover - 防御
                q_state["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                q_state["ms"] = (time.perf_counter() - t0) * 1000.0

        if not getattr(self, "skip_quality", False):
            q_thread = threading.Thread(target=_run_quality, name="quality-analysis", daemon=True)
            q_thread.start()
        quality = None
        quality_time = 0.0
        q_joined = False
        result["quality"] = None

        def _join_quality() -> None:
            nonlocal quality, quality_time, q_joined
            if q_joined:
                return
            if q_thread is None:
                q_joined = True
                quality = None
                result["quality"] = None
                result["quality_time_ms"] = float(quality_time)
                return
            q_thread.join()
            q_joined = True
            quality = q_state["quality"]
            # 原图质量分析在后台线程完成；quality_time 还累计了车牌质量分析与双几何备选质量分析耗时
            quality_time = float(q_state["ms"]) + quality_time
            result["quality"] = quality
            result["quality_time_ms"] = quality_time
            if q_state["error"]:
                result["warnings"].append(f"原图质量分析失败：{q_state['error']}")

        # 3) 输入模式判定：车辆图 → YOLOv11-Pose 检测；车牌裁剪图 → 直通（跳过检测）
        auto_crop = bool(is_plate_crop_image(img))
        passthrough = auto_crop if plate_crop is None else bool(plate_crop)
        probe_det_res = None
        if passthrough and plate_crop is None:
            # 尺寸规则只是快速预筛：低分辨率整车图（如 500×232 的 C7）也会命中，
            # 用快速检测复核一次——若车牌只占整图很小一块，则按车辆图走正常检测/矫正。
            try:
                probe_res = self.detector.detect(img, allow_retry=False)
                probe_dets = probe_res.get("detections") or []
                img_area = float(img.shape[0] * img.shape[1])
                small_plate_found = False
                if img_area > 0:
                    for det in probe_dets:
                        b = det.get("bbox")
                        if b is None or len(b) < 4:
                            continue
                        ratio = ((float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1]))) / img_area
                        if ratio < CROP_PASSTHROUGH_PROBE_MAX_BBOX_RATIO:
                            small_plate_found = True
                            break
                if small_plate_found:
                    passthrough = False
                    probe_det_res = probe_res
            except Exception:
                probe_det_res = None
        result["plate_crop"] = passthrough
        result["input_mode"] = "crop_passthrough" if passthrough else "vehicle"
        result["source_mode"] = "crop_passthrough" if passthrough else "detected"
        det_for_validation = None
        detection_confidence = None
        detection_quality_review = False

        if passthrough:
            # 裁剪图直通：整图即车牌，跳过 YOLO 检测 / 角点校验 / 透视变换，直接缩放到矫正图尺寸
            det_val = {"ok": True, "passthrough": True, "issues": [],
                       "warnings": ["裁剪图直通：跳过 YOLO 检测（输入为车牌裁剪图）"]}
            result["detection_validation"] = det_val
            result["detections"] = []
            result["bbox"] = None
            result["keypoints"] = None
            result["detection_confidence"] = None
            result["detection_time_ms"] = 0.0
            t0 = time.perf_counter()
            rectified = None
            rect_info = {
                "method": "crop_passthrough", "warnings": [], "error": None,
                "input_size": [int(img.shape[1]), int(img.shape[0])],
                "output_size": [int(RECTIFY_W), int(RECTIFY_H)],
            }
            try:
                if img.shape[1] == RECTIFY_W and img.shape[0] == RECTIFY_H:
                    rectified = img.copy()
                else:
                    upscale = img.shape[1] < RECTIFY_W or img.shape[0] < RECTIFY_H
                    interp = cv2.INTER_CUBIC if upscale else cv2.INTER_AREA
                    rectified = cv2.resize(img, (RECTIFY_W, RECTIFY_H), interpolation=interp)
            except Exception as exc:
                rect_info["method"] = "failed"
                rect_info["error"] = str(exc)
            result["perspective_time_ms"] = (time.perf_counter() - t0) * 1000.0
            result["rectification"] = rect_info
            if rectified is None:
                _join_quality()
                result["total_inference_time_ms"] = _core_stage_sum(result)
                result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)
                return self._finalize_failed(
                    result, f"裁剪图直通缩放失败：{rect_info.get('error') or '未知原因'}",
                    quality=quality, region_hint=hint_used, source_mode="crop_passthrough",
                )
            result["rectified_image"] = rectified
        else:
            # 3) YOLOv11-Pose 检测
            try:
                det_res = probe_det_res if probe_det_res is not None else self.detector.detect(img)
            except Exception as exc:
                _join_quality()
                result["total_inference_time_ms"] = _core_stage_sum(result)
                result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)
                return self._finalize_failed(result, f"车牌检测失败：{exc}", quality=quality,
                                             region_hint=hint_used)
            detections = det_res.get("detections") or []
            raw_candidates = list(det_res.get("candidates") or detections)
            result["detection_time_ms"] = float(det_res.get("elapsed_ms", 0.0))
            result["detection_fallback"] = bool(det_res.get("fallback", False))
            result["detection_fallback_conf"] = det_res.get("fallback_conf")
            result["detection_fallback_mode"] = det_res.get("fallback_mode")

            if not raw_candidates and getattr(self, "intl_recognizer", None) is not None:
                # YOLO 对低对比度/小尺寸港澳外国车牌可能漏检：用非大陆识别模型
                # 做识别置信度驱动的滑窗定位兜底，只在此失败路径付出开销。
                # 注意：A/B 子类覆写 _scan_plate_with_intl 返回 None，所以关闭扫描后
                # 同样无候选会直接走 failed_fast；不会生成扫描文本，也不会伪装成功。
                scan = self._scan_plate_with_intl(img)
                if scan is not None:
                    scan_candidates, scan_ms, scan_stats = scan
                    result["detection_scan"] = scan_stats
                    result["detection_time_ms"] = float(result["detection_time_ms"]) + float(scan_ms)
                    if scan_candidates:
                        raw_candidates = list(scan_candidates)
                        result["detection_fallback"] = True
                        result["detection_fallback_conf"] = None
                        result["detection_fallback_mode"] = "recognition_scan"

            # E1：检测候选几何质量校验（不降低检测阈值；保留全部候选与来源追溯）
            quality_traces, accepted_candidates = evaluate_detection_candidates(
                raw_candidates, img.shape[:2]
            )
            result["detection_candidates"] = quality_traces
            result["detection_quality"] = summarize_detection_quality(quality_traces)
            detections = accepted_candidates
            result["detections"] = detections

            if not detections:
                _join_quality()
                result["total_inference_time_ms"] = _core_stage_sum(result)
                result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)
                if raw_candidates:
                    hard_msgs = []
                    for tr in quality_traces:
                        if tr.get("decision") != "reject":
                            continue
                        for reason in tr.get("reasons") or []:
                            if reason.get("severity") == "hard" and reason.get("message"):
                                msg = str(reason["message"])
                                if msg not in hard_msgs:
                                    hard_msgs.append(msg)
                    detail = "；".join(hard_msgs[:3]) if hard_msgs else "候选框未通过几何质量校验"
                    fail_msg = f"未检测到可靠车牌（候选框几何质量不合格：{detail}）"
                else:
                    fail_msg = "未检测到车牌（请确认图片包含清晰车牌或目标较小）"
                return self._finalize_failed(
                    result, fail_msg,
                    detection={"bbox": None, "keypoints": None, "confidence": None,
                               "image_shape": tuple(img.shape[:2])},
                    quality=quality, region_hint=hint_used)

            best = detections[0]
            bbox = best.get("bbox")
            keypoints = best.get("keypoints")
            raw_det_conf = best.get("confidence")
            # scan 候选没有真实检测置信度（confidence=None），不要用 LPRNet 置信度冒充。
            detection_confidence = None if raw_det_conf is None else float(raw_det_conf)
            result["bbox"] = bbox
            result["keypoints"] = keypoints
            result["detection_confidence"] = detection_confidence
            result["detection_source"] = str(
                best.get("detection_source") or best.get("source") or ""
            ) or None
            best_quality = best.get("quality") or {}
            selected_trace = next(
                (tr for tr in quality_traces if tr.get("index") == best_quality.get("index")),
                best_quality,
            )
            if selected_trace.get("decision") == "review":
                detection_quality_review = True
                for reason in selected_trace.get("reasons") or []:
                    if reason.get("severity") != "soft":
                        continue
                    q_warning = f"检测框质量提醒：{reason.get('message')}"
                    if q_warning not in result["warnings"]:
                        result["warnings"].append(q_warning)

            # 3.1) 检测结果校验（框/角点/置信度）
            try:
                det_val = validate_detection(bbox, keypoints, img.shape[:2], detection_confidence)
            except Exception as exc:
                det_val = {"ok": False, "issues": [], "warnings": [f"检测校验异常：{exc}"]}
            result["detection_validation"] = det_val
            # validate_plate 的 detection 约定：{"bbox","keypoints","confidence","image_shape"}
            det_for_validation = {
                "bbox": bbox, "keypoints": keypoints,
                "confidence": detection_confidence, "image_shape": tuple(img.shape[:2]),
            }

            # 4) 透视矫正（角点校验 + 关键点矫正，失败回退检测框四角）
            t0 = time.perf_counter()
            rectified = None
            rect_info = None
            try:
                corner_check = validate_corners(keypoints, img.shape[:2])
                if not corner_check.get("ok", True):
                    det_val.setdefault("warnings", []).extend(corner_check.get("warnings") or [])
                rectified, rect_info = self._rectify_with_fallback(
                    img, keypoints, bbox, corner_check=corner_check
                )
            except Exception as exc:
                rect_info = {"method": "failed", "warnings": [], "error": str(exc)}
            perspective_time = (time.perf_counter() - t0) * 1000.0
            result["perspective_time_ms"] = perspective_time
            result["rectification"] = rect_info
            if rectified is None:
                _join_quality()
                result["total_inference_time_ms"] = _core_stage_sum(result)
                result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)
                return self._finalize_failed(
                    result,
                    f"透视矫正失败：{(rect_info or {}).get('error') or '未知原因'}",
                    detection=det_for_validation, quality=quality, region_hint=hint_used,
                )
            result["rectified_image"] = rectified
            if rect_info:
                for w in rect_info.get("warnings") or []:
                    det_val.setdefault("warnings", []).append(w)

        # 5) 矫正后车牌质量分析（增强前）
        #    A/B skip_quality=True 跳过；quality/plate_quality=None 是性能配置下明确
        #    关闭的字段，不代表图片质量差或识别失败。
        plate_quality = None
        if not getattr(self, "skip_quality", False):
            try:
                t0 = time.perf_counter()
                plate_quality = analyze_quality(rectified)
                quality_time += (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                result["warnings"].append(f"车牌质量分析失败：{exc}")
        result["plate_quality"] = plate_quality

        # 6) 质量感知自适应增强 / 固定增强 / 不增强
        mode = self._resolve_mode(enable_enhancement, enhancement_mode)
        result["enhancement_mode"] = mode
        # 底版样式与增强互不依赖；仅在增强真正耗时（自适应触发算子或固定增强）时
        # 放到后台线程与增强/增强后质量分析重叠，正常图（增强为空操作）同步计算，
        # 避免线程调度开销反而拖慢轻量路径。
        will_enhance = mode == "legacy_fixed" or (
            mode == "adaptive" and isinstance(plate_quality, dict) and any(
                plate_quality.get(k) for k in ("is_dark", "is_low_contrast", "is_blurry", "is_noisy")
            )
        )
        style_state: dict = {"style": None, "error": None}

        def _run_plate_style() -> None:
            try:
                style_state["style"] = assess_plate_style(rectified)
            except Exception as exc:  # pragma: no cover - 防御
                style_state["error"] = f"{type(exc).__name__}: {exc}"

        style_thread = None
        if will_enhance:
            style_thread = threading.Thread(
                target=_run_plate_style, name="plate-style-analysis", daemon=True
            )
            style_thread.start()
        cropped, enhanced, enh_info, enh_ms, enh_warning = self._enhance(rectified, plate_quality, mode)
        result["cropped_plate"] = cropped
        result["enhanced_image"] = enhanced
        result["enhancement"] = enh_info
        result["enhancement_time_ms"] = float(enh_ms)
        if enh_warning:
            result["warnings"].append(enh_warning)

        # 7) 多地区字符识别（自动/显式地区提示；权重缺失时严格退回大陆单模型）
        # 底版样式只对当前矫正车牌算一次，供识别分支挑选与后续后处理/校验复用。
        if style_thread is not None:
            style_thread.join()
            plate_style = style_state["style"]
        else:
            try:
                plate_style = assess_plate_style(rectified)
            except Exception:
                plate_style = None
        result["plate_style"] = plate_style
        try:
            rec, rec_branch = self._recognize_best(cropped, rectified, hint_used, plate_style=plate_style)
            result["recognizer_branch"] = rec_branch
        except Exception as exc:
            result["recognition_time_ms"] = 0.0
            _join_quality()
            result["total_inference_time_ms"] = _core_stage_sum(result)
            result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)
            return self._finalize_failed(
                result, f"LPRNet 字符识别失败：{exc}",
                detection=det_for_validation, quality=quality, region_hint=hint_used,
                plate_bgr=rectified, plate_quality=plate_quality,
                source_mode=result["source_mode"],
            )
        plate_text = str(rec.get("plate_text", ""))
        confidence = float(rec.get("confidence", 0.0))
        char_confs = [float(v) for v in (rec.get("char_confidences") or [])]
        result["plate_text"] = plate_text
        result["confidence"] = confidence
        result["char_confidences"] = char_confs
        result["recognition_time_ms"] = float(rec.get("recognition_time_ms", 0.0))
        result["logits"] = rec.get("logits")
        result["total_inference_time_ms"] = _core_stage_sum(result)

        # 7.5) C2 倾斜场景：触发式双几何候选
        #   触发条件见 perspective.tilt_rect_trigger（高度方向塌缩 |v|/|u|<0.28 或倾斜角异常）；
        #   触发时用 rectprior_quad 按「质心 + 水平边方向 + 先验长宽比」重建四边形，独立跑
        #   质量→增强→识别，取识别置信度高者（相同时保留 base）。额外开销按实际发生计入
        #   perspective/enhancement/recognition 字段，total_inference_time_ms 同步重算。
        #   C/B 保留此分支；A 版 tilt_dual_geometry=False 完全跳过（B 相对 A 多保住
        #   v074/v083/v090 三张倾斜车牌，这是 B 准确率高于 A 的主要来源之一）。
        dual_info = {"triggered": False, "trigger": None, "chosen": "base",
                     "base_confidence": round(confidence, 4), "alt_confidence": None}
        if getattr(self, "tilt_dual_geometry", TILT_DUAL_GEOMETRY) and not passthrough and keypoints is not None:
            trigger = tilt_rect_trigger(keypoints)
            if trigger:
                dual_info["triggered"] = True
                dual_info["trigger"] = trigger
                alt_quad = rectprior_quad(keypoints)
                alt_rect = None
                alt_persp_ms = 0.0
                if alt_quad is not None:
                    t0 = time.perf_counter()
                    try:
                        alt_rect = self._rectify_plate(img, alt_quad)
                    except Exception:
                        alt_rect = None
                    alt_persp_ms = (time.perf_counter() - t0) * 1000.0
                if alt_rect is not None:
                    alt_pq = None
                    alt_q_ms = 0.0
                    try:
                        if not getattr(self, "skip_quality", False):
                            t0 = time.perf_counter()
                            alt_pq = analyze_quality(alt_rect)
                            alt_q_ms = (time.perf_counter() - t0) * 1000.0
                    except Exception:
                        alt_pq = None
                    alt_cropped, alt_enhanced, alt_enh_info, alt_enh_ms, alt_enh_warning = self._enhance(
                        alt_rect, alt_pq, mode)
                    alt_rec = None
                    alt_branch = "mainland"
                    alt_style = None
                    try:
                        alt_style = assess_plate_style(alt_rect)
                    except Exception:
                        alt_style = None
                    try:
                        alt_rec, alt_branch = self._recognize_best(
                            alt_cropped, alt_rect, hint_used, plate_style=alt_style)
                    except Exception:
                        alt_rec = None
                    if alt_rec is not None:
                        alt_conf = float(alt_rec.get("confidence", 0.0))
                        dual_info["alt_confidence"] = round(alt_conf, 4)
                        # 如实计入额外开销；原图质量线程尚未 join，备选车牌质量耗时先累加到
                        # 局部 quality_time，稍后由 _join_quality() 与原图质量耗时一起写回。
                        result["perspective_time_ms"] = float(result["perspective_time_ms"]) + alt_persp_ms
                        quality_time = float(quality_time) + alt_q_ms
                        result["enhancement_time_ms"] = float(result["enhancement_time_ms"]) + float(alt_enh_ms)
                        result["recognition_time_ms"] = float(result["recognition_time_ms"]) + float(
                            alt_rec.get("recognition_time_ms", 0.0))
                        if alt_conf > confidence + 1e-9:
                            dual_info["chosen"] = "rectprior"
                            rectified = alt_rect
                            plate_quality = alt_pq
                            plate_style = alt_style
                            cropped, enhanced, enh_info = alt_cropped, alt_enhanced, alt_enh_info
                            rec = alt_rec
                            rec_branch = alt_branch
                            result["recognizer_branch"] = rec_branch
                            plate_text = str(alt_rec.get("plate_text", ""))
                            confidence = alt_conf
                            char_confs = [float(v) for v in (alt_rec.get("char_confidences") or [])]
                            result["rectified_image"] = rectified
                            result["plate_quality"] = plate_quality
                            result["cropped_plate"] = cropped
                            result["enhanced_image"] = enhanced
                            result["enhancement"] = enh_info
                            result["plate_text"] = plate_text
                            result["confidence"] = confidence
                            result["char_confidences"] = char_confs
                            result["logits"] = alt_rec.get("logits")
                            result["rectification"] = {
                                "method": "keypoints_rectprior", "warnings": [], "error": None,
                            }
                            if alt_enh_warning:
                                result["warnings"].append(alt_enh_warning)
                        result["total_inference_time_ms"] = _core_stage_sum(result)
        result["dual_geometry"] = dual_info

        # 7.6) 识别后处理：8 位非法文本的「多识 1 位」修复（仅大陆蓝/绿样式、非特殊车牌）
        #    第二轮（H1/M4/M5）：
        #    - 修复前先留存原始文本与逐字符置信度（raw_plate_text / raw_char_confidences）；
        #    - 同一张矫正车牌只计算一次 plate_style（M4），并透传给 validate_plate；
        #    - 仅当地区提示为自动/mainland、底版样式可靠且为大陆蓝/绿、文本经 classify_region
        #      判为大陆非特殊车牌时才尝试修复；repair_overlong_mainland_text 内部再做
        #      特殊车牌排除、置信度缺失/长度不匹配拒绝、最低字符级启发式置信度（非校准概率）
        #      <=0.85 且与次低候选相差>=0.10、修复后复验等严格约束；
        #    - 修复结果与拒绝原因写入 result["postprocess"]（repair_applied 标识是否应用）。
        result["raw_plate_text"] = plate_text
        result["raw_char_confidences"] = list(char_confs)
        result["confidence_source"] = "recognizer_char_mean"
        result["postprocess"] = None
        result["plate_style"] = plate_style
        hint_auto_or_mainland = hint_used in (None, "mainland")
        # 注意：此处 norm_text / text_cls 是「修复前」文本，仅用于 7.6 修复准入判断；
        # 地区判定与 region_decision 一律由 validate_plate 对最终 plate_text（修复后）
        # 执行，pipeline 不再自行用修复前文本重算地区决策（避免 v240/v279 类不一致）。
        norm_text = normalize_text(plate_text)
        text_is_mainland_regular = False
        if (
            hint_auto_or_mainland
            and plate_style
            and plate_style.get("mainland_style") is True
            and plate_style.get("reliable") is True
            and len(norm_text) == 8
        ):
            text_cls = classify_region(norm_text, hint=None) if norm_text else None
            text_is_mainland_regular = bool(
                text_cls is not None
                and text_cls.get("region") == "mainland"
                and text_cls.get("plate_type") != "特殊车牌"
            )
        if (
            hint_auto_or_mainland
            and plate_style
            and plate_style.get("mainland_style") is True
            and plate_style.get("reliable") is True
            and text_is_mainland_regular
            and len(norm_text) == 8
        ):
            repaired = repair_overlong_mainland_text(norm_text, char_confs)
            if repaired is not None:
                removed_idx = int(repaired["removed_index"])
                new_char_confs = [c for i, c in enumerate(char_confs) if i != removed_idx]
                new_conf = (
                    sum(new_char_confs) / len(new_char_confs) if new_char_confs else confidence
                )
                result["postprocess"] = {
                    "repair_applied": True,
                    "repair_reason": repaired["reason"],
                    "original_text": plate_text,
                    "corrected_text": repaired["text"],
                    "removed_char": repaired["removed_char"],
                    "removed_index": removed_idx,
                    "removed_confidence": repaired["removed_confidence"],
                }
                plate_text = repaired["text"]
                char_confs = new_char_confs
                confidence = float(new_conf)
                result["plate_text"] = plate_text
                result["char_confidences"] = char_confs
                result["confidence"] = confidence
                result["confidence_source"] = "repaired_char_mean"
            else:
                result["postprocess"] = {
                    "repair_applied": False,
                    "repair_reason": "conditions_not_met_keep_original",
                    "original_text": plate_text,
                    "corrected_text": plate_text,
                    "removed_char": None,
                    "removed_index": None,
                    "removed_confidence": None,
                }

        # 8) 车牌校验 + 可信度评分（创新二/三：地区/格式/空/低置信/框异常）
        #    先汇合后台原图质量分析线程（正常路径下此时早已完成，join 几乎零等待）。
        _join_quality()
        region_decision_out: dict = {}
        try:
            val = validate_plate(
                plate_text,
                hint=hint_used,
                detection_confidence=None if passthrough else detection_confidence,
                recognition_score=confidence,
                char_scores=char_confs,
                quality=quality,
                detection=None if passthrough else det_for_validation,
                plate_bgr=rectified,
                plate_quality=plate_quality,
                source_mode=result["source_mode"],
                plate_style=plate_style,
                region_decision_out=region_decision_out,
                intl_supported=(str(result.get("recognizer_branch", "mainland")) == "intl"),
            )
        except Exception as exc:
            val = None
            result["warnings"].append(f"车牌校验模块异常：{exc}")
        if isinstance(val, dict):
            result["status"] = val.get("status", "warning")
            result["region"] = val.get("region", "unknown")
            result["region_supported"] = bool(val.get("region_supported", False))
            result["plate_type"] = val.get("plate_type", "未知")
            result["plate_type_cn"] = val.get("plate_type_cn", val.get("plate_type", "未知"))
            result["format_valid"] = bool(val.get("format_valid", False))
            result["trust_score"] = float(val.get("trust_score", 0.0) or 0.0)
            result["needs_review"] = bool(val.get("needs_review", result["status"] != "success"))
            if detection_quality_review:
                result["needs_review"] = True
            result["suggestion"] = val.get("suggestion", "")
            result["issues"] = list(val.get("issues") or [])
            result["warnings"] = list(result["warnings"]) + [
                w for w in (val.get("warnings") or []) if w not in result["warnings"]
            ]
            # 校验模块若给出更精确的识别评分，以它为准（默认等于 confidence）
            if val.get("recognition_score") is not None:
                result["confidence"] = float(val["recognition_score"])
            # 地区判定来源追踪（M6）：直接采用 validate_plate 对最终 plate_text（修复后）
            # 实际执行的判定路径（经 region_decision_out 带出），pipeline 不再独立推算，
            # 保证 source/matched_rule/reason 与真实路径一致且 final_region == result["region"]；
            # 追踪为空或字段不完整时使用统一 unknown 兜底。
            result["region_decision"] = _region_decision_from_trace(
                region_decision_out, result.get("region")
            )
        else:
            # 校验模块不可用（异常或返回非 dict）：保守兜底，同时保证地区追踪完整：
            # region_decision 为 source=unknown 且 final_region == result["region"]。
            result["region_decision"] = _unknown_region_decision(result.get("region"))
            if plate_text:
                result["status"] = "warning"
                result["needs_review"] = True
                det_fallback = 0.0 if passthrough else float(detection_confidence or 0.0)
                result["trust_score"] = round(0.6 * confidence + 0.2 * det_fallback, 4)

        # 9) 保存结果
        result["saved_paths"] = self._maybe_save(result, save_dir, save_prediction, stem)

        # 10) 内存优化：不需要图像时释放大数组（必须在保存之后）
        if not return_images:
            result["original_image"] = None
            result["rectified_image"] = None
            result["cropped_plate"] = None
            result["enhanced_image"] = None
            result["logits"] = None
        return result

    def _maybe_save(self, result: dict, save_dir, save_prediction: bool, stem: str) -> dict:
        if save_dir is None and save_prediction:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_dir = Path(RESULTS_DIR) / "predictions" / f"{ts}_{stem}"
        if save_dir is None:
            return result.get("saved_paths") or {}
        try:
            paths = self._save_outputs(result, save_dir, stem)
            # 保存时把增强对比图路径等追加到 saved_paths；同时修正 meta 中的 saved_paths
            result["saved_paths"] = paths
            return paths
        except Exception as exc:
            result.setdefault("warnings", []).append(f"保存结果失败：{exc}")
            return result.get("saved_paths") or {}


# ══════════════════════════════════════════════════
# 进程级单例 & 统一入口
# ══════════════════════════════════════════════════
_PIPELINE_CACHE: dict[tuple, PlateRecognitionPipeline] = {}


def _cache_key(kwargs: dict) -> tuple:
    def _hashable(v):
        if isinstance(v, (list, tuple)):
            return tuple(_hashable(x) for x in v)
        if isinstance(v, dict):
            return tuple(sorted((k, _hashable(x)) for k, x in v.items()))
        if isinstance(v, Path):
            return str(v)
        return v
    return tuple(sorted((k, _hashable(v)) for k, v in kwargs.items()))


def get_pipeline(**kwargs) -> PlateRecognitionPipeline:
    """获取进程级缓存的完整功能 Pipeline（C 版语义；相同构造参数只加载一次模型）。

    兼容性约定：旧脚本、实验复现与单测依赖本函数保持阶段五完整行为；因此不要把
    这里改成默认 B/A。应用默认入口（GUI 工作线程）使用 ``src.phase6_profiles`` 的
    ``get_default_pipeline()``，默认 B，并可通过 ``PLATE_PROFILE=A|B|C`` 切换。
    若需在代码中显式选择版本，请用 ``create_pipeline("C")`` /
    ``get_profile_pipeline("C")``，而不是改本函数的默认行为。
    """
    key = _cache_key(kwargs)
    pipe = _PIPELINE_CACHE.get(key)
    if pipe is None:
        pipe = PlateRecognitionPipeline(**kwargs)
        _PIPELINE_CACHE[key] = pipe
    return pipe


def close_pipeline() -> None:
    """关闭并清空所有缓存 Pipeline。"""
    for pipe in list(_PIPELINE_CACHE.values()):
        try:
            pipe.close()
        except Exception:
            pass
    _PIPELINE_CACHE.clear()


def recognize_vehicle(image, *, pipeline: PlateRecognitionPipeline | None = None, **kwargs) -> dict:
    """统一识别入口（完整功能 C 版语义）：`recognize_vehicle(image, ...)`。

    - 未传 pipeline 时使用 `get_pipeline()` 单例（完整功能 C 版，自动预热一次）；
    - 其余关键字参数透传给 `PlateRecognitionPipeline.recognize_vehicle`；
    - 车辆图与车牌裁剪图（P1–P5）都走此入口：裁剪图按尺寸自动判定走直通模式
      （跳过 YOLO），也可传 ``plate_crop=True/False`` 显式指定。
    - 阶段六起 GUI/演示默认改用 ``src.phase6_profiles.recognize_vehicle_default``
      （B 平衡版）；本函数保留给 C 版对照、复现实验与旧调用方，不代表项目默认版本。
    """
    if pipeline is None:
        pipeline = get_pipeline()
    return pipeline.recognize_vehicle(image, **kwargs)


def recognize_plate_crop(image, *, pipeline: PlateRecognitionPipeline | None = None, **kwargs) -> dict:
    """车牌裁剪图便捷入口（C 版完整功能）：强制直通模式（跳过 YOLO 检测），其余参数同 ``recognize_vehicle``。"""
    kwargs.setdefault("plate_crop", True)
    if pipeline is None:
        pipeline = get_pipeline()
    return pipeline.recognize_vehicle(image, **kwargs)


# ══════════════════════════════════════════════════
# 命令行自检：python -m src.pipeline <图片> [--mode ...] [--save-dir ...]
# ══════════════════════════════════════════════════
def _summary(result: dict) -> dict:
    keys = [
        "image_path", "input_mode", "plate_crop", "source_mode",
        "plate_text", "confidence", "confidence_source", "raw_plate_text", "raw_char_confidences",
        "trust_score", "status", "region",
        "region_supported", "region_decision", "plate_type", "format_valid", "needs_review",
        "plate_style", "postprocess",
        "bbox", "keypoints", "detection_confidence", "detection_fallback",
        "detection_fallback_conf", "dual_geometry", "issues", "warnings",
        "detection_time_ms", "perspective_time_ms", "enhancement_time_ms",
        "recognition_time_ms", "quality_time_ms", "total_inference_time_ms",
        "wall_time_ms",
        "enhancement_mode", "saved_paths", "error",
    ]
    out = {k: result.get(k) for k in keys}
    enh = result.get("enhancement") or {}
    out["enhancement"] = {k: enh.get(k) for k in ("mode", "applied", "methods", "elapsed_ms", "note")}
    q = result.get("quality") or {}
    out["quality"] = {k: q.get(k) for k in ("level", "brightness", "contrast", "sharpness", "noise", "quality_score", "issues")}
    pq = result.get("plate_quality") or {}
    out["plate_quality"] = {k: pq.get(k) for k in ("level", "brightness", "contrast", "sharpness", "noise", "quality_score", "issues")}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="车牌识别流水线单张测试")
    parser.add_argument("image", help="输入车辆图片路径（支持中文路径）")
    parser.add_argument("--mode", choices=ENHANCEMENT_MODES, default=None, help="增强模式（默认按 Pipeline 配置 adaptive）")
    parser.add_argument("--no-enhance", action="store_true", help="关闭增强")
    parser.add_argument("--region-hint", default=None, help="地区提示：mainland/hongkong/macau/foreign")
    parser.add_argument("--save-dir", default=None, help="结果保存目录")
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda:0")
    parser.add_argument("--no-warmup", action="store_true", help="跳过预热")
    parser.add_argument("--plate-crop", choices=["auto", "on", "off"], default="auto",
                        help="车牌裁剪图直通模式：auto=按尺寸自动判定（默认）/on=强制直通/off=强制走检测")
    args = parser.parse_args(argv)

    plate_crop = {"auto": None, "on": True, "off": False}[args.plate_crop]
    pipe = get_pipeline(device=args.device, auto_warmup=not args.no_warmup)
    result = pipe.recognize_vehicle(
        args.image,
        enable_enhancement=False if args.no_enhance else None,
        enhancement_mode=args.mode,
        region_hint=args.region_hint,
        save_dir=args.save_dir,
        plate_crop=plate_crop,
    )
    print(json.dumps(_summary(result), ensure_ascii=False, indent=2, default=str))
    return 0 if result.get("status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
