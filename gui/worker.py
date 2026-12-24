"""后台线程：模型预热、单张识别、批量识别、保存结果。

约定
----
* 线程内只做推理/读图/落盘，**绝不触碰任何 Qt 控件**；所有结果通过 Qt Signal 回传，
  由主线程（MainWindow）更新界面。
* 任何异常都在 ``run()`` 内捕获：识别失败时发出带 ``error`` 的 failed 结果字典
  （字段与 ``src.pipeline.recognize_vehicle`` 返回结构一致），不让未处理异常逃出线程。
* 推理统一经 ``src.phase6_profiles`` 的应用默认入口（``get_default_pipeline`` /
  ``recognize_vehicle_default``），不直接引用 YOLO / LPRNet 或模型权重。
* 阶段六默认版本：**B 平衡版**（关闭扫描/legacy、高分辨率/旋转重试、增强与质量分析；
  保留完整透视几何、倾斜双几何与 low_conf 回退）。答辩现场需要对照时，可在启动前设置
  环境变量 ``PLATE_PROFILE=A``（极限速度）或 ``PLATE_PROFILE=C``（完整功能/回滚基准），
  无需改代码；未设置时始终使用 B。
* 计时口径（避免答辩混淆）：
  - ``total_inference_time_ms``：pipeline 核心链路（检测 + 透视 + 增强 + 识别）之和；
  - ``wall_ms``：本 worker 从读图前到结果返回的端到端耗时（含磁盘读图、质量分析、
    推理与可选落盘），与阶段六报告的 core E2E（已解码图像进入 pipeline 到返回）不同。
* ``run.py`` 已把项目根加入 ``sys.path``；这里仍做一次兜底，保证单独导入本模块也可用。
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

from PySide6.QtCore import QThread, Signal

# 兜底：确保可以 `from src.pipeline import ...`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


# ---------------------------------------------------------------------------
# 失败结果模板（字段与契约 §2 对齐）
# ---------------------------------------------------------------------------
def failed_result(image_path: str, message: str, *, region_hint: str | None = None) -> dict[str, Any]:
    """构造一个 failed 状态的结果字典（用于读图失败 / 推理异常）。

    第五阶段起与 ``src.pipeline._fail_result`` / ``_finalize_failed`` 契约对齐：
    保留 raw 字段与完整五字段 ``region_decision``，便于 GUI/CSV 统一展示和导出。
    """
    return {
        "image_path": str(image_path or ""),
        "original_image": None,
        "bbox": None,
        "keypoints": None,
        "rectified_image": None,
        "cropped_plate": None,
        "enhanced_image": None,
        "plate_text": "",
        "raw_plate_text": "",
        "confidence": 0.0,
        "confidence_source": "none",
        "char_confidences": [],
        "raw_char_confidences": [],
        "detection_confidence": None,
        "trust_score": 0.0,
        "status": "failed",
        "region": "unknown",
        "region_supported": False,
        "plate_type": "未知",
        "plate_type_cn": "未知",
        "format_valid": False,
        "issues": [message],
        "warnings": [],
        "needs_review": True,
        "suggestion": "请确认图片可读且包含清晰车牌后重试。",
        "quality": None,
        "plate_quality": None,
        "plate_style": None,
        "postprocess": None,
        "region_decision": {
            "source": "unknown",
            "text_region": None,
            "final_region": "unknown",
            "matched_rule": None,
            "reason": f"未执行识别或校验：{message}",
        },
        "enhancement": {
            "mode": "none",
            "applied": False,
            "methods": [],
            "params": {},
            "elapsed_ms": 0.0,
            "before_quality": None,
            "after_quality": None,
            "note": "未执行增强",
        },
        "enhancement_mode": "none",
        "detection_time_ms": 0.0,
        "perspective_time_ms": 0.0,
        "enhancement_time_ms": 0.0,
        "recognition_time_ms": 0.0,
        "quality_time_ms": 0.0,
        "total_inference_time_ms": 0.0,
        "detections": [],
        "region_hint": region_hint or "auto",
        "error": message,
        "saved_paths": {},
    }


# ---------------------------------------------------------------------------
# 读图 / 推理辅助（全部在后台线程中执行）
# ---------------------------------------------------------------------------
def read_image_bgr(image_path: str):
    """读取图片为 BGR ndarray；支持中文路径。读不到返回 ``None``。"""
    path = Path(str(image_path))
    if not path.is_file():
        return None
    try:
        import numpy as np
        import cv2

        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return image
    except Exception:
        traceback.print_exc()
        return None


def _region_hint_arg(region_hint: str | None) -> str | None:
    """界面里的 ``auto`` 映射为 None（由 pipeline 自动判断）。"""
    if region_hint is None:
        return None
    hint = str(region_hint).strip()
    if not hint or hint == "auto":
        return None
    return hint


def recognize_with_pipeline(
    image,
    *,
    enhance: bool = True,
    region_hint: str | None = "auto",
    save_dir: str | None = None,
    save_prediction: bool = False,
) -> dict[str, Any]:
    """调用应用默认推理入口（阶段六默认 B 平衡版），保证返回 dict 含 ``image_path``。

    * 默认 profile 由 ``PLATE_PROFILE``（A/B/C）解析，未设置时为 B；
    * ``enhance`` 保留 GUI 原有参数契约：B/A 版内部固定不增强，C 版按原逻辑生效；
    * 返回结果附带 ``profile`` 字段，历史记录/导出能追溯该次识别使用的版本。
    """
    from src.phase6_profiles import recognize_vehicle_default  # 延迟导入：避免界面启动即加载 torch

    kwargs: dict[str, Any] = {
        "enable_enhancement": bool(enhance),
        "region_hint": _region_hint_arg(region_hint),
        "save_dir": str(save_dir) if save_dir else None,
        "save_prediction": bool(save_prediction or save_dir),
        "return_images": True,
    }
    result = recognize_vehicle_default(image, **kwargs)
    if not isinstance(result, dict):
        raise TypeError(f"src.phase6_profiles.recognize_vehicle_default 返回了意外类型：{type(result).__name__}")
    return result


def _safe_stem(path: str, max_len: int = 48) -> str:
    stem = Path(str(path)).stem.strip() or "image"
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in stem)
    cleaned = cleaned.strip("._") or "image"
    return cleaned[:max_len]


# ---------------------------------------------------------------------------
# 1) 模型预热
# ---------------------------------------------------------------------------
class WarmupWorker(QThread):
    """后台加载并预热 pipeline，避免首次识别时界面长时间无响应。"""

    warmed = Signal(str, float)  # message, elapsed_ms
    failed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.elapsed_ms: float = 0.0

    def run(self) -> None:  # noqa: D401 - Qt 线程入口
        started = time.perf_counter()
        try:
            # 与识别线程共用 get_default_pipeline() 的进程级缓存，确保预热与正式识别
            # 使用同一个 profile（默认 B）；PLATE_PROFILE 可切换 A/C。
            from src.phase6_profiles import get_default_pipeline

            pipeline = get_default_pipeline()
            load = getattr(pipeline, "load", None)
            if callable(load):
                load()
            warmup = getattr(pipeline, "warmup", None)
            if callable(warmup):
                warmup()
            self.elapsed_ms = (time.perf_counter() - started) * 1000.0
            self.warmed.emit("模型加载完成", self.elapsed_ms)
        except Exception as exc:  # noqa: BLE001 - 线程内兜底
            self.elapsed_ms = (time.perf_counter() - started) * 1000.0
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# 2) 单张识别
# ---------------------------------------------------------------------------
class RecognitionWorker(QThread):
    """识别单张图片；结果（含失败）统一通过 ``result_ready`` 回传。"""

    result_ready = Signal(object)

    def __init__(
        self,
        image_path: str,
        *,
        enhance: bool = True,
        region_hint: str = "auto",
        request_id: int = 0,
        save_dir: str | None = None,
        save_prediction: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_path = str(image_path)
        self.enhance = bool(enhance)
        self.region_hint = str(region_hint or "auto")
        self.request_id = int(request_id)
        self.save_dir = str(save_dir) if save_dir else None
        self.save_prediction = bool(save_prediction)

    def run(self) -> None:
        started = time.perf_counter()
        result: dict[str, Any]
        try:
            if self.isInterruptionRequested():
                return
            image = read_image_bgr(self.image_path)
            if image is None:
                result = failed_result(
                    self.image_path,
                    f"无法读取图片：{self.image_path}（文件不存在或格式不受支持）",
                    region_hint=self.region_hint,
                )
                result["total_inference_time_ms"] = (time.perf_counter() - started) * 1000.0
            else:
                result = recognize_with_pipeline(
                    image,
                    enhance=self.enhance,
                    region_hint=self.region_hint,
                    save_dir=self.save_dir,
                    save_prediction=self.save_prediction,
                )
                result["image_path"] = self.image_path
        except Exception as exc:  # noqa: BLE001 - 线程内兜底
            traceback.print_exc()
            result = failed_result(
                self.image_path,
                f"识别异常：{type(exc).__name__}: {exc}",
                region_hint=self.region_hint,
            )
            result["total_inference_time_ms"] = (time.perf_counter() - started) * 1000.0

        # 附加元信息（主线程据此决定记录字段；不属于 pipeline 契约字段）
        result["request_id"] = self.request_id
        result["enhance_enabled"] = self.enhance
        result["region_hint_used"] = self.region_hint
        if self.save_dir:
            result["save_dir"] = self.save_dir
        # 端到端 wall：从读图前开始到结果返回（含原图质量分析、推理、校验与保存落盘）。
        # 若 pipeline 也返回 wall 字段，另存 pipeline_wall_ms 供诊断；统一口径由
        # gui.records.derive_timings 选取 wall_ms（worker 实测）作为「端到端耗时」。
        # 注意：阶段六报告的 core E2E 不包含读图与落盘，不应拿本字段直接对比 10ms。
        result["pipeline_wall_ms"] = result.get("wall_time_ms", result.get("e2e_time_ms"))
        result["wall_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        result["wall_source"] = "gui_worker"
        if self.isInterruptionRequested():
            return
        self.result_ready.emit(result)


# ---------------------------------------------------------------------------
# 3) 批量识别
# ---------------------------------------------------------------------------
class BatchWorker(QThread):
    """按队列逐张识别；每张完成后立即回传结果并更新进度。"""

    item_started = Signal(int, int, str)  # order(1-based), total, image_path
    item_done = Signal(int, int, object)  # order(1-based), total, result
    progress = Signal(int, int, str)  # done, total, message
    batch_finished = Signal(object)  # summary dict

    def __init__(
        self,
        image_paths: Iterable[str],
        *,
        enhance: bool = True,
        region_hint: str = "auto",
        save_dir: str | None = None,
        batch_id: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_paths: list[str] = [str(p) for p in image_paths]
        self.enhance = bool(enhance)
        self.region_hint = str(region_hint or "auto")
        self.save_dir = str(save_dir) if save_dir else None
        self.batch_id = str(batch_id or "")
        self.summary: dict[str, Any] = {}

    def _one(self, order: int, total: int, image_path: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            image = read_image_bgr(image_path)
            if image is None:
                result = failed_result(
                    image_path,
                    f"无法读取图片：{image_path}（文件不存在或格式不受支持）",
                    region_hint=self.region_hint,
                )
                result["total_inference_time_ms"] = (time.perf_counter() - started) * 1000.0
            else:
                item_save_dir = None
                if self.save_dir:
                    item_save_dir = str(Path(self.save_dir) / f"{order:02d}_{_safe_stem(image_path)}")
                result = recognize_with_pipeline(
                    image,
                    enhance=self.enhance,
                    region_hint=self.region_hint,
                    save_dir=item_save_dir,
                    save_prediction=bool(item_save_dir),
                )
                result["image_path"] = image_path
                if item_save_dir:
                    result["save_dir"] = item_save_dir
        except Exception as exc:  # noqa: BLE001 - 单张失败不拖垮整个批次
            traceback.print_exc()
            result = failed_result(
                image_path,
                f"识别异常：{type(exc).__name__}: {exc}",
                region_hint=self.region_hint,
            )
            result["total_inference_time_ms"] = (time.perf_counter() - started) * 1000.0
        result["request_id"] = order
        result["batch_id"] = self.batch_id
        result["enhance_enabled"] = self.enhance
        result["region_hint_used"] = self.region_hint
        # 端到端 wall（读图 → 结果返回，含该张落盘）；见 RecognitionWorker 同名字段说明
        result["pipeline_wall_ms"] = result.get("wall_time_ms", result.get("e2e_time_ms"))
        result["wall_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        result["wall_source"] = "gui_worker"
        return result

    def run(self) -> None:
        total = len(self.image_paths)
        started = time.perf_counter()
        summary: dict[str, Any] = {
            "batch_id": self.batch_id,
            "save_dir": self.save_dir or "",
            "total": total,
            "processed": 0,
            "success": 0,
            "warning": 0,
            "failed": 0,
            "cancelled": False,
            "elapsed_ms": 0.0,
            "paths": [],
            "failed_paths": [],
            "errors": [],
        }
        try:
            for order, path in enumerate(self.image_paths, start=1):
                if self.isInterruptionRequested():
                    summary["cancelled"] = True
                    break
                name = Path(path).name
                self.item_started.emit(order, total, path)
                self.progress.emit(order - 1, total, f"正在识别 {order}/{total}：{name}")
                result = self._one(order, total, path)
                status = str(result.get("status") or "failed")
                if status not in ("success", "warning", "failed"):
                    status = "failed"
                summary["processed"] += 1
                summary[status] = int(summary.get(status, 0)) + 1
                summary["paths"].append(path)
                if status == "failed":
                    summary["failed_paths"].append(path)
                    summary["errors"].append(f"{name}: {result.get('error') or '识别失败'}")
                self.item_done.emit(order, total, result)
                if self.isInterruptionRequested():
                    summary["cancelled"] = True
                    break
                self.progress.emit(order, total, f"已完成 {order}/{total}：{name}")
        except Exception as exc:  # noqa: BLE001 - 极端情况兜底
            traceback.print_exc()
            summary["errors"].append(f"批量异常：{type(exc).__name__}: {exc}")
        finally:
            summary["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
            self.summary = summary
            self.batch_finished.emit(summary)


# ---------------------------------------------------------------------------
# 4) 保存结果（识别并落盘）
# ---------------------------------------------------------------------------
class SaveWorker(QThread):
    """对当前图片重新执行一次带 ``save_dir`` 的识别以落盘结果文件。"""

    saved = Signal(object)  # result dict（含 saved_paths）
    failed = Signal(str)

    def __init__(
        self,
        image_path: str,
        *,
        enhance: bool = True,
        region_hint: str = "auto",
        save_dir: str,
        save_prediction: bool = True,
        request_id: int = 0,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_path = str(image_path)
        self.enhance = bool(enhance)
        self.region_hint = str(region_hint or "auto")
        self.save_dir = str(save_dir)
        self.save_prediction = bool(save_prediction)
        self.request_id = int(request_id)

    def run(self) -> None:
        started = time.perf_counter()
        try:
            if self.isInterruptionRequested():
                return
            image = read_image_bgr(self.image_path)
            if image is None:
                self.failed.emit(f"无法读取图片：{self.image_path}")
                return
            result = recognize_with_pipeline(
                image,
                enhance=self.enhance,
                region_hint=self.region_hint,
                save_dir=self.save_dir,
                save_prediction=self.save_prediction,
            )
            result["image_path"] = self.image_path
            result["request_id"] = self.request_id
            result["enhance_enabled"] = self.enhance
            result["region_hint_used"] = self.region_hint
            result["save_dir"] = self.save_dir
            # 保存动作的端到端 wall（含重跑识别 + 落盘）；主线程据此刷新该记录的耗时
            result["pipeline_wall_ms"] = result.get("wall_time_ms", result.get("e2e_time_ms"))
            result["wall_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            result["wall_source"] = "gui_worker"
            self.saved.emit(result)
        except Exception as exc:  # noqa: BLE001 - 线程内兜底
            traceback.print_exc()
            self.failed.emit(f"保存异常：{type(exc).__name__}: {exc}")
