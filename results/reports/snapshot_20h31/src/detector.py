"""YOLOv11-Pose 车牌检测与四角点定位模块。

功能：
    - 加载一次 YOLOv11-Pose 权重，复用推理（避免原 demo 每次调用重复加载）
    - 输入 BGR 车辆图像，输出车牌检测框、四角点关键点、检测置信度、检测耗时
    - 支持多候选检测（按置信度降序）；角点统一排序为 [左上, 右上, 右下, 左下]
    - 自动选择 GPU/CPU，GPU 计时做 CUDA 同步
    - 预热接口

推理加速（GPU，自动启用、失败自动回退）：
    - 快速路径：`torch.jit.trace` → `freeze` → `optimize_for_inference` → CUDA Graph 捕获，
      固定 640×640 输入，`replay` 一次前向（本机 RTX 5060 Laptop 实测前向 ~4–5ms，旧版
      `model.predict` 约 13–15ms；后者主要耗在 ultralytics 预处理与逐层 kernel launch 固定开销）。
    - 快速路径的后处理（NMS、框/关键点坐标还原）复用 ultralytics 的 `non_max_suppression` /
      `scale_boxes` / `scale_coords`，与 `model.predict` 语义一致（自检记录最大绝对差）。
    - 任意一步失败（CPU、trace 失败、CUDA Graph 不支持等）自动回退到 `model.predict`，
      对外返回结构不变；`load_info["fast_mode"]` 记录实际模式（graph/traced/predict）。
    - 加载后恢复 OpenCV 线程数：ultralytics 导入时会执行 `cv2.setNumThreads(0)`，
      会把后续透视矫正/质量分析等 OpenCV 调用拖慢约 3–4 倍（实测 2.9ms → 11.2ms）。

模型来源：`models/yolov11-pose.pt`（原仓库 `inference/weights/yolov11-pose.pt`）。
注意：必须使用带关键点输出的 Pose 权重，不能替换为普通 YOLO 检测权重。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.config import (
    CV2_NUM_THREADS,
    DET_CONF,
    DET_FALLBACK_CONF,
    DET_FAST,
    DET_FAST_IMGSZ,
    DET_IMGSZ,
    DET_IOU,
    DET_MAX_DET,
    YOLO_WEIGHTS,
)
from src.perspective import sort_corners


def _resolve_device(device: str = "auto") -> str:
    """把 'auto' 解析为 ultralytics 可接受设备字符串。"""
    if device is None or str(device).lower() == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


class _YoloWrap(torch.nn.Module):
    """只返回预测张量的包装器（供 trace 用；`_predict_once` 返回 (y, aux)）。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model._predict_once(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.dim() == 2:
            out = out.unsqueeze(0)
        return out


def _letterbox(image: np.ndarray, new_shape: tuple[int, int]) -> np.ndarray:
    """与 ultralytics `LetterBox(auto=False, center=True, scaleup=True, padding_value=114)` 等价的
    居中 letterbox（BGR uint8，INTER_LINEAR，114 灰边）。"""
    new_h, new_w = int(new_shape[0]), int(new_shape[1])
    h, w = image.shape[:2]
    r = min(new_h / h, new_w / w)
    unpad_w, unpad_h = max(round(w * r), 1), max(round(h * r), 1)
    dw = (new_w - unpad_w) / 2.0
    dh = (new_h - unpad_h) / 2.0
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    if (unpad_w, unpad_h) != (w, h):
        image = cv2_resize(image, (unpad_w, unpad_h))
    return cv2_copy_make_border(image, top, bottom, left, right)


def cv2_resize(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def cv2_copy_make_border(image: np.ndarray, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    import cv2

    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )


class PlateDetector:
    """YOLOv11-Pose 车牌检测器。"""

    def __init__(self, model_path=None, device: str = "auto",
                 conf: float = DET_CONF, iou: float = DET_IOU,
                 imgsz: int = DET_IMGSZ, max_det: int = DET_MAX_DET,
                 half: bool = False, fast: bool | None = None,
                 fallback_conf: float | None = DET_FALLBACK_CONF):
        self.model_path = Path(model_path) if model_path is not None else Path(YOLO_WEIGHTS)
        self.device = _resolve_device(device)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.max_det = int(max_det)
        # FP16 半精度推理（仅 CUDA 生效；CPU 上自动忽略）。快速路径默认 fp32（实测比 fp16 快）。
        self.half = bool(half)
        # 快速路径开关：None=按 config.DET_FAST；True/False 强制。CPU 下自动退回 predict。
        self.fast = bool(DET_FAST) if fast is None else bool(fast)
        # 兜底检测置信度：常规阈值无检出时用更低阈值再解码一次（<=0 或 None 关闭）。
        self.fallback_conf = None if fallback_conf is None else float(fallback_conf)
        self.model = None
        self.load_info: dict = {}
        self._fast_mode = "predict"
        self._fast_error: str | None = None
        self._fast_imgsz = int(DET_FAST_IMGSZ)
        self._graph = None
        self._graph_in = None
        self._graph_out = None
        self._traced = None
        self._input_buf = None
        self._nms_fn = None
        self._ul_ops = None
        self._fast_out_maxdiff: float | None = None

    # ── 加载 ─────────────────────────────────────────
    def load(self):
        """加载 YOLO 权重（幂等）。CUDA 下同时尝试构建快速路径。"""
        if self.model is not None:
            return self.model
        if not self.model_path.is_file():
            raise FileNotFoundError(f"YOLOv11-Pose 权重不存在：{self.model_path}")
        from ultralytics import YOLO  # 延迟导入，加快无模型场景（如单测纯逻辑）的启动

        # ultralytics 导入时把 cv2 线程设为 0（单线程）；恢复线程数，避免拖慢透视/质量等 OpenCV 调用。
        try:
            import cv2

            cv2.setNumThreads(int(CV2_NUM_THREADS))
        except Exception:  # pragma: no cover - OpenCV 不可用时忽略
            pass

        self.model = YOLO(str(self.model_path))
        names = getattr(self.model, "names", None)
        kpt_shape = None
        try:
            kpt_shape = list(self.model.model.kpt_shape)  # 例如 [4, 3]
        except Exception:  # pragma: no cover - 仅用于信息展示
            pass

        # 快速路径（仅 CUDA；失败自动回退 predict，不影响功能）
        if self.fast:
            try:
                self._init_fast()
            except Exception as exc:  # pragma: no cover - 环境相关
                self._fast_mode = "predict"
                self._fast_error = f"{type(exc).__name__}: {exc}"
                self._graph = None
                self._traced = None

        self.load_info = {
            "model_path": str(self.model_path),
            "device": self.device,
            "names": names,
            "kpt_shape": kpt_shape,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
            "fallback_conf": self.fallback_conf,
            "half": self.half,
            "fast_mode": self._fast_mode,
            "fast_error": self._fast_error,
            "fast_out_maxdiff": self._fast_out_maxdiff,
            "cv2_num_threads": _safe_cv2_threads(),
        }
        return self.model

    def _init_fast(self) -> None:
        """构建 trace + CUDA Graph 快速路径；不满足条件时设置 `_fast_mode` 并返回。"""
        import cv2  # noqa: F401  (确保 OpenCV 线程数已恢复)

        if not str(self.device).startswith("cuda") or not torch.cuda.is_available():
            self._fast_mode = "predict"
            self._fast_error = "非 CUDA 设备，使用 ultralytics predict"
            return
        net = getattr(self.model, "model", None)
        if net is None or not hasattr(net, "_predict_once"):
            self._fast_mode = "predict"
            self._fast_error = "模型无 _predict_once，无法构建快速路径"
            return

        from ultralytics.utils import ops as ul_ops
        from ultralytics.utils.nms import non_max_suppression

        imgsz = int(DET_FAST_IMGSZ)
        torch.backends.cudnn.benchmark = True
        net = net.eval().float().to(self.device)
        # 关键：Pose head 在非导出模式下用 in-place 写入（`y[:, 0::ndim] = ...`），
        # torch.jit.trace 的二次校验会报 "Tensor-valued Constant nodes differed"。
        # 置 head.export=True 后走 `kpts_decode` 的导出分支（无 in-place），trace 稳定。
        head = net.model[-1] if hasattr(net, "model") and len(net.model) else None
        head_export_before = getattr(head, "export", None)
        if head is not None:
            head.export = True
        dummy = torch.zeros((1, 3, imgsz, imgsz), device=self.device, dtype=torch.float32)
        wrap = _YoloWrap(net).eval().to(self.device)

        try:
            with torch.inference_mode():
                # 先做一次前向：Pose/Detect 头在首次前向时才初始化 anchors/strides/shape
                # （见 ultralytics head.py `_get_decode_boxes`）；不先跑一次，trace 的二次校验
                # 会因“第二次不再重算 anchors”而报 Graphs differed across invocations。
                ref = net(dummy)
                ref = ref[0] if isinstance(ref, (tuple, list)) else ref
                if ref.dim() == 2:
                    ref = ref.unsqueeze(0)
                traced = torch.jit.trace(wrap, dummy, strict=False)
                traced = torch.jit.freeze(traced)
                traced = torch.jit.optimize_for_inference(traced)
                for _ in range(3):
                    traced(dummy)
                torch.cuda.synchronize()
                out = traced(dummy)
                self._fast_out_maxdiff = float((out - ref).abs().max().item())
        except Exception:
            # 失败回退 predict 前恢复 head 状态，否则 predict 期待 (y, preds) 元组会出错
            if head is not None and head_export_before is not None:
                head.export = head_export_before
            raise

        self._traced = traced
        self._nms_fn = non_max_suppression
        self._ul_ops = ul_ops
        self._fast_imgsz = imgsz
        self._input_buf = torch.empty((3, imgsz, imgsz), device=self.device, dtype=torch.float32)

        # CUDA Graph 捕获（失败则使用 traced eager 模式，仍比 predict 快）
        try:
            static_in = torch.zeros((1, 3, imgsz, imgsz), device=self.device, dtype=torch.float32)
            static_in.copy_(dummy)
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.inference_mode():
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        traced(static_in)
                torch.cuda.current_stream().wait_stream(stream)
                with torch.cuda.graph(graph):
                    static_out = traced(static_in)
            graph.replay()
            torch.cuda.synchronize()
            self._graph = graph
            self._graph_in = static_in
            self._graph_out = static_out
            self._fast_mode = "graph"
        except Exception as exc:  # pragma: no cover - CUDA Graph 环境相关
            self._fast_mode = "traced"
            self._fast_error = f"CUDA Graph 捕获失败，回退 traced：{type(exc).__name__}: {exc}"

    # ── 快速路径 ─────────────────────────────────────
    def _prepare_input(self, image: np.ndarray) -> torch.Tensor:
        """letterbox → 上传 GPU（uint8）→ BGR→RGB → /255，写入复用的 (3,H,W) fp32 缓冲。"""
        lb = _letterbox(image, (self._fast_imgsz, self._fast_imgsz))
        u8 = torch.from_numpy(np.ascontiguousarray(lb)).to(self.device, non_blocking=True)
        dst = self._graph_in[0] if self._fast_mode == "graph" else self._input_buf
        dst.copy_(u8.permute(2, 0, 1).flip(0))
        dst.div_(255.0)
        return dst

    def _fast_decode(self, pred, image: np.ndarray, conf: float, t0: float) -> tuple[list[dict], float]:
        """对已算好的预测张量做 NMS + 坐标还原（不重跑前向）。"""
        with torch.inference_mode():
            dets = self._nms_fn(
                pred, conf, self.iou, None, False,
                max_det=self.max_det, nc=1, end2end=False, rotated=False,
            )
        d = dets[0].float() if dets else torch.zeros((0, 18), device=self.device)
        detections: list[dict] = []
        if len(d):
            boxes = d[:, :4].clone()
            kpts = d[:, 6:].view(-1, 4, 3).clone()
            shape = (self._fast_imgsz, self._fast_imgsz)
            self._ul_ops.scale_boxes(shape, boxes, image.shape[:2])
            self._ul_ops.scale_coords(shape, kpts, image.shape[:2])
            boxes_np = boxes.cpu().numpy()
            kpts_np = kpts.cpu().numpy()
            confs_np = d[:, 4].cpu().numpy()
            detections = build_detections(boxes_np, confs_np, kpts_np[..., :2], kpts_np[..., 2])
        detections.sort(key=lambda x: x["confidence"], reverse=True)
        return detections, (time.perf_counter() - t0) * 1000.0

    def _detect_fast(self, image: np.ndarray) -> dict:
        """快速路径：letterbox + trace/graph 前向 + ultralytics NMS/坐标还原。

        常规阈值无检出时，复用同一预测张量以 ``fallback_conf`` 再解码一次（仅多一次 NMS，
        几乎不增加耗时），用于找回 C3/C4/C7 的弱检测；``fallback`` 标记是否走了兜底。
        """
        t0 = time.perf_counter()
        _sync(self.device)
        x = self._prepare_input(image)
        if self._fast_mode == "graph":
            self._graph.replay()
            pred = self._graph_out
        else:
            with torch.inference_mode():
                pred = self._traced(x.unsqueeze(0))
        detections, elapsed_ms = self._fast_decode(pred, image, self.conf, t0)
        fallback = False
        fallback_conf = None
        if (
            not detections
            and self.fallback_conf is not None
            and self.fallback_conf > 0
            and self.fallback_conf < self.conf - 1e-9
        ):
            detections, elapsed_ms = self._fast_decode(pred, image, self.fallback_conf, t0)
            if detections:
                fallback = True
                fallback_conf = float(self.fallback_conf)
        _sync(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
        }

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

        if self._fast_mode in ("graph", "traced"):
            return self._detect_fast(image)

        img = np.ascontiguousarray(image)
        t0 = time.perf_counter()
        _sync(self.device)
        predict_kwargs = dict(
            source=img,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        if self.half and str(self.device).startswith("cuda"):
            # 仅在显式开启半精度时传参，避免 ultralytics 对默认 half=False 的弃用告警刷屏
            predict_kwargs["half"] = True
        results = self.model.predict(**predict_kwargs)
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
                kpts_xy = None
                if kpts_obj is not None:
                    try:
                        kpts_xy = kpts_obj.xy.detach().cpu().numpy()
                    except Exception:  # pragma: no cover
                        kpts_xy = None
                    try:
                        kc = kpts_obj.conf
                        kpt_confs = kc.detach().cpu().numpy() if kc is not None else None
                    except Exception:  # pragma: no cover
                        kpt_confs = None
                detections = build_detections(xyxy, confs, kpts_xy, kpt_confs)
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        fallback = False
        fallback_conf = None
        if (
            not detections
            and self.fallback_conf is not None
            and self.fallback_conf > 0
            and self.fallback_conf < self.conf - 1e-9
        ):
            # 兜底：以更低阈值重跑一次 predict（仅无检出的失败路径付出该代价）
            fb_kwargs = dict(predict_kwargs)
            fb_kwargs["conf"] = self.fallback_conf
            fb_results = self.model.predict(**fb_kwargs)
            _sync(self.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            detections = []
            if fb_results and len(fb_results) > 0:
                r = fb_results[0]
                boxes = getattr(r, "boxes", None)
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.detach().cpu().numpy()
                    confs = boxes.conf.detach().cpu().numpy()
                    kpts_obj = getattr(r, "keypoints", None)
                    kpts_xy = None
                    kpt_confs = None
                    if kpts_obj is not None:
                        try:
                            kpts_xy = kpts_obj.xy.detach().cpu().numpy()
                        except Exception:  # pragma: no cover
                            kpts_xy = None
                        try:
                            kc = kpts_obj.conf
                            kpt_confs = kc.detach().cpu().numpy() if kc is not None else None
                        except Exception:  # pragma: no cover
                            kpt_confs = None
                    detections = build_detections(xyxy, confs, kpts_xy, kpt_confs)
                    detections.sort(key=lambda d: d["confidence"], reverse=True)
                    if detections:
                        fallback = True
                        fallback_conf = float(self.fallback_conf)
        return {
            "detections": detections,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
        }

    def warmup(self, image: np.ndarray | None = None, runs: int = 3) -> None:
        """预热检测模型（默认使用合成图，避免依赖数据集）。"""
        if self.model is None:
            self.load()
        if image is None:
            image = np.full((720, 1280, 3), 96, dtype=np.uint8)
        for _ in range(max(1, int(runs))):
            self.detect(image)


def _safe_cv2_threads() -> int | None:
    try:
        import cv2

        return int(cv2.getNumThreads())
    except Exception:  # pragma: no cover
        return None


def build_detections(xyxy, confs, kpts_xy, kpt_confs) -> list[dict]:
    """把 (N,4) 框、(N,) 置信度、(N,4,2) 关键点、(N,4) 关键点置信度整理为对外结构。"""
    out: list[dict] = []
    n = len(xyxy)
    for i in range(n):
        bbox = [float(v) for v in xyxy[i][:4]]
        keypoints = None
        raw = None
        kconf = None
        if kpts_xy is not None and i < len(kpts_xy) and len(kpts_xy[i]) >= 4:
            raw = [[float(p[0]), float(p[1])] for p in kpts_xy[i][:4]]
            try:
                keypoints = [[float(p[0]), float(p[1])] for p in sort_corners(raw)]
            except ValueError:
                keypoints = None
            if kpt_confs is not None and i < len(kpt_confs):
                kconf = [float(v) for v in kpt_confs[i][:4]]
        out.append({
            "bbox": bbox,
            "keypoints": keypoints,
            "raw_keypoints": raw,
            "keypoint_confidences": kconf,
            "confidence": float(confs[i]),
        })
    return out


def detect(image: np.ndarray, detector: PlateDetector | None = None, **kwargs) -> dict:
    """便捷函数：用给定或新建的检测器执行一次检测。"""
    if detector is None:
        detector = PlateDetector(**kwargs)
        detector.load()
    return detector.detect(image)


__all__ = ["PlateDetector", "detect", "sort_corners", "build_detections"]
