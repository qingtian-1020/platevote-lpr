"""YOLOv11-Pose 车牌检测与四角点定位模块。

功能：
    - 加载一次 YOLOv11-Pose 权重，复用推理（避免原 demo 每次调用重复加载）
    - 输入 BGR 车辆图像，输出车牌检测框、四角点关键点、检测置信度、检测耗时
    - 支持多候选检测（按置信度降序）；角点统一排序为 [左上, 右上, 右下, 左下]
    - 自动选择 GPU/CPU，GPU 计时做 CUDA 同步
    - 预热接口

推理加速（GPU，自动启用、失败自动回退）：
    - 快速路径：`torch.jit.trace` → `freeze` → `optimize_for_inference` → CUDA Graph 捕获，
      固定 `DET_FAST_HW`（默认 480×288，高宽均为 32 的倍数）输入，`replay` 一次前向
      （本机 RTX 5060 Laptop 实测前向 ~3–4ms；旧版 `model.predict` 约 13–15ms，后者主要耗在
      ultralytics 预处理与逐层 kernel launch 固定开销）。
    - 快速路径的后处理：单类别 NMS 直接调用 ultralytics 的 `nms_boxes`（与 `non_max_suppression`
      单类路径相同：候选 > conf、最多 30000 个、`max_det` 截断）；框/关键点坐标还原在 CPU 上按
      LetterBox 的取整增益/填充复刻 `scale_boxes` / `scale_coords`（与 `model.predict` 语义一致，
      自检/对拍记录最大绝对差，实测 v001 框差 <1e-6、角点差 <1e-3 px）。
    - 任意一步失败（CPU、trace 失败、CUDA Graph 不支持等）自动回退到 `model.predict`，
      对外返回结构不变；`load_info["fast_mode"]` 记录实际模式（graph/traced/predict）。
    - 加载后恢复 OpenCV 线程数：ultralytics 导入时会执行 `cv2.setNumThreads(0)`，
      会把后续透视矫正/质量分析等 OpenCV 调用拖慢约 3–4 倍（实测 2.9ms → 11.2ms）。

模型来源：`models/yolov11-pose.pt`（原仓库 `inference/weights/yolov11-pose.pt`）。
注意：必须使用带关键点输出的 Pose 权重，不能替换为普通 YOLO 检测权重。

阶段六配置与计时说明（A/B/C 共用同一检测器实现与权重）：
    - C/B 保留快速路径 + low_conf=0.10 回退 + `_retry_for_missing_detection`
      （高分辨率 960 与 ±15°/±30° 旋转失败重试）；A/B 的 `FastPlateDetector` 只覆写
      `_retry_for_missing_detection` 返回空，禁用失败重试，正常路径前向/解码不变。
    - CUDA Graph 只降低 kernel launch 固定开销，不改变计算图；`_fast_decode` 中
      `pred[0].detach().cpu().numpy()` 是一次整体 D2H 拷贝，会等待 GPU 完成并同步，
      因此 `elapsed_ms` 是包含同步等待的真实耗时，不是异步少计时。
    - 快速路径固定 480×288 输入是为了降低常规车辆延迟；高分辨率/旋转/ONNX/FP16
      等实验结论见 docs/phase6_final_report.md，当前正式流程只使用 PyTorch FP32 +
      CUDA Graph（FP16/ONNX 均因掉点或更慢未采用）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from src.config import (
    CV2_NUM_THREADS,
    DET_CONF,
    DET_CUDNN_BENCHMARK,
    DET_FALLBACK_CONF,
    DET_FAST,
    DET_FAST_HW,
    DET_FAST_IMGSZ,
    DET_IMGSZ,
    DET_IOU,
    DET_MAX_DET,
    DET_RETRY_CONF,
    DET_RETRY_IMGSZ,
    DET_RETRY_ROTATE_ANGLES,
    DET_RETRY_ROTATE_CONF,
    DET_RETRY_ROTATE_IMGSZ,
    YOLO_WEIGHTS,
)
from src.perspective import sort_corners


# 快速路径候选筛选：先取分数最高的 K 个再过滤（K 远大于实际候选数，极端情况自动回退完整筛选）
_FAST_TOPK = 128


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


class _LetterboxBuffer:
    """复用预分配画布的 ``_letterbox`` 快速路径（数值与逐像素结果完全一致）。

    仅当缩放后宽度恰好铺满目标宽度（无左右灰边，竖图/竖屏比例）时走缓存画布；
    其它比例回退通用 ``_letterbox``。画布每次几何变化时整体重置为 114 灰。
    """

    __slots__ = ("shape", "buf", "key")

    def __init__(self, shape: tuple[int, int]):
        self.shape = (int(shape[0]), int(shape[1]))
        self.buf = np.full((self.shape[0], self.shape[1], 3), 114, dtype=np.uint8)
        self.key: tuple[int, int] | None = None

    def __call__(self, image: np.ndarray) -> np.ndarray:
        import cv2

        new_h, new_w = self.shape
        h, w = image.shape[:2]
        r = min(new_h / h, new_w / w)
        unpad_w, unpad_h = max(round(w * r), 1), max(round(h * r), 1)
        dw = (new_w - unpad_w) / 2.0
        dh = (new_h - unpad_h) / 2.0
        top, bottom = round(dh - 0.1), round(dh + 0.1)
        left, right = round(dw - 0.1), round(dw + 0.1)
        if (
            (unpad_w, unpad_h) != (w, h)
            and left == 0 and right == 0
            and unpad_w == new_w
            and top >= 0 and top + unpad_h <= new_h
            and top + unpad_h + bottom == new_h
        ):
            key = (h, w)
            if key != self.key:
                self.buf.fill(114)
                self.key = key
            cv2.resize(
                image, (new_w, unpad_h), dst=self.buf[top:top + unpad_h],
                interpolation=cv2.INTER_LINEAR,
            )
            return self.buf
        return _letterbox(image, self.shape)


def cv2_copy_make_border(image: np.ndarray, top: int, bottom: int, left: int, right: int) -> np.ndarray:
    import cv2

    return cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )


def _nms_boxes_numpy(boxes: np.ndarray, scores: np.ndarray,
                     iou_threshold: float, max_det: int) -> np.ndarray:
    """与 ultralytics ``TorchNMS.nms``（GPU float32 框）等价的 NumPy 贪心 NMS。

    返回按置信度降序排列、最多 ``max_det`` 个保留框下标（NCCL 平局按 stable 排序保序）。
    """
    n = len(boxes)
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    x = np.concatenate(
        (np.asarray(boxes, dtype=np.float32), np.asarray(scores, dtype=np.float32)[:, None]),
        axis=1,
    )
    order = np.argsort(-x[:, 4], kind="stable")
    x1, y1, x2, y2 = x[order, :4].T
    thr = np.float32(iou_threshold)
    keep = np.ones(len(order), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        area = (x2 - x1) * (y2 - y1)
        for s in range(0, len(order), 256):
            r = np.arange(s, min(s + 256, len(order)))[:, None]
            c = np.flatnonzero(keep[s:]) + s
            w = (np.minimum(x2[r], x2[c]) - np.maximum(x1[r], x1[c])).clip(0)
            inter = w * (np.minimum(y2[r], y2[c]) - np.maximum(y1[r], y1[c])).clip(0)
            over = (inter / (area[r] + area[c] - inter) > thr) & (c > r)
            for i, row in zip(r[:, 0].tolist(), over):
                if keep[i]:
                    keep[c[row]] = False
    return order[keep][:int(max_det)]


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
        # 快速路径固定输入尺寸 (高, 宽)；必须为 32 的倍数
        self._fast_hw = tuple(int(v) for v in (DET_FAST_HW or (DET_FAST_IMGSZ, DET_FAST_IMGSZ)))
        self._graph = None
        self._graph_in = None
        self._graph_out = None
        self._traced = None
        self._input_buf = None
        self._nms_boxes_fn = None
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
            "fast_hw": list(self._fast_hw),
            "fast_imgsz": self._fast_hw[0] if self._fast_hw[0] == self._fast_hw[1] else list(self._fast_hw),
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

        from ultralytics.utils.nms import nms_boxes

        H, W = self._fast_hw
        if H % 32 != 0 or W % 32 != 0:
            self._fast_mode = "predict"
            self._fast_error = f"快速路径输入 {H}x{W} 非 32 的倍数，使用 ultralytics predict"
            return
        # 默认关闭 cuDNN autotune：benchmark=True 会按进程选择不同卷积算法，导致跨进程输出
        # 微小差异并可能让个别样本识别文本翻转（可复现性优先，见 config.DET_CUDNN_BENCHMARK）。
        torch.backends.cudnn.benchmark = bool(DET_CUDNN_BENCHMARK)
        net = net.eval().float().to(self.device)
        # 关键：Pose head 在非导出模式下用 in-place 写入（`y[:, 0::ndim] = ...`），
        # torch.jit.trace 的二次校验会报 "Tensor-valued Constant nodes differed"。
        # 置 head.export=True 后走 `kpts_decode` 的导出分支（无 in-place），trace 稳定。
        head = net.model[-1] if hasattr(net, "model") and len(net.model) else None
        head_export_before = getattr(head, "export", None)
        if head is not None:
            head.export = True
        dummy = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float32)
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
        self._nms_boxes_fn = nms_boxes
        self._input_buf = torch.empty((3, H, W), device=self.device, dtype=torch.float32)

        # CUDA Graph 捕获（失败则使用 traced eager 模式，仍比 predict 快）
        try:
            static_in = torch.zeros((1, 3, H, W), device=self.device, dtype=torch.float32)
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
        lb_buf = getattr(self, "_letterbox_buf", None)
        if lb_buf is None or lb_buf.shape != self._fast_hw:
            lb_buf = _LetterboxBuffer(self._fast_hw)
            self._letterbox_buf = lb_buf
        lb = lb_buf(image)
        u8 = torch.from_numpy(lb).to(self.device, non_blocking=True)
        dst = self._graph_in[0] if self._fast_mode == "graph" else self._input_buf
        dst.copy_(u8.permute(2, 0, 1).flip(0))
        dst.div_(255.0)
        return dst

    def _fast_decode(self, pred, image: np.ndarray, conf: float, t0: float) -> tuple[list[dict], float]:
        """对已算好的预测张量做 NMS + 坐标还原（不重跑前向）。

        - 预测张量形状 (1, 17, N)：前 4 行 xywh，第 5 行类别置信度（单类），后 12 行为 4 角点
          [x, y, conf]；语义与 ultralytics `Pose` 导出分支一致。
        - 候选筛选、NMS 与 `non_max_suppression` 的单类路径一致：score > conf（严格大于）、
          超出 30000 个按置信度截断、`nms_boxes`（>128 走 torchvision，否则 TorchNMS）、
          `max_det` 截断。
        - 坐标还原按 LetterBox 的取整增益/填充复刻 `scale_boxes` / `scale_coords`：
          gain=min(H/h0, W/w0)，new_h/new_w=round(h0/w0*gain)，gain_y/gain_x=new_h/h0,new_w/w0，
          pad_x/pad_y=round((W-new_w)/2-0.1) / round((H-new_h)/2-0.1)；还原后 clip 到 [0,w0]/[0,h0]。
        """
        H, W = self._fast_hw
        h0, w0 = int(image.shape[0]), int(image.shape[1])
        gain = min(H / h0, W / w0)
        new_h = max(round(h0 * gain), 1)
        new_w = max(round(w0 * gain), 1)
        gx = new_w / w0
        gy = new_h / h0
        pad_x = round((W - new_w) / 2 - 0.1)
        pad_y = round((H - new_h) / 2 - 0.1)
        with torch.inference_mode():
            # 单次 D2H：把整张 (17,N) 预测拷回 CPU 后用 NumPy 完成筛选/框变换/NMS。
            # 旧路径在 GPU 上 topk→两次 .cpu()→torch 索引→nms_boxes（内部又 D2H 一次并回传 GPU）
            # →再 .cpu()，多次设备同步使纯后处理耗时约 2.5–3 ms；预测张量仅 ~0.2 MB，
            # 一次整体拷贝后 CPU 处理可降到 ~0.2 ms，且数值语义保持不变。
            # 下面的 .cpu() 会同步等待 graph.replay() 完成，故测得的 elapsed_ms 包含
            # GPU 前向真实耗时；不要为追求数字把这步改成异步/延迟读取（会破坏计时口径）。
            p_np = pred[0].detach().cpu().numpy()
            scores = p_np[4]
            idx_np = np.flatnonzero(scores > conf)
            if idx_np.size == 0:
                return [], (time.perf_counter() - t0) * 1000.0
            if idx_np.size > 30000:
                idx_np = idx_np[np.argsort(-scores[idx_np], kind="stable")[:30000]]
            # 候选数 >1024 时保持原 torchvision GPU NMS 路径（极罕见），避免 CPU 平方复杂度；
            # 正常情况（通常 1–10 个候选）走与 TorchNMS 完全一致的 float32 贪心 NMS。
            if idx_np.size > 1024:
                p = pred[0]
                idx = torch.from_numpy(idx_np.astype(np.int64)).to(self.device)
                box = p[:4].index_select(1, idx)
                sc = p[4].index_select(0, idx)
                kp = p[5:].index_select(1, idx)
                xyxy_t = torch.stack(
                    (box[0] - box[2] * 0.5, box[1] - box[3] * 0.5,
                     box[0] + box[2] * 0.5, box[1] + box[3] * 0.5),
                    dim=1,
                )
                keep = self._nms_boxes_fn(xyxy_t, sc, self.iou, rotated=False, max_det=self.max_det)
                sel = torch.cat((xyxy_t.index_select(0, keep), sc.index_select(0, keep)[:, None],
                                 kp.index_select(1, keep).t()), dim=1)
                arr = sel.float().cpu().numpy()
            else:
                box = p_np[:4, idx_np]  # (4, n) xywh
                sc = scores[idx_np]  # (n,)
                kp = p_np[5:, idx_np]  # (12, n) 4×[x,y,conf]
                xyxy = np.empty((idx_np.size, 4), dtype=np.float32)
                xyxy[:, 0] = box[0] - box[2] * 0.5
                xyxy[:, 1] = box[1] - box[3] * 0.5
                xyxy[:, 2] = box[0] + box[2] * 0.5
                xyxy[:, 3] = box[1] + box[3] * 0.5
                keep = _nms_boxes_numpy(xyxy, sc, float(self.iou), int(self.max_det))
                if keep.size:
                    arr = np.concatenate(
                        (xyxy[keep], sc[keep, None], kp[:, keep].T), axis=1
                    ).astype(np.float32, copy=False)
                else:
                    arr = np.empty((0, 17), dtype=np.float32)
        detections: list[dict] = []
        if len(arr):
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

    def _predict_detections(self, image: np.ndarray, imgsz: int, conf: float) -> list[dict]:
        """用 ultralytics predict 在指定尺寸/阈值下检测，返回输入图坐标系内的结果。"""
        img = np.ascontiguousarray(image)
        predict_kwargs = dict(
            source=img,
            imgsz=int(imgsz),
            conf=float(conf),
            iou=self.iou,
            max_det=self.max_det,
            device=self.device,
            verbose=False,
        )
        if self.half and str(self.device).startswith("cuda"):
            predict_kwargs["half"] = True
        results = self.model.predict(**predict_kwargs)
        _sync(self.device)
        detections: list[dict] = []
        if results and len(results) > 0:
            r = results[0]
            boxes = getattr(r, "boxes", None)
            kpts_obj = getattr(r, "keypoints", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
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
        return detections

    @staticmethod
    def _map_detection_from_rotated(det: dict, inv_matrix: np.ndarray,
                                    width: int, height: int) -> dict | None:
        """把旋转图上的框/角点逆仿射映射回原图。"""
        bbox = det.get("bbox")
        if not bbox or len(bbox) < 4:
            return None
        corners = np.array(
            [
                [bbox[0], bbox[1], 1.0],
                [bbox[2], bbox[1], 1.0],
                [bbox[2], bbox[3], 1.0],
                [bbox[0], bbox[3], 1.0],
            ],
            dtype=np.float64,
        )
        mapped_corners = corners @ inv_matrix.T
        xs = mapped_corners[:, 0]
        ys = mapped_corners[:, 1]
        mapped_bbox = [
            float(np.clip(xs.min(), 0.0, width)),
            float(np.clip(ys.min(), 0.0, height)),
            float(np.clip(xs.max(), 0.0, width)),
            float(np.clip(ys.max(), 0.0, height)),
        ]
        if mapped_bbox[2] - mapped_bbox[0] < 2.0 or mapped_bbox[3] - mapped_bbox[1] < 2.0:
            return None
        raw_kpts = det.get("raw_keypoints")
        mapped_kpts = None
        keypoints = None
        if raw_kpts:
            pts = np.array(
                [[p[0], p[1], 1.0] for p in raw_kpts],
                dtype=np.float64,
            )
            mapped = pts @ inv_matrix.T
            mapped_kpts = [
                [
                    float(np.clip(p[0], 0.0, width)),
                    float(np.clip(p[1], 0.0, height)),
                ]
                for p in mapped
            ]
            try:
                keypoints = [[float(x), float(y)] for x, y in sort_corners(mapped_kpts)]
            except ValueError:
                keypoints = None
        return {
            "bbox": mapped_bbox,
            "keypoints": keypoints,
            "raw_keypoints": mapped_kpts,
            "keypoint_confidences": det.get("keypoint_confidences"),
            "confidence": float(det.get("confidence", 0.0)),
        }

    def _retry_for_missing_detection(self, image: np.ndarray) -> tuple[list[dict], float | None, str | None]:
        """常规与低阈值均无检出时的失败重试：高分辨率 + 旋转检测。

        返回 ``(detections, 命中模式使用的 conf, 模式名)``。只在无检出时调用，
        通过提高有效目标尺寸/把倾斜车牌转正来恢复漏检；所有框与角点都映射回原图坐标。
        代价说明：高分辨率 960 前向与 4 个旋转角度（±15°/±30°）各做一次 predict，
        一旦触发单张耗时可达百毫秒级，是阶段六 A/B 关闭的主要失败路径长尾；
        C 版保留用于困难样本召回。
        """
        import cv2

        candidates: list[tuple[dict, float, str]] = []
        # 1) 高分辨率原图：找回在快速路径 480×288 下过小的车牌/低对比目标
        high_conf = float(DET_RETRY_CONF)
        high_mode = f"high_res_{int(DET_RETRY_IMGSZ)}"
        for det in self._predict_detections(image, DET_RETRY_IMGSZ, high_conf):
            det["source"] = high_mode
            candidates.append((det, high_conf, high_mode))
        # 2) 小幅旋转：把大倾角车牌转回模型更熟悉的近水平方向
        h, w = image.shape[:2]
        rot_conf = float(DET_RETRY_ROTATE_CONF)
        for angle in DET_RETRY_ROTATE_ANGLES:
            matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
            rotated = cv2.warpAffine(
                image, matrix, (w, h),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            inv_matrix = cv2.invertAffineTransform(matrix)
            rot_mode = f"rotate_{angle:+.0f}"
            for det in self._predict_detections(rotated, DET_RETRY_ROTATE_IMGSZ, rot_conf):
                mapped = self._map_detection_from_rotated(det, inv_matrix, w, h)
                if mapped is not None:
                    mapped["source"] = rot_mode
                    candidates.append((mapped, rot_conf, rot_mode))
        if not candidates:
            return [], None, None
        candidates.sort(key=lambda item: item[0]["confidence"], reverse=True)
        # 保留所有重试候选供 E1 质量校验/追溯；detections 仍由调用方只取最佳以兼容旧接口
        return [c[0] for c in candidates], candidates[0][1], candidates[0][2]

    def _detect_fast(self, image: np.ndarray, *, allow_retry: bool = True) -> dict:
        """快速路径：letterbox + trace/graph 前向 + ultralytics NMS/坐标还原。

        常规阈值无检出时，复用同一预测张量以 ``fallback_conf`` 再解码一次（仅多一次 NMS，
        几乎不增加耗时），用于找回 C3/C4/C7 的弱检测；仍无检出再走高分辨率/旋转失败重试。
        阶段六 A/B 保留 low_conf 回退（8 张样本、均值 15.7ms），但通过子类覆写
        ``_retry_for_missing_detection`` 禁止后面的高耗时重试；C 版两者都保留。
        """
        t0 = time.perf_counter()
        x = self._prepare_input(image)
        if self._fast_mode == "graph":
            self._graph.replay()
            pred = self._graph_out
        else:
            with torch.inference_mode():
                pred = self._traced(x.unsqueeze(0))
        detections, elapsed_ms = self._fast_decode(pred, image, self.conf, t0)
        for det in detections:
            det["source"] = "yolo_fast"
        candidates = list(detections)
        fallback = False
        fallback_conf = None
        fallback_mode = None
        if (
            allow_retry
            and not detections
            and self.fallback_conf is not None
            and self.fallback_conf > 0
            and self.fallback_conf < self.conf - 1e-9
        ):
            detections, elapsed_ms = self._fast_decode(pred, image, self.fallback_conf, t0)
            if detections:
                for det in detections:
                    det["source"] = "low_conf"
                candidates = list(detections)
                fallback = True
                fallback_conf = float(self.fallback_conf)
                fallback_mode = "low_conf"
        if allow_retry and not detections:
            retry_dets, retry_conf, retry_mode = self._retry_for_missing_detection(image)
            if retry_dets:
                candidates = list(retry_dets)
                detections = retry_dets[:1]
                fallback = True
                fallback_conf = retry_conf
                fallback_mode = retry_mode
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections,
            "candidates": candidates,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
            "fallback_mode": fallback_mode,
        }

    # ── 检测 ─────────────────────────────────────────
    def detect(self, image: np.ndarray, *, allow_retry: bool = True) -> dict:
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
            return self._detect_fast(image, allow_retry=allow_retry)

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
        for det in detections:
            det["source"] = "yolo_fast"
        candidates = list(detections)
        fallback = False
        fallback_conf = None
        fallback_mode = None
        if (
            allow_retry
            and not detections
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
                        for det in detections:
                            det["source"] = "low_conf"
                        candidates = list(detections)
                        fallback = True
                        fallback_conf = float(self.fallback_conf)
                        fallback_mode = "low_conf"
        if allow_retry and not detections:
            retry_dets, retry_conf, retry_mode = self._retry_for_missing_detection(image)
            if retry_dets:
                candidates = list(retry_dets)
                detections = retry_dets[:1]
                fallback = True
                fallback_conf = retry_conf
                fallback_mode = retry_mode
                _sync(self.device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections,
            "candidates": candidates,
            "elapsed_ms": elapsed_ms,
            "image_shape": [int(image.shape[0]), int(image.shape[1])],
            "fallback": fallback,
            "fallback_conf": fallback_conf,
            "fallback_mode": fallback_mode,
        }

    def warmup(self, image: np.ndarray | None = None, runs: int = 3) -> None:
        """预热检测模型（默认使用合成图，避免依赖数据集）。

        除前向本身外，还会预热快速路径的「解码 + NMS」分支：合成灰图没有候选，
        首次真实检出时 `index_select` 等 CUDA 内核惰性加载可达 ~45ms（实测），
        这里用假预测张量先把该分支走通，避免首张真实图片出现冷启动长尾。
        """
        if self.model is None:
            self.load()
        if image is None:
            image = np.full((720, 1280, 3), 96, dtype=np.uint8)
        for _ in range(max(1, int(runs))):
            self.detect(image)
        if self._fast_mode in ("graph", "traced") and getattr(self, "_nms_boxes_fn", None) is not None:
            try:
                n = int(self._graph_out.shape[-1]) if getattr(self, "_graph_out", None) is not None else 8400
                fake = torch.zeros((1, 17, n), device=self.device, dtype=torch.float32)
                kp = torch.tensor(
                    [[210.0, 150.0, 0.9], [270.0, 150.0, 0.9], [270.0, 130.0, 0.9], [210.0, 130.0, 0.9]],
                    device=self.device, dtype=torch.float32,
                ).reshape(-1)
                for ci, (cx, cy, w, h, conf) in enumerate(
                    [(240.0, 144.0, 120.0, 36.0, 0.9), (200.0, 160.0, 100.0, 30.0, 0.6)]
                ):
                    fake[0, 0, ci] = cx
                    fake[0, 1, ci] = cy
                    fake[0, 2, ci] = w
                    fake[0, 3, ci] = h
                    fake[0, 4, ci] = conf
                    fake[0, 5:17, ci] = kp
                fake_img = np.zeros((image.shape[0], image.shape[1], 3), dtype=np.uint8)
                for _ in range(2):
                    self._fast_decode(fake, fake_img, self.conf, time.perf_counter())
            except Exception:  # pragma: no cover - 预热失败不影响功能
                pass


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
