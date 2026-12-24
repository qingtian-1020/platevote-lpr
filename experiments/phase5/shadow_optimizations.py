"""第五阶段 Shadow 优化实验补丁（仅实验脚本使用，不修改 src）。

每个补丁都设计为语义/数值等价，通过 monkeypatch 注入并在 400 张新鲜基线
上对拍结果签名与耗时；只有全部满足准入条件的补丁才会合入 src。
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import cv2
import numpy as np
import torch

from src.config import CHARS, INTL_CHARS, LPR_INPUT_SIZE, NUM_CLASSES, RECOGNIZER_CHANNEL_ORDER
from src.recognizer import preprocess_for_lprnet
from src import recognizer as rec_mod
from src import scan_candidates as scan_mod
from src import pipeline as pipe_mod


# ── A. infer_batch: numpy 预分配 batch buffer，避免逐 patch Tensor 创建与 cat ──
def fast_infer_batch(self, plate_images: list[np.ndarray]) -> np.ndarray:
    if self.model is None:
        self.load()
    if not plate_images:
        raise ValueError("输入列表为空")
    width, height = LPR_INPUT_SIZE
    batch = len(plate_images)
    buf = np.empty((batch, 3, height, width), dtype=np.float32)
    order = self.channel_order
    for i, plate_bgr in enumerate(plate_images):
        if plate_bgr is None or not isinstance(plate_bgr, np.ndarray) or plate_bgr.size == 0:
            raise ValueError("车牌图像为空或类型非法")
        if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
            raise ValueError(f"车牌图像应为 BGR 三通道，实际 shape={plate_bgr.shape}")
        if order == "rgb":
            img = cv2.resize(plate_bgr, (width, height))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.resize(plate_bgr, (width, height))
        buf[i] = img.transpose(2, 0, 1)
    np.divide(buf, 255.0, out=buf)
    tensor = torch.from_numpy(buf).to(self.device)
    logits = self._forward_logits(tensor)
    return logits.detach().float().cpu().numpy()


# ── B. greedy_decode: 仅对最终保留字符所在帧计算 softmax（逐行结果不变） ──
def _greedy_decode_from_array(arr, chars_table, blank):
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"logits 形状应为 (T, C)，实际 {arr.shape}")
    pred = arr.argmax(axis=1)
    chars: list[str] = []
    frame_indices: list[int] = []
    char_indices: list[int] = []
    last = -1
    for t, idx in enumerate(pred):
        idx = int(idx)
        if idx != last and idx != blank:
            chars.append(chars_table[idx])
            char_indices.append(idx)
            frame_indices.append(t)
        last = idx
    if char_indices:
        # 保持原始 (T, C) 数组形状与广播路径，逐位复现 NumPy 浮点结果；
        # 仅对最终保留字符所在帧计算 exp，避免对全部帧做 exp。
        shifted = arr - arr.max(axis=1, keepdims=True)
        exp_full = np.ones_like(shifted)
        exp_full[frame_indices] = np.exp(shifted[frame_indices])
        probs = exp_full / exp_full.sum(axis=1, keepdims=True)
        char_confs = [float(probs[t, idx]) for t, idx in zip(frame_indices, char_indices)]
        confidence = float(np.mean(char_confs))
    else:
        char_confs = []
        confidence = 0.0
    return {
        "plate_text": "".join(chars),
        "char_confidences": char_confs,
        "confidence": confidence,
        "frame_indices": frame_indices,
    }


def fast_greedy_decode(logits, chars=None, blank_idx=None) -> dict:
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().float().cpu().numpy()
    else:
        arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    chars_table = list(CHARS) if chars is None else list(chars)
    expect_classes = len(chars_table) + 1
    if arr.shape[1] != expect_classes:
        raise ValueError(f"logits 类别维应为 {expect_classes}，实际 {arr.shape[1]}")
    blank = expect_classes - 1 if blank_idx is None else int(blank_idx)
    if not (0 <= blank < expect_classes):
        raise ValueError(f"blank_idx 越界：{blank}（类别数 {expect_classes}）")
    return _greedy_decode_from_array(arr, chars_table, blank)


def fast_greedy_decode_batch(arrs, chars=None, blank_idx=None) -> list[dict]:
    arr = np.asarray(arrs, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"logits 形状应为 (B, T, C)，实际 {arr.shape}")
    chars_table = list(CHARS) if chars is None else list(chars)
    expect_classes = len(chars_table) + 1
    if arr.shape[2] != expect_classes:
        raise ValueError(f"logits 类别维应为 {expect_classes}，实际 {arr.shape[2]}")
    blank = expect_classes - 1 if blank_idx is None else int(blank_idx)
    if not (0 <= blank < expect_classes):
        raise ValueError(f"blank_idx 越界：{blank}（类别数 {expect_classes}）")
    return [_greedy_decode_from_array(row, chars_table, blank) for row in arr]


# ── C. compute_text_support: 按唯一文本聚合 boxes，复杂度从 U*N 降到 U^2 ──
def fast_compute_text_support(scored: Iterable[dict[str, Any]]) -> dict[str, int]:
    boxes_by_text: dict[str, set[tuple[float, float, float, float]]] = {}
    for cand in scored or []:
        if not isinstance(cand, dict) or cand.get("bbox") is None:
            continue
        text = str(cand.get("scan_text") or "").strip().upper()
        if not text:
            continue
        box = tuple(float(v) for v in cand.get("bbox", (0, 0, 0, 0))[:4])
        boxes_by_text.setdefault(text, set()).add(box)
    unique_texts = sorted(boxes_by_text)
    support_boxes: dict[str, set[tuple[float, float, float, float]]] = {}
    for text in unique_texts:
        boxes = set(boxes_by_text[text])
        lt = len(text)
        for other in unique_texts:
            if other == text:
                continue
            if lt <= len(other):
                short, long = text, other
            else:
                short, long = other, text
            if short == long or (len(short) >= 3 and short in long):
                boxes.update(boxes_by_text[other])
        support_boxes[text] = boxes
    return {text: len(boxes) for text, boxes in support_boxes.items()}


def baseline_infer_batch(self, plate_images: list[np.ndarray]) -> np.ndarray:
    """阶段五优化前的原始 infer_batch（逐 patch Tensor + torch.cat），用于对拍。"""
    if self.model is None:
        self.load()
    if not plate_images:
        raise ValueError("输入列表为空")
    tensor = preprocess_for_lprnet(plate_images[0], channel_order=self.channel_order)
    if len(plate_images) > 1:
        tensor = torch.cat(
            [tensor] + [preprocess_for_lprnet(p, channel_order=self.channel_order)
                        for p in plate_images[1:]],
            dim=0,
        )
    tensor = tensor.to(self.device)
    logits = self._forward_logits(tensor)
    return logits.detach().float().cpu().numpy()


def baseline_compute_text_support(scored: Iterable[dict[str, Any]]) -> dict[str, int]:
    """阶段五优化前的原始 compute_text_support（U×N 双重遍历），用于对拍。"""
    entries: list[tuple[str, tuple[float, float, float, float]]] = []
    for cand in scored or []:
        if not isinstance(cand, dict) or cand.get("bbox") is None:
            continue
        text = str(cand.get("scan_text") or "").strip().upper()
        if not text:
            continue
        box = tuple(float(v) for v in cand.get("bbox", (0, 0, 0, 0))[:4])
        entries.append((text, box))
    unique_texts = sorted({text for text, _ in entries})
    supports: dict[str, int] = {}
    for text in unique_texts:
        boxes = {
            box
            for other_text, box in entries
            if scan_mod.text_compatible(text, other_text)
        }
        supports[text] = len(boxes)
    return supports


# ── 补丁应用/撤销 ──
def _scan_score_patch(use_batch_decode: bool):
    """把 pipeline 两个 score_windows 的逐 patch greedy_decode 改为批量解码。"""
    orig_gd = rec_mod.greedy_decode
    def patched_gd(arr, chars=None, blank_idx=None):
        return orig_gd(arr, chars=chars, blank_idx=blank_idx)
    # 实际替换需要改 pipeline 源码，此处仅提供函数工具；合入时由 src 直接调用批量接口。
    return patched_gd


_ORIG = {
    "infer_batch": rec_mod.LPRRecognizer.infer_batch,
    "greedy_decode": rec_mod.greedy_decode,
    "compute_text_support": scan_mod.compute_text_support,
    "pipeline_compute_text_support": pipe_mod.compute_text_support,
    "ensure_graph": rec_mod.LPRRecognizer._ensure_graph,
}

_ORIG_ENSURE_GRAPH = _ORIG["ensure_graph"]


def fast_ensure_graph_16(self, batch: int):
    """在原有 batch 1/2 基础上允许 batch=16（扫描批量前向）复用 CUDA Graph。"""
    from src import recognizer as _rm
    if batch not in (1, 2, 16):
        return _ORIG_ENSURE_GRAPH(self, batch)
    if self.device.type != "cuda" or not _rm.LPR_USE_CUDA_GRAPH:
        return None
    if self.model is None:
        self.load()
    entry = self._graphs.get(batch)
    if entry is not None:
        return entry
    if self._graph_error is not None:
        return None
    try:
        height, width = _rm.LPR_INPUT_SIZE[1], _rm.LPR_INPUT_SIZE[0]
        torch.cuda.synchronize(self.device)
        with torch.inference_mode(False):
            static_in = torch.zeros((batch, 3, height, width),
                                    device=self.device, dtype=torch.float32)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(static_in)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = self.model(static_in)
        graph.replay()
        torch.cuda.synchronize(self.device)
        entry = (graph, static_in, static_out)
        self._graphs[batch] = entry
        self.graph_info["graphs"] = sorted(self._graphs)
        return entry
    except Exception as exc:  # pragma: no cover
        self._graph_error = f"{type(exc).__name__}: {exc}"
        self.graph_info["error"] = self._graph_error
        return None


def apply_patch(name: str) -> None:
    if name == "infer_batch":
        rec_mod.LPRRecognizer.infer_batch = fast_infer_batch
    elif name == "greedy_decode":
        rec_mod.greedy_decode = fast_greedy_decode
    elif name == "text_support":
        scan_mod.compute_text_support = fast_compute_text_support
        pipe_mod.compute_text_support = fast_compute_text_support
    elif name == "batch_size_16":
        import src.config as cfg
        cfg.SCAN_BATCH_SIZE = 16
        cfg.SCAN_LEGACY_BATCH_SIZE = 16
        pipe_mod.SCAN_BATCH_SIZE = 16
        pipe_mod.SCAN_LEGACY_BATCH_SIZE = 16
    elif name == "batch_size_16_all":
        apply_patch("batch_size_16")
        apply_patch("infer_batch")
        apply_patch("greedy_decode")
        apply_patch("text_support")
    elif name == "cuda_graph_16":
        apply_patch("batch_size_16")
        rec_mod.LPRRecognizer._ensure_graph = fast_ensure_graph_16
    elif name == "batch16_all_graph":
        apply_patch("batch_size_16")
        apply_patch("infer_batch")
        apply_patch("text_support")
        rec_mod.LPRRecognizer._ensure_graph = fast_ensure_graph_16
    elif name == "baseline_runtime":
        # 阶段五优化前运行口径：原始 infer_batch / 文本支持 / batch=32 / graph 仅 1,2。
        import src.config as cfg
        cfg.SCAN_BATCH_SIZE = 32
        cfg.SCAN_LEGACY_BATCH_SIZE = 32
        pipe_mod.SCAN_BATCH_SIZE = 32
        pipe_mod.SCAN_LEGACY_BATCH_SIZE = 32
        rec_mod.LPRRecognizer.infer_batch = baseline_infer_batch
        scan_mod.compute_text_support = baseline_compute_text_support
        pipe_mod.compute_text_support = baseline_compute_text_support
        _orig_ensure = rec_mod.LPRRecognizer._ensure_graph
        def _no_graph16(self, batch):
            if batch == 16:
                return None
            return _orig_ensure(self, batch)
        rec_mod.LPRRecognizer._ensure_graph = _no_graph16
    else:
        raise ValueError(f"未知补丁: {name}")