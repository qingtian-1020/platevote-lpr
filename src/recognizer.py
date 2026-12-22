"""LPRNet 车牌字符识别模块。

严格沿用原仓库 `inference/plate_recognition_pipeline_demo.py` 的：
    - 字符映射（CHARS，65 类 + blank=65，共 66 类）
    - 输入预处理（BGR 直接 resize 到 94×24，/255.0，无均值方差归一化，BGR→CHW）
    - 网络结构（backbone 分支层 {2,6,10,22} 自适应池化到 23 宽 → 拼接 → 1×1 卷积）
    - CTC 贪心解码（argmax → 去连续重复 → 去 blank）

相对原 demo 的增强：
    - 权重加载校验：记录 matched/missing/unexpected，缺键时明确报错，避免静默丢权重
    - 输出字符级置信度评分（CTC 帧级 softmax 最大值），作为启发式评分而非校准概率
    - 设备自动选择、推理模式、耗时统计
    - 批量接口（便于实验/基准测试）

注意：原仓库 `LPRnet/src/model.py` 中 `container` 是 `nn.Conv2d`，而预训练权重键名为
`container.0.weight`（原 demo 用 `nn.Sequential(nn.Conv2d(...))` 包裹）。因此本模块使用与
demo 一致的 `Sequential` 结构，保证权重全量加载。
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    BLANK_IDX,
    CHARS,
    LPR_INPUT_SIZE,
    LPR_WEIGHTS,
    NUM_CLASSES,
    RECOGNIZER_CHANNEL_ORDER,
)


# ══════════════════════════════════════════════════
# 网络结构（与原 demo 完全一致）
# ══════════════════════════════════════════════════
class SmallBasicBlock(nn.Module):
    """轻量残差块：1×1 → 3×1 → 1×3 → 1×1，带残差连接。"""

    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        mid = ch_out // 4
        self.block = nn.Sequential(
            nn.Conv2d(ch_in, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (3, 1), padding=(1, 0)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, (1, 3), padding=(0, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch_out, 1),
        )
        self.shortcut = nn.Conv2d(ch_in, ch_out, 1) if ch_in != ch_out else nn.Identity()

    def forward(self, x):
        return self.block(x) + self.shortcut(x)


class LPRNet(nn.Module):
    """LPRNet：多尺度特征融合的车牌字符识别网络（输出 CTC 序列 logits）。"""

    def __init__(self, class_num: int = NUM_CLASSES):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),                       # 0
            nn.BatchNorm2d(64),                               # 1
            nn.ReLU(inplace=True),                            # 2  ← 特征分支 0
            nn.MaxPool2d(3, 1, 1),                            # 3
            SmallBasicBlock(64, 128),                         # 4
            nn.BatchNorm2d(128),                              # 5
            nn.ReLU(inplace=True),                            # 6  ← 特征分支 1
            nn.MaxPool2d(3, 2, 1),                            # 7
            SmallBasicBlock(128, 384),                        # 8
            nn.BatchNorm2d(384),                              # 9
            nn.ReLU(inplace=True),                            # 10 ← 特征分支 2
            SmallBasicBlock(384, 384),                        # 11
            nn.BatchNorm2d(384),                              # 12
            nn.ReLU(inplace=True),                            # 13
            nn.MaxPool2d((4, 2), (4, 2)),                     # 14
            nn.Dropout(0.25),                                 # 15
            nn.Conv2d(384, 384, (1, 4), 1, (0, 0)),           # 16
            nn.BatchNorm2d(384),                              # 17
            nn.ReLU(inplace=True),                            # 18
            nn.Dropout(0.25),                                 # 19
            nn.Conv2d(384, class_num, (3, 1), 1, (0, 0)),     # 20
            nn.BatchNorm2d(class_num),                        # 21
            nn.ReLU(inplace=True),                            # 22 ← 特征分支 3
        )
        # 必须用 nn.Sequential 包裹以匹配权重键名 container.0.weight / container.0.bias
        fuse_in = 64 + 128 + 384 + class_num
        self.container = nn.Sequential(nn.Conv2d(fuse_in, class_num, 1))

    def forward(self, x):
        branch_layers = {2, 6, 10, 22}
        branches = []
        for i, layer in enumerate(self.backbone.children()):
            x = layer(x)
            if i in branch_layers:
                branches.append(x)
        fused = torch.cat([F.adaptive_avg_pool2d(f, (1, 23)) for f in branches], dim=1)
        out = self.container(fused)               # (B, class_num, 1, 23)
        return out.squeeze(2).permute(0, 2, 1)    # (B, 23, class_num)


# ══════════════════════════════════════════════════
# 预处理 / 解码（纯函数，便于单测）
# ══════════════════════════════════════════════════
def preprocess_for_lprnet(plate_bgr: np.ndarray, input_size=LPR_INPUT_SIZE,
                          channel_order: str = RECOGNIZER_CHANNEL_ORDER) -> torch.Tensor:
    """BGR 车牌图 → LPRNet 输入张量 [1, 3, H, W]，值域 [0, 1]。

    ``channel_order``：``"rgb"``（默认，与训练 ``data_loader.py`` 的 BGR→RGB 转换一致）；
    ``"bgr"``（原 demo 推理脚本的写法，与原 demo 自身训练不一致，实测大幅掉点，仅作消融对照）。
    两者差异见 BGR/RGB 消融实验与 docs/experiment_report.md。
    """
    if plate_bgr is None or not isinstance(plate_bgr, np.ndarray) or plate_bgr.size == 0:
        raise ValueError("车牌图像为空或类型非法")
    if plate_bgr.ndim != 3 or plate_bgr.shape[2] != 3:
        raise ValueError(f"车牌图像应为 BGR 三通道，实际 shape={plate_bgr.shape}")
    order = str(channel_order or RECOGNIZER_CHANNEL_ORDER).strip().lower()
    if order not in ("bgr", "rgb"):
        raise ValueError(f"channel_order 必须是 'bgr' 或 'rgb'，实际 {channel_order!r}")
    src = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB) if order == "rgb" else plate_bgr
    img = cv2.resize(src, input_size).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0)


def greedy_decode(logits) -> dict:
    """CTC 贪心解码（去重 + 去 blank），并给出字符级 softmax 评分。

    参数:
        logits: np.ndarray 或 torch.Tensor，形状 (T, C) 或 (1, T, C)
    返回:
        {"plate_text": str,
         "char_confidences": list[float],   # 每个字符在其输出帧上的最大 softmax 概率
         "confidence": float,               # 字符级评分均值（0–1）；空串为 0.0
         "frame_indices": list[int]}        # 每个字符首次出现的帧下标
    """
    if isinstance(logits, torch.Tensor):
        arr = logits.detach().float().cpu().numpy()
    else:
        arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"logits 形状应为 (T, C)，实际 {arr.shape}")
    if arr.shape[1] != NUM_CLASSES:
        raise ValueError(f"logits 类别维应为 {NUM_CLASSES}，实际 {arr.shape[1]}")

    # softmax（数值稳定）
    shifted = arr - arr.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)

    pred = arr.argmax(axis=1)
    chars: list[str] = []
    char_confs: list[float] = []
    frame_indices: list[int] = []
    last = -1
    for t, idx in enumerate(pred):
        idx = int(idx)
        if idx != last and idx != BLANK_IDX:
            chars.append(CHARS[idx])
            char_confs.append(float(probs[t, idx]))
            frame_indices.append(t)
        last = idx
    text = "".join(chars)
    confidence = float(np.mean(char_confs)) if char_confs else 0.0
    return {
        "plate_text": text,
        "char_confidences": char_confs,
        "confidence": confidence,
        "frame_indices": frame_indices,
    }


def _resolve_device(device: str = "auto") -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _sync(device: torch.device) -> None:
    """GPU 计时前同步 CUDA，避免异步执行导致计时偏小。"""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


# ══════════════════════════════════════════════════
# 识别器
# ══════════════════════════════════════════════════
class LPRRecognizer:
    """LPRNet 识别器：加载一次、复用推理。"""

    def __init__(self, model_path=None, device: str = "auto",
                 channel_order: str = RECOGNIZER_CHANNEL_ORDER):
        self.model_path = Path(model_path) if model_path is not None else Path(LPR_WEIGHTS)
        self.device = _resolve_device(device)
        order = str(channel_order or RECOGNIZER_CHANNEL_ORDER).strip().lower()
        if order not in ("bgr", "rgb"):
            raise ValueError(f"channel_order 必须是 'bgr' 或 'rgb'，实际 {channel_order!r}")
        self.channel_order = order
        self.model: LPRNet | None = None
        self.load_info: dict = {}

    # ── 加载 ─────────────────────────────────────────
    def load(self) -> dict:
        """加载权重并校验键名匹配；幂等。"""
        if self.model is not None:
            return self.load_info
        if not self.model_path.is_file():
            raise FileNotFoundError(f"LPRNet 权重不存在：{self.model_path}")

        model = LPRNet(class_num=NUM_CLASSES).to(self.device).eval()
        ckpt = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict):
            state = ckpt.get("state_dict", ckpt.get("model", ckpt))
        else:  # pragma: no cover
            state = ckpt
        state = {str(k).replace("_orig_mod.", ""): v for k, v in state.items()}

        model_state = model.state_dict()
        matched = {k: v for k, v in state.items()
                   if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)}
        missing = [k for k in model_state if k not in matched]
        unexpected = [k for k in state if k not in model_state]
        if missing:
            raise RuntimeError(
                f"LPRNet 权重键缺失/形状不匹配（缺失 {len(missing)} 个，如 {missing[:5]}），"
                f"请检查权重与网络结构是否对应：{self.model_path}"
            )
        model.load_state_dict(matched, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        self.load_info = {
            "model_path": str(self.model_path),
            "device": str(self.device),
            "num_classes": NUM_CLASSES,
            "matched_keys": len(matched),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "checkpoint_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else [],
        }
        return self.load_info

    # ── 推理 ─────────────────────────────────────────
    @torch.inference_mode()
    def infer_batch(self, plate_images: list[np.ndarray]) -> np.ndarray:
        """批量前向，返回 (B, T, C) numpy logits。"""
        if self.model is None:
            self.load()
        if not plate_images:
            raise ValueError("输入列表为空")
        tensor = torch.cat([preprocess_for_lprnet(p, channel_order=self.channel_order)
                            for p in plate_images], dim=0).to(self.device)
        _sync(self.device)
        logits = self.model(tensor)
        _sync(self.device)
        return logits.detach().float().cpu().numpy()

    def infer(self, plate_bgr: np.ndarray) -> np.ndarray:
        """单张前向，返回 (T, C) numpy logits。"""
        return self.infer_batch([plate_bgr])[0]

    def decode(self, logits) -> dict:
        """对 logits 做 CTC 贪心解码并给出字符级评分。"""
        return greedy_decode(logits)

    def recognize(self, plate_bgr: np.ndarray) -> dict:
        """识别单张矫正车牌，返回文本、置信度评分与耗时。"""
        if self.model is None:
            self.load()
        t0 = time.perf_counter()
        tensor = preprocess_for_lprnet(plate_bgr, channel_order=self.channel_order).to(self.device)
        _sync(self.device)
        logits = self.model(tensor)
        _sync(self.device)
        arr = logits[0].detach().float().cpu().numpy()
        decoded = greedy_decode(arr)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "plate_text": decoded["plate_text"],
            "confidence": decoded["confidence"],
            "char_confidences": decoded["char_confidences"],
            "frame_indices": decoded["frame_indices"],
            "recognition_time_ms": elapsed_ms,
            "logits": arr,
        }

    def warmup(self, runs: int = 3) -> None:
        """用合成车牌图预热模型与显存。"""
        dummy = np.full((140, 440, 3), 128, dtype=np.uint8)
        if self.model is None:
            self.load()
        for _ in range(max(1, int(runs))):
            self.recognize(dummy)


if __name__ == "__main__":  # 简易自检：加载权重并跑一张合成图
    rec = LPRRecognizer()
    info = rec.load()
    print("load_info:", {k: v for k, v in info.items() if k != "checkpoint_keys"})
    out = rec.recognize(np.full((140, 440, 3), 128, dtype=np.uint8))
    print("text:", repr(out["plate_text"]), "conf:", round(out["confidence"], 4),
          "ms:", round(out["recognition_time_ms"], 2), "logits:", out["logits"].shape)
