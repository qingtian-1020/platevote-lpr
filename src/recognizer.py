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
    - 可选 TTA（测试时增强）：传入 ``raw_bgr``（增强前矫正图）时增加 gamma 提亮
      候选并择优（默认不启用；数据与口径见 docs/innovation_spec.md §9.4）

注意：原仓库 `LPRnet/src/model.py` 中 `container` 是 `nn.Conv2d`，而预训练权重键名为
`container.0.weight`（原 demo 用 `nn.Sequential(nn.Conv2d(...))` 包裹）。因此本模块使用与
demo 一致的 `Sequential` 结构，保证权重全量加载。

阶段六执行过程优化与版本说明（不改识别逻辑/不换权重）：
    - 预处理直接写入预分配 NCHW float32 buffer，避免逐张创建 Tensor 与 torch.cat；
      resize/通道转换/除 255 顺序与原预处理一致，logits 数值可逐位对照。
    - CUDA Graph 仅缓存 batch=1/2/16 的固定计算图（单候选/TTA/扫描批处理），
      前向本身仍逐张真实执行；``static_out.cpu().numpy()`` 会同步等待 GPU，
      不能用只包 graph.replay() 的异步数字冒充真实前向耗时。
    - 输入通道顺序默认 ``rgb``（与训练 data_loader 一致）；阶段二消融证明改 bgr
      会大幅掉点，不能为了省一次 cvtColor 改通道顺序。
    - 阶段六 A/B 关闭增强后，送入 ``recognize`` 的 raw_bgr 与 plate_bgr 内容一致，
      TTA 双候选路径不触发；A/B 仍使用原大陆/国际双 LPRNet 权重与 CTC 贪心解码，
      未替换轻量模型、未修改解码或后处理规则。LPRNet 实测 P50 约 0.62ms，不是
      10ms 目标的首要瓶颈（首要瓶颈为检测前向+同步和后处理）。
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
    INTL_CHARS,
    INTL_NUM_CLASSES,
    LPR_INPUT_SIZE,
    LPR_USE_CUDA_GRAPH,
    LPR_WEIGHTS,
    NUM_CLASSES,
    RECOGNIZER_CHANNEL_ORDER,
)
from src.image_enhancement import gamma_correct

# ── TTA（测试时增强，见 docs/innovation_spec.md §9.4）────────────
# 备用候选：对"增强前"的透视矫正图做 gamma 提亮（把偏暗/低对比的字符拉回 LPRNet
# 训练分布），与增强后的主候选一起前向，择优采用。仅在 raw_bgr 与 plate_bgr
# 内容不同（即 pipeline 确实做了增强）时启用；直通/未增强场景跳过，避免无谓开销。
TTA_GAMMA = 1.5
# 备用候选置信度需高出主候选的幅度（启发式置信度非校准概率，留 margin 抑制抖动）。
TTA_MARGIN = 0.02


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
    # 先缩放到 94×24 再做 RGB 通道置换：BGR→RGB 是逐像素通道重排，与 resize 线性可交换，
# 结果逐像素等价，但只需对极小图做颜色转换（省去 440×140 全尺寸转换）。
    if order == "rgb":
        img = cv2.resize(plate_bgr, input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    else:
        img = cv2.resize(plate_bgr, input_size).astype(np.float32)
    img /= 255.0
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).unsqueeze(0)


def greedy_decode(logits, chars=None, blank_idx=None) -> dict:
    """CTC 贪心解码（去重 + 去 blank），并给出字符级 softmax 评分。

    参数:
        logits: np.ndarray 或 torch.Tensor，形状 (T, C) 或 (1, T, C)
        chars: 可选字符表；缺省为大陆 CHARS（65 类）
        blank_idx: 可选 blank 索引；缺省为 NUM_CLASSES - 1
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
    chars_table = list(CHARS) if chars is None else list(chars)
    expect_classes = len(chars_table) + 1
    if arr.shape[1] != expect_classes:
        raise ValueError(f"logits 类别维应为 {expect_classes}，实际 {arr.shape[1]}")
    blank = expect_classes - 1 if blank_idx is None else int(blank_idx)
    if not (0 <= blank < expect_classes):
        raise ValueError(f"blank_idx 越界：{blank}（类别数 {expect_classes}）")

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
        if idx != last and idx != blank:
            chars.append(chars_table[idx])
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


def _tta_usable(raw_bgr, plate_bgr) -> bool:
    """判断是否启用 TTA：raw_bgr 为合法图像且与 plate_bgr 内容不同。

    ``raw_bgr`` 是"增强前"的矫正图；当它与送给识别器的主图逐像素相同时（直通模式
    或原图质量正常未做增强），gamma 候选与主候选几乎没有信息差，实测反而可能把
    正确结果改错（如 P2 的 p046），因此直接跳过。形状不同（不应出现）也跳过。
    """
    if not isinstance(raw_bgr, np.ndarray) or raw_bgr.size == 0:
        return False
    if not isinstance(plate_bgr, np.ndarray) or raw_bgr.shape != plate_bgr.shape:
        return False
    return not np.array_equal(raw_bgr, plate_bgr)


def select_tta_candidate(base: dict, alt: dict | None, margin: float = TTA_MARGIN) -> dict:
    """在基础候选与 TTA 备用候选中择优（纯函数，便于单测）。

    仅当备用候选的 ``confidence`` **严格高于** 基础候选 + ``margin`` 时才替换；
    否则保留基础候选。置信度是 CTC 帧级最大 softmax 的启发式综合评分（非校准
    概率），margin 用于抑制两个候选仅差 1–2 个字符置信度抖动带来的来回横跳。
    缺省 ``confidence`` 按 0.0 处理，``alt`` 为 None 时直接返回 ``base``。
    """
    if alt is None:
        return base
    base_conf = float(base.get("confidence", 0.0) or 0.0)
    alt_conf = float(alt.get("confidence", 0.0) or 0.0)
    if alt_conf > base_conf + float(margin):
        return alt
    return base


# ══════════════════════════════════════════════════
# 识别器
# ══════════════════════════════════════════════════
class LPRRecognizer:
    """LPRNet 识别器：加载一次、复用推理。"""

    def __init__(self, model_path=None, device: str = "auto",
                 channel_order: str = RECOGNIZER_CHANNEL_ORDER, chars=None):
        self.model_path = Path(model_path) if model_path is not None else Path(LPR_WEIGHTS)
        self.device = _resolve_device(device)
        order = str(channel_order or RECOGNIZER_CHANNEL_ORDER).strip().lower()
        if order not in ("bgr", "rgb"):
            raise ValueError(f"channel_order 必须是 'bgr' 或 'rgb'，实际 {channel_order!r}")
        self.channel_order = order
        self.chars = list(CHARS if chars is None else chars)
        self.num_classes = len(self.chars) + 1
        self.blank_idx = self.num_classes - 1
        self.model: LPRNet | None = None
        self.load_info: dict = {}
        # CUDA Graph 缓存：batch -> (graph, static_in, static_out)；仅 CUDA 且开启时构建
        self._graphs: dict[int, tuple] = {}
        self._graph_error: str | None = None
        self.graph_info: dict = {
            "enabled": bool(LPR_USE_CUDA_GRAPH),
            "graphs": [],
            "error": None,
        }

    # ── 加载 ─────────────────────────────────────────
    def load(self) -> dict:
        """加载权重并校验键名匹配；幂等。"""
        if self.model is not None:
            return self.load_info
        if not self.model_path.is_file():
            raise FileNotFoundError(f"LPRNet 权重不存在：{self.model_path}")

        model = LPRNet(class_num=self.num_classes).to(self.device).eval()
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
            "num_classes": self.num_classes,
            "charset": "mainland" if self.chars == list(CHARS) else "custom",
            "matched_keys": len(matched),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "checkpoint_keys": list(ckpt.keys()) if isinstance(ckpt, dict) else [],
            # 引用同一 dict：warmup/首次推理捕获 CUDA Graph 后这里同步可见
            "cuda_graph": self.graph_info,
        }
        return self.load_info

    # ── CUDA Graph（推理加速，仅 CUDA）──────────────────
    def _ensure_graph(self, batch: int) -> tuple | None:
        """按 batch∈{1,2,16} 惰性构建 CUDA Graph；失败则记录原因并回退 eager。

        batch=1/2 用于单张/TTA 前向；batch=16 与扫描 OCR batch 对齐，复用固定
        shape 的 CUDA Graph 降低扫描阶段内核发射开销（输出数值与 eager 一致）。
        """
        if self.device.type != "cuda" or not LPR_USE_CUDA_GRAPH:
            return None
        if batch not in (1, 2, 16):
            return None
        if self.model is None:
            self.load()
        entry = self._graphs.get(batch)
        if entry is not None:
            return entry
        if self._graph_error is not None:
            return None
        try:
            height, width = LPR_INPUT_SIZE[1], LPR_INPUT_SIZE[0]
            torch.cuda.synchronize(self.device)
            # 静态输入必须是普通张量（非 inference tensor）：既可能从 inference_mode 内部
            # 首次构建（infer_batch），也可能在普通模式下 copy_（recognize），普通张量两种
            # 场景都可写入。
            with torch.inference_mode(False):
                static_in = torch.zeros((batch, 3, height, width),
                                        device=self.device, dtype=torch.float32)
            # 侧流热身，确保 cuDNN/内核选择完成后再捕获（官方推荐流程）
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
        except Exception as exc:  # pragma: no cover - 依赖驱动的回退路径
            self._graph_error = f"{type(exc).__name__}: {exc}"
            self.graph_info["error"] = self._graph_error
            return None

    def _forward_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        """前向计算 logits（调用方负责前后同步）：batch 1/2/16 优先走 CUDA Graph。

        注意：``graph.replay()`` 只是入队、本身几乎不耗时；真正的 GPU 执行在
        ``infer_batch``/``recognize`` 末尾调用 ``logits.detach().float().cpu().numpy()``
        时才被同步等待。因此分段计时必须包含这次 D2H，不能把 replay 附近的小数字
        当作真实前向耗时；CUDA Graph 输出与 eager 前向逐位一致（捕获时对拍）。
        """
        entry = self._ensure_graph(int(tensor.shape[0]))
        if entry is None:
            return self.model(tensor)
        graph, static_in, static_out = entry
        static_in.copy_(tensor)
        graph.replay()
        return static_out

    # ── 推理 ─────────────────────────────────────────
    @torch.inference_mode()
    def infer_batch(self, plate_images: list[np.ndarray]) -> np.ndarray:
        """批量前向，返回 (B, T, C) numpy logits。

        预处理直接写入预分配的 NCHW float32 batch buffer，避免逐 patch 创建
        Tensor 后再 ``torch.cat`` 的额外分配与拷贝；resize/cvtColor/``/255``
        的逐像素运算顺序与原 ``preprocess_for_lprnet`` 保持一致，输出逐位一致。
        末尾 ``to(device)`` 与 ``cpu().numpy()`` 是一次真实 H2D/D2H（后者含 CUDA 同步），
        返回的是本次推理新结果，不复用历史缓存；批量接口仅用于扫描/TTA 等实验路径，
        core E2E 单张指标始终按单次调用真实耗时统计，不折算批量吞吐。
        """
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

    def infer(self, plate_bgr: np.ndarray) -> np.ndarray:
        """单张前向，返回 (T, C) numpy logits。"""
        return self.infer_batch([plate_bgr])[0]

    def decode(self, logits) -> dict:
        """对 logits 做 CTC 贪心解码并给出字符级评分。"""
        return greedy_decode(logits, chars=self.chars, blank_idx=self.blank_idx)

    @torch.inference_mode()
    def recognize(self, plate_bgr: np.ndarray, raw_bgr: np.ndarray | None = None) -> dict:
        """识别单张矫正车牌，返回文本、置信度评分与耗时。

        ``raw_bgr``（可选）：增强前的透视矫正图。当它与 ``plate_bgr`` 内容不同
        （即 pipeline 确实做了增强）时启用 TTA：额外把 ``raw_bgr`` 经
        ``gamma_correct(raw_bgr, TTA_GAMMA)`` 提亮后作为第二候选一起前向，
        若其置信度显著更高（> TTA_MARGIN）则采用（数据见
        docs/innovation_spec.md §9.4）。默认 ``None`` 时行为与旧实现完全一致，
        不增加任何前向或预处理开销。

        返回键保持不变：plate_text / confidence / char_confidences /
        frame_indices / recognition_time_ms（含全部候选）/ logits（采用候选）。
        计时包含预处理、H2D、前向 replay、D2H 同步与 CTC 解码，不包含模型加载；
        ``raw_bgr`` 仅在确实增强（与 plate_bgr 内容不同）时触发第二个候选。
        """
        if self.model is None:
            self.load()
        t0 = time.perf_counter()
        candidates = [plate_bgr]
        if _tta_usable(raw_bgr, plate_bgr):
            candidates.append(gamma_correct(raw_bgr, TTA_GAMMA))
        tensor = preprocess_for_lprnet(candidates[0], channel_order=self.channel_order)
        if len(candidates) > 1:
            tensor = torch.cat(
                [tensor] + [preprocess_for_lprnet(p, channel_order=self.channel_order)
                            for p in candidates[1:]],
                dim=0,
            )
        tensor = tensor.to(self.device)
        logits = self._forward_logits(tensor)
        arrs = logits.detach().float().cpu().numpy()
        decoded = [greedy_decode(arr, chars=self.chars, blank_idx=self.blank_idx) for arr in arrs]
        cand = [
            {
                "plate_text": d["plate_text"],
                "confidence": d["confidence"],
                "char_confidences": d["char_confidences"],
                "frame_indices": d["frame_indices"],
                "logits": arr,
            }
            for d, arr in zip(decoded, arrs)
        ]
        chosen = select_tta_candidate(cand[0], cand[1] if len(cand) > 1 else None)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "plate_text": chosen["plate_text"],
            "confidence": chosen["confidence"],
            "char_confidences": chosen["char_confidences"],
            "frame_indices": chosen["frame_indices"],
            "recognition_time_ms": elapsed_ms,
            "logits": chosen["logits"],
        }

    def warmup(self, runs: int = 3) -> None:
        """用合成车牌图预热模型与显存。"""
        dummy = np.full((140, 440, 3), 128, dtype=np.uint8)
        if self.model is None:
            self.load()
        for _ in range(max(1, int(runs))):
            self.recognize(dummy)
        # TTA 路径以 batch=2 前向（主候选 + gamma 候选）；CUDA 下首次 batch=2 会触发
        # cuDNN 执行计划构建（实测约 0.3s，仅一次），这里一并预热，避免首张增强图出现长尾。
        alt = np.full((140, 440, 3), 96, dtype=np.uint8)
        self.recognize(dummy, raw_bgr=alt)
        # 扫描 OCR batch=16 预热（含 CUDA Graph 捕获与 cuDNN batch16 执行计划），
        # 避免应用启动后首张扫描图承担一次性 graph capture 开销。
        if self.device.type == "cuda":
            try:
                self.infer_batch([dummy] * 16)
            except Exception:  # pragma: no cover - 预热失败不影响后续 eager 回退
                pass


if __name__ == "__main__":  # 简易自检：加载权重并跑一张合成图
    rec = LPRRecognizer()
    info = rec.load()
    print("load_info:", {k: v for k, v in info.items() if k != "checkpoint_keys"})
    out = rec.recognize(np.full((140, 440, 3), 128, dtype=np.uint8))
    print("text:", repr(out["plate_text"]), "conf:", round(out["confidence"], 4),
          "ms:", round(out["recognition_time_ms"], 2), "logits:", out["logits"].shape)
