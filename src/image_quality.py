"""图像质量分析（创新一：质量感知自适应增强的感知层）。

对输入的 BGR 图像计算 4 个可解释指标，并给出质量标签与 0–1 质量分。
该模块被三处复用：
1. ``image_enhancement.adaptive_enhance``：按标签选择增强算子；
2. ``plate_validator.validate_plate``：取 ``quality_score`` 参与可信度评分；
3. GUI / 实验报告：展示原车图与矫正后车牌的质量指标。

阶段六说明：A/B 平衡/极速版在 pipeline 中关闭质量分析（``skip_quality=True``），
不会调用本模块，因此结果中 ``quality=None`` / ``plate_quality=None``、
``quality_time_ms=0``；C 版保留本模块作为质量感知增强与可信评分输入。关闭质量分析
能省掉原图缩放/四指标计算及后台线程 join 的等待，但会让自动放行率上升（见
``docs/phase6_final_report.md``），必须在报告中如实说明该取舍。

指标定义
--------
- ``brightness``：灰度均值（0–255）。灰度 = OpenCV ``BGR2GRAY``（0.114B+0.587G+0.299R）。
- ``contrast``：灰度标准差（总体标准差，0–255）。
- ``sharpness``：Laplacian 方差 ``cv2.Laplacian(gray, CV_64F).var()``，越大越清晰。
- ``noise``：鲁棒噪声 sigma 估计。对灰度图做 3×3 拉普拉斯
  ``lap = [[0,1,0],[1,-4,1],[0,1,0]]``（``ksize=1``），取
  ``sigma = median(|lap|) / (0.6745 * sqrt(20))``。
  白噪声下 ``std(lap) = sqrt(20) * sigma`` 且 ``median(|lap|) ≈ 0.6745 * sqrt(20) * sigma``；
  用中位数而非均值，可抵抗车牌字符边缘/纹理等少量强响应像素的影响。

判定阈值（全部取自 ``src/config.py``，可在调用时用关键字参数临时覆盖）
--------------------------------------------------------------------
- ``is_dark``         : ``brightness < QUALITY_DARK_BRIGHTNESS``（默认 70）
- ``is_low_contrast`` : ``contrast   < QUALITY_LOW_CONTRAST``（默认 40）
- ``is_blurry``       : ``sharpness  < QUALITY_BLUR_SHARPNESS``（默认 100）
- ``is_noisy``        : ``noise      > QUALITY_NOISE_SIGMA``（默认 12）

``level`` 主导项规则
--------------------
无标签触发 → ``normal``；仅一个标签 → 该标签；多个标签同时触发时，按归一化严重度
（偏暗 (T-b)/T、模糊 (T-s)/T、噪声 (n-T)/(2T)，T 为对应阈值）排序：
最严重项的严重度 ≥ 1.5 × 次严重项 → 取最严重项作为主导（如 ``dark``）；
否则记为 ``mixed``。``issues`` 会列出全部触发项（中文短句，可直接显示在 GUI）。

说明：**偏暗图几乎必然同时低对比度**（整体亮度低 → 灰度标准差小），低对比度是偏暗的
伴随现象而非独立病因；因此 ``is_dark`` 触发时低对比度不参与 ``level`` 主导项竞争
（``is_low_contrast`` 标志位与 issues 仍照实给出，严重度也不参与排序），避免夜间图被
判成 ``mixed`` 而掩盖"首先需要提亮"这一主因。非偏暗的低对比度图（雾天/过曝）仍判
``low_contrast``。

``quality_score`` 公式（0–1，1 最好）
------------------------------------
``quality_score = 0.25*brightness_score + 0.25*contrast_score
                + 0.30*sharpness_score + 0.20*noise_score``

各子分归一化方式（参考值由 config 阈值派生，使阈值与评分自洽）：
- ``brightness_score = 1 - min(1, |brightness - 128| / 128)``（越接近 128 越好）
- ``contrast_score   = min(1, contrast / (1.5 * QUALITY_LOW_CONTRAST))``（默认参考 60）
- ``sharpness_score  = min(1, log1p(sharpness) / log1p(6 * QUALITY_BLUR_SHARPNESS))``
  （拉普拉斯方差跨数量级，采用对数归一化；默认参考 600）
- ``noise_score      = 1 - min(1, noise / (2.5 * QUALITY_NOISE_SIGMA))``（默认参考 30）

该评分是**启发式质量分，不是校准概率**，仅用于增强决策、可信度加权与展示。

输入约定：接受 uint8 的 BGR（H×W×3）图像，也兼容灰度（H×W）与 BGRA（H×W×4）；
``None``、非 ndarray、空图、非 uint8、通道数非法、尺寸小于 3×3 等非法输入抛 ``ValueError``。

实现与性能（2026-12 提速，指标定义不变）
----------------------------------------
内部改用与旧实现数学等价的高速路径（440×140 车牌图约 0.2 ms、720×1160 整图约 3 ms）：
- ``brightness`` / ``contrast``：一次 ``cv2.meanStdDev(gray)``（替代 float32 转换 + mean/std）；
- ``sharpness``：单次 ``cv2.Laplacian(gray, CV_16S, ksize=1)`` 的整数响应（值域
  [-1020, 1020]）经 ``cv2.meanStdDev`` 得标准差再平方（与原 ``CV_64F`` 的 ``var()``
  数学等价，实测相对误差 < 1e-12）；
- ``noise``：复用同一份 ``CV_16S`` Laplacian 响应，对 ``|lap|``（0..1020 整数）转
  ``uint16`` 后用 ``cv2.calcHist`` 直方图 + 前缀和取中位数（等价于
  ``np.median(|lap|)``，实测差 0），避免排序/分区与浮点转换；720×1160 整图
  ``noise`` 估计约 1.4 ms（占 ``analyze_quality`` 约 3.0 ms 的一半）。
与旧实现逐图对拍（合成图 + dev 全量）：brightness/contrast 差 ≤ 2e-5、sharpness 差 ≤ 3e-12、
noise 差 0；标签/level/quality_score 在默认阈值下不变（详见 docs/innovation_spec.md §9）。
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

import src.config as config

__all__ = [
    "analyze_quality",
    "SCORE_WEIGHTS",
    "IDEAL_BRIGHTNESS",
    "DOMINANCE_RATIO",
]

# ── 评分权重与参考值（参考值由 config 阈值派生，见模块 docstring）──
SCORE_WEIGHTS = {"brightness": 0.25, "contrast": 0.25, "sharpness": 0.30, "noise": 0.20}
IDEAL_BRIGHTNESS = 128.0                 # 灰度均值理想值
CONTRAST_SCORE_FACTOR = 1.5              # 对比度评分参考 = 1.5 × 低对比度阈值
SHARPNESS_SCORE_FACTOR = 6.0             # 锐度评分参考 = 6 × 模糊阈值
NOISE_SCORE_FACTOR = 2.5                 # 噪声评分参考 = 2.5 × 噪声阈值
DOMINANCE_RATIO = 1.5                    # 多标签时“主导项”所需严重度领先倍数

# 拉普拉斯 MAD 噪声估计常数：median(|lap|) ≈ 0.6745 * sqrt(20) * sigma
_LAPLACIAN_MAD_FACTOR = 1.0 / (0.6745 * math.sqrt(20.0))
_MIN_IMAGE_SIDE = 3                      # 小于 3×3 无法做 3×3 拉普拉斯
# ksize=1 拉普拉斯核 [[0,1,0],[1,-4,1],[0,1,0]] 对 uint8 输入的最大 |响应| = 4*255 = 1020
_LAPLACIAN_MAX_ABS = 4 * 255


def _to_gray_bgr(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """校验输入并返回 (BGR uint8 三通道图, 灰度 uint8 图)。"""
    if not isinstance(image_bgr, np.ndarray):
        raise ValueError(f"image_bgr 必须是 numpy.ndarray，实际为 {type(image_bgr).__name__}")
    if image_bgr.size == 0:
        raise ValueError("图像为空（size == 0），无法进行质量分析")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"仅支持 uint8 图像，实际 dtype = {image_bgr.dtype}")
    if image_bgr.ndim == 2:
        gray = image_bgr
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        bgr = image_bgr
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 1:
        gray = image_bgr[:, :, 0]
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        raise ValueError(
            f"不支持的图像形状 {image_bgr.shape}；需要 (H,W)、(H,W,1)、(H,W,3) 或 (H,W,4)"
        )
    h, w = gray.shape[:2]
    if h < _MIN_IMAGE_SIDE or w < _MIN_IMAGE_SIDE:
        raise ValueError(f"图像尺寸过小（{w}×{h}），至少需要 {_MIN_IMAGE_SIDE}×{_MIN_IMAGE_SIDE}")
    return bgr, gray


def _median_abs_laplacian(lap16: np.ndarray) -> float:
    """对 CV_16S 的 3×3 Laplacian 响应取 ``|lap|`` 的中位数（整数直方图 + 前缀和）。

    与 ``np.median(np.abs(lap))`` 精确等价：``|lap| ∈ [0, 1020]`` 为整数，转成
    ``uint16`` 后用 ``cv2.calcHist``（1021 个 bin，区间 [0, 1021)）统计每个取值的
    出现次数，再对前缀和做二分定位两个中位位置（偶数个元素取中间两数的平均）。
    比 ``np.median``/``np.partition`` 与 ``np.bincount``（内部需 int64 转换）快
    （720×1160 整图约 1.4 ms vs 2.5 ms；避免排序/分区与 int→float 转换）。
    """
    n = lap16.size
    # |lap| ≤ 1020 且 laplace 响应此后不再使用：原地取绝对值并零拷贝视图为 uint16，
    # 与 np.abs(lap).astype(np.uint16) 数值完全一致，省去一次 1.6MB 分配+转换。
    np.abs(lap16, out=lap16)
    abs_u16 = lap16.view(np.uint16)
    hist = cv2.calcHist(
        [abs_u16], [0], None, [_LAPLACIAN_MAX_ABS + 1], [0, _LAPLACIAN_MAX_ABS + 1]
    ).ravel()
    cdf = np.cumsum(hist.astype(np.int64))
    k1 = (n - 1) // 2  # 0-based 下中位
    k2 = n // 2        # 0-based 上中位
    m1, m2 = np.searchsorted(cdf, (k1 + 1, k2 + 1))  # 累计数 > k 的最小取值
    return 0.5 * (float(m1) + float(m2))


def estimate_noise(gray: np.ndarray) -> float:
    """基于 Laplacian 残差 MAD 的鲁棒噪声 sigma 估计（见模块 docstring）。

    实现：``cv2.Laplacian(gray, CV_16S, ksize=1)`` → ``|lap|`` 中位数 → 乘 MAD 常数。
    """
    lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=1)
    return float(_median_abs_laplacian(lap) * _LAPLACIAN_MAD_FACTOR)


def analyze_quality(
    image_bgr: np.ndarray,
    *,
    dark_threshold: float | None = None,
    low_contrast_threshold: float | None = None,
    blur_threshold: float | None = None,
    noise_threshold: float | None = None,
) -> dict:
    """分析图像质量，返回契约 §3.4 规定的 dict。

    参数
    ----
    image_bgr : np.ndarray
        uint8 BGR 图像（兼容灰度/BGRA）。
    dark_threshold, low_contrast_threshold, blur_threshold, noise_threshold : float | None
        可选阈值覆盖；默认取 ``src.config.QUALITY_*``。

    返回键
    ------
    brightness, contrast, sharpness, noise : float
    is_dark, is_low_contrast, is_blurry, is_noisy : bool
    level : "normal" | "dark" | "low_contrast" | "blurry" | "noisy" | "mixed"
    issues : list[str]       中文短句（全部触发项）
    quality_score : float    0–1，1 最好（公式见模块 docstring）
    elapsed_ms : float
    """
    t0 = time.perf_counter()
    bgr, gray = _to_gray_bgr(image_bgr)

    # 阈值：默认来自 config，可被关键字参数覆盖
    dark_thr = float(config.QUALITY_DARK_BRIGHTNESS if dark_threshold is None else dark_threshold)
    contrast_thr = float(
        config.QUALITY_LOW_CONTRAST if low_contrast_threshold is None else low_contrast_threshold
    )
    blur_thr = float(config.QUALITY_BLUR_SHARPNESS if blur_threshold is None else blur_threshold)
    noise_thr = float(config.QUALITY_NOISE_SIGMA if noise_threshold is None else noise_threshold)
    for name, value in (
        ("dark_threshold", dark_thr),
        ("low_contrast_threshold", contrast_thr),
        ("blur_threshold", blur_thr),
        ("noise_threshold", noise_thr),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须为正的有限数，实际为 {value!r}")

    # ── 指标计算（高速等价路径，见模块 docstring「实现与性能」）──
    # brightness/contrast：一次 meanStdDev（uint8 输入，内部双精度累加）
    gray_mean, gray_std = cv2.meanStdDev(gray)
    brightness = float(gray_mean[0, 0])
    contrast = float(gray_std[0, 0])
    # 单次 CV_16S Laplacian：方差 = meanStdDev 标准差²；噪声 = |lap| 中位数 × MAD 常数
    lap = cv2.Laplacian(gray, cv2.CV_16S, ksize=1)
    _, lap_std = cv2.meanStdDev(lap)
    sharpness = float(lap_std[0, 0]) ** 2
    noise = float(_median_abs_laplacian(lap) * _LAPLACIAN_MAD_FACTOR)

    is_dark = brightness < dark_thr
    is_low_contrast = contrast < contrast_thr
    is_blurry = sharpness < blur_thr
    is_noisy = noise > noise_thr

    # ── issues 与严重度 ────────────────────────────────────
    issues: list[str] = []
    severities: dict[str, float] = {}
    if is_dark:
        issues.append(f"图像偏暗（平均亮度 {brightness:.1f} < {dark_thr:g}）")
        severities["dark"] = (dark_thr - brightness) / dark_thr
    if is_low_contrast:
        issues.append(f"对比度偏低（灰度标准差 {contrast:.1f} < {contrast_thr:g}）")
        if not is_dark:
            # 偏暗时低对比度是伴随现象，不参与 level 主导项竞争（见模块 docstring）
            severities["low_contrast"] = (contrast_thr - contrast) / contrast_thr
    if is_blurry:
        issues.append(f"图像偏模糊（Laplacian 方差 {sharpness:.1f} < {blur_thr:g}）")
        severities["blurry"] = (blur_thr - sharpness) / blur_thr
    if is_noisy:
        issues.append(f"噪声偏大（估计 sigma {noise:.1f} > {noise_thr:g}）")
        severities["noisy"] = min(1.0, (noise - noise_thr) / (2.0 * noise_thr))

    # ── 主导项 level ───────────────────────────────────────
    if not severities:
        level = "normal"
    elif len(severities) == 1:
        level = next(iter(severities))
    else:
        ranked = sorted(severities.items(), key=lambda kv: kv[1], reverse=True)
        (top_name, top_sev), (_, second_sev) = ranked[0], ranked[1]
        level = top_name if top_sev >= DOMINANCE_RATIO * second_sev else "mixed"

    # ── quality_score（0–1）────────────────────────────────
    brightness_score = 1.0 - min(1.0, abs(brightness - IDEAL_BRIGHTNESS) / IDEAL_BRIGHTNESS)
    contrast_score = min(1.0, contrast / (CONTRAST_SCORE_FACTOR * contrast_thr))
    sharpness_score = min(
        1.0, math.log1p(sharpness) / math.log1p(SHARPNESS_SCORE_FACTOR * blur_thr)
    )
    noise_score = 1.0 - min(1.0, noise / (NOISE_SCORE_FACTOR * noise_thr))
    quality_score = (
        SCORE_WEIGHTS["brightness"] * brightness_score
        + SCORE_WEIGHTS["contrast"] * contrast_score
        + SCORE_WEIGHTS["sharpness"] * sharpness_score
        + SCORE_WEIGHTS["noise"] * noise_score
    )
    quality_score = float(min(1.0, max(0.0, quality_score)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "noise": noise,
        "is_dark": bool(is_dark),
        "is_low_contrast": bool(is_low_contrast),
        "is_blurry": bool(is_blurry),
        "is_noisy": bool(is_noisy),
        "level": level,
        "issues": issues,
        "quality_score": quality_score,
        "elapsed_ms": float(elapsed_ms),
    }
