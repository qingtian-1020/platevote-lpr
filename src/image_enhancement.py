"""车牌图像增强（创新一：质量感知自适应增强；创新二对照：固定增强复现）。

两组入口
--------
- ``adaptive_enhance(image_bgr, quality=None)``：**质量感知自适应增强**。
  依据 ``image_quality.analyze_quality`` 的标签选择算子，顺序固定为
  **去噪 → Gamma → CLAHE → 非锐化**；原图质量正常时不做任何处理（像素不变）。
  返回 ``(增强后图像, info)``，info 含 before/after 质量与各算子参数，便于报告与复现。
- ``legacy_fixed_enhance(image_bgr)``：**精确复现**原仓库 demo 的 ``enhance_plate``
  （固定参数、不感知画质），作为 A/B 对照基线。逐像素等价于
  ``yolov11-lprnet-ccpd/inference/plate_recognition_pipeline_demo.py:147-156``。

自适应策略（质量标签 → 算子）
------------------------------
=============  =========================================================  ==========================
质量标签        算子                                                        关键参数
=============  =========================================================  ==========================
is_dark        Gamma 校正，目标灰度均值 110（最终约 110–125）              gamma ∈ [1.0, 4.0] 二分求解
is_low_contrast LAB 的 L 通道 CLAHE（clip=3.0 经 C3/C5 调参选定）          clipLimit=3.0, tile=8×8
is_noisy       轻度保边去噪（双边滤波，耗时可控）                          d=7, sigmaColor=45, sigmaSpace=45
is_blurry      非锐化掩模（限制强度避免过冲）                              amount=0.6, sigma=1.2
正常            不处理，原样返回（applied=False, methods=[]）               —
=============  =========================================================  ==========================

Gamma 求解：``out = 255 * (in/255)^(1/gamma)``（gamma>1 提亮）。对候选 gamma 用
256 项 LUT 与各通道直方图快速估算变换后的灰度均值（0.114B+0.587G+0.299R），
在 [1.0, 4.0] 上二分 18 次逼近目标亮度 110；接近全黑的图在 gamma=4.0 处截断。
Gamma 在去噪之后、CLAHE 之前执行；各算子均为逐像素/局部操作，不改变尺寸与长宽比。
目标亮度取 110 而非 115：Gamma 之后若还触发 CLAHE，亮度会再抬升到 ~115–125（实测
C3 夜间车牌中位亮度 115、合成暗图 120），落在 110–120 目标区间附近。
CLAHE clip=3.0（tile 8×8）为真实数据调参结果：clip 2.0→3.0 使 C3 夜间图增强后
"normal" 13→17/28、C5 模糊图 5→14/28；再升到 4.0 收益递减且噪声/过增强风险上升，
详见 ``docs/innovation_spec.md`` 的调参记录。

耗时（2026-12 提速后实测，440×140 单张，见 ``docs/innovation_spec.md`` §9）：
- 正常图（pipeline 传入 quality、无算子）：约 0.05 ms；
- 仅 CLAHE / 非锐化 / 两者（如 C5 模糊+低对比，含增强后质量分析）：约 1.0–1.4 ms；
- 暗光（Gamma 二分 + CLAHE + 非锐化，如 C3 夜间，含增强后质量分析）：约 1.5–1.9 ms；
- dev 280 张裁剪图均值（传 quality）：约 0.5 ms。
提速点：Gamma 求解改为**只统计一次各通道直方图**（旧实现每轮二分都重新 bincount，
C3 暗图单张约 11 ms → 1.7 ms），二分结果与旧实现逐位一致（输出像素不变）；
CLAHE 用 ``extractChannel/insertChannel`` 原地替换 L 通道（像素与 split/merge 完全一致）；
未触发任何算子时不再预先复制图像。
仅在 ``is_noisy`` 时使用双边滤波（~1 ms 级），不使用 fastNlMeans 重操作。
``legacy_fixed_enhance`` 含 fastNlMeansDenoisingColored，440×140 约 100 ms，仅用于对照实验。

输入约定：图像必须为 ``np.ndarray``、uint8、H×W×3 的 BGR 图且尺寸非空；否则抛 ``ValueError``。
输出与输入同尺寸、同 dtype、BGR 三通道。

阶段六取舍说明：E4 消融显示关闭图像增强后整牌准确率不降反升且延迟更低（自适应增强
会调用两次质量分析并增加 CLAHE/非锐化/Gamma 成本），因此 A/B 版在 pipeline 构造时
显式 ``enable_enhancement=False, enhancement_mode="none"``，也不会触发 LPRNet 的 TTA
双候选；C 版保留本模块完整能力。原始 ``legacy_fixed_enhance`` 仅用于对照实验。
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from src.image_quality import analyze_quality

__all__ = [
    "adaptive_enhance",
    "legacy_fixed_enhance",
    "gamma_correct",
    "clahe_enhance",
    "unsharp_mask",
    "denoise_image",
    "ADAPTIVE_TARGET_BRIGHTNESS",
    "ADAPTIVE_GAMMA_RANGE",
    "ADAPTIVE_CLAHE_CLIP",
    "ADAPTIVE_CLAHE_TILE",
    "ADAPTIVE_UNSHARP_AMOUNT",
    "ADAPTIVE_UNSHARP_SIGMA",
]

# ── 自适应增强超参数（集中在此，便于报告披露与实验复核）──────────
ADAPTIVE_TARGET_BRIGHTNESS = 110.0       # Gamma 目标亮度（CLAHE 后最终约 110–125；实测见 docs/innovation_spec.md）
ADAPTIVE_GAMMA_RANGE = (1.0, 4.0)        # Gamma 搜索范围；上限防止近全黑图过度放大
ADAPTIVE_CLAHE_CLIP = 3.0                # CLAHE 对比度限制（2.0→3.0 经 C3/C5 调参选定）
ADAPTIVE_CLAHE_TILE = (8, 8)             # CLAHE 网格（车牌 440×140，8×8 局部块更细）
ADAPTIVE_UNSHARP_AMOUNT = 0.6            # 非锐化强度（参考原 demo 的 0.6 负权重，避免过冲）
ADAPTIVE_UNSHARP_SIGMA = 1.2             # 非锐化高斯 sigma
ADAPTIVE_DENOISE_STRENGTH = "mild"       # 自适应路径只做轻度去噪（控制耗时）

# ── 去噪强度档位（denoise_image）────────────────────────────
_DENOISE_PRESETS = {
    # 轻度：双边滤波（保边、快），用于自适应路径
    # 注：d=7/σ=45 实测对合成强噪声（σ=30/通道）可把噪声估计 20.2→11.3、恢复 normal；
    # 真实数据中 is_noisy 未触发（P1/P2/C3/C5 均无），故该档位不影响实拍图。
    "mild": {"method": "bilateral", "d": 7, "sigma_color": 45.0, "sigma_space": 45.0},
    # 中度/强度：fastNlMeans 小/标准参数（较慢，供显式调用或消融实验）
    "medium": {
        "method": "fastNlMeans",
        "h": 4.0,
        "h_color": 4.0,
        "template_window": 7,
        "search_window": 15,
    },
    "strong": {
        "method": "fastNlMeans",
        "h": 6.0,
        "h_color": 6.0,
        "template_window": 7,
        "search_window": 21,
    },
}

# 灰度权重（与 OpenCV BGR2GRAY 一致）
_GRAY_WEIGHTS_BGR = (0.114, 0.587, 0.299)


def _require_bgr(image_bgr: np.ndarray, func_name: str) -> None:
    """校验增强入口的图像输入：非空 uint8 BGR 三通道。"""
    if not isinstance(image_bgr, np.ndarray):
        raise ValueError(f"{func_name}: image_bgr 必须是 numpy.ndarray，实际为 {type(image_bgr).__name__}")
    if image_bgr.size == 0:
        raise ValueError(f"{func_name}: 图像为空（size == 0）")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"{func_name}: 仅支持 uint8 图像，实际 dtype = {image_bgr.dtype}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"{func_name}: 需要 H×W×3 的 BGR 图像，实际形状 {image_bgr.shape}")
    if image_bgr.shape[0] < 1 or image_bgr.shape[1] < 1:
        raise ValueError(f"{func_name}: 图像尺寸非法 {image_bgr.shape}")


def _as_positive_float(value, name: str) -> float:
    """把标量转成有限正浮点数，非法则抛 ValueError。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须为正数，不能是 bool")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须为正数，实际为 {value!r}") from exc
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} 必须为正的有限数，实际为 {value!r}")
    return v


def _is_identity(gamma: float) -> bool:
    return abs(gamma - 1.0) < 1e-9


def _gamma_lut(gamma: float) -> np.ndarray:
    """构造 256 项 Gamma LUT（uint8）。gamma>1 提亮，gamma=1 为恒等映射。"""
    idx = np.arange(256, dtype=np.float64) / 255.0
    values = 255.0 * np.power(idx, 1.0 / gamma)
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def gamma_correct(image: np.ndarray, gamma: float) -> np.ndarray:
    """Gamma 校正：``out = 255 * (in/255)^(1/gamma)``；gamma>1 提亮，gamma=1 原样返回。"""
    _require_bgr(image, "gamma_correct")
    g = _as_positive_float(gamma, "gamma")
    if g > 10.0:
        raise ValueError(f"gamma 过大（{g}），超出合理范围 (0, 10]")
    if _is_identity(g):
        return image.copy()
    return cv2.LUT(image, _gamma_lut(g))


def clahe_enhance(
    image: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8)
) -> np.ndarray:
    """LAB 空间仅对 L 通道做 CLAHE（限制对比度自适应直方图均衡），保持色度 a/b 不变。"""
    _require_bgr(image, "clahe_enhance")
    clip = _as_positive_float(clip_limit, "clip_limit")
    if clip > 40.0:
        raise ValueError(f"clip_limit 过大（{clip}），超出合理范围 (0, 40]")
    if not isinstance(tile_grid, (tuple, list)) or len(tile_grid) != 2:
        raise ValueError(f"tile_grid 需为长度为 2 的 (列数, 行数)，实际为 {tile_grid!r}")
    tiles: list[int] = []
    for v in tile_grid:
        if isinstance(v, bool):
            raise ValueError(f"tile_grid 元素必须为正整数，实际为 {tile_grid!r}")
        try:
            fv = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"tile_grid 元素必须为正整数，实际为 {tile_grid!r}") from exc
        if not math.isfinite(fv) or fv < 1 or abs(fv - round(fv)) > 1e-9:
            raise ValueError(f"tile_grid 元素必须为正整数，实际为 {tile_grid!r}")
        tiles.append(int(round(fv)))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles[0], tiles[1]))
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    # 原地取/写 L 通道（比 split/merge 少两次整图拷贝；像素结果逐位一致，见单测）
    l_ch = cv2.extractChannel(lab, 0)
    l_eq = clahe.apply(l_ch)
    cv2.insertChannel(l_eq, lab, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def unsharp_mask(image: np.ndarray, amount: float = 0.6, sigma: float = 1.2) -> np.ndarray:
    """非锐化掩模：``out = (1+amount)*img - amount*GaussianBlur(img, sigma)``，uint8 饱和截断。

    amount 限制在 [0, 2]，默认 0.6（与原 demo 的 0.6 负权重同量级），避免高反差边缘过冲。
    """
    _require_bgr(image, "unsharp_mask")
    if isinstance(amount, bool):
        raise ValueError("amount 必须为 [0, 2] 内的数，不能是 bool")
    try:
        amt = float(amount)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"amount 必须为 [0, 2] 内的数，实际为 {amount!r}") from exc
    if not math.isfinite(amt) or amt < 0.0 or amt > 2.0:
        raise ValueError(f"amount 必须在 [0, 2] 内，实际为 {amount!r}")
    sig = _as_positive_float(sigma, "sigma")
    if sig > 10.0:
        raise ValueError(f"sigma 过大（{sig}），超出合理范围 (0, 10]")
    if amt == 0.0:
        return image.copy()
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX=sig)
    return cv2.addWeighted(image, 1.0 + amt, blur, -amt, 0)


def denoise_image(image: np.ndarray, strength: str = "mild") -> np.ndarray:
    """保边去噪。strength ∈ {"mild","medium","strong"}。

    - mild：双边滤波（d=7, sigmaColor=45, sigmaSpace=45），快速，自适应路径使用；
    - medium / strong：fastNlMeansDenoisingColored（h=hColor=4 / 6），较慢，供显式调用。
    """
    _require_bgr(image, "denoise_image")
    if not isinstance(strength, str) or strength not in _DENOISE_PRESETS:
        raise ValueError(
            f"strength 必须是 {sorted(_DENOISE_PRESETS)} 之一，实际为 {strength!r}"
        )
    preset = _DENOISE_PRESETS[strength]
    if preset["method"] == "bilateral":
        return cv2.bilateralFilter(
            image, d=preset["d"], sigmaColor=preset["sigma_color"], sigmaSpace=preset["sigma_space"]
        )
    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=preset["h"],
        hColor=preset["h_color"],
        templateWindowSize=preset["template_window"],
        searchWindowSize=preset["search_window"],
    )


def _channel_histograms(image: np.ndarray) -> tuple[list[np.ndarray], float]:
    """统计 B/G/R 三通道的 256 级直方图，返回 ``(hists, 像素数 n)``。

    超大图（> 4M 像素，如直接传入整帧 24MP 原图）按步长降采样后统计，避免
    ``np.bincount`` 分配与像素数同量级的内存；车牌图（440×140 ≈ 6 万像素）走全量精确计算。
    直方图只统计一次，任意候选 LUT 下的加权灰度均值都可由 ``dot(hist_c, lut)/n`` 直接得到，
    这是 Gamma 二分从 ~7 ms 降到 ~0.5 ms 的关键（旧实现每轮二分重复统计 3 次直方图）。
    """
    pixels = image.shape[0] * image.shape[1]
    if pixels > 4_000_000:
        step = int(math.ceil(math.sqrt(pixels / 4_000_000.0)))
        image = image[::step, ::step]
        pixels = image.shape[0] * image.shape[1]
    hists = [np.bincount(image[:, :, c].reshape(-1), minlength=256) for c in range(3)]
    return hists, float(pixels)


def _estimate_brightness_after_lut(image: np.ndarray, lut: np.ndarray) -> float:
    """用各通道直方图快速估算经 LUT 变换后的灰度均值（与 analyze_quality 的 brightness 同口径）。

    等价于 ``0.114*mean(B') + 0.587*mean(G') + 0.299*mean(R')``；保留本函数便于单独调用/对拍，
    ``solve_gamma_for_brightness`` 内部对同一张图只统计一次直方图。
    """
    hists, n = _channel_histograms(image)
    return sum(
        w * (float(np.dot(hist, lut)) / n) for w, hist in zip(_GRAY_WEIGHTS_BGR, hists)
    )


def solve_gamma_for_brightness(
    image: np.ndarray, target_brightness: float = ADAPTIVE_TARGET_BRIGHTNESS
) -> float:
    """求使变换后灰度均值最接近 ``target_brightness`` 的 gamma（二分，范围 [1.0, 4.0]）。

    若当前亮度已不低于目标 → 返回 1.0；若 gamma=4.0 仍达不到目标（接近全黑）→ 返回 4.0。
    实现：直方图只统计一次，每轮二分只需 3 次 256 维点积 + 一次 LUT 生成；二分次数与
    判定顺序同旧实现，结果与旧实现逐位一致（见单测与 ``docs/innovation_spec.md`` §9）。
    """
    _require_bgr(image, "solve_gamma_for_brightness")
    target = _as_positive_float(target_brightness, "target_brightness")
    hists, n = _channel_histograms(image)

    def brightness(lut: np.ndarray) -> float:
        return sum(
            w * (float(np.dot(hist, lut)) / n) for w, hist in zip(_GRAY_WEIGHTS_BGR, hists)
        )

    lo, hi = ADAPTIVE_GAMMA_RANGE
    if brightness(_gamma_lut(1.0)) >= target:
        return 1.0
    if brightness(_gamma_lut(hi)) <= target:
        return float(hi)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if brightness(_gamma_lut(mid)) < target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def adaptive_enhance(
    image_bgr: np.ndarray, quality: dict | None = None
) -> tuple[np.ndarray, dict]:
    """质量感知自适应增强（创新一）。

    参数
    ----
    image_bgr : np.ndarray
        uint8 BGR 图像（440×140 车牌图或任意 BGR 图）。
    quality : dict | None
        ``analyze_quality`` 的结果；为 None 或缺少任一 ``is_*`` 标签时内部重新分析。

    返回
    ----
    (enhanced_bgr, info)
    info 键：``mode``（"adaptive"）、``applied``、``methods``（按执行顺序，取自
    ["denoise","gamma","clahe","unsharp"]）、``params``、``before_quality``、
    ``after_quality``、``elapsed_ms``、``note``。

    处理顺序固定为 去噪 → Gamma → CLAHE → 非锐化；未触发任何标签时原样返回（像素不变，
    applied=False，methods=[]）。
    """
    t0 = time.perf_counter()
    _require_bgr(image_bgr, "adaptive_enhance")

    flags = ("is_dark", "is_low_contrast", "is_blurry", "is_noisy")
    if isinstance(quality, dict) and all(k in quality for k in flags):
        before = quality
        if "quality_score" not in before:
            before = analyze_quality(image_bgr)
    else:
        before = analyze_quality(image_bgr)

    out = image_bgr  # 不预先复制：仅触发算子时才生成新数组，正常图在下方 else 分支 copy
    methods: list[str] = []
    params: dict = {}

    # 1) 去噪（轻度，保边）
    if before.get("is_noisy"):
        out = denoise_image(out, ADAPTIVE_DENOISE_STRENGTH)
        methods.append("denoise")
        params["denoise"] = dict(_DENOISE_PRESETS[ADAPTIVE_DENOISE_STRENGTH], strength=ADAPTIVE_DENOISE_STRENGTH)

    # 2) 暗光 → Gamma（目标亮度 110；若随后 CLAHE，最终约 110–125）
    if before.get("is_dark"):
        gamma = solve_gamma_for_brightness(out, ADAPTIVE_TARGET_BRIGHTNESS)
        if not _is_identity(gamma):
            out = gamma_correct(out, gamma)
            methods.append("gamma")
            params["gamma"] = round(float(gamma), 3)
            params["target_brightness"] = ADAPTIVE_TARGET_BRIGHTNESS

    # 3) 低对比度 → CLAHE（LAB L 通道）
    if before.get("is_low_contrast"):
        out = clahe_enhance(out, clip_limit=ADAPTIVE_CLAHE_CLIP, tile_grid=ADAPTIVE_CLAHE_TILE)
        methods.append("clahe")
        params["clahe"] = {
            "clip_limit": ADAPTIVE_CLAHE_CLIP,
            "tile_grid": list(ADAPTIVE_CLAHE_TILE),
        }

    # 4) 轻微模糊 → 非锐化掩模
    if before.get("is_blurry"):
        out = unsharp_mask(out, amount=ADAPTIVE_UNSHARP_AMOUNT, sigma=ADAPTIVE_UNSHARP_SIGMA)
        methods.append("unsharp")
        params["unsharp"] = {"amount": ADAPTIVE_UNSHARP_AMOUNT, "sigma": ADAPTIVE_UNSHARP_SIGMA}

    applied = bool(methods)
    if applied:
        after = analyze_quality(out)
        desc = []
        if "denoise" in methods:
            desc.append("轻度去噪（双边滤波）")
        if "gamma" in methods:
            desc.append(f"Gamma 校正（γ={params['gamma']:.2f}，目标亮度 {ADAPTIVE_TARGET_BRIGHTNESS:g}）")
        if "clahe" in methods:
            desc.append(
                f"CLAHE（clip={ADAPTIVE_CLAHE_CLIP:g}，tile={ADAPTIVE_CLAHE_TILE[0]}×{ADAPTIVE_CLAHE_TILE[1]}）"
            )
        if "unsharp" in methods:
            desc.append(
                f"非锐化掩模（amount={ADAPTIVE_UNSHARP_AMOUNT:g}，σ={ADAPTIVE_UNSHARP_SIGMA:g}）"
            )
        note = (
            f"按质量标签执行：{' → '.join(desc)}；"
            f"增强后亮度 {after['brightness']:.1f}、对比度 {after['contrast']:.1f}、"
            f"拉普拉斯方差 {after['sharpness']:.1f}、噪声 σ {after['noise']:.1f}"
        )
    else:
        # 未触发任何标签：不处理，像素不变；after_quality 与 before 相同
        out = image_bgr.copy()
        after = dict(before)
        note = "原图质量正常，未做增强（原样返回，像素不变）"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "mode": "adaptive",
        "applied": applied,
        "methods": methods,
        "params": params,
        "before_quality": before,
        "after_quality": after,
        "elapsed_ms": float(elapsed_ms),
        "note": note,
    }
    return out, info


def legacy_fixed_enhance(image_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """精确复现原仓库 demo 的固定增强 ``enhance_plate``（对照基线，创新二）。

    逐像素等价于 ``yolov11-lprnet-ccpd/inference/plate_recognition_pipeline_demo.py:147-156``：
    ``fastNlMeansDenoisingColored(img, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21)``
    → LAB 的 L 通道 CLAHE(clipLimit=2.0, tileGridSize=(4,4)) → ``GaussianBlur(enhanced, (0,0), sigmaX=1.5)``
    → ``addWeighted(enhanced, 1.6, blur, -0.6, 0)``。

    不读取质量标签、所有图都执行；固定参数对正常图可能造成过增强/过平滑。返回 info 同
    ``adaptive_enhance``，其中 ``mode="legacy_fixed"``、``applied=True``。
    """
    t0 = time.perf_counter()
    _require_bgr(image_bgr, "legacy_fixed_enhance")
    before = analyze_quality(image_bgr)

    # ↓↓↓ 以下 5 行与原 demo enhance_plate 一一对应（勿改参数/顺序，单测做逐像素比对）↓↓↓
    denoised = cv2.fastNlMeansDenoisingColored(
        image_bgr, None, h=6, hColor=6, templateWindowSize=7, searchWindowSize=21
    )
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.5)
    out = cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)
    # ↑↑↑ 以上与原 demo 一一对应 ↑↑↑

    after = analyze_quality(out)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "mode": "legacy_fixed",
        "applied": True,
        "methods": ["denoise", "clahe", "unsharp"],
        "params": {
            "denoise": {
                "method": "fastNlMeans",
                "h": 6,
                "h_color": 6,
                "template_window": 7,
                "search_window": 21,
            },
            "clahe": {"clip_limit": 2.0, "tile_grid": [4, 4]},
            "unsharp": {"weight_src": 1.6, "weight_blur": -0.6, "sigma": 1.5},
        },
        "before_quality": before,
        "after_quality": after,
        "elapsed_ms": float(elapsed_ms),
        "note": (
            "复现原仓库 enhance_plate 固定增强（不感知质量）：fastNlMeans(h=6,hColor=6,7,21) → "
            "LAB CLAHE(2.0, 4×4) → 非锐化(1.6·src - 0.6·GaussianBlur σ=1.5)"
        ),
    }
    return out, info
