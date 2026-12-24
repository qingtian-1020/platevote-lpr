"""检测框/角点校验、整牌可信度评分与三态状态机（创新三：可信校验与人工复核分流）。

本模块把「检测质量 + 识别置信度 + 格式合法性 + 原图质量 + 地区支持性」统一成一个
可解释的三态结论（绿/黄/红）与 0–1 可信度评分，供 GUI 状态徽章、历史记录与实验统计使用。

状态机（与契约 §2 一致）
------------------------
- ``failed``（红，level="red"）：无检测框 / 无有效车牌文本（``plate_text`` 规范化后不含任何
  字母、数字或汉字）/ 检测框坐标无效。``issues`` 给出硬问题原因。
- ``warning``（黄，level="yellow"）：地区不支持（港澳/外国/特殊车牌）；或格式非法
  （含"非绿牌 8 位字符"，见下）；或 ``trust_score < TRUST_SUCCESS_MIN``；
  或 ``confidence < RECOG_WARN_MIN``；或 ``detection_confidence < DET_WARN_MIN``；
  或检测框/角点异常；或**矫正车牌**画质预警；或存在低置信度字符；或缺少识别/检测置信度
  （按 0 计入）。
- ``success``（绿，level="green"）：以上均不触发。

原车图画质（``quality``）与 8 位新能源规则（2026-12 修订）
----------------------------------------------------------
- **原车图 ``quality`` 仅作非触发提示**：其 ``issues`` 仍写入 ``warnings``（前缀"原车图画质："），
  ``quality_score`` 仍按 0.10 权重计入 ``trust_score``，但**不单独触发黄灯**——原车图模糊/偏暗
  但矫正后车牌清晰、识别高可信时仍可 ``success``（例如 C1 车辆图中 6 张仅因原车图画质被标黄，
  修订后恢复绿灯）。**矫正车牌** ``plate_quality`` 的 issues 仍触发 warning（直接作用于识别输入）。
- **8 位新能源号牌必须有绿色证据**：中国大陆 8 位文本仅在车牌颜色判定为绿色新能源牌
  （``classify_plate_color(plate_bgr)["color"] == "green"``）时才视为格式合法；非绿牌 8 位
  （蓝/黄/白/黑/未知，或未提供车牌图）按格式不符处理：``format_valid=False``、
  ``format_score=0.0``、warning ``车牌格式校验未通过：8 位新能源号牌仅接受绿色新能源车牌…``。
  依据：dev 中 8 位真牌全部是绿色新能源牌（P2），非绿 8 位均为误识别（如蓝牌 ``皖LJ9979F``）；
  C7 的 ``皖AD00008`` 实际是绿色新能源牌（图片确为绿牌"闽A·D00008"，GT 为标注噪声），
  颜色无法也不应拦截，详见 ``docs/innovation_spec.md`` §9。
- **阈值比较容差**：所有 ``< 阈值`` 比较统一用 ``< 阈值 - _THRESHOLD_EPS``，``_THRESHOLD_EPS = 1e-6``；
  恰好落在阈值上（含浮点误差级 ``0.7999999999999999``）视为达到阈值 → ``0.80`` 边界为 ``success``。

**阶段六低延迟配置下 behavior 变化（答辩常问）**
- A/B 版关闭原图/车牌质量分析，``quality=None`` / ``plate_quality=None``；本模块按
  ``quality_score = 0.7`` 默认值计入（并在 warnings 说明），不因缺少质量字段判 failed；
  ``plate_quality`` 预警也不触发。因此 success 自动放行率会从质量开启时的约 26.0%
  升到 B 约 66.75% / A 约 67.0%，错误自动放行率从 6.45% 升到 B 8.71% / A 9.54%。
  这不代表质量门失效，而是 B/A 明确关闭质量分析后的统计口径变化；A/B/C 仍共用同一
  格式/地区/可信度评分逻辑，C 保留完整质量预警。
- 阶段六没有修改 CTC 解码、地区判定、8 位新能源颜色规则与三态状态机；关闭功能只在
  ``src/phase6_profiles.py`` 的扫描/重试/增强/质量/几何钩子中发生，逐图差异见
  ``results/reports/phase6_accuracy_comparison.json``。

**重要：格式合法 ≠ 识别正确。** LPRNet 可能把一块外国车牌"硬识别"成合法的中国大陆格式；
``trust_score`` 是启发式可信度评分，不是校准概率；``success`` 仅表示"通过了格式与分数校验"，
不构成"识别正确"的保证。多地区模型接入后，仅当调用方传入 ``intl_supported=True``
（即 pipeline 本轮实际走了非大陆识别分支）时，港澳/外国车牌才按受支持地区校验
（外国车牌按 A–Z/0–9、3–12 位通用字符规则）；特殊车牌与 ``intl_supported=False``
的旧调用仍为 ``warning + region_supported=False + needs_review=True``。

``trust_score`` 公式（契约 §2）
-------------------------------
默认（``source_mode="detected"``，车辆图经 YOLO 检测）::

    trust_score = 0.60*recognition_score + 0.20*detection_confidence
                + 0.10*format_score + 0.10*quality_score

裁剪图直通（``source_mode="crop_passthrough"``，跳过检测，无检测置信度分量）：
去掉 0.20 后其余三项等比重归一::

    trust_score = 0.75*recognition_score + 0.125*format_score + 0.125*quality_score

直通模式不校验检测信息、不报"缺少检测置信度"预警，只追加一条说明性 warning（不触发黄灯）。

- ``recognition_score``：识别置信度（字符帧级 softmax 最大概率均值）；缺省时若给了
  ``char_scores`` 则取其均值，否则按 0 计入并在 ``warnings`` 说明。
- ``detection_confidence``：YOLO 检测框置信度；缺省按 0 计入并在 ``warnings`` 说明。
- ``format_score``：``region_supported=False``（地区不支持/未知/特殊车牌）→ 0.4；
  否则格式合法 → 1.0，格式非法 → 0.0。
  （实现顺序：先判地区不支持 → 0.4；再判格式。这样港澳/外国即使"格式符合当地规则"也只得 0.4。）
- ``quality_score``：``quality.get("quality_score", 0.7)``（原车图质量分，0–1）；
  未提供质量分析时按默认 0.7 并在 ``warnings`` 说明（非阻塞提示，不单独触发黄灯）。

所有分数分量截断到 [0,1]；结果 ``trust_score`` 截断到 [0,1]，不四舍五入（展示层自行格式化）。

检测/角点几何阈值（本模块顶部常量，启发式，非 config 项）
---------------------------------------------------------
- ``MIN_BBOX_AREA_RATIO = 0.001``（框面积占原图 < 0.1% → 过小/过远）
- ``MAX_BBOX_AREA_RATIO = 0.85``（> 85% → 疑似误检）
- 长宽比预警（软）：有有效四角点时用**四角点四边形**的长宽比（长边/短边，正常车牌约 2.0–4.5）；
  缺少/无效/过小四角点时回退到轴对齐检测框的宽高比。范围分别为
  ``QUAD_ASPECT_RANGE = (1.2, 9.0)``（四边形）与 ``BBOX_ASPECT_RANGE = (1.0, 9.0)``（回退）。
  倾斜车牌（如 C2）的轴对齐框可能接近正方形（宽高比 < 1），用四边形长宽比可避免误报。
- ``KEYPOINT_MIN_POLY_AREA_RATIO = 0.0005``（四角点多边形面积占原图 < 0.05% → 退化）
- ``KEYPOINT_MIN_POLY_TO_BBOX = 0.25``（多边形面积 / 检测框面积 < 25% → 角点共线/退化；
  取 0.25 而非 0.35：倾斜约 30°–35° 的合法角点四边形约为轴对齐框的 30%–35%，0.35 会误报 C2 的
  v052(33%)、v055(30%)、v095(32%)；真异常 v074(10%)、v083(4%)、v087(13%) 仍被检出）
- ``KEYPOINT_BORDER_MARGIN = 0.05``（角点允许超出图像 5% 的容差）
- ``CHAR_LOW_CONF = 0.50``（单字符置信度低于该值 → 低置信度字符预警）
- 几何检查中"明显超界"容差为图像边长的 1%，1% 内越界仅告警。

接口约定
--------
- ``validate_plate`` 额外接受两个可选关键字参数（契约签名的向后兼容扩展，不传不影响）：
  ``plate_quality``（矫正后车牌质量分析，仅用于画质预警）、``image_shape``（图像 (H,W)，
  也可放在 ``detection["image_shape"]`` 或 ``detection["shape"]`` 中）。
- ``region`` 参数：当 ``hint`` 为 None/"auto" 且 ``region`` 取 hongkong/macau/foreign/hk_macau
  时作为地区提示；默认 ``"mainland"`` 视为**自动判定**（按文本规则判地区）；如需强制按中国大陆
  处理请显式传 ``hint="mainland"``。
- ``plate_bgr`` 仅用于颜色分类（类别标签），其缺失**不**单独判 failed（真实流程中"无车牌图"
  必然伴随空文本/无检测框，已由这两条覆盖）。
"""

from __future__ import annotations

import math

import numpy as np

from src.config import (
    CROP_PASSTHROUGH_TRUST_WEIGHTS,
    DET_LOW_CONF,
    DET_WARN_MIN,
    RECOG_WARN_MIN,
    TRUST_REVIEW_MIN,
    TRUST_SUCCESS_MIN,
)
from src.plate_region import (
    assess_plate_style,
    build_auto_region_result,
    classify_plate_color,
    classify_region,
    evaluate_auto_region,
    find_illegal_chars,
    normalize_text,
    validate_region_format,
)

__all__ = [
    "validate_detection",
    "validate_plate",
    "compare_correction",
    "MIN_BBOX_AREA_RATIO",
    "MAX_BBOX_AREA_RATIO",
    "BBOX_ASPECT_RANGE",
    "KEYPOINT_MIN_POLY_AREA_RATIO",
    "KEYPOINT_MIN_POLY_TO_BBOX",
    "QUAD_ASPECT_RANGE",
    "KEYPOINT_BORDER_MARGIN",
    "CHAR_LOW_CONF",
]

# ── 可信度权重（契约 §2 固定）────────────────────────────────
TRUST_WEIGHTS = {
    "recognition": 0.60,
    "detection": 0.20,
    "format": 0.10,
    "quality": 0.10,
}
FORMAT_SCORE_VALID = 1.0
FORMAT_SCORE_UNSUPPORTED = 0.4
FORMAT_SCORE_INVALID = 0.0
DEFAULT_QUALITY_SCORE = 0.7

# ── 检测框 / 角点几何启发式阈值（见模块 docstring）────────────
MIN_BBOX_AREA_RATIO = 0.001        # 检测框面积 / 图像面积 下限
MAX_BBOX_AREA_RATIO = 0.85         # 检测框面积 / 图像面积 上限
BBOX_ASPECT_RANGE = (1.0, 9.0)     # 检测框宽高比合理范围（回退口径）
QUAD_ASPECT_RANGE = (1.2, 9.0)     # 四角点四边形长宽比合理范围（主口径）
QUAD_MIN_EDGE_PX = 12.0            # 四边形短边至少 12px 才用四边形长宽比判异常
KEYPOINT_MIN_POLY_AREA_RATIO = 0.0005   # 四角点多边形面积 / 图像面积 下限
KEYPOINT_MIN_POLY_TO_BBOX = 0.25   # 四角点多边形面积 / 检测框面积 下限
KEYPOINT_BORDER_MARGIN = 0.05      # 角点允许超出图像边界的比例容差
BBOX_OVERFLOW_TOLERANCE = 0.01     # 检测框允许的轻微越界比例（超过则判"明显超界"）
CHAR_LOW_CONF = 0.50               # 单字符置信度预警阈值
MAX_LOW_CHAR_WARNINGS = 3          # 低置信度字符最多逐条列出个数
# 阈值比较容差：避免 0.6*0.85+0.2*0.5+0.1*1+0.1*0.9 这类浮点结果 0.7999999999999999
# 被误判为"低于 0.80"；所有 < 阈值 的比较统一用 `< 阈值 - _THRESHOLD_EPS`。
# 取 1e-6：覆盖浮点累加误差（~1e-16），只对"恰好落在阈值上"的结果生效——
# 0.7999999999999999 视为 0.80（success），而 0.799（差 1e-3）仍判低于阈值。
_THRESHOLD_EPS = 1e-6

_STATUS_TO_LEVEL = {"success": "green", "warning": "yellow", "failed": "red"}
_SUPPORTED_REGIONS = ("mainland", "hongkong", "macau", "foreign", "hk_macau")


# ──────────────────────────────────────────────────────────────
# 通用小工具
# ──────────────────────────────────────────────────────────────
def _polygon_area(points: np.ndarray) -> float:
    """鞋带公式计算四边形面积（points: (4,2)）。"""
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _parse_image_shape(image_shape) -> tuple[int, int] | None:
    """解析图像形状为 (H, W)；None 返回 None；非法抛 ValueError。"""
    if image_shape is None:
        return None
    try:
        vals = [float(v) for v in list(image_shape)[:2]]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image_shape 应为 (H, W)，实际为 {image_shape!r}") from exc
    if len(vals) < 2 or any((not math.isfinite(v)) or v <= 0 for v in vals):
        raise ValueError(f"image_shape 应为两个正数 (H, W)，实际为 {image_shape!r}")
    return int(round(vals[0])), int(round(vals[1]))


def _sanitize_confidence(value) -> float | None:
    """把置信度转成 [0,1] 浮点；非数值/NaN/bool 返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return float(min(1.0, max(0.0, v)))


def _confidence_warnings(conf: float) -> list[str]:
    """按 DET_WARN_MIN / DET_LOW_CONF 生成检测置信度预警。"""
    if conf < DET_WARN_MIN - _THRESHOLD_EPS:
        return [f"检测置信度低（{conf:.2f} < 预警阈值 {DET_WARN_MIN:.2f}），检测结果可能不可靠"]
    if conf < DET_LOW_CONF - _THRESHOLD_EPS:
        return [f"检测置信度偏低（{conf:.2f} < {DET_LOW_CONF:.2f}），建议复核"]
    return []


def _bbox_usable(bbox) -> tuple[bool, np.ndarray | None]:
    """判断 bbox 是否为可用坐标（长度 4、有限、宽高为正）。"""
    if bbox is None:
        return False, None
    try:
        arr = np.asarray(bbox, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return False, None
    if arr.size != 4 or not np.all(np.isfinite(arr)):
        return False, None
    x1, y1, x2, y2 = (float(v) for v in arr)
    if x2 <= x1 or y2 <= y1:
        return False, None
    return True, arr


def _clamp01(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


# ──────────────────────────────────────────────────────────────
# 检测框 / 角点校验
# ──────────────────────────────────────────────────────────────
def validate_detection(bbox, keypoints, image_shape, detection_confidence) -> dict:
    """校验检测框、四角点与检测置信度。

    返回 ``{"ok": bool, "issues": [...], "warnings": [...]}``：
    - ``issues``：结构性硬问题（bbox 缺失/无效、宽高非正、面积过小/过大、明显超界、
      角点格式无效/退化）→ ``ok=False``；
    - ``warnings``：软预警（长宽比异常、轻微越界、角点缺失/越界、置信度偏低）→ 不影响 ``ok``。

    ``image_shape=None`` 时跳过依赖图像尺寸的检查；非法 ``image_shape`` 抛 ``ValueError``。
    在 ``validate_plate`` 中，``issues`` 会降级为软预警（检测框/角点异常 → 黄灯），
    因为流程仍可能通过回退角点完成识别。
    """
    issues: list[str] = []
    warnings: list[str] = []
    shape = _parse_image_shape(image_shape)
    img_h, img_w = shape if shape is not None else (None, None)

    # ── 1) 检测框 ──────────────────────────────────────────
    bbox_area = 0.0
    bbox_aspect: float | None = None
    if bbox is None:
        issues.append("检测框缺失（bbox 为空）")
        bbox_arr = None
    else:
        try:
            raw = np.asarray(bbox, dtype=float)
        except (TypeError, ValueError):
            raw = None
        if raw is None or raw.size != 4 or not np.all(np.isfinite(raw)):
            issues.append(f"检测框坐标无效（应为 [x1,y1,x2,y2]，实际为 {bbox!r}）")
            bbox_arr = None
        else:
            bbox_arr = raw.reshape(-1)

    if bbox_arr is not None:
        x1, y1, x2, y2 = (float(v) for v in bbox_arr)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            issues.append(f"检测框宽高非正（宽 {bw:.1f}、高 {bh:.1f}），坐标顺序可能颠倒")
        else:
            bbox_area = bw * bh
            bbox_aspect = bw / bh
            if img_w is not None and img_h is not None:
                img_area = float(img_w * img_h)
                ratio = bbox_area / img_area
                if ratio < MIN_BBOX_AREA_RATIO:
                    issues.append(
                        f"检测框面积过小（占图像 {ratio * 100:.2f}% < {MIN_BBOX_AREA_RATIO * 100:.2f}%），"
                        "车牌可能过远/过小"
                    )
                elif ratio > MAX_BBOX_AREA_RATIO:
                    issues.append(
                        f"检测框面积过大（占图像 {ratio * 100:.1f}% > {MAX_BBOX_AREA_RATIO * 100:.0f}%），疑似误检"
                    )
                mx, my = BBOX_OVERFLOW_TOLERANCE * img_w, BBOX_OVERFLOW_TOLERANCE * img_h
                if x1 < -mx or y1 < -my or x2 > img_w + mx or y2 > img_h + my:
                    issues.append(
                        f"检测框明显超出图像边界（框 [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]，"
                        f"图像 {img_w}×{img_h}）"
                    )
                elif x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
                    warnings.append(
                        f"检测框轻微越界（框 [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]，"
                        f"图像 {img_w}×{img_h}）"
                    )

    # ── 2) 四角点 ──────────────────────────────────────────
    kp_valid = False
    quad_aspect: float | None = None
    if keypoints is None:
        warnings.append("未提供四角点（keypoints），将回退为检测框四角")
    else:
        kp = None
        try:
            kp = np.asarray(keypoints, dtype=float)
        except (TypeError, ValueError):
            kp = None
        if kp is None or kp.shape != (4, 2) or not np.all(np.isfinite(kp)):
            issues.append("四角点格式无效（应为 4×2 坐标）")
        else:
            kp_valid = True
            poly_area = _polygon_area(kp)
            # 四边形长宽比：长边均值 / 短边均值（对倾斜/梯形车牌比轴对齐框更稳定）
            u = 0.5 * (np.linalg.norm(kp[1] - kp[0]) + np.linalg.norm(kp[2] - kp[3]))
            v = 0.5 * (np.linalg.norm(kp[3] - kp[0]) + np.linalg.norm(kp[2] - kp[1]))
            short_side = float(min(u, v))
            if short_side >= QUAD_MIN_EDGE_PX and max(u, v) > 0:
                quad_aspect = float(max(u, v) / short_side)
            if img_w is not None and img_h is not None:
                img_area = float(img_w * img_h)
                if poly_area / img_area < KEYPOINT_MIN_POLY_AREA_RATIO:
                    issues.append(
                        f"四角点多边形面积过小（{poly_area:.0f} px²，占图像 "
                        f"{poly_area / img_area * 100:.3f}%），角点可能退化"
                    )
                mx, my = KEYPOINT_BORDER_MARGIN * img_w, KEYPOINT_BORDER_MARGIN * img_h
                if (
                    np.any(kp[:, 0] < -mx)
                    or np.any(kp[:, 0] > img_w + mx)
                    or np.any(kp[:, 1] < -my)
                    or np.any(kp[:, 1] > img_h + my)
                ):
                    warnings.append("四角点超出图像范围，透视矫正可能异常")
            elif poly_area <= 1.0:
                issues.append("四角点退化（多边形面积近似为 0，角点可能共线/重合）")
            if bbox_area > 0 and poly_area / bbox_area < KEYPOINT_MIN_POLY_TO_BBOX:
                issues.append(
                    f"四角点退化（多边形面积仅为检测框面积的 {poly_area / bbox_area * 100:.0f}% "
                    f"< {KEYPOINT_MIN_POLY_TO_BBOX * 100:.0f}%），角点可能共线或排序异常"
                )

    # ── 2.5) 长宽比软预警：优先用四角点四边形长宽比；缺少/过小四角点时回退轴对齐框 ──
    aspect = quad_aspect
    aspect_range = QUAD_ASPECT_RANGE
    if aspect is None:
        aspect = bbox_aspect
        aspect_range = BBOX_ASPECT_RANGE
    if aspect is not None and (aspect < aspect_range[0] or aspect > aspect_range[1]):
        warnings.append(
            f"检测框长宽比异常（{aspect:.2f}，正常车牌约 2.5–4.5），疑似误检或框选不准"
        )

    # ── 3) 检测置信度 ──────────────────────────────────────
    if detection_confidence is not None:
        conf = _sanitize_confidence(detection_confidence)
        if conf is None:
            warnings.append(f"检测置信度无效（{detection_confidence!r}），已忽略")
        else:
            warnings.extend(_confidence_warnings(conf))

    return {"ok": len(issues) == 0, "issues": issues, "warnings": warnings}


# ──────────────────────────────────────────────────────────────
# 整牌校验 / 可信度评分
# ──────────────────────────────────────────────────────────────
def _unsupported_issue(region: str, region_name: str) -> str:
    """生成"地区不支持"硬问题文案。"""
    if region == "mainland":
        return "地区不支持：特殊车牌（字符集不含使/领/警/学/挂/港/澳/试/超 等特殊字符，待扩展）"
    if region == "hongkong":
        return "地区不支持：香港车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展）"
    if region == "macau":
        return "地区不支持：澳门车牌（当前 LPRNet 字符集/训练域仅覆盖中国大陆车牌，待扩展）"
    if region == "foreign":
        return "地区不支持：外国车牌（当前仅支持中国大陆车牌，待扩展）"
    return f"地区不支持：{region_name}车牌（待扩展）"


def _length_ok(norm: str, region: str) -> bool:
    """文本长度是否符合该地区号牌长度规则（只看长度，不看字符）。"""
    if not norm:
        return False
    n = len(norm)
    if region == "mainland":
        return n in (7, 8)
    if region == "hongkong":
        return 2 <= n <= 6          # 1–2 字母 + 1–4 数字
    if region == "macau":
        return n == 6               # M + 字母 + 4 数字
    if region == "foreign":
        return True                 # 无统一长度规则
    return True


def _strip_separators_has_valid(norm: str) -> bool:
    """是否含至少一个有效字符（字母/数字/汉字）；纯符号视为空。"""
    for ch in norm:
        if ch.isalnum() or "\u4e00" <= ch <= "\u9fff":
            return True
    return False


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein 编辑距离（插入/删除/替换各计 1）。"""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _auto_region_override_rule(norm: str, style: dict | None) -> dict | None:
    """兼容旧调用点：自动模式下用底版样式 + 文本证据给出地区修正建议。

    第二轮起具体规则收敛到 ``plate_region.evaluate_auto_region``（H2/M1/M6）：
    白/黑底不再单独判 foreign（与合法大陆文本冲突时改为 unknown），蓝/绿仅弱正向
    证据（文本格式非法时 unknown，不强行判大陆）。仅在建议动作为 foreign / unknown
    时返回该建议 dict（含 action/matched_rule/reason/user_reason），否则返回 None。
    """
    ev = evaluate_auto_region(norm, style)
    return ev if ev.get("action") in ("foreign", "unknown") else None


def validate_plate(
    plate_text: str | None,
    *,
    region: str = "mainland",
    hint: str | None = None,
    detection_confidence: float | None = None,
    recognition_score: float | None = None,
    char_scores: list[float] | None = None,
    quality: dict | None = None,
    detection: dict | None = None,
    plate_bgr: np.ndarray | None = None,
    plate_quality: dict | None = None,
    image_shape: tuple[int, int] | None = None,
    source_mode: str = "detected",
    plate_style: dict | None = None,
    region_decision_out: dict | None = None,
    intl_supported: bool = False,
) -> dict:
    """整牌校验：地区/格式/分数 → 三态结论 + 可信度评分 + 中文建议。

    参数
    ----
    plate_text : str | None
        识别文本（None 视为空文本）。
    region : str
        默认 "mainland"；当 ``hint`` 为 None/"auto" 且 ``region`` 为 hongkong/macau/foreign/
        hk_macau 时作为地区提示；默认 "mainland" 视为自动判定（见模块 docstring）。
    hint : str | None
        地区提示：None/"auto"/"mainland"/"hongkong"/"macau"/"foreign"/"hk_macau"。
    detection_confidence : float | None
        检测框置信度；未传时尝试取 ``detection["confidence"]``。
    recognition_score : float | None
        识别置信度评分；未传时若给了 ``char_scores`` 取其均值。
    char_scores : list[float] | None
        逐字符置信度；用于低置信度字符预警与 recognition_score 回退。
    quality : dict | None
        原车图 ``analyze_quality`` 结果：``quality_score`` 计入 trust_score，``issues`` 转画质预警。
    detection : dict | None
        检测信息：``{"bbox": [...], "keypoints": [[x,y]×4], "confidence": float,
        "image_shape": (H,W)}``（键均可缺省；bbox 缺失/无效 → failed）。
    plate_bgr : np.ndarray | None
        矫正后车牌图（增强前），用于颜色分类得类别标签；缺失不影响状态机。
    plate_quality : dict | None
        矫正后车牌 ``analyze_quality`` 结果：``issues`` 转画质预警（不计入 trust_score）。
    image_shape : tuple[int, int] | None
        原图 (H,W)；优先级高于 ``detection["image_shape"]``。
    source_mode : str
        输入来源：``"detected"``（默认，车辆图经 YOLO 检测）或
        ``"crop_passthrough"``（车牌裁剪图直通，跳过检测）。直通模式不要求/不校验
        检测信息，不报"缺少检测置信度"预警，可信度权重按比例重归一为
        recognition 0.75 + format 0.125 + quality 0.125（见 ``config.CROP_PASSTHROUGH_TRUST_WEIGHTS``）。
    plate_style : dict | None
        可选的 ``assess_plate_style`` 结果（M4：由 pipeline 对同一张矫正车牌只计算一次后
        透传，避免重复计算）。未传时（旧调用兼容）在需要时由 ``plate_bgr`` 现算。
    region_decision_out : dict | None
        可选的输出字典：若传入，本函数会把「实际执行的地区判定路径」写入其中
        （``source / text_region / final_region / matched_rule / reason``），供 pipeline
        生成 ``result["region_decision"]``，避免调用方用不同的文本重复推算。不改变
        返回 dict 的固定键契约；旧调用不传时行为完全不变。

    返回键（固定，契约 §3.7）
    ------------------------
    status, level, is_empty, length_ok, illegal_chars, format_valid, region,
    region_supported, plate_type, plate_type_cn, trust_score, recognition_score,
    detection_confidence, issues, warnings, needs_review, suggestion。
    """
    if plate_text is not None and not isinstance(plate_text, str):
        raise TypeError(f"plate_text 必须为 str 或 None，实际为 {type(plate_text).__name__}")
    if detection is not None and not isinstance(detection, dict):
        raise TypeError(f"detection 必须为 dict 或 None，实际为 {type(detection).__name__}")
    for name, val in (("quality", quality), ("plate_quality", plate_quality)):
        if val is not None and not isinstance(val, dict):
            raise TypeError(f"{name} 必须为 dict 或 None，实际为 {type(val).__name__}")
    source_mode = str(source_mode or "detected").strip().lower()
    if source_mode not in ("detected", "crop_passthrough"):
        raise ValueError(f"source_mode 必须是 'detected' 或 'crop_passthrough'，实际 {source_mode!r}")
    passthrough = source_mode == "crop_passthrough"

    issues: list[str] = []
    warnings: list[str] = []
    failed_issues: list[str] = []
    triggered = False  # 是否触发 warning（黄灯）

    norm = normalize_text(plate_text)
    raw_empty = norm == ""
    has_valid = _strip_separators_has_valid(norm)
    is_empty = not has_valid

    # ── 1) 地区提示：hint 优先；region 仅作回退（默认 mainland 视为自动）──
    region_key = None if region is None else str(region).strip().lower()
    if region_key not in (None, "", "auto", "unknown"):
        if region_key not in _SUPPORTED_REGIONS:
            # 可能是 register_region 注册的自定义地区 key；非法值交由 classify_region 报错
            pass
    hint_key = None if hint is None else str(hint).strip().lower()
    hint_is_auto = hint_key in (None, "", "auto")
    if not hint_is_auto:
        effective_hint = hint
    elif region_key not in (None, "", "auto", "unknown", "mainland"):
        effective_hint = region_key
    else:
        effective_hint = None  # 自动判定

    # 车牌底色只计算一次：classify_region 推断类别与下方 8 位新能源颜色证据共用，
    # 避免同一张矫正车牌重复做 HSV 统计（实测约省 0.4 ms/张）。
    _plate_color_info = classify_plate_color(plate_bgr) if plate_bgr is not None else None
    cls = classify_region(
        norm if not is_empty else "", hint=effective_hint, plate_bgr=plate_bgr,
        intl_supported=bool(intl_supported), plate_color_info=_plate_color_info,
    )
    # 地区判定来源追踪（M6，内部结构化记录，不新增返回键）：text_region 为未经视觉改判的
    # 文本规则地区；final_region 与实际返回的 region 同源，保证二者恒等。
    # 语义说明：classify_region 的 plate_bgr 仅用于中国大陆文本时推断 color/plate_type
    # （见 plate_region.classify_region docstring 的 _finish_mainland），不会改变 region 或
    # matched_rule；因此自动模式下 cls["region"] 本身就是纯文本规则判定结果。视觉样式改判
    # 在本函数下方 1.1 节单独执行，届时追踪改记 source="auto_style" 并更新 final_region。
    decision_text_region = (
        cls["region"]
        if effective_hint is None
        else (classify_region(norm, hint=None)["region"] if not is_empty else "unknown")
    )
    if effective_hint is None:
        region_decision = {
            "source": "auto_text",
            "text_region": decision_text_region if not is_empty else "unknown",
            "final_region": cls["region"],
            "matched_rule": cls.get("matched_rule"),
            "reason": cls.get("reason"),
        }
    else:
        region_decision = {
            "source": "hint",
            "text_region": decision_text_region,
            "final_region": cls["region"],
            "matched_rule": cls.get("matched_rule"),
            "reason": "显式地区提示优先，不做自动样式改判",
        }
    region_override_warning: str | None = None
    region_override_issue: str | None = None
    region_override_rule: str | None = None
    # ── 1.1) 自动地区判定的底版样式复核（仅自动模式；显式 hint 不覆盖）────────
    # 文本含省简称只会判成 mainland，而港澳/境外牌被 LPRNet「硬识别」后也以省简称开头
    # （如 DL49 AK49 → 皖649A49）。第二轮（H2/M1/M6）：具体判定收敛到
    # plate_region.evaluate_auto_region——白/黑底不再单独判 foreign（与合法大陆文本
    # 冲突 → unknown），蓝/绿仅弱正向证据（文本格式非法 → unknown）；改判后文本校验
    # 仍按大陆规则进行（不把原合法省简称报成非法字符）；告警为自然中文，规则 ID 仅
    # 保留在内部变量/结构化字段（由 pipeline 写入 region_decision）。
    if (
        effective_hint is None
        and cls["region"] == "mainland"
        and cls["plate_type"] != "特殊车牌"
        and not is_empty
        and (plate_bgr is not None or isinstance(plate_style, dict))
    ):
        style_ev = plate_style if isinstance(plate_style, dict) else assess_plate_style(plate_bgr)
        ev = evaluate_auto_region(norm, style_ev)
        action = ev.get("action")
        if action in ("foreign", "unknown"):
            cls = build_auto_region_result(
                norm, action, str(ev.get("matched_rule", "")), str(ev.get("reason", ""))
            )
            region_override_rule = ev.get("matched_rule")
            region_decision = {
                "source": "auto_style",
                "text_region": decision_text_region,
                "final_region": cls["region"],
                "matched_rule": ev.get("matched_rule"),
                "reason": ev.get("reason"),
            }
            user_reason = ev.get("user_reason") or ev.get("reason", "")
            if action == "foreign":
                region_override_warning = (
                    f"自动地区判定：{user_reason}，已按非中国大陆车牌（待扩展）处理，请人工核对"
                )
            else:
                region_override_warning = (
                    f"自动地区判定：{user_reason}，已标记为未知地区，请人工复核"
                )
                region_override_issue = (
                    f"地区未能确定：{user_reason}，请人工核对并录入车牌号码"
                )
    region_name = cls["region_name"]
    region_supported = bool(cls["supported"])
    plate_type = cls["plate_type"]
    plate_type_cn = cls["plate_type_cn"]

    # ── 2) 格式校验 / 非法字符 / 长度 ───────────────────────
    # 地区因视觉证据被改判 foreign/unknown 时，文本校验仍按大陆规则（H2：不得把原本
    # 合法的大陆省份简称误报为非法字符；地区未知也不等于字符识别失败）。
    validation_region = "mainland" if region_override_rule else cls["region"]
    fmt = validate_region_format(norm, validation_region)
    format_valid = bool(fmt["format_valid"])
    if intl_supported and cls["region"] == "foreign" and not is_empty:
        # 外国车牌没有统一版式：启用非大陆识别模型后，按通用字符与长度规则校验
        import re as _re
        ok_foreign = bool(_re.fullmatch(r"[A-Z0-9]{3,12}", norm))
        format_valid = ok_foreign
        fmt = {
            "format_valid": ok_foreign,
            "reason": "符合境外车牌通用字符格式（A–Z / 0–9，3–12 位）" if ok_foreign
            else "不符合境外车牌通用字符格式（应为 A–Z / 0–9，3–12 位）",
            "expected": "境外车牌通用字符（A–Z / 0–9，3–12 位）",
        }
    illegal_chars = find_illegal_chars(norm, validation_region)
    length_ok = _length_ok(norm, validation_region)

    # ── 2.1) 8 位新能源号牌的颜色证据（仅绿色新能源牌接受 8 位字符）──
    # 中国大陆 8 位文本仅在车牌底色判为绿色时才视为格式合法；非绿牌 8 位
    # （蓝/黄/白/黑/未知，或未提供车牌图）按格式不符处理（C7 假通过教训，见模块 docstring）。
    plate_color = "unknown"
    plate_color_cn = "未提供车牌图"
    if plate_bgr is not None and isinstance(_plate_color_info, dict):
        plate_color = _plate_color_info["color"]
        plate_color_cn = _plate_color_info["plate_type"]
    elif plate_bgr is not None:  # 极端防御：保持原行为
        color_info = classify_plate_color(plate_bgr)
        plate_color = color_info["color"]
        plate_color_cn = color_info["plate_type"]
    if (
        not is_empty
        and cls["region"] == "mainland"
        and cls["plate_type"] != "特殊车牌"
        and len(norm) == 8
        and format_valid
        and plate_color != "green"
    ):
        format_valid = False
        fmt = {
            "format_valid": False,
            "reason": (
                f"8 位新能源号牌仅接受绿色新能源车牌（当前颜色：{plate_color_cn}），"
                "非绿色 8 位字符不视为有效新能源号牌"
            ),
            "expected": fmt.get("expected", ""),
        }

    # ── 3) 检测信息与检测置信度 ─────────────────────────────
    det_val: float | None = None
    det_present = False
    if passthrough:
        # 裁剪图直通：整图即车牌，跳过 YOLO 检测，无检测信息/检测置信度可校验
        warnings.append(
            "裁剪图直通模式：跳过 YOLO 检测，检测置信度不计入可信度评分"
            "（权重已重归一为 识别 0.75 + 格式 0.125 + 画质 0.125）"
        )
    else:
        det_conf_raw = detection_confidence
        det_shape = image_shape
        det_warnings: list[str] = []
        if detection is not None:
            if det_conf_raw is None:
                det_conf_raw = detection.get("confidence")
            if det_shape is None:
                det_shape = detection.get("image_shape", detection.get("shape"))
            bbox = detection.get("bbox")
            usable, _ = _bbox_usable(bbox)
            if bbox is None:
                failed_issues.append("未检测到车牌（检测结果中 bbox 为空）")
            elif not usable:
                failed_issues.append(f"未检测到有效车牌框（bbox 坐标无效：{bbox!r}）")
            else:
                # 置信度由本函数统一处理，这里传 None 避免重复预警
                dv = validate_detection(bbox, detection.get("keypoints"), det_shape, None)
                # 检测框/角点异常在整牌校验中按契约降级为软预警（仍可能完成识别）
                det_warnings.extend(dv["issues"])
                det_warnings.extend(dv["warnings"])

        if det_conf_raw is not None:
            det_val = _sanitize_confidence(det_conf_raw)
            if det_val is None:
                warnings.append(f"检测置信度无效（{det_conf_raw!r}），按 0 计入可信度评分")
                triggered = True
            else:
                det_present = True
                conf_w = _confidence_warnings(det_val)
                if conf_w:
                    warnings.extend(conf_w)
                    triggered = True
        else:
            warnings.append("缺少检测置信度（detection_confidence），按 0 计入可信度评分")
            triggered = True
        if det_warnings:
            warnings.extend(det_warnings)
            triggered = True

    # ── 4) 识别置信度 / 字符级置信度 ────────────────────────
    recog_val: float | None = None
    recog_present = False
    if recognition_score is not None:
        if isinstance(recognition_score, bool):
            warnings.append("识别置信度评分无效（bool），按 0 计入可信度评分")
            triggered = True
            recog_val = 0.0
        else:
            try:
                rv = float(recognition_score)
            except (TypeError, ValueError):
                rv = float("nan")
            if not math.isfinite(rv):
                warnings.append("识别置信度评分无效（非有限数），按 0 计入可信度评分")
                triggered = True
                recog_val = 0.0
            else:
                if rv < 0.0 or rv > 1.0:
                    warnings.append(f"识别置信度评分 {rv:.3f} 超出 [0,1]，已截断")
                recog_val = _clamp01(rv)
                recog_present = True
    elif char_scores is not None:
        cs_vals: list[float] = []
        cs_ok = True
        try:
            cs_iter = list(char_scores)
        except TypeError:
            cs_iter = []
            cs_ok = False
        for v in cs_iter:
            sv = _sanitize_confidence(v)
            if sv is None:
                cs_ok = False
            else:
                cs_vals.append(sv)
        if cs_vals and cs_ok:
            recog_val = float(sum(cs_vals) / len(cs_vals))
            recog_present = True
        else:
            warnings.append("char_scores 含无效值或为空，无法计算识别置信度，按 0 计入可信度评分")
            triggered = True
            recog_val = 0.0
    if not recog_present:
        if recognition_score is None:
            warnings.append("缺少识别置信度评分（recognition_score/char_scores），按 0 计入可信度评分")
        recog_val = 0.0 if recog_val is None else recog_val
        triggered = True

    if recog_present and recog_val is not None and recog_val < RECOG_WARN_MIN - _THRESHOLD_EPS:
        warnings.append(
            f"识别置信度评分 {recog_val:.2f} 低于预警阈值 {RECOG_WARN_MIN:.2f}，识别结果可能不可靠"
        )
        triggered = True

    # 字符级置信度预警
    low_char_count = 0
    if char_scores is not None:
        try:
            cs_list = list(char_scores)
        except TypeError:
            cs_list = []
        if cs_list and len(cs_list) != len(norm):
            warnings.append(
                f"字符置信度数量（{len(cs_list)}）与识别文本长度（{len(norm)}）不一致，仅供参考"
            )
        low_items: list[tuple[int, str, float]] = []
        for i, v in enumerate(cs_list):
            sv = _sanitize_confidence(v)
            if sv is not None and sv < CHAR_LOW_CONF:
                ch = norm[i] if i < len(norm) else "?"
                low_items.append((i, ch, sv))
        low_char_count = len(low_items)
        if low_items:
            detail = "、".join(f"第 {i + 1} 位 '{ch}'（{p:.2f}）" for i, ch, p in low_items[:MAX_LOW_CHAR_WARNINGS])
            more = f" 等 {low_char_count} 个" if low_char_count > MAX_LOW_CHAR_WARNINGS else ""
            warnings.append(
                f"存在低置信度字符：{detail}{more}（< {CHAR_LOW_CONF:.2f}），建议人工核对"
            )
            triggered = True

    # ── 5) 画质预警（原车图 + 矫正车牌）─────────────────────
    is_dark_quality = False
    quality_issues: list[str] = []
    if isinstance(quality, dict):
        for iss in quality.get("issues", []) or []:
            quality_issues.append(f"原车图画质：{iss}")
    if quality_issues:
        # 原车图画质仅作非触发提示：保留 warnings 与 quality_score 权重，不单独触发黄灯；
        # 真正决定识别输入的是矫正车牌（plate_quality），其 issues 仍触发 warning。
        warnings.extend(quality_issues)
    if isinstance(plate_quality, dict):
        pq_issues = [f"矫正车牌画质：{iss}" for iss in (plate_quality.get("issues", []) or [])]
        if pq_issues:
            warnings.extend(pq_issues)
            triggered = True

    # ── 6) 可信度评分 ───────────────────────────────────────
    # 6.1 format_score：不支持 → 0.4；支持且合法 → 1.0；支持但非法 → 0.0
    if not region_supported:
        format_score = FORMAT_SCORE_UNSUPPORTED
    elif format_valid:
        format_score = FORMAT_SCORE_VALID
    else:
        format_score = FORMAT_SCORE_INVALID

    # 6.2 quality_score：quality.get("quality_score", 0.7)
    if isinstance(quality, dict) and "quality_score" in quality:
        q_raw = quality.get("quality_score")
        q_val = _sanitize_confidence(q_raw)
        if q_val is None:
            warnings.append(
                f"原车图 quality_score 无效（{q_raw!r}），按默认 {DEFAULT_QUALITY_SCORE:.1f} 计入可信度评分"
            )
            quality_score = DEFAULT_QUALITY_SCORE
        else:
            quality_score = q_val
    else:
        quality_score = DEFAULT_QUALITY_SCORE
        warnings.append(
            f"未提供原车图质量分（quality.quality_score），按默认 {DEFAULT_QUALITY_SCORE:.1f} 计入可信度评分"
        )

    recog_for_trust = recog_val if recog_val is not None else 0.0
    det_for_trust = det_val if det_val is not None else 0.0
    if passthrough:
        # 直通模式无检测分量：权重等比重归一（recognition 0.75 + format 0.125 + quality 0.125）
        trust_score = _clamp01(
            CROP_PASSTHROUGH_TRUST_WEIGHTS["recognition"] * recog_for_trust
            + CROP_PASSTHROUGH_TRUST_WEIGHTS["format"] * format_score
            + CROP_PASSTHROUGH_TRUST_WEIGHTS["quality"] * quality_score
        )
    else:
        trust_score = _clamp01(
            TRUST_WEIGHTS["recognition"] * recog_for_trust
            + TRUST_WEIGHTS["detection"] * det_for_trust
            + TRUST_WEIGHTS["format"] * format_score
            + TRUST_WEIGHTS["quality"] * quality_score
        )

    # ── 7) 硬问题 / 软预警 / 状态判定 ───────────────────────
    if is_empty:
        if raw_empty:
            failed_issues.append("车牌识别结果为空（未识别到有效车牌文本）")
        else:
            failed_issues.append(f"车牌识别结果不含有效字符（规范化后为 {norm!r}）")

    # 地区不支持（空文本已由 failed 覆盖，不重复报"地区不支持"）
    if not is_empty and not region_supported and cls["region"] != "unknown":
        issues.append(_unsupported_issue(cls["region"], region_name))
        triggered = True
    if region_override_warning:
        warnings.append(region_override_warning)
    if region_override_issue:
        issues.append(region_override_issue)
        triggered = True

    # 格式非法（仅受支持地区；不支持地区由"地区不支持"覆盖）
    if not is_empty and region_supported and not format_valid:
        warnings.append(f"车牌格式校验未通过：{fmt['reason']}")
        triggered = True

    # 非法字符（未在格式预警中体现时单独告警，如港澳/外国/自定义地区）
    if illegal_chars and not (region_supported and not format_valid and not is_empty):
        warnings.append("识别文本含字符集外/非法字符：" + "、".join(f"'{c}'" for c in illegal_chars))
        triggered = True

    # 可信度阈值
    if trust_score < TRUST_REVIEW_MIN - _THRESHOLD_EPS:
        warnings.append(
            f"可信度评分 {trust_score:.2f} 低于复核阈值 {TRUST_REVIEW_MIN:.2f}，强烈建议人工复核"
        )
        triggered = True
    elif trust_score < TRUST_SUCCESS_MIN - _THRESHOLD_EPS:
        warnings.append(
            f"可信度评分 {trust_score:.2f} 低于成功阈值 {TRUST_SUCCESS_MIN:.2f}，建议人工复核"
        )
        triggered = True

    # ── 8) 状态 / 建议 ──────────────────────────────────────
    if failed_issues:
        status = "failed"
    elif triggered:
        status = "warning"
    else:
        status = "success"
    level = _STATUS_TO_LEVEL[status]
    needs_review = status != "success"

    if status == "failed":
        if any("bbox" in f for f in failed_issues):
            suggestion = "未检测到车牌，请更换图片重试或人工录入车牌号码"
        else:
            suggestion = "未识别到有效车牌，请更换图片重试或人工录入车牌号码"
    elif status == "warning":
        if not region_supported:
            suggestion = "该地区/类型车牌暂不支持自动识别，请人工核对并录入车牌号码"
        elif not format_valid:
            suggestion = "识别文本不符合车牌格式，请人工核对并修正车牌号码"
        elif trust_score < TRUST_REVIEW_MIN - _THRESHOLD_EPS:
            suggestion = "可信度评分偏低，强烈建议人工复核后再使用"
        elif trust_score < TRUST_SUCCESS_MIN - _THRESHOLD_EPS:
            suggestion = "可信度评分未达成功阈值，建议人工核对车牌号码"
        elif recog_present and recog_val is not None and recog_val < RECOG_WARN_MIN - _THRESHOLD_EPS:
            suggestion = "识别置信度偏低，建议人工核对车牌号码"
        elif det_present and det_val is not None and det_val < DET_LOW_CONF - _THRESHOLD_EPS:
            # 检测置信度告警分两档：< DET_WARN_MIN（低）与 < DET_LOW_CONF（偏低）；
            # 只要触发任一档，建议都指向「检测置信度偏低」，避免 0.30~0.35 区间告警说
            # 「偏低」而建议却是通用句（两档阈值均读自 config）。
            suggestion = "检测置信度偏低，建议人工核对检测框与车牌号码"
        elif low_char_count:
            suggestion = "部分字符置信度偏低，建议重点核对这些字符"
        else:
            suggestion = "存在画质或检测异常预警，建议人工核对或更换更清晰的图片"
    else:
        suggestion = "识别结果通过格式与可信度校验，可直接使用；可信度为启发式评分（非校准概率），重要场景建议抽检"

    if isinstance(region_decision_out, dict):
        region_decision_out.clear()
        region_decision_out.update(region_decision)
        region_decision_out["final_region"] = cls["region"]

    return {
        "status": status,
        "level": level,
        "is_empty": bool(is_empty),
        "length_ok": bool(length_ok),
        "illegal_chars": illegal_chars,
        "format_valid": format_valid,
        "region": cls["region"],
        "region_supported": region_supported,
        "plate_type": plate_type,
        "plate_type_cn": plate_type_cn,
        "trust_score": float(trust_score),
        "recognition_score": float(recog_val) if recog_val is not None else 0.0,
        "detection_confidence": float(det_val) if det_val is not None else None,
        "issues": issues + failed_issues,
        "warnings": warnings,
        "needs_review": bool(needs_review),
        "suggestion": suggestion,
    }


# ──────────────────────────────────────────────────────────────
# 人工修正对比
# ──────────────────────────────────────────────────────────────
def compare_correction(auto_text: str | None, corrected_text: str | None) -> dict:
    """对比自动识别文本与人工修正文本（均先 ``normalize_text``）。

    返回 ``{"corrected": bool, "before": str, "after": str, "changed_chars": int, "note": str}``：
    - ``corrected``：人工修正后文本与自动识别文本是否不同（仅规范化后比较，空格/连字符差异不算修改）；
    - ``before`` / ``after``：规范化后的自动识别文本 / 人工修正文本；
    - ``changed_chars``：两文本的 Levenshtein 编辑距离（插入/删除/替换各计 1）；
    - ``corrected_text`` 为 None 或空串 → 视为未修正（``after = before``、``changed_chars = 0``）。
    """
    if auto_text is not None and not isinstance(auto_text, str):
        raise TypeError(f"auto_text 必须为 str 或 None，实际为 {type(auto_text).__name__}")
    if corrected_text is not None and not isinstance(corrected_text, str):
        raise TypeError(
            f"corrected_text 必须为 str 或 None，实际为 {type(corrected_text).__name__}"
        )
    before = normalize_text(auto_text)
    if corrected_text is None:
        return {
            "corrected": False,
            "before": before,
            "after": before,
            "changed_chars": 0,
            "note": "未提供人工修正文本，视为未修正",
        }
    after = normalize_text(corrected_text)
    if after == "":
        return {
            "corrected": False,
            "before": before,
            "after": before,
            "changed_chars": 0,
            "note": "人工修正文本为空，视为未修正",
        }
    if after == before:
        return {
            "corrected": False,
            "before": before,
            "after": after,
            "changed_chars": 0,
            "note": "人工确认：修正文本与自动识别一致（规范化后无差异）",
        }
    changed = _edit_distance(before, after)
    return {
        "corrected": True,
        "before": before,
        "after": after,
        "changed_chars": int(changed),
        "note": f"人工修正：共修改 {changed} 个字符（{before or '空'} → {after}）",
    }
