"""车牌透视矫正与角点校验。

矫正流程（在复现原仓库 `inference/plate_recognition_pipeline_demo.py` 的基础上做了多处修正/优化）：
    1. 四角点排序为 [左上, 右上, 右下, 左下]：质心极角排序 + 最小 x+y 作为左上角
       （旧实现按 y 分上下两排，车牌旋转超过 atan(h/w)≈18° 时顺序会整体错乱；
        C2 倾斜场景 20°–35° 的样本因此大量矫正失败，现已修复）
    2. 只裁剪角点外接矩形 + 边距作为 ROI，在 ROI 上做透视变换到 440*3 × 140*3
       （旧实现先对整幅原图 Lanczos 放大 3 倍再 warp，单步约 100ms 且无必要；
        ROI 方案结果等价，耗时降到 ~1ms 量级）
    3. 高分辨率下 getPerspectiveTransform + warpPerspective（INTER_LINEAR：A/B 实测
       全量 dev 主实验整牌 115/133 优于 INTER_CUBIC 的 112/133、字符 890/931 优于
       887/931，且 warp 更快 0.61ms vs 1.93ms；见 docs/experiments.md 与
       docs/architecture_contract.md）
    4. INTER_AREA 缩回 440×140（本模块不包含增强；增强在 image_enhancement 中按质量自适应执行）

相对原 demo 的增强点（防止角点错误造成空白/无效输出）：
    - 角点数量、有限值、共线/面积过小、长宽比异常、越界等有效性检查
    - 越界坐标裁剪到图像范围内
    - 变换结果空白检测（方差过小/全黑/全白/全纯色）
    - 失败时抛出 ValueError，由 Pipeline 回退到 bbox 四角或返回失败结果
"""

from __future__ import annotations

import cv2
import numpy as np

from src.config import (
    RECTIFY_H,
    RECTIFY_W,
    TILT_RECT_PRIOR_RATIO,
    TILT_RECT_PRIOR_SX,
    TILT_RECT_RATIO_MIN,
    TILT_V_ANGLE_RANGE,
    UPSCALE,
)

# 车牌长宽比合理范围（中国标准车牌 440:140 ≈ 3.14，透视/倾斜下允许更大范围）
MIN_ASPECT = 1.0
MAX_ASPECT = 9.0
# 角点围成四边形的最小面积（像素²），过小说明关键点退化
MIN_QUAD_AREA = 64.0
# 变换结果"空白"判定阈值
BLANK_STD_MIN = 1.0


def sort_corners(pts) -> np.ndarray:
    """将 4 个角点排列为 [左上, 右上, 右下, 左下]。

    采用「质心极角排序 + 最小 x+y 作为左上角」的稳健方法：
    1. 以四角点质心为原点按 atan2 升序排序，得到图像坐标下的顺时针环序；
    2. 取 x+y 最小的点作为左上角（对 ±45° 以内的平面旋转都成立），
       将环序旋转到以它为起点，得到 [TL, TR, BR, BL]。

    原实现按 y 坐标分上下两排；当车牌旋转角超过 atan(h/w)（约 18°）时，
    右上角 y 会大于左下角 y，导致上下分组错位、角点顺序整体错乱。
    C2（CCPD-Tilt/Rotate）中大量 20°–35° 的倾斜样本因此矫正失败，
    本实现修复该问题；对常规车牌结果与旧实现一致。
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"需要 4 个角点，实际得到 {pts.shape[0]} 个")
    if not np.all(np.isfinite(pts)):
        raise ValueError("角点包含非有限数值")
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    cyclic = pts[np.argsort(angles, kind="stable")]
    tl_idx = int(np.argmin(cyclic[:, 0] + cyclic[:, 1]))
    return np.float32(np.roll(cyclic, -tl_idx, axis=0))


def _polygon_area(pts: np.ndarray) -> float:
    """鞋带公式计算四边形面积（像素²）。"""
    x, y = pts[:, 0], pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_corners(keypoints, image_shape) -> dict:
    """检查四角点顺序与有效性。

    返回:
        {"ok": bool, "reasons": list[str], "warnings": list[str],
         "area": float, "aspect": float, "sorted": np.ndarray | None}
    `ok=False` 时 Pipeline 应回退到检测框四角；`warnings` 仅提示，不阻止矫正。
    """
    reasons: list[str] = []
    warnings: list[str] = []
    result = {"ok": False, "reasons": reasons, "warnings": warnings,
              "area": 0.0, "aspect": 0.0, "sorted": None}
    if image_shape is None or len(image_shape) < 2:
        reasons.append("图像尺寸无效")
        return result
    h, w = int(image_shape[0]), int(image_shape[1])
    if keypoints is None:
        reasons.append("缺少角点")
        return result
    pts = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        reasons.append(f"角点数量为 {pts.shape[0]}，应为 4")
        return result
    if not np.all(np.isfinite(pts)):
        reasons.append("角点包含非有限数值")
        return result

    try:
        ordered = sort_corners(pts)
    except ValueError as exc:  # pragma: no cover - 已在上方检查
        reasons.append(str(exc))
        return result
    result["sorted"] = ordered

    # 越界检查（YOLO 关键点可能略超出图像边界，允许小范围外扩）
    margin_x, margin_y = 0.10 * w, 0.10 * h
    if (ordered[:, 0].min() < -margin_x or ordered[:, 0].max() > w + margin_x
            or ordered[:, 1].min() < -margin_y or ordered[:, 1].max() > h + margin_y):
        reasons.append("角点明显超出图像范围")
        return result

    area = _polygon_area(ordered)
    result["area"] = area
    if area < MIN_QUAD_AREA:
        reasons.append(f"角点围成面积过小（{area:.1f} px²）")
        return result

    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bottom_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
    mean_w = (top_w + bottom_w) / 2.0
    mean_h = (left_h + right_h) / 2.0
    if mean_w < 4 or mean_h < 3:
        reasons.append(f"车牌边长过小（宽 {mean_w:.1f}px，高 {mean_h:.1f}px）")
        return result

    aspect = mean_w / max(mean_h, 1e-6)
    result["aspect"] = aspect
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
        reasons.append(f"车牌长宽比异常（{aspect:.2f}，合理范围 {MIN_ASPECT}–{MAX_ASPECT}）")
        return result

    # 四边形凸性/自交检查（排序后按 TL→TR→BR→BL 顺序，叉积应同号）
    crosses = []
    for i in range(4):
        a, b, c = ordered[i], ordered[(i + 1) % 4], ordered[(i + 2) % 4]
        crosses.append(float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    crosses = np.asarray(crosses)
    if not (np.all(crosses > 0) or np.all(crosses < 0)):
        reasons.append("角点顺序异常（四边形自交或非凸）")
        return result

    # 软告警：对边长度差异大 → 透视严重/角点可能错位
    if top_w > 0 and bottom_w > 0:
        ratio = max(top_w, bottom_w) / min(top_w, bottom_w)
        if ratio > 2.5:
            warnings.append(f"上下边长度差异较大（{ratio:.2f} 倍），透视畸变严重")
    if left_h > 0 and right_h > 0:
        ratio = max(left_h, right_h) / min(left_h, right_h)
        if ratio > 2.5:
            warnings.append(f"左右边长度差异较大（{ratio:.2f} 倍），透视畸变严重")

    result["ok"] = True
    return result


def tilt_rect_trigger(keypoints, ratio_min: float = TILT_RECT_RATIO_MIN,
                      v_angle_range: tuple = TILT_V_ANGLE_RANGE) -> str | None:
    """判断四个关键点是否落入 C2 倾斜双几何候选的触发条件。

    触发（返回原因字符串）：
      - ``|v| / |u| < ratio_min``（高度方向系统性塌缩；正常约 0.30–0.36，C2 中位约 0.23）；
      - 高度方向角 ``atan2(v)`` 不在 ``v_angle_range``（默认 72°–108°），即中间行倾斜/旋转明显。
    不触发（返回 None）：关键点无效、四边形接近矩形且比例正常。

    坐标约定：``u`` 为水平边平均向量（TL→TR 与 BL→BR 的平均），
    ``v`` 为高度边平均向量（TL→BL 与 TR→BR 的平均，图像坐标系 y 向下）。
    """
    if keypoints is None:
        return None
    try:
        pts = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] != 4 or not np.all(np.isfinite(pts)):
            return None
        kp = sort_corners(pts)
    except (ValueError, TypeError):
        return None
    u = ((kp[1] - kp[0]) + (kp[2] - kp[3])) / 2.0
    v = ((kp[3] - kp[0]) + (kp[2] - kp[1])) / 2.0
    u_len = float(np.linalg.norm(u))
    if u_len < 4.0:
        return None
    v_len = float(np.linalg.norm(v))
    ratio = v_len / u_len
    ang = float(np.degrees(np.arctan2(float(v[1]), float(v[0]))))
    if ang < 0:
        ang += 180.0
    lo, hi = float(v_angle_range[0]), float(v_angle_range[1])
    if ratio < ratio_min:
        return f"v/u={ratio:.3f}<{ratio_min}"
    if ang < lo or ang > hi:
        return f"v_angle={ang:.1f}°"
    return None


def rectprior_quad(keypoints, ratio: float = TILT_RECT_PRIOR_RATIO,
                   sx: float = TILT_RECT_PRIOR_SX,
                   max_v_tilt: float = 20.0) -> np.ndarray | None:
    """C2（倾斜车牌）触发式双几何候选：按「水平边方向 + 先验长宽比」重建角点四边形。

    YOLOv11-pose 在 20°–35° 大幅倾斜车牌的短边（高度方向）上存在系统性塌缩
    （见 tools/tmp/task8_findings.md §2：C2 的 |v|/|u| 中位数约 0.23，而正常约 0.34），
    导致透视矫正后车牌被纵向压扁、字符粘连。本函数保留模型对车牌**位置与旋转方向**
    的估计（质心 c、水平边 u），用先验长宽比 ratio 重建高度方向 v：

        c   = 四角点质心
        u   = ((TR-TL) + (BR-BL)) / 2          # 水平边平均向量
        v   = ((BL-TL) + (BR-TR)) / 2          # 高度边平均向量
        kva = atan2(v)                         # 高度方向角（度）
        d   = clip(0.5*(kva-90), ±max_v_tilt)  # 仅保留小角度剪切
        va  = 90 + d
        vl  = |u| / ratio                      # 先验短边长度
        u2  = u * sx                           # 长边略放宽，避免字符被切
        v2  = (vl*cos(va), vl*sin(va))
        quad = [c-u2/2-v2/2, c+u2/2-v2/2, c+u2/2+v2/2, c-u2/2+v2/2]  # TL,TR,BR,BL

    参数:
        keypoints: 4 个角点（任意顺序，内部先 sort_corners）
        ratio: 先验长宽比（来自 dev C2 的 |u|/|v| 中位数，约 2.5）
        sx: 长边放大系数（1.04；覆盖长边中位误差）
        max_v_tilt: 允许的剪切角上限（度）

    返回:
        (4,2) float32 四边形；输入无效时返回 None。
    """
    if keypoints is None:
        return None
    try:
        pts = np.asarray(keypoints, dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] != 4 or not np.all(np.isfinite(pts)):
            return None
        kp = sort_corners(pts)
    except (ValueError, TypeError):
        return None
    c = kp.mean(axis=0)
    u = ((kp[1] - kp[0]) + (kp[2] - kp[3])) / 2.0
    v = ((kp[3] - kp[0]) + (kp[2] - kp[1])) / 2.0
    u_len = float(np.linalg.norm(u))
    if u_len < 4.0 or ratio <= 0:
        return None
    kva = float(np.degrees(np.arctan2(float(v[1]), float(v[0]))))
    d = max(-max_v_tilt, min(max_v_tilt, 0.5 * (kva - 90.0)))
    va = np.radians(90.0 + d)
    vl = u_len / float(ratio)
    u2 = u * float(sx)
    v2 = np.float32([vl * np.cos(va), vl * np.sin(va)])
    half_u = u2 / 2.0
    half_v = v2 / 2.0
    quad = np.float32([c - half_u - half_v, c + half_u - half_v,
                       c + half_u + half_v, c - half_u + half_v])
    if not np.all(np.isfinite(quad)):
        return None
    return quad


def bbox_to_corners(bbox) -> np.ndarray:
    """检测框 [x1,y1,x2,y2] → 四角点 [TL, TR, BR, BL]（矫正失败时的回退）。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def _is_blank(img: np.ndarray) -> bool:
    """判断透视结果是否为空白/纯色图。

    用 cv2.meanStdDev 做快速统计，并先下采样到最长边 ≤128 再统计：
    空白判定不需要全分辨率，旧实现在 1320×420 上做 float64 mean/std 单次约 5ms，
    优化后 <0.1ms，且判定结果稳定（纯色/全黑/全白仍会被识别）。
    """
    if img is None or img.size == 0:
        return True
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > 128:
        scale = 128.0 / float(longest)
        gray = cv2.resize(gray, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                          interpolation=cv2.INTER_AREA)
    mean, std = cv2.meanStdDev(gray)
    mean_v, std_v = float(mean[0, 0]), float(std[0, 0])
    if std_v < BLANK_STD_MIN:
        return True
    if mean_v < 2.0 or mean_v > 253.0:
        # 全黑/全白：标准差可能因 JPEG 噪声略大于阈值，再以比例复核
        near = float(((gray < 8) | (gray > 247)).mean())
        if near > 0.995:
            return True
    return False


def rectify_plate(image: np.ndarray, keypoints,
                  target_w: int = RECTIFY_W, target_h: int = RECTIFY_H,
                  upscale: int = UPSCALE, *, corner_check: dict | None = None) -> np.ndarray:
    """按四角点对车牌做透视矫正，返回 BGR uint8、尺寸 target_w×target_h。

    流程：角点排序/校验 → 裁剪车牌 ROI → ROI 上高分辨率透视变换 → 缩回目标尺寸；
    本函数不做任何增强（增强由 image_enhancement 决定）。

    参数:
        image: BGR 图像 (H, W, 3)
        keypoints: 4 个角点（任意顺序，内部会 sort_corners）
        target_w, target_h: 输出尺寸（默认 440×140）
        upscale: 透视变换时的超采样倍数（默认 3）

    异常:
        ValueError: 角点无效/退化、输出空白等。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入图像为空或类型非法")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"输入图像应为 BGR 三通道，实际 shape={image.shape}")

    h, w = image.shape[:2]
    if image.dtype != np.uint8:
        raise ValueError(f"输入图像应为 uint8，实际 dtype={image.dtype}")
    # corner_check 可由调用方复用（pipeline 已在矫正前做过同一校验），避免重复计算。
    check = corner_check if isinstance(corner_check, dict) and "ok" in corner_check else validate_corners(keypoints, image.shape)
    if not check["ok"]:
        raise ValueError("角点无效：" + "；".join(check["reasons"]))
    src_pts = check["sorted"].copy()

    # 裁剪到图像范围内（允许角点略超出边界），避免 warp 出现大片空白
    src_pts[:, 0] = np.clip(src_pts[:, 0], 0.0, float(w - 1))
    src_pts[:, 1] = np.clip(src_pts[:, 1], 0.0, float(h - 1))

    # ── 性能优化：只对车牌角点外接矩形（加边距）做透视变换 ──────────────
    # 旧实现把整幅原图（如 720×1160）Lanczos 放大 3 倍再 warp，仅透视一步就 ~100ms；
    # 实际上 warp 只采样角点四边形内部像素，ROI 裁剪后结果等价、耗时降到 ~1ms。
    # 仍然先在 upscale 倍目标分辨率上 warp，再 INTER_AREA 缩回，保持抗锯齿效果。
    span_x = float(src_pts[:, 0].max() - src_pts[:, 0].min())
    span_y = float(src_pts[:, 1].max() - src_pts[:, 1].min())
    margin_x = max(2.0, 0.12 * span_x)
    margin_y = max(2.0, 0.25 * span_y)
    rx1 = int(max(0, np.floor(src_pts[:, 0].min() - margin_x)))
    ry1 = int(max(0, np.floor(src_pts[:, 1].min() - margin_y)))
    rx2 = int(min(w, np.ceil(src_pts[:, 0].max() + margin_x)))
    ry2 = int(min(h, np.ceil(src_pts[:, 1].max() + margin_y)))
    if rx2 - rx1 < 2 or ry2 - ry1 < 2:
        raise ValueError("车牌角点区域过小，无法矫正")
    roi = image[ry1:ry2, rx1:rx2]
    src_roi = src_pts - np.float32([rx1, ry1])

    up = max(1, int(upscale))
    tw, th = target_w * up, target_h * up
    dst = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    matrix = cv2.getPerspectiveTransform(src_roi, dst)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("透视变换矩阵包含非有限数值")
    warped = cv2.warpPerspective(roi, matrix, (tw, th),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    # 空白检测只在 440×140 结果上做一次：若 warped 为纯色，缩放后仍为纯色；
    # 在 1320×420 上重复检测约多 0.9ms 而无额外判别力（见 prof2 基准）。
    out = cv2.resize(warped, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if _is_blank(out):
        raise ValueError("透视变换输出为空白/纯色图像（缩放后）")
    return out


def rectify_with_fallback(image: np.ndarray, keypoints, bbox=None,
                          target_w: int = RECTIFY_W, target_h: int = RECTIFY_H,
                          upscale: int = UPSCALE, *, corner_check: dict | None = None) -> tuple[np.ndarray, dict]:
    """先按关键点矫正；失败时用检测框四角回退。

    返回:
        (rectified, info)  info = {"method": "keypoints"|"bbox_fallback",
                                   "warnings": [...], "error": str | None}
    两次都失败时抛出 ValueError。
    """
    info = {"method": "keypoints", "warnings": [], "error": None}
    if keypoints is not None:
        try:
            return rectify_plate(image, keypoints, target_w, target_h, upscale,
                                 corner_check=corner_check), info
        except ValueError as exc:
            info["error"] = str(exc)
            info["warnings"].append(f"关键点矫正失败，尝试检测框回退：{exc}")
    if bbox is None:
        raise ValueError(info["error"] or "缺少角点与检测框，无法矫正")
    info["method"] = "bbox_fallback"
    corners = bbox_to_corners(bbox)
    rectified = rectify_plate(image, corners, target_w, target_h, upscale)
    return rectified, info
