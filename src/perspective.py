"""车牌透视矫正与角点校验。

依据原仓库 `inference/plate_recognition_pipeline_demo.py` 的实现复现矫正流程：
    1. 四角点排序为 [左上, 右上, 右下, 左下]（按 y 分成上下两组，再按 x 分左右）
    2. 原图 + 角点同步放大 UPSCALE=3 倍（Lanczos）
    3. 高分辨率下 getPerspectiveTransform + warpPerspective 到 440*3 × 140*3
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

from src.config import RECTIFY_H, RECTIFY_W, UPSCALE

# 车牌长宽比合理范围（中国标准车牌 440:140 ≈ 3.14，透视/倾斜下允许更大范围）
MIN_ASPECT = 1.0
MAX_ASPECT = 9.0
# 角点围成四边形的最小面积（像素²），过小说明关键点退化
MIN_QUAD_AREA = 64.0
# 变换结果"空白"判定阈值
BLANK_STD_MIN = 1.0


def sort_corners(pts) -> np.ndarray:
    """将 4 个角点排列为 [左上, 右上, 右下, 左下]（与原 demo 一致）。

    先按 y 坐标排序取上、下各两点，再各自按 x 坐标分左右。
    对常规车牌（上边两点 y 较小）稳健；极端旋转下可能失效，
    因此调用方应配合 validate_corners 的告警使用。
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"需要 4 个角点，实际得到 {pts.shape[0]} 个")
    order_y = np.argsort(pts[:, 1])
    top, bottom = pts[order_y[:2]], pts[order_y[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]
    return np.float32([tl, tr, br, bl])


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


def bbox_to_corners(bbox) -> np.ndarray:
    """检测框 [x1,y1,x2,y2] → 四角点 [TL, TR, BR, BL]（矫正失败时的回退）。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def _is_blank(img: np.ndarray) -> bool:
    """判断透视结果是否为空白/纯色图。"""
    if img is None or img.size == 0:
        return True
    if float(img.std()) < BLANK_STD_MIN:
        return True
    mean = float(img.mean())
    if mean < 2.0 or mean > 253.0:
        # 全黑/全白：标准差可能因 JPEG 噪声略大于阈值，再以比例复核
        near = float(((img < 8) | (img > 247)).mean())
        if near > 0.995:
            return True
    return False


def rectify_plate(image: np.ndarray, keypoints,
                  target_w: int = RECTIFY_W, target_h: int = RECTIFY_H,
                  upscale: int = UPSCALE) -> np.ndarray:
    """按四角点对车牌做透视矫正，返回 BGR uint8、尺寸 target_w×target_h。

    流程与原 demo 一致：放大原图与角点 → 高分辨率透视变换 → 缩回目标尺寸；
    区别：本函数不做任何增强（增强由 image_enhancement 决定）。

    参数:
        image: BGR 图像 (H, W, 3)
        keypoints: 4 个角点（任意顺序，内部会 sort_corners）
        target_w, target_h: 输出尺寸（默认 440×140）
        upscale: 矫正前放大倍数（默认 3，与原 demo 一致）

    异常:
        ValueError: 角点无效/退化、输出空白等。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入图像为空或类型非法")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"输入图像应为 BGR 三通道，实际 shape={image.shape}")

    h, w = image.shape[:2]
    check = validate_corners(keypoints, image.shape)
    if not check["ok"]:
        raise ValueError("角点无效：" + "；".join(check["reasons"]))
    src_pts = check["sorted"].copy()

    # 裁剪到图像范围内（允许角点略超出边界），避免 warp 出现大片空白
    src_pts[:, 0] = np.clip(src_pts[:, 0], 0.0, float(w - 1))
    src_pts[:, 1] = np.clip(src_pts[:, 1], 0.0, float(h - 1))

    # 放大原图 & 角点（与原 demo 相同的 Lanczos 超分 + 高分辨率透视 + INTER_AREA 缩回）
    image_up = cv2.resize(image, (w * upscale, h * upscale), interpolation=cv2.INTER_LANCZOS4)
    src_up = src_pts * float(upscale)
    tw, th = target_w * upscale, target_h * upscale
    dst = np.float32([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]])
    matrix = cv2.getPerspectiveTransform(src_up, dst)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("透视变换矩阵包含非有限数值")
    warped = cv2.warpPerspective(image_up, matrix, (tw, th),
                                 flags=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_REPLICATE)
    if _is_blank(warped):
        raise ValueError("透视变换输出为空白/纯色图像")
    out = cv2.resize(warped, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if _is_blank(out):
        raise ValueError("透视变换输出为空白/纯色图像（缩放后）")
    return out


def rectify_with_fallback(image: np.ndarray, keypoints, bbox=None,
                          target_w: int = RECTIFY_W, target_h: int = RECTIFY_H,
                          upscale: int = UPSCALE) -> tuple[np.ndarray, dict]:
    """先按关键点矫正；失败时用检测框四角回退。

    返回:
        (rectified, info)  info = {"method": "keypoints"|"bbox_fallback",
                                   "warnings": [...], "error": str | None}
    两次都失败时抛出 ValueError。
    """
    info = {"method": "keypoints", "warnings": [], "error": None}
    if keypoints is not None:
        try:
            return rectify_plate(image, keypoints, target_w, target_h, upscale), info
        except ValueError as exc:
            info["error"] = str(exc)
            info["warnings"].append(f"关键点矫正失败，尝试检测框回退：{exc}")
    if bbox is None:
        raise ValueError(info["error"] or "缺少角点与检测框，无法矫正")
    info["method"] = "bbox_fallback"
    corners = bbox_to_corners(bbox)
    rectified = rectify_plate(image, corners, target_w, target_h, upscale)
    return rectified, info
