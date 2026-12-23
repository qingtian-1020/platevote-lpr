"""可视化与图像读写工具（中文路径安全、叠加检测框/四角点、增强前后对比图）。

约定：
    - 输入输出图像均为 BGR uint8 ndarray。
    - 读写含中文的路径统一用 np.fromfile + cv2.imdecode / cv2.imencode，避免 cv2.imread 在
      Windows 中文路径上失败。
    - 图像上文字优先使用 Windows 自带中文字体（微软雅黑/黑体/宋体），找不到时退回英文标签。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:  # Pillow 随 ultralytics 安装；缺失时自动退回 cv2 英文标签
    from PIL import Image, ImageDraw, ImageFont
    _PIL_AVAILABLE = True
except Exception:  # pragma: no cover
    Image = ImageDraw = ImageFont = None
    _PIL_AVAILABLE = False

from src.config import ROOT

_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("C:/Windows/Fonts/simsun.ttc"),
    ROOT / "assets" / "fonts" / "msyh.ttc",
]
_font_cache: dict[int, object] = {}


# ══════════════════════════════════════════════════
# 中文路径安全的读写
# ══════════════════════════════════════════════════
def imread_bgr(path) -> np.ndarray:
    """读取图片为 BGR；失败抛 FileNotFoundError/ValueError。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"图片文件不存在：{p}")
    raw = p.read_bytes()
    if not raw:
        raise ValueError(f"图片文件为空：{p}")
    data = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图片（格式损坏或不受支持）：{p}")
    return img


def imwrite_bgr(path, image: np.ndarray, quality: int = 95) -> str:
    """写入 BGR 图片（支持中文路径），返回实际路径字符串。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    suffix = p.suffix.lower() or ".jpg"
    if suffix in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    elif suffix == ".png":
        ok, buf = cv2.imencode(".png", image)
    else:
        ok, buf = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"图片编码失败：{p}")
    buf.tofile(str(p))
    return str(p)


# ══════════════════════════════════════════════════
# 中文文字绘制（PIL）
# ══════════════════════════════════════════════════
def _get_font(size: int):
    if not _PIL_AVAILABLE:
        return None
    size = max(10, int(size))
    if size in _font_cache:
        return _font_cache[size]
    font = None
    for cand in _FONT_CANDIDATES:
        try:
            if cand.is_file():
                font = ImageFont.truetype(str(cand), size)
                break
        except Exception:
            font = None
    if font is None:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
    _font_cache[size] = font
    return font


def _draw_texts_pil(image: np.ndarray, texts: list[tuple]) -> np.ndarray:
    """在 BGR 图上批量绘制带描边的文字。

    texts: [(x, y, text, font_size, color_rgb, stroke_rgb, stroke_width), ...]
    坐标 (x, y) 为文字左上角。
    """
    if not _PIL_AVAILABLE or not texts:
        return image
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    for x, y, text, size, color, stroke, stroke_w in texts:
        font = _get_font(size)
        if font is None:
            continue
        try:
            draw.text((x, y), str(text), font=font, fill=tuple(color),
                      stroke_width=int(stroke_w), stroke_fill=tuple(stroke))
        except Exception:
            continue
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _put_text(image: np.ndarray, x: int, y: int, text: str, size: int = 18,
              color_rgb=(255, 255, 255), stroke_rgb=(0, 0, 0), stroke_w: int = 2) -> np.ndarray:
    if _PIL_AVAILABLE:
        return _draw_texts_pil(image, [(x, y, text, size, color_rgb, stroke_rgb, stroke_w)])
    # 回退：cv2 仅支持 ASCII
    ascii_text = "".join(ch if ord(ch) < 128 else "?" for ch in str(text))
    cv2.putText(image, ascii_text, (int(x), int(y) + size), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, size / 32.0), (int(stroke_rgb[2]), int(stroke_rgb[1]), int(stroke_rgb[0])),
                int(stroke_w) + 2, cv2.LINE_AA)
    cv2.putText(image, ascii_text, (int(x), int(y) + size), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, size / 32.0), (int(color_rgb[2]), int(color_rgb[1]), int(color_rgb[0])),
                max(1, int(stroke_w)), cv2.LINE_AA)
    return image


# ══════════════════════════════════════════════════
# 检测框 + 四角点叠加
# ══════════════════════════════════════════════════
def draw_overlay(image: np.ndarray, bbox=None, keypoints=None, detections=None,
                 plate_text: str | None = None) -> np.ndarray:
    """在车辆图上叠加检测框与四角点，返回新图（不修改原图）。

    - detections：全部候选检测，非最佳候选以细橙色框绘制；
    - bbox/keypoints：最佳检测（粗青色框 + 绿色角点 + TL/TR/BR/BL 标签）；
    - plate_text：若给出，在最佳框上方绘制识别号码。
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("输入图像为空或类型非法")
    out = image.copy()
    h, w = out.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360.0)))

    # 1) 非最佳候选（细橙框）
    if detections:
        for det in detections:
            b = det.get("bbox")
            if b is None:
                continue
            is_best = bbox is not None and all(abs(float(a) - float(c)) < 1e-6 for a, c in zip(b, bbox))
            if is_best:
                continue
            x1, y1, x2, y2 = [int(round(float(v))) for v in b[:4]]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 140, 255), max(1, thickness - 1), cv2.LINE_AA)

    # 2) 最佳检测框（青色）
    best_bbox = bbox
    if best_bbox is None and detections:
        best_bbox = detections[0].get("bbox")
    if best_bbox is not None:
        x1, y1, x2, y2 = [int(round(float(v))) for v in best_bbox[:4]]
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), thickness + 1, cv2.LINE_AA)

    # 3) 四角点与标签
    kpts = keypoints
    if kpts is None and detections:
        kpts = detections[0].get("keypoints")
    labels = ["TL", "TR", "BR", "BL"]
    colors_rgb = [(0, 220, 120), (0, 200, 255), (255, 120, 80), (255, 220, 60)]
    if kpts is not None:
        for i, pt in enumerate(list(kpts)[:4]):
            px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
            color = colors_rgb[i % 4]
            cv2.circle(out, (px, py), max(4, thickness * 2 + 2), (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), max(3, thickness * 2), color, -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), max(5, thickness * 2 + 4), color, max(1, thickness - 1), cv2.LINE_AA)
            # 标签放在角点外侧（避免压住车牌）
            lx = px + 8 if i in (0, 3) else px - 26
            ly = py - 24 if i in (0, 1) else py + 6
            lx = int(np.clip(lx, 2, max(2, w - 34)))
            ly = int(np.clip(ly, 2, max(2, h - 24)))
            out = _put_text(out, lx, ly, labels[i], size=max(14, int(min(h, w) / 42)),
                            color_rgb=color, stroke_rgb=(0, 0, 0), stroke_w=2)

    # 4) 号码文字
    if plate_text:
        x1, y1 = int(max(0, float(best_bbox[0]))) if best_bbox is not None else 8, \
                 int(max(0, float(best_bbox[1]))) if best_bbox is not None else 8
        ty = max(2, y1 - max(30, int(min(h, w) / 22)))
        label = f"车牌: {plate_text}" if _PIL_AVAILABLE else f"Plate: {plate_text}"
        out = _put_text(out, max(4, x1), ty, label, size=max(16, int(min(h, w) / 32)),
                        color_rgb=(255, 255, 255), stroke_rgb=(20, 20, 20), stroke_w=2)
    return out


# ══════════════════════════════════════════════════
# 增强前后对比图
# ══════════════════════════════════════════════════
def make_enhancement_compare(before: np.ndarray, after: np.ndarray,
                             before_label: str = "增强前（透视矫正）",
                             after_label: str = "增强后（质量感知自适应）",
                             gap: int = 12, header: int = 40) -> np.ndarray:
    """生成「增强前 | 增强后」并排对比图（含标题栏）。"""
    if before is None or after is None:
        raise ValueError("对比图输入不能为空")
    bh, bw = before.shape[:2]
    # 统一高度（正常情况两者都是 440×140，直接并排）
    if after.shape[0] != bh:
        scale = bh / float(after.shape[0])
        after = cv2.resize(after, (max(1, int(round(after.shape[1] * scale))), bh),
                           interpolation=cv2.INTER_AREA)
    ah, aw = after.shape[:2]
    canvas = np.full((header + bh + gap * 2, bw + aw + gap * 3, 3), 28, dtype=np.uint8)
    canvas[header + gap:header + gap + bh, gap:gap + bw] = before
    canvas[header + gap:header + gap + ah, gap * 2 + bw:gap * 2 + bw + aw] = after
    # 边框
    cv2.rectangle(canvas, (gap - 1, header + gap - 1), (gap + bw, header + gap + bh), (90, 90, 90), 1)
    cv2.rectangle(canvas, (gap * 2 + bw - 1, header + gap - 1),
                  (gap * 2 + bw + aw, header + gap + ah), (90, 90, 90), 1)
    canvas = _put_text(canvas, gap, 8, before_label, size=20, color_rgb=(235, 235, 235),
                       stroke_rgb=(0, 0, 0), stroke_w=2)
    canvas = _put_text(canvas, gap * 2 + bw, 8, after_label, size=20, color_rgb=(120, 255, 200),
                       stroke_rgb=(0, 0, 0), stroke_w=2)
    return canvas


__all__ = [
    "imread_bgr",
    "imwrite_bgr",
    "draw_overlay",
    "make_enhancement_compare",
]
