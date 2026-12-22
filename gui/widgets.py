"""可复用界面控件：卡片、徽章、评分条、耗时芯片、图像画布与三种结果视图。

约定
----
* 所有控件只做「展示 + 轻交互」，不直接调用 ``src.pipeline``，不启动线程。
* 图像统一以 QImage 传入；BGR ndarray 用 ``bgr_to_qimage`` 转换。
* 深色科技风：背景 #081120 圆角画布 + 青色检测框 + 琥珀色四角点 + 标签 TL/TR/BR/BL。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .theme import BADGE_STYLES, BADGE_TEXT, COLORS, mono_font, rgba, ui_font

# ---------------------------------------------------------------------------
# 基础函数
# ---------------------------------------------------------------------------
def bgr_to_qimage(arr: Any) -> QImage:
    """OpenCV BGR ndarray → QImage（深拷贝，脱离 numpy 内存）。"""
    if arr is None:
        return QImage()
    try:
        a = np.asarray(arr)
    except Exception:
        return QImage()
    if a.size == 0 or a.ndim not in (2, 3):
        return QImage()
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    if a.shape[2] < 3:
        return QImage()
    rgb = np.ascontiguousarray(a[:, :, 2::-1])
    h, w = rgb.shape[:2]
    if w <= 0 or h <= 0:
        return QImage()
    image = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888)
    return image.copy()


def qimage_from_bgr_or_none(arr: Any) -> QImage:
    """``bgr_to_qimage`` 的容错版本：None / 空数组返回空 QImage。"""
    try:
        return bgr_to_qimage(arr)
    except Exception:
        return QImage()


def qimage_from_path(path: str | Path) -> QImage:
    """读取本地图片为 QImage（失败返回空 QImage）。"""
    try:
        text = str(path)
        if not text or not Path(text).is_file():
            return QImage()
        image = QImage(text)
        return image if not image.isNull() else QImage()
    except Exception:
        return QImage()


def elide_text(text: str, max_chars: int = 44) -> str:
    """按字符数截断长文本（用于卡片右上角小字）。"""
    text = str(text or "")
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 1)].rstrip() + "…"


# ---------------------------------------------------------------------------
# 检测叠加绘制（画布与检测可视化共用）
# ---------------------------------------------------------------------------
def draw_tag(
    painter: QPainter,
    text: str,
    *,
    bounds: QRectF | None = None,
    left: float | None = None,
    top: float | None = None,
    center: QPointF | None = None,
    fg: str = "#fde68a",
    bg: str = "#2a210c",
    border: str = "#fbbf24",
    font_size: int = 10,
) -> QRectF:
    """在指定位置绘制圆角小标签（自动夹在 bounds 内，避免被裁切）。"""
    text = str(text)
    font = ui_font(font_size, bold=True)
    painter.setFont(font)
    fm = QFontMetrics(font)
    w = float(fm.horizontalAdvance(text) + 10)
    h = float(fm.height() + 4)
    if center is not None:
        x = center.x() - w / 2.0
        y = center.y() - h / 2.0
    else:
        x = float(left or 0.0)
        y = float(top or 0.0)
    if bounds is not None:
        x = min(max(x, bounds.left() + 2.0), max(bounds.left() + 2.0, bounds.right() - w - 2.0))
        y = min(max(y, bounds.top() + 2.0), max(bounds.top() + 2.0, bounds.bottom() - h - 2.0))
    rect = QRectF(x, y, w, h)
    painter.setPen(QPen(QColor(border), 1.0))
    painter.setBrush(rgba(bg, 0.94))
    painter.drawRoundedRect(rect, 4.0, 4.0)
    painter.setPen(QColor(fg))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
    return rect


def paint_detection_overlay(
    painter: QPainter,
    map_pt: Callable[[float, float], QPointF],
    bounds: QRectF,
    *,
    bbox: Any = None,
    keypoints: Any = None,
    labels: bool = True,
    tag: str | None = None,
) -> None:
    """在 painter 上绘制检测框、四角点（TL/TR/BR/BL 标签）与可选标签。

    ``map_pt(x, y)`` 负责把原图坐标映射到控件坐标；``bounds`` 用于标签夹取。
    """
    bbox_rect: QRectF | None = None
    if bbox is not None:
        try:
            x1, y1, x2, y2 = (float(v) for v in bbox)
            p1 = map_pt(x1, y1)
            p2 = map_pt(x2, y2)
            bbox_rect = QRectF(p1, p2).normalized()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            # 外发光
            glow = QPen(rgba("#22d3ee", 0.20), 7.0)
            glow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(glow)
            painter.drawRoundedRect(bbox_rect.adjusted(-1.0, -1.0, 1.0, 1.0), 6.0, 6.0)
            # 主框
            pen = QPen(rgba("#22d3ee", 0.96), 2.0)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawRoundedRect(bbox_rect, 5.0, 5.0)
            # 四角加粗角标
            tick = max(7.0, min(16.0, bbox_rect.width() * 0.14))
            corner_pen = QPen(rgba("#ecfeff", 0.96), 2.4)
            corner_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(corner_pen)
            for cx, cy, sx, sy in (
                (bbox_rect.left(), bbox_rect.top(), 1.0, 1.0),
                (bbox_rect.right(), bbox_rect.top(), -1.0, 1.0),
                (bbox_rect.right(), bbox_rect.bottom(), -1.0, -1.0),
                (bbox_rect.left(), bbox_rect.bottom(), 1.0, -1.0),
            ):
                painter.drawLine(QPointF(cx, cy), QPointF(cx + sx * tick, cy))
                painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * tick))
        except Exception:
            bbox_rect = None

    # 四角点与标签
    pts: list[QPointF] = []
    if keypoints is not None:
        try:
            for kp in keypoints:
                if kp is None or len(kp) < 2:
                    continue
                pts.append(map_pt(float(kp[0]), float(kp[1])))
        except Exception:
            pts = []

    if pts:
        if len(pts) >= 4:
            painter.setPen(QPen(rgba("#fbbf24", 0.95), 2.0))
            painter.setBrush(rgba("#fbbf24", 0.08))
            painter.drawPolygon(QPolygonF(pts[:4]))
        for pt in pts:
            painter.setPen(QPen(rgba("#0a1220", 0.95), 1.6))
            painter.setBrush(QColor("#fbbf24"))
            painter.drawEllipse(pt, 4.2, 4.2)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rgba("#fff7d6", 0.96))
            painter.drawEllipse(pt, 1.5, 1.5)
        if labels and len(pts) >= 4:
            names = ("TL", "TR", "BR", "BL")
            cx = sum(p.x() for p in pts[:4]) / 4.0
            cy = sum(p.y() for p in pts[:4]) / 4.0
            for name, pt in zip(names, pts[:4]):
                dx = pt.x() - cx
                dy = pt.y() - cy
                norm = max((dx * dx + dy * dy) ** 0.5, 1.0)
                center = QPointF(pt.x() + dx / norm * 15.0, pt.y() + dy / norm * 15.0)
                draw_tag(
                    painter,
                    name,
                    center=center,
                    bounds=bounds,
                    fg="#fde68a",
                    bg="#2a210c",
                    border="#fbbf24",
                    font_size=9,
                )

    # 检测框标签（最后绘制，保证在顶层）
    if bbox_rect is not None and tag:
        draw_tag(
            painter,
            tag,
            left=bbox_rect.left(),
            top=bbox_rect.top() - 22.0,
            bounds=bounds,
            fg="#9ff3ff",
            bg="#0b2a3a",
            border="#22d3ee",
            font_size=10,
        )


# ---------------------------------------------------------------------------
# 卡片容器
# ---------------------------------------------------------------------------
class Card(QFrame):
    """圆角卡片：标题行（渐变竖条 + 标题 + 右侧可追加小控件）+ 内容区。"""

    def __init__(
        self,
        title: str = "",
        parent: QWidget | None = None,
        *,
        margins: tuple[int, int, int, int] = (12, 10, 12, 10),
        spacing: int = 8,
        object_name: str = "card",
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(*margins)
        self._root.setSpacing(spacing)
        self.header: QHBoxLayout | None = None
        self.title_label: QLabel | None = None
        if title:
            self._build_header(title)

    def _build_header(self, title: str) -> None:
        self.header = QHBoxLayout()
        self.header.setContentsMargins(0, 0, 0, 0)
        self.header.setSpacing(6)
        bar = QFrame()
        bar.setObjectName("accentBar")
        bar.setFixedSize(3, 13)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("sectionTitle")
        self.header.addWidget(bar)
        self.header.addWidget(self.title_label)
        self.header.addStretch(1)
        self._root.addLayout(self.header)

    def add_header_widget(self, widget: QWidget) -> QWidget:
        """向标题行右侧追加小控件（小字/徽章/按钮）。"""
        if self.header is not None:
            self.header.addWidget(widget)
        return widget

    def add_widget(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self._root.addWidget(widget, stretch)
        return widget

    def add_layout(self, layout, stretch: int = 0):
        self._root.addLayout(layout, stretch)
        return layout

    def add_stretch(self, stretch: int = 1) -> None:
        self._root.addStretch(stretch)


# ---------------------------------------------------------------------------
# 状态徽章
# ---------------------------------------------------------------------------
class StatusBadge(QLabel):
    """状态徽章：绿=识别成功 / 黄=待人工复核 / 红=识别失败 / 蓝=已复核 / 灰=待识别。"""

    def __init__(self, state: str = "idle", *, text: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("statusBadge")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(26)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self._state = "idle"
        self._plain = ""
        self.set_state(state, text)

    def set_state(self, state: str, text: str | None = None) -> None:
        state = state if state in BADGE_STYLES else "idle"
        full = str(text) if text is not None else BADGE_TEXT.get(state, state)
        fg, bg, border = BADGE_STYLES[state]
        self._state = state
        self._plain = full
        self.setText(f"●  {full}")
        self.setStyleSheet(
            "QLabel#statusBadge {"
            f" color: {fg}; background-color: {bg}; border: 1px solid {border};"
            " border-radius: 13px; padding: 3px 12px; font-size: 12px; font-weight: 700;"
            "}"
        )
        self.setToolTip(full)

    @property
    def state(self) -> str:
        return self._state

    @property
    def plain_text(self) -> str:
        """不含圆点的状态文字（如「识别成功」「已复核」）。"""
        return self._plain


# ---------------------------------------------------------------------------
# 评分条
# ---------------------------------------------------------------------------
class ScoreBar(QWidget):
    """评分条：标题 + 数值 + 带阈值分区的进度条。"""

    def __init__(
        self,
        title: str,
        *,
        thresholds: tuple[float, float] = (0.55, 0.80),
        palette: tuple[str, str, str] = ("#f87171", "#fbbf24", "#34d399"),
        tooltip: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("scoreBar")
        self.title = title
        self._thresholds = (float(thresholds[0]), float(thresholds[1]))
        self._palette = palette
        self._value: float | None = None
        self.setFixedHeight(42)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)

    # ---- 数据 -------------------------------------------------------------
    def set_value(self, value: Any) -> None:
        try:
            self._value = None if value is None else float(value)
        except (TypeError, ValueError):
            self._value = None
        self.update()

    def value(self) -> float | None:
        return self._value

    def value_text(self) -> str:
        return "—" if self._value is None else f"{self._value:.3f}"

    def _color_for(self, value: float | None) -> QColor:
        if value is None:
            return QColor(COLORS["muted"])
        v = max(0.0, min(1.0, float(value)))
        t0, t1 = self._thresholds
        if v < t0:
            return QColor(self._palette[0])
        if v < t1:
            return QColor(self._palette[1])
        return QColor(self._palette[2])

    # ---- 绘制 -------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        if w <= 0:
            painter.end()
            return

        # 标题（左）与数值（右）
        painter.setFont(ui_font(11))
        painter.setPen(QColor(COLORS["muted"]))
        painter.drawText(
            QRectF(0.0, 0.0, max(10.0, w - 56.0), 16.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self.title,
        )
        painter.setFont(mono_font(14, bold=True))
        painter.setPen(self._color_for(self._value))
        painter.drawText(
            QRectF(max(0.0, w - 60.0), 0.0, 60.0, 16.0),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self.value_text(),
        )

        # 轨道
        track = QRectF(0.0, 23.0, w, 7.0)
        track_path = QPainterPath()
        track_path.addRoundedRect(track, 3.5, 3.5)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(COLORS["track"]))
        painter.drawPath(track_path)
        painter.save()
        painter.setClipPath(track_path)
        t0, t1 = self._thresholds
        painter.fillRect(QRectF(0.0, 23.0, w * t0, 7.0), rgba(self._palette[0], 0.30))
        painter.fillRect(QRectF(w * t0, 23.0, w * (t1 - t0), 7.0), rgba(self._palette[1], 0.30))
        painter.fillRect(QRectF(w * t1, 23.0, w * (1.0 - t1), 7.0), rgba(self._palette[2], 0.30))
        painter.restore()

        # 阈值刻度
        for t in (t0, t1):
            painter.setPen(QPen(rgba("#e9f1ff", 0.32), 1.0))
            painter.drawLine(QPointF(w * t, 21.5), QPointF(w * t, 31.5))

        # 填充条
        if self._value is not None:
            v = max(0.0, min(1.0, self._value))
            fill_w = max(7.0, v * w)
            color = self._color_for(self._value)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rgba(color.name(), 0.96))
            painter.drawRoundedRect(QRectF(0.0, 23.0, fill_w, 7.0), 3.5, 3.5)
            painter.setBrush(rgba("#ffffff", 0.9))
            painter.drawEllipse(QPointF(min(w - 3.5, max(3.5, fill_w)), 26.5), 2.0, 2.0)
        painter.end()


# ---------------------------------------------------------------------------
# 耗时芯片
# ---------------------------------------------------------------------------
class MetricChip(QFrame):
    """单个耗时指标：名称（小字）+ 数值（等宽字体，ms）。"""

    def __init__(self, name: str, *, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("metricChip")
        self.name = name
        self._ms: float | None = None
        self.setMinimumHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QFrame#metricChip { background-color: #0b1628; border: 1px solid #1b3050; border-radius: 8px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(0)
        self.name_label = QLabel(name)
        self.name_label.setStyleSheet("color: #7f97b8; font-size: 10px; background: transparent; border: none;")
        self.value_label = QLabel("—")
        self.value_label.setFont(mono_font(13, bold=True))
        self.value_label.setStyleSheet(
            f"color: #7de9ff; font-size: 13px; font-weight: 700; background: transparent; border: none;"
        )
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.name_label)
        layout.addWidget(self.value_label)
        if tooltip:
            self.setToolTip(tooltip)

    def set_value(self, ms: Any) -> None:
        if ms is None or ms == "":
            self._ms = None
            self.value_label.setText("—")
            return
        try:
            self._ms = float(ms)
        except (TypeError, ValueError):
            self._ms = None
            self.value_label.setText("—")
            return
        self.value_label.setText(f"{self._ms:.1f} ms")

    def set_text(self, text: str) -> None:
        self._ms = None
        self.value_label.setText(str(text))

    def value_ms(self) -> float | None:
        return self._ms

    def value_text(self) -> str:
        return self.value_label.text()


# ---------------------------------------------------------------------------
# 原始图像画布（缩放 / 平移 / 叠加检测框与四角点）
# ---------------------------------------------------------------------------
class ImageCanvas(QWidget):
    """原始车辆图像画布：滚轮缩放、拖拽平移、双击适应，叠加检测框与四角点。"""

    zoomChanged = Signal(float)

    PLACEHOLDER_TITLE = "等待导入车辆图片"
    PLACEHOLDER_HINT = "点击顶部「导入图片」，或把 JPG / PNG 文件直接拖入窗口"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageCanvas")
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._image: QImage = QImage()
        self._overlay: dict[str, Any] | None = None
        self._scale: float = 1.0
        self._offset = QPointF(0.0, 0.0)
        self._fit: bool = True
        self._dragging: bool = False
        self._drag_pos = QPointF()
        self._drag_origin = QPointF()
        self._placeholder_title = self.PLACEHOLDER_TITLE
        self._placeholder_hint = self.PLACEHOLDER_HINT
        self._tip = "滚轮缩放 · 按住左键拖拽平移 · 双击适应窗口"

    # ---- 数据接口 ---------------------------------------------------------
    def set_placeholder(self, title: str | None = None, hint: str | None = None) -> None:
        if title is not None:
            self._placeholder_title = title
        if hint is not None:
            self._placeholder_hint = hint
        self.update()

    def set_image_qimage(self, image: QImage, *, fit: bool = True) -> None:
        """设置要显示的图像；``fit=True`` 时自动适应窗口。"""
        self._image = image if isinstance(image, QImage) else QImage()
        self._fit = True
        self._fit_to_window()
        self.update()

    def set_image_bgr(self, arr: Any, *, fit: bool = True) -> None:
        self.set_image_qimage(bgr_to_qimage(arr), fit=fit)

    def clear_image(self) -> None:
        self._image = QImage()
        self._overlay = None
        self._fit = True
        self._scale = 1.0
        self._offset = QPointF(0.0, 0.0)
        self.zoomChanged.emit(1.0)
        self.update()

    def has_image(self) -> bool:
        return not self._image.isNull()

    def image_size(self) -> tuple[int, int]:
        if self._image.isNull():
            return 0, 0
        return int(self._image.width()), int(self._image.height())

    def set_overlay(
        self,
        *,
        bbox: Any = None,
        keypoints: Any = None,
        tag: str | None = None,
        labels: bool = True,
    ) -> None:
        """叠加检测框/四角点；传 None 清除。"""
        if bbox is None and keypoints is None:
            self._overlay = None
        else:
            self._overlay = {"bbox": bbox, "keypoints": keypoints, "tag": tag, "labels": bool(labels)}
        self.update()

    def clear_overlay(self) -> None:
        self._overlay = None
        self.update()

    def overlay(self) -> dict[str, Any] | None:
        return self._overlay

    # ---- 缩放接口 ---------------------------------------------------------
    def _fit_to_window(self) -> None:
        if self._image.isNull():
            self._scale = 1.0
            self._offset = QPointF(0.0, 0.0)
            self._fit = True
            self.zoomChanged.emit(1.0)
            return
        iw = float(self._image.width())
        ih = float(self._image.height())
        avail_w = max(40.0, self.width() - 28.0)
        avail_h = max(40.0, self.height() - 28.0)
        scale = min(avail_w / iw, avail_h / ih)
        scale = max(0.01, min(scale, 6.0))
        self._scale = scale
        self._offset = QPointF(
            (self.width() - iw * scale) / 2.0,
            (self.height() - ih * scale) / 2.0,
        )
        self._fit = True
        self.zoomChanged.emit(self.zoom_percent())

    def fit_to_window(self) -> None:
        self._fit_to_window()
        self.update()

    def _clamp_offset(self) -> None:
        if self._image.isNull():
            return
        iw = self._image.width() * self._scale
        ih = self._image.height() * self._scale
        w = float(self.width())
        h = float(self.height())
        margin = 56.0
        min_x, max_x = margin - iw, w - margin
        min_y, max_y = margin - ih, h - margin
        if min_x > max_x:
            min_x = max_x = (w - iw) / 2.0
        if min_y > max_y:
            min_y = max_y = (h - ih) / 2.0
        self._offset = QPointF(
            min(max(self._offset.x(), min_x), max_x),
            min(max(self._offset.y(), min_y), max_y),
        )

    def _zoom_by(self, factor: float, anchor: QPointF | None = None) -> None:
        if self._image.isNull():
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        old = self._scale
        new = max(0.04, min(old * float(factor), 24.0))
        if abs(new - old) < 1e-6:
            return
        img_x = (anchor.x() - self._offset.x()) / old
        img_y = (anchor.y() - self._offset.y()) / old
        self._scale = new
        self._offset = QPointF(anchor.x() - img_x * new, anchor.y() - img_y * new)
        self._fit = False
        self._clamp_offset()
        self.zoomChanged.emit(self.zoom_percent())
        self.update()

    def zoom_in(self) -> None:
        self._zoom_by(1.25)

    def zoom_out(self) -> None:
        self._zoom_by(0.8)

    def zoom_percent(self) -> float:
        return float(self._scale * 100.0)

    def zoom_label(self) -> str:
        if self._image.isNull():
            return "—"
        return f"{self._scale * 100.0:.0f}%"

    # ---- 事件 -------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._fit:
            self._fit_to_window()
        else:
            self._clamp_offset()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._image.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        steps = delta / 120.0
        factor = 1.16 ** steps
        self._zoom_by(factor, event.position())
        event.accept()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._image.isNull():
            self._dragging = True
            self._drag_pos = event.position()
            self._drag_origin = QPointF(self._offset)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging and not self._image.isNull():
            delta = event.position() - self._drag_pos
            self._offset = self._drag_origin + delta
            self._fit = False
            self._clamp_offset()
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and not self._image.isNull():
            self.fit_to_window()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    # ---- 绘制 -------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect())
        outer = rect.adjusted(0.5, 0.5, -0.5, -0.5)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(outer, 10.0, 10.0)
        painter.setClipPath(clip_path)

        # 背景渐变 + 细网格
        gradient = QLinearGradient(0.0, 0.0, 0.0, float(self.height()))
        gradient.setColorAt(0.0, QColor("#0a1424"))
        gradient.setColorAt(1.0, QColor("#070f1c"))
        painter.fillRect(rect, gradient)
        painter.setPen(QPen(rgba("#1c3352", 0.34), 1.0))
        step = 36
        for x in range(0, int(self.width()) + step, step):
            painter.drawLine(x, 0, x, int(self.height()))
        for y in range(0, int(self.height()) + step, step):
            painter.drawLine(0, y, int(self.width()), y)

        if self._image.isNull():
            self._paint_placeholder(painter, rect)
        else:
            target = QRectF(
                self._offset.x(),
                self._offset.y(),
                self._image.width() * self._scale,
                self._image.height() * self._scale,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#04070d"))
            painter.drawRect(target.adjusted(-2, -2, 2, 2))
            painter.drawImage(target, self._image)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(rgba("#22d3ee", 0.42), 1.0))
            painter.drawRect(target)
            if self._overlay:
                overlay = self._overlay

                def map_pt(x: float, y: float) -> QPointF:
                    return QPointF(target.left() + x * self._scale, target.top() + y * self._scale)

                paint_detection_overlay(
                    painter,
                    map_pt,
                    target.adjusted(-6, -6, 6, 6),
                    bbox=overlay.get("bbox"),
                    keypoints=overlay.get("keypoints"),
                    labels=bool(overlay.get("labels", True)),
                    tag=overlay.get("tag"),
                )

        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(COLORS["card_border"]), 1.0))
        painter.drawRoundedRect(outer, 10.0, 10.0)
        painter.end()

    def _paint_placeholder(self, painter: QPainter, rect: QRectF) -> None:
        cx = rect.center().x()
        cy = rect.center().y()
        pw, ph = 200.0, 64.0
        plate_rect = QRectF(cx - pw / 2.0, cy - 98.0, pw, ph)

        # 柔光
        glow = QLinearGradient(plate_rect.left(), plate_rect.top(), plate_rect.right(), plate_rect.bottom())
        glow.setColorAt(0.0, rgba("#22d3ee", 0.16))
        glow.setColorAt(0.5, rgba("#3b82f6", 0.10))
        glow.setColorAt(1.0, rgba("#8b5cf6", 0.12))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawRoundedRect(plate_rect, 14.0, 14.0)

        # 车牌轮廓
        painter.setPen(QPen(rgba("#22d3ee", 0.72), 1.6))
        painter.setBrush(rgba("#0b2036", 0.94))
        painter.drawRoundedRect(plate_rect, 10.0, 10.0)
        painter.setPen(QPen(rgba("#22d3ee", 0.30), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(plate_rect.adjusted(5.0, 5.0, -5.0, -5.0), 7.0, 7.0)
        painter.setFont(ui_font(21, bold=True, letter_spacing=2.0))
        painter.setPen(rgba("#7de9ff", 0.94))
        painter.drawText(plate_rect, Qt.AlignmentFlag.AlignCenter, "车牌识别")

        # 螺丝装饰
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(rgba("#22d3ee", 0.62))
        for sx in (plate_rect.left() + 10.0, plate_rect.right() - 10.0):
            painter.drawEllipse(QPointF(sx, plate_rect.center().y()), 2.2, 2.2)

        # 四角取景框
        bracket = 22.0
        br = plate_rect.adjusted(-20.0, -18.0, 20.0, 18.0)
        painter.setPen(QPen(rgba("#22d3ee", 0.55), 2.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for bx, by, sx, sy in (
            (br.left(), br.top(), 1.0, 1.0),
            (br.right(), br.top(), -1.0, 1.0),
            (br.right(), br.bottom(), -1.0, -1.0),
            (br.left(), br.bottom(), 1.0, -1.0),
        ):
            painter.drawLine(QPointF(bx, by), QPointF(bx + sx * bracket, by))
            painter.drawLine(QPointF(bx, by), QPointF(bx, by + sy * bracket))

        # 标题与提示
        painter.setFont(ui_font(15, bold=True))
        painter.setPen(QColor("#dbe8ff"))
        painter.drawText(
            QRectF(cx - 280.0, plate_rect.bottom() + 28.0, 560.0, 26.0),
            Qt.AlignmentFlag.AlignCenter,
            self._placeholder_title,
        )
        painter.setFont(ui_font(12))
        painter.setPen(QColor(COLORS["muted"]))
        painter.drawText(
            QRectF(cx - 320.0, plate_rect.bottom() + 58.0, 640.0, 22.0),
            Qt.AlignmentFlag.AlignCenter,
            self._placeholder_hint,
        )
        if rect.height() > 360.0:
            painter.setFont(ui_font(11))
            painter.setPen(QColor(COLORS["muted_soft"]))
            painter.drawText(
                QRectF(cx - 320.0, plate_rect.bottom() + 88.0, 640.0, 20.0),
                Qt.AlignmentFlag.AlignCenter,
                "支持单张识别与批量队列 · 结果自动写入历史记录，可导出 CSV",
            )


# ---------------------------------------------------------------------------
# 检测结果可视化（裁剪放大 + 框 + 四角点 + TL/TR/BR/BL 标签）
# ---------------------------------------------------------------------------
class DetectionView(QWidget):
    """检测结果可视化：对原图按检测框裁剪放大，叠加检测框、四角点与角点标签。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("detectionView")
        self.setMinimumSize(160, 72)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._image: QImage = QImage()
        self._bbox: list[float] | None = None
        self._keypoints: list[list[float]] | None = None
        self._det_conf: float | None = None
        self._state = "empty"  # empty / detection / no_detection
        self._message = "识别后显示检测框与四角点"

    def clear(self, message: str = "识别后显示检测框与四角点") -> None:
        self._image = QImage()
        self._bbox = None
        self._keypoints = None
        self._det_conf = None
        self._state = "empty"
        self._message = message
        self.update()

    def set_result(self, result: dict[str, Any] | None, *, fallback_image: QImage | None = None) -> None:
        """根据 pipeline 结果更新视图；``result`` 为 None 时回到占位状态。"""
        self._image = QImage()
        self._bbox = None
        self._keypoints = None
        self._det_conf = None
        self._message = ""
        if not result:
            self._state = "empty"
            self._message = "识别后显示检测框与四角点"
            self.update()
            return

        image = qimage_from_bgr_or_none(result.get("original_image"))
        if image.isNull() and fallback_image is not None and not fallback_image.isNull():
            image = fallback_image
        self._image = image

        try:
            bbox = result.get("bbox")
            if bbox is not None and len(bbox) == 4:
                self._bbox = [float(v) for v in bbox]
        except Exception:
            self._bbox = None
        try:
            kps = result.get("keypoints")
            if kps is not None:
                parsed = [[float(p[0]), float(p[1])] for p in kps if p is not None and len(p) >= 2]
                if parsed:
                    self._keypoints = parsed
        except Exception:
            self._keypoints = None
        try:
            det = result.get("detection_confidence")
            self._det_conf = None if det is None else float(det)
        except (TypeError, ValueError):
            self._det_conf = None

        if image.isNull() or self._bbox is None:
            self._state = "no_detection"
            status = str(result.get("status") or "")
            if status == "failed":
                self._message = "未检测到车牌 · 识别失败"
            else:
                self._message = "未检测到车牌（无检测框）"
        else:
            self._state = "detection"
        self.update()

    def has_detection(self) -> bool:
        return self._state == "detection"

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        painter.setClipPath(path)
        painter.fillRect(rect, QColor("#081120"))

        if self._state == "empty":
            self._paint_placeholder(painter, rect, "◈", self._message, QColor(COLORS["muted"]))
            painter.end()
            return

        if self._state == "no_detection" or self._image.isNull() or self._bbox is None:
            failed = str(self._message).find("失败") >= 0
            color = QColor(COLORS["danger"] if failed else COLORS["warning"])
            self._paint_placeholder(painter, rect, "⊘", self._message, color)
            painter.end()
            return

        iw = float(self._image.width())
        ih = float(self._image.height())
        x1, y1, x2, y2 = self._bbox
        x1, x2 = sorted((max(0.0, min(iw, x1)), max(0.0, min(iw, x2))))
        y1, y2 = sorted((max(0.0, min(ih, y1)), max(0.0, min(ih, y2))))
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)

        avail = rect.adjusted(8.0, 8.0, -8.0, -8.0)
        if avail.width() <= 10.0 or avail.height() <= 10.0:
            painter.end()
            return
        aspect = avail.width() / avail.height()

        # 以车牌为中心裁一块与画布同比例的窗口，保证检测框与角点清晰可见
        crop_h = max(bh * 2.0, 96.0)
        crop_w = crop_h * aspect
        min_w = bw * 1.35
        if crop_w < min_w:
            crop_w = min_w
            crop_h = crop_w / aspect
        if crop_w > iw:
            crop_w = iw
            crop_h = crop_w / aspect
        if crop_h > ih:
            crop_h = ih
            crop_w = crop_h * aspect
        if crop_w > iw:
            crop_w = iw
        if crop_h > ih:
            crop_h = ih
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        crop_x1 = max(0.0, min(iw - crop_w, cx - crop_w / 2.0))
        crop_y1 = max(0.0, min(ih - crop_h, cy - crop_h / 2.0))
        crop_x2 = crop_x1 + crop_w
        crop_y2 = crop_y1 + crop_h

        target = QRectF(avail.left(), avail.top(), avail.width(), avail.height())
        source = QRectF(crop_x1, crop_y1, crop_w, crop_h)
        painter.drawImage(target, self._image, source)
        # 压暗四周，突出检测区域
        vignette = QLinearGradient(target.left(), target.top(), target.left(), target.bottom())
        vignette.setColorAt(0.0, rgba("#04070d", 0.34))
        vignette.setColorAt(0.25, rgba("#04070d", 0.0))
        vignette.setColorAt(0.75, rgba("#04070d", 0.0))
        vignette.setColorAt(1.0, rgba("#04070d", 0.34))
        painter.fillRect(target, QBrush(vignette))

        sx = target.width() / crop_w
        sy = target.height() / crop_h

        def map_pt(px: float, py: float) -> QPointF:
            return QPointF(target.left() + (px - crop_x1) * sx, target.top() + (py - crop_y1) * sy)

        tag = "车牌检测"
        if self._det_conf is not None:
            tag = f"车牌 · 置信度 {self._det_conf:.2f}"
        paint_detection_overlay(
            painter,
            map_pt,
            target.adjusted(-4.0, -4.0, 4.0, 4.0),
            bbox=self._bbox,
            keypoints=self._keypoints,
            labels=True,
            tag=tag,
        )
        painter.setClipping(False)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(rgba("#22d3ee", 0.30), 1.0))
        painter.drawRoundedRect(rect, 9.0, 9.0)
        painter.end()

    @staticmethod
    def _paint_placeholder(painter: QPainter, rect: QRectF, icon: str, message: str, color: QColor) -> None:
        cx = rect.center().x()
        cy = rect.center().y()
        painter.setFont(ui_font(20, bold=True))
        painter.setPen(rgba(color.name(), 0.92))
        painter.drawText(QRectF(cx - 20.0, cy - 30.0, 40.0, 28.0), Qt.AlignmentFlag.AlignCenter, icon)
        painter.setFont(ui_font(12))
        painter.setPen(rgba(color.name(), 0.88))
        painter.drawText(QRectF(cx - rect.width() / 2.0 + 8.0, cy + 2.0, rect.width() - 16.0, 22.0), Qt.AlignmentFlag.AlignCenter, message)
        # 虚线边框
        pen = QPen(rgba(color.name(), 0.35), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(6.0, 6.0, -6.0, -6.0), 7.0, 7.0)


# ---------------------------------------------------------------------------
# 透视矫正车牌视图
# ---------------------------------------------------------------------------
class FitImageView(QWidget):
    """按比例居中显示一张图（用于透视矫正车牌）；无图时显示占位提示。"""

    def __init__(self, *, placeholder: str = "识别后显示透视矫正车牌", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("fitImageView")
        self.setMinimumSize(120, 64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._image = QImage()
        self._placeholder = placeholder
        self._badge = ""
        self._state = "empty"  # empty / image / missing
        self._missing_text = "无车牌图像"

    def clear(self, placeholder: str | None = None) -> None:
        if placeholder is not None:
            self._placeholder = placeholder
        self._image = QImage()
        self._badge = ""
        self._state = "empty"
        self.update()

    def set_missing(self, text: str = "未生成矫正车牌") -> None:
        self._image = QImage()
        self._badge = ""
        self._state = "missing"
        self._missing_text = text
        self.update()

    def set_image_qimage(self, image: QImage, *, badge: str = "") -> None:
        if image is None or image.isNull():
            self.set_missing()
            return
        self._image = image
        self._badge = str(badge or "")
        self._state = "image"
        self.update()

    def set_bgr(self, arr: Any, *, badge: str = "") -> None:
        self.set_image_qimage(bgr_to_qimage(arr), badge=badge)

    def has_image(self) -> bool:
        return self._state == "image" and not self._image.isNull()

    def image_size(self) -> tuple[int, int]:
        if self._image.isNull():
            return 0, 0
        return int(self._image.width()), int(self._image.height())

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        painter.setClipPath(path)
        painter.fillRect(rect, QColor("#081120"))

        if self._state != "image" or self._image.isNull():
            color = QColor(COLORS["muted"] if self._state == "empty" else COLORS["warning"])
            text = self._placeholder if self._state == "empty" else self._missing_text
            self._paint_placeholder(painter, rect, "▭", text, color)
            painter.end()
            return

        iw = float(self._image.width())
        ih = float(self._image.height())
        avail = rect.adjusted(8.0, 7.0, -8.0, -7.0)
        scale = min(avail.width() / iw, avail.height() / ih)
        dw = iw * scale
        dh = ih * scale
        target = QRectF(avail.center().x() - dw / 2.0, avail.center().y() - dh / 2.0, dw, dh)

        img_path = QPainterPath()
        img_path.addRoundedRect(target, 5.0, 5.0)
        painter.save()
        painter.setClipPath(img_path)
        painter.drawImage(target, self._image)
        painter.restore()
        painter.setPen(QPen(rgba("#22d3ee", 0.55), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(target, 5.0, 5.0)
        if self._badge:
            draw_tag(
                painter,
                self._badge,
                left=target.left() + 5.0,
                top=target.top() + 5.0,
                bounds=target.adjusted(2.0, 2.0, -2.0, -2.0),
                fg="#9ff3ff",
                bg="#0b2a3a",
                border="#22d3ee",
                font_size=9,
            )
        painter.end()

    @staticmethod
    def _paint_placeholder(painter: QPainter, rect: QRectF, icon: str, message: str, color: QColor) -> None:
        cx = rect.center().x()
        cy = rect.center().y()
        painter.setFont(ui_font(19, bold=True))
        painter.setPen(rgba(color.name(), 0.9))
        painter.drawText(QRectF(cx - 20.0, cy - 28.0, 40.0, 26.0), Qt.AlignmentFlag.AlignCenter, icon)
        painter.setFont(ui_font(12))
        painter.setPen(rgba(color.name(), 0.9))
        painter.drawText(QRectF(cx - rect.width() / 2.0 + 8.0, cy + 2.0, rect.width() - 16.0, 22.0), Qt.AlignmentFlag.AlignCenter, message)
        pen = QPen(rgba(color.name(), 0.32), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect.adjusted(6.0, 6.0, -6.0, -6.0), 7.0, 7.0)


# ---------------------------------------------------------------------------
# 增强前后对比视图
# ---------------------------------------------------------------------------
class CompareView(QWidget):
    """并排展示「增强前 · 透视矫正」与「增强后 · 送入 LPRNet」；未启用增强时右侧显示说明。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("compareView")
        self.setMinimumSize(260, 84)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._before = QImage()
        self._after = QImage()
        self._state = "empty"  # empty / compare / no_after
        self._after_placeholder = "未启用增强"
        self._before_caption = "增强前 · 透视矫正结果"
        self._after_caption = "增强后 · 送入 LPRNet"

    def clear(self, message: str = "识别后显示增强前后对比") -> None:
        self._before = QImage()
        self._after = QImage()
        self._state = "empty"
        self._placeholder_message = message
        self.update()

    def set_data(
        self,
        before: QImage | None,
        after: QImage | None,
        *,
        after_placeholder: str = "未启用增强",
    ) -> None:
        """``before``=透视矫正图，``after``=增强后送识别图（未增强时传 None）。"""
        if before is None or before.isNull():
            self._before = QImage()
            self._after = QImage()
            self._state = "empty"
            self._placeholder_message = "未生成对比图（无车牌图像）"
            self.update()
            return
        self._before = before
        self._after = after if (after is not None and not after.isNull()) else QImage()
        self._after_placeholder = str(after_placeholder or "未启用增强")
        self._state = "compare" if not self._after.isNull() else "no_after"
        self.update()

    def has_data(self) -> bool:
        return self._state != "empty" and not self._before.isNull()

    def has_after(self) -> bool:
        return self._state == "compare" and not self._after.isNull()

    @staticmethod
    def _draw_placeholder(painter: QPainter, panel: QRectF, text: str, color: QColor) -> None:
        painter.setPen(QPen(rgba(color.name(), 0.36), 1.0, Qt.PenStyle.DashLine))
        painter.setBrush(rgba("#0a1626", 0.7))
        painter.drawRoundedRect(panel, 6.0, 6.0)
        painter.setFont(ui_font(11))
        painter.setPen(rgba(color.name(), 0.92))
        painter.drawText(panel, Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 9.0, 9.0)
        painter.setClipPath(path)
        painter.fillRect(rect, QColor("#081120"))

        if self._state == "empty" or self._before.isNull():
            text = getattr(self, "_placeholder_message", "识别后显示增强前后对比")
            cx = rect.center().x()
            cy = rect.center().y()
            painter.setFont(ui_font(18, bold=True))
            painter.setPen(rgba(COLORS["muted"], 0.9))
            painter.drawText(QRectF(cx - 20.0, cy - 26.0, 40.0, 24.0), Qt.AlignmentFlag.AlignCenter, "⇄")
            painter.setFont(ui_font(12))
            painter.setPen(rgba(COLORS["muted"], 0.9))
            painter.drawText(QRectF(cx - rect.width() / 2.0 + 8.0, cy + 2.0, rect.width() - 16.0, 22.0), Qt.AlignmentFlag.AlignCenter, text)
            painter.end()
            return

        content = rect.adjusted(8.0, 6.0, -8.0, -6.0)
        gap = 30.0
        caption_h = 18.0
        col_w = (content.width() - gap) / 2.0
        if col_w <= 20.0:
            painter.end()
            return
        img_h = max(10.0, content.height() - caption_h - 2.0)
        before_panel = QRectF(content.left(), content.top(), col_w, img_h)
        after_panel = QRectF(content.left() + col_w + gap, content.top(), col_w, img_h)

        def draw_one(image: QImage, panel: QRectF, caption: str, accent: bool) -> None:
            iw = float(image.width())
            ih = float(image.height())
            if iw <= 0 or ih <= 0:
                return
            scale = min(panel.width() / iw, panel.height() / ih)
            dw = iw * scale
            dh = ih * scale
            target = QRectF(panel.center().x() - dw / 2.0, panel.center().y() - dh / 2.0, dw, dh)
            img_path = QPainterPath()
            img_path.addRoundedRect(target, 5.0, 5.0)
            painter.save()
            painter.setClipPath(img_path)
            painter.drawImage(target, image)
            painter.restore()
            border = rgba("#22d3ee" if accent else "#4b6488", 0.72 if accent else 0.55)
            painter.setPen(QPen(border, 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(target, 5.0, 5.0)
            painter.setFont(ui_font(10))
            painter.setPen(QColor("#9fb6d6" if not accent else "#9ff3ff"))
            painter.drawText(
                QRectF(panel.left(), panel.bottom() + 3.0, panel.width(), caption_h),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                caption,
            )

        draw_one(self._before, before_panel, self._before_caption, accent=False)
        if self._state == "compare":
            draw_one(self._after, after_panel, self._after_caption, accent=True)
        else:
            self._draw_placeholder(
                painter,
                after_panel.adjusted(0.0, 0.0, 0.0, 0.0),
                self._after_placeholder,
                QColor(COLORS["muted"]),
            )
            painter.setFont(ui_font(10))
            painter.setPen(QColor("#7f97b8"))
            painter.drawText(
                QRectF(after_panel.left(), after_panel.bottom() + 3.0, after_panel.width(), caption_h),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                "增强未启用 · 直接使用透视结果送识别",
            )

        # 中间箭头
        arrow_center = QPointF(content.center().x(), content.top() + img_h / 2.0)
        painter.setFont(ui_font(18, bold=True))
        painter.setPen(rgba("#22d3ee", 0.92))
        painter.drawText(
            QRectF(arrow_center.x() - gap / 2.0, arrow_center.y() - 14.0, gap, 28.0),
            Qt.AlignmentFlag.AlignCenter,
            "→",
        )
        painter.end()


# ---------------------------------------------------------------------------
# 自定义复选框（在 QSS 指示器上绘制对勾）与下拉框（自绘箭头）
# ---------------------------------------------------------------------------
class ToggleCheckBox(QCheckBox):
    """带自绘对勾的复选框（QSS 只能画底色，不能画勾）。"""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self.isChecked():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        h = float(self.height())
        x0 = 0.0
        y0 = (h - 18.0) / 2.0
        pen = QPen(QColor("#06222e"))
        pen.setWidthF(2.4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath()
        path.moveTo(x0 + 4.6, y0 + 9.2)
        path.lineTo(x0 + 7.9, y0 + 12.5)
        path.lineTo(x0 + 13.7, y0 + 5.6)
        painter.drawPath(path)
        painter.end()


class RegionComboBox(QComboBox):
    """地区提示下拉框：自绘下拉箭头，与深色主题统一。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(96)
        self.setFixedHeight(28)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        cx = w - 13.0
        cy = h / 2.0
        pen = QPen(QColor(COLORS["muted"]))
        pen.setWidthF(1.6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        path = QPainterPath()
        path.moveTo(cx - 4.0, cy - 2.0)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 4.0, cy - 2.0)
        painter.drawPath(path)
        painter.end()


# ---------------------------------------------------------------------------
# 便捷构造
# ---------------------------------------------------------------------------
def make_button(
    text: str,
    *,
    variant: str | None = None,
    tooltip: str = "",
    min_width: int = 0,
    parent: QWidget | None = None,
) -> QPushButton:
    """创建统一风格的按钮；``variant`` ∈ primary / accent / danger / confirm / ghost。"""
    button = QPushButton(text, parent)
    if variant:
        button.setProperty("variant", variant)
    if tooltip:
        button.setToolTip(tooltip)
    if min_width:
        button.setMinimumWidth(int(min_width))
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    button.setAutoDefault(False)
    button.setDefault(False)
    return button
