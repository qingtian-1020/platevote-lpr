"""独立的人工复核中心（PySide6）。

把人工复核从主界面的“改号码输入框”升级为独立工作台：
- 顶部质量概览（待复核 / 高风险 / 已完成 / 未解决）；
- 左侧四视图：原始车辆图（叠加检测框、缩放/拖拽/旋转/亮度对比度）、检测框图、
  车牌裁剪图、透视矫正图，以及增强前后对比；
- 右侧复核确认区：只读自动结果、风险评分/原因、最终号码输入、原因分类、
  确认无误 / 确认修正 / 人工补录 / 无法确认 / 转交高级复核、撤销、恢复 AI、重新复核；
- 底部风险队列：按 P0→P3 风险排序、可按队列筛选；
- 每次提交先写入追加式审计日志并更新 record.json，持久化成功后才自动跳到下一条。
"""
from __future__ import annotations

import copy
import io
import json
import traceback
from pathlib import Path
from typing import Any, Callable, Sequence

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.review_policy import (
    PRIORITY_LABELS,
    PRIORITY_ORDER,
    REVIEW_REASON_LABELS,
    normalize_review_plate,
)

from .records import (
    HistoryRecord,
    append_review_audit,
    export_records_csv,
    export_review_json,
    image_identity_of,
    latest_versions,
    load_ground_truth,
    load_ground_truth_details,
    normalize_review_state,
    review_statistics,
)
from .theme import COLORS
from .widgets import (
    Card,
    CompareView,
    DetectionView,
    FitImageView,
    ImageCanvas,
    make_button,
    qimage_from_bgr_or_none,
)

ACTION_LABELS = {
    "confirm": "确认无误",
    "correct": "确认修正",
    "manual_entry": "人工补录",
    "reject": "无法确认",
    "escalate": "转交高级复核",
    "revert": "撤销上一次",
    "restore_auto": "恢复原始AI结果",
    "reopen": "重新复核",
}

FILTER_DEFS: list[tuple[str, str]] = [
    ("pending", "待复核"),
    ("P0", "P0 紧急"),
    ("P1", "P1 高风险"),
    ("P2", "P2 普通"),
    ("P3", "P3 抽样"),
    ("completed", "已完成"),
    ("unresolved", "未解决"),
    ("all", "全部"),
]


def _format_ratio(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _load_qimage(path: str | Path) -> QImage:
    if not path:
        return QImage()
    p = Path(path)
    if not p.is_file():
        return QImage()
    image = QImage(str(p))
    return image if not image.isNull() else QImage()


def _adjust_qimage(image: QImage, *, rotation: int, brightness: float, contrast: float) -> QImage:
    """旋转 + 亮度/对比度调整（仅辅助观察；增强伪影不能作为修改号码的依据）。"""
    if image.isNull():
        return QImage()
    out = image
    if rotation % 360:
        out = out.transformed(QTransform().rotate(rotation), Qt.TransformationMode.SmoothTransformation)
    if abs(brightness - 1.0) < 0.01 and abs(contrast - 1.0) < 0.01:
        return out
    try:
        from PIL import Image, ImageEnhance  # type: ignore

        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        out.save(buffer, "PNG")
        pil = Image.open(io.BytesIO(bytes(buffer.data()))).convert("RGB")
        if abs(brightness - 1.0) >= 0.01:
            pil = ImageEnhance.Brightness(pil).enhance(brightness)
        if abs(contrast - 1.0) >= 0.01:
            pil = ImageEnhance.Contrast(pil).enhance(contrast)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        result = QImage()
        result.loadFromData(buf.getvalue(), "PNG")
        return result if not result.isNull() else out
    except Exception:
        return out


class ReviewCenterWindow(QMainWindow):
    """人工复核中心主窗口（与主窗口共享 ``list[HistoryRecord]`` 对象）。"""

    def __init__(
        self,
        records: Sequence[HistoryRecord],
        parent: QWidget | None = None,
        *,
        on_record_changed: Callable[[HistoryRecord | None], None] | None = None,
        initial_record: HistoryRecord | None = None,
    ) -> None:
        super().__init__(parent)
        self._all_records: list[HistoryRecord] = list(records)  # 完整历史（含旧识别版本），仅作定位参考
        # 复核队列与统计只使用每张图片的最新识别版本，避免同一识别结果重复生成任务
        self._records: list[HistoryRecord] = latest_versions(self._all_records)
        self._ground_truth_details = load_ground_truth_details()
        self._on_record_changed = on_record_changed
        self._current: HistoryRecord | None = None
        self._filter_key = "pending"
        self._filter_buttons: dict[str, QPushButton] = {}
        self._queue_records_cache: list[HistoryRecord] = []
        self._base_original = QImage()
        self._rotation = 0
        self._brightness = 1.0
        self._contrast = 1.0
        self._focus_original = False

        self.setWindowTitle("人工复核中心 · 车牌识别")
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.resize(1540, 940)
        self.setMinimumSize(1180, 760)
        self._build_ui()
        if initial_record is not None and any(r is initial_record for r in self._records):
            self.focus_record(initial_record)
        else:
            self.refresh_all()

    # ------------------------------------------------------------------
    # 界面搭建
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # 标题与概览
        header = QHBoxLayout()
        header.setSpacing(8)
        title_box = QVBoxLayout()
        title_box.setSpacing(1)
        title = QLabel("人工复核中心")
        title.setStyleSheet(
            f"color: {COLORS['text']}; font-size: 18px; font-weight: 700; background: transparent;"
        )
        subtitle = QLabel("按风险优先处理待复核任务；自动结果只读，人工修改会追加到审计历史。")
        subtitle.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; background: transparent;")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.summary_labels: dict[str, QLabel] = {}
        for key, caption in (
            ("pending", "待复核"),
            ("high_risk", "高风险"),
            ("completed", "已完成"),
            ("unresolved", "未解决"),
        ):
            box = QFrame()
            box.setStyleSheet(
                f"QFrame {{ background: {COLORS['card']}; border: 1px solid {COLORS['card_border']};"
                " border-radius: 6px; }"
            )
            v = QVBoxLayout(box)
            v.setContentsMargins(10, 4, 10, 4)
            v.setSpacing(0)
            cap = QLabel(caption)
            cap.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; border: none; background: transparent;")
            val = QLabel("0")
            val.setStyleSheet(
                f"color: {COLORS['text']}; font-size: 18px; font-weight: 700; border: none; background: transparent;"
            )
            v.addWidget(cap)
            v.addWidget(val)
            box.setMinimumWidth(76)
            header.addWidget(box)
            self.summary_labels[key] = val

        self.reviewer_edit = QLineEdit("本地复核员")
        self.reviewer_edit.setMaximumWidth(120)
        self.reviewer_edit.setToolTip("复核人 ID（写入审计日志；默认本地复核员）")
        reviewer_wrap = QVBoxLayout()
        reviewer_wrap.setSpacing(0)
        reviewer_cap = QLabel("复核员")
        reviewer_cap.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; background: transparent;")
        reviewer_wrap.addWidget(reviewer_cap)
        reviewer_wrap.addWidget(self.reviewer_edit)
        header.addLayout(reviewer_wrap)

        self.export_json_btn = make_button("导出复核 JSON", tooltip="按 record_id 导出自动结果/最终结果/复核历史")
        self.export_csv_btn = make_button("导出复核 CSV", tooltip="导出包含三层状态、风险分与复核人的 CSV")
        self.close_btn = make_button("关闭")
        self.export_json_btn.clicked.connect(self._export_json)
        self.export_csv_btn.clicked.connect(self._export_csv)
        self.close_btn.clicked.connect(self.close)
        for btn in (self.export_json_btn, self.export_csv_btn, self.close_btn):
            header.addWidget(btn)
        root.addLayout(header)

        # 主体：左侧四视图 + 右侧确认区
        main_split = QSplitter(Qt.Orientation.Horizontal)
        main_split.setChildrenCollapsible(False)

        left_card = Card("图像对照（辅助观察，不直接作为号码依据）")
        left_wrap = QWidget()
        left_layout = QVBoxLayout(left_wrap)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.show_bbox_btn = make_button("隐藏检测框", tooltip="切换原始车辆图上的检测框与四角点")
        self.show_bbox_btn.setCheckable(True)
        self.show_bbox_btn.setChecked(True)
        self.show_bbox_btn.toggled.connect(self._on_bbox_toggled)
        self.zoom_btn = make_button("放大/恢复", tooltip="切换原始车辆图放大模式（Space）")
        self.zoom_btn.clicked.connect(self._toggle_zoom)
        self.fit_btn = make_button("适应窗口")
        self.fit_btn.clicked.connect(self._fit_original)
        self.rotate_btn = make_button("旋转90°")
        self.rotate_btn.clicked.connect(self._rotate_original)
        self.bright_down_btn = make_button("亮度−")
        self.bright_down_btn.clicked.connect(lambda: self._adjust_view(brightness=-0.15))
        self.bright_up_btn = make_button("亮度＋")
        self.bright_up_btn.clicked.connect(lambda: self._adjust_view(brightness=0.15))
        self.contrast_down_btn = make_button("对比度−")
        self.contrast_down_btn.clicked.connect(lambda: self._adjust_view(contrast=-0.15))
        self.contrast_up_btn = make_button("对比度＋")
        self.contrast_up_btn.clicked.connect(lambda: self._adjust_view(contrast=0.15))
        self.reset_view_btn = make_button("重置视图")
        self.reset_view_btn.clicked.connect(self._reset_view_adjustments)
        for btn in (
            self.show_bbox_btn,
            self.zoom_btn,
            self.fit_btn,
            self.rotate_btn,
            self.bright_down_btn,
            self.bright_up_btn,
            self.contrast_down_btn,
            self.contrast_up_btn,
            self.reset_view_btn,
        ):
            toolbar.addWidget(btn)
        toolbar.addStretch(1)
        self.view_hint = QLabel("滚轮缩放 · 拖拽平移 · 双击适应")
        self.view_hint.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; background: transparent;")
        toolbar.addWidget(self.view_hint)
        left_layout.addLayout(toolbar)

        views_grid = QHBoxLayout()
        views_grid.setSpacing(6)
        original_col = QVBoxLayout()
        original_col.setSpacing(3)
        self.original_caption = QLabel("原始车辆图")
        self.original_caption.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.canvas = ImageCanvas()
        self.canvas.setMinimumSize(420, 330)
        self.canvas.zoomChanged.connect(lambda _v: self._update_view_hint())
        original_col.addWidget(self.original_caption)
        original_col.addWidget(self.canvas, 1)
        views_grid.addLayout(original_col, 5)

        side_col = QVBoxLayout()
        side_col.setSpacing(4)
        self.detection_caption = QLabel("检测框图")
        self.detection_caption.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.detection_view = DetectionView()
        self.detection_view.setMinimumHeight(150)
        self.plate_caption = QLabel("车牌裁剪图")
        self.plate_caption.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.crop_view = FitImageView(placeholder="未生成车牌裁剪图")
        self.crop_view.setMinimumHeight(100)
        self.rect_caption = QLabel("透视矫正图")
        self.rect_caption.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.rect_view = FitImageView(placeholder="未生成透视矫正图")
        self.rect_view.setMinimumHeight(100)
        for widget in (
            self.detection_caption,
            self.detection_view,
            self.plate_caption,
            self.crop_view,
            self.rect_caption,
            self.rect_view,
        ):
            side_col.addWidget(widget)
        side_col.addStretch(1)
        views_grid.addLayout(side_col, 4)
        left_layout.addLayout(views_grid, 1)

        compare_caption = QLabel("增强前后对比（左：矫正图；右：增强图）")
        compare_caption.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        self.compare_view = CompareView()
        self.compare_view.setMinimumHeight(118)
        self.compare_view.setMaximumHeight(150)
        left_layout.addWidget(compare_caption)
        left_layout.addWidget(self.compare_view)
        left_card.add_widget(left_wrap, 1)
        main_split.addWidget(left_card)

        # 右侧确认区
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setMinimumWidth(400)
        right_card = Card("复核确认")
        right_card.setMinimumWidth(380)

        top_meta = QHBoxLayout()
        top_meta.setSpacing(6)
        self.task_title = QLabel("未选择任务")
        self.task_title.setStyleSheet(
            f"color: {COLORS['text']}; font-size: 13px; font-weight: 700; background: transparent;"
        )
        self.task_title.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.priority_badge = QLabel("—")
        self.priority_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.priority_badge.setMinimumWidth(94)
        top_meta.addWidget(self.task_title, 1)
        top_meta.addWidget(self.priority_badge)
        right_card.add_layout(top_meta)

        self.auto_plate_label = QLabel("自动识别：—")
        self.auto_plate_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.auto_plate_label.setStyleSheet(
            f"color: {COLORS['text']}; font-size: 17px; font-weight: 700; background: {COLORS['card_alt']};"
            f" border: 1px solid {COLORS['card_border']}; border-radius: 5px; padding: 6px 8px;"
        )
        self.auto_plate_label.setToolTip("自动识别结果只读，人工修改不会覆盖该字段")
        right_card.add_widget(self.auto_plate_label)

        self.status_meta_label = QLabel("—")
        self.status_meta_label.setWordWrap(True)
        self.status_meta_label.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 12px; background: transparent;")
        right_card.add_widget(self.status_meta_label)

        self.risk_label = QLabel("风险评分：—")
        self.risk_label.setWordWrap(True)
        self.risk_label.setStyleSheet(
            f"color: {COLORS['warning']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        right_card.add_widget(self.risk_label)

        self.reason_label = QLabel("风险原因：—")
        self.reason_label.setWordWrap(True)
        self.reason_label.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 12px; background: transparent;")
        right_card.add_widget(self.reason_label)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.plate_edit = QLineEdit()
        self.plate_edit.setPlaceholderText("输入最终车牌号码（Enter 提交当前修改）")
        self.plate_edit.setStyleSheet(
            f"QLineEdit {{ font-size: 19px; font-weight: 700; padding: 6px 8px; color: {COLORS['text']};"
            f" background: {COLORS['input_bg']}; border: 1px solid {COLORS['card_border']}; border-radius: 5px; }}"
            f"QLineEdit[modified=\"true\"] {{ border: 2px solid {COLORS['accent']}; }}"
        )
        self.plate_edit.returnPressed.connect(self._submit_enter)
        self.plate_edit.textChanged.connect(self._on_plate_changed)
        input_row.addWidget(self.plate_edit, 1)
        right_card.add_layout(input_row)

        reason_row = QHBoxLayout()
        reason_row.setSpacing(6)
        self.reason_combo = QComboBox()
        self.reason_combo.addItem("— 原因分类（可选） —", "")
        for code, label in REVIEW_REASON_LABELS.items():
            self.reason_combo.addItem(f"{label}（{code}）", code)
        self.reason_combo.setToolTip("复核原因分类码，用于后续按场景/错误原因统计")
        self.reason_note_edit = QLineEdit()
        self.reason_note_edit.setPlaceholderText("复核说明（可选）")
        reason_row.addWidget(self.reason_combo, 1)
        reason_row.addWidget(self.reason_note_edit, 1)
        right_card.add_layout(reason_row)

        self.message_label = QLabel("")
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; background: transparent;")
        right_card.add_widget(self.message_label)

        actions_row1 = QHBoxLayout()
        actions_row1.setSpacing(5)
        self.confirm_btn = make_button("确认无误", variant="primary", tooltip="Ctrl+Enter：自动号码正确，确认通过")
        self.correct_btn = make_button("确认修正", variant="accent", tooltip="Enter：按输入的最终号码确认修正")
        self.manual_btn = make_button("人工补录", tooltip="仅自动失败记录：人工补录号码后保持自动失败原始状态")
        for btn in (self.confirm_btn, self.correct_btn, self.manual_btn):
            actions_row1.addWidget(btn)
        right_card.add_layout(actions_row1)

        actions_row2 = QHBoxLayout()
        actions_row2.setSpacing(5)
        self.reject_btn = make_button("无法确认", variant="danger", tooltip="模糊/遮挡/信息不足：进入未解决队列")
        self.escalate_btn = make_button("转交高级复核", tooltip="标记 escalated，进入未解决队列等待高级复核")
        self.undo_btn = make_button("撤销上一次", tooltip="Ctrl+Z：追加 revert 事件，不删除历史")
        self.restore_auto_btn = make_button("恢复AI结果", tooltip="恢复原始自动识别号码，追加审计事件")
        self.reopen_btn = make_button("重新复核", tooltip="重新打开已完成/未解决任务，必须填写原因")
        for btn in (self.reject_btn, self.escalate_btn, self.undo_btn, self.restore_auto_btn, self.reopen_btn):
            actions_row2.addWidget(btn)
        right_card.add_layout(actions_row2)

        self.confirm_btn.clicked.connect(lambda: self._submit("confirm"))
        self.correct_btn.clicked.connect(lambda: self._submit("correct"))
        self.manual_btn.clicked.connect(lambda: self._submit("manual_entry"))
        self.reject_btn.clicked.connect(lambda: self._submit("reject"))
        self.escalate_btn.clicked.connect(lambda: self._submit("escalate"))
        self.undo_btn.clicked.connect(self._undo_last)
        self.restore_auto_btn.clicked.connect(self._restore_auto)
        self.reopen_btn.clicked.connect(self._reopen)

        audit_title = QLabel("复核历史（只追加、不可覆盖）")
        audit_title.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent;"
        )
        right_card.add_widget(audit_title)
        self.audit_table = QTableWidget(0, 6)
        self.audit_table.setHorizontalHeaderLabels(["时间", "操作", "修改前", "修改后", "原因", "复核员"])
        self.audit_table.verticalHeader().setVisible(False)
        self.audit_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.audit_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.audit_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.audit_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.audit_table.setMinimumHeight(150)
        self.audit_table.setMaximumHeight(220)
        right_card.add_widget(self.audit_table)

        stats_box = QFrame()
        stats_box.setStyleSheet(
            f"QFrame {{ background: {COLORS['card_alt']}; border: 1px solid {COLORS['card_border']};"
            " border-radius: 5px; }"
        )
        stats_layout = QVBoxLayout(stats_box)
        stats_layout.setContentsMargins(8, 6, 8, 6)
        stats_layout.setSpacing(4)
        stats_title = QLabel("质量统计（自动准确率基于已知 Ground Truth）")
        stats_title.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: 12px; font-weight: 600; background: transparent; border: none;"
        )
        stats_layout.addWidget(stats_title)
        self.stats_label = QLabel("—")
        self.stats_label.setWordWrap(True)
        self.stats_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stats_label.setStyleSheet(f"color: {COLORS['text_dim']}; font-size: 12px; background: transparent; border: none;")
        stats_layout.addWidget(self.stats_label)
        self.reason_stats_label = QLabel("—")
        self.reason_stats_label.setWordWrap(True)
        self.reason_stats_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; background: transparent; border: none;")
        stats_layout.addWidget(self.reason_stats_label)
        right_card.add_widget(stats_box)
        right_card.add_stretch(1)

        right_scroll.setWidget(right_card)
        main_split.addWidget(right_scroll)
        main_split.setStretchFactor(0, 3)
        main_split.setStretchFactor(1, 2)
        root.addWidget(main_split, 1)

        # 底部任务队列
        queue_card = Card("复核任务队列（按风险排序）")
        filter_row = QHBoxLayout()
        filter_row.setSpacing(5)
        filter_caption = QLabel("队列")
        filter_caption.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; background: transparent;")
        filter_row.addWidget(filter_caption)
        for key, label in FILTER_DEFS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setObjectName("filterBtn")
            btn.setStyleSheet(
                f"QPushButton {{ padding: 3px 9px; font-size: 12px; border-radius: 4px; color: {COLORS['text_dim']};"
                f" background: {COLORS['card']}; border: 1px solid {COLORS['card_border']}; }}"
                "QPushButton:checked { color: #ffffff; background: #2563eb; border-color: #2563eb; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _checked=False, k=key: self._set_filter(k))
            filter_row.addWidget(btn)
            self._filter_buttons[key] = btn
        filter_row.addStretch(1)
        self.nav_label = QLabel("←/→ 上一条/下一条 · Enter 确认修改 · Ctrl+Enter 确认无误 · Ctrl+Z 撤销 · Space 放大 · Esc 恢复")
        self.nav_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; background: transparent;")
        filter_row.addWidget(self.nav_label)
        queue_card.add_layout(filter_row)

        self.queue_table = QTableWidget(0, 8)
        self.queue_table.setHorizontalHeaderLabels(
            ["优先级", "序号", "文件名", "自动号码", "最终号码", "处理状态", "风险分", "复核原因"]
        )
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.queue_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header_view = self.queue_table.horizontalHeader()
        header_view.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        header_view.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        header_view.setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.queue_table.setMinimumHeight(150)
        self.queue_table.setMaximumHeight(215)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection_changed)
        queue_card.add_widget(self.queue_table)
        root.addWidget(queue_card, 0)

        self.statusBar().showMessage("人工复核中心已就绪")

    # ------------------------------------------------------------------
    # 快捷键
    # ------------------------------------------------------------------
    def _focus_in_text_input(self) -> bool:
        widget = QApplication.focusWidget()
        return isinstance(widget, (QLineEdit, QComboBox))

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if ctrl and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not shift:
                self._submit("confirm")
            event.accept()
            return
        if ctrl and key == Qt.Key.Key_Z:
            if self._focus_in_text_input():
                super().keyPressEvent(event)
                return
            self._undo_last()
            event.accept()
            return
        if ctrl and key == Qt.Key.Key_S:
            self._save_current()
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not ctrl:
            if isinstance(QApplication.focusWidget(), QLineEdit):
                super().keyPressEvent(event)
                return
            self._submit_enter()
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            if self._focus_original:
                self._toggle_zoom()
            self._reset_view_adjustments()
            event.accept()
            return
        if key == Qt.Key.Key_Space and not self._focus_in_text_input() and not isinstance(
            QApplication.focusWidget(), QPushButton
        ):
            self._toggle_zoom()
            event.accept()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right) and not self._focus_in_text_input():
            step = -1 if key == Qt.Key.Key_Left else 1
            self._navigate(step)
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # 数据刷新
    # ------------------------------------------------------------------
    def set_records(self, records: Sequence[HistoryRecord]) -> None:
        self._all_records = list(records)
        self._records = latest_versions(self._all_records)
        if self._current is not None and self._current not in self._records:
            self._current = self._latest_for(self._current)
        self.refresh_all()

    def _latest_for(self, record: HistoryRecord | None) -> HistoryRecord | None:
        """给定记录若为历史版本，返回同图片的最新版本记录（用于队列定位）。"""
        if record is None:
            return None
        if any(r is record for r in self._records):
            return record
        ident = image_identity_of(record)
        for candidate in self._records:
            if image_identity_of(candidate) == ident:
                return candidate
        return None

    def refresh_all(self) -> None:
        if self._current is not None and self._current not in self._records:
            self._current = None
        if self._current is None:
            queue = self._filtered_records()
            self._current = queue[0] if queue else (self._records[0] if self._records else None)
        self._refresh_summary()
        self._refresh_queue()
        self._present_current()
        self._refresh_stats()

    def focus_record(self, record: HistoryRecord | None) -> bool:
        """定位到指定记录：切到能显示它的队列筛选，选中该行并滚动到可见，展示其详情。"""
        record = self._latest_for(record)
        if record is None or not any(r is record for r in self._records):
            self.refresh_all()
            return False
        self._current = record
        # 当前筛选不含该记录时，按 待复核 → 已完成 → 未解决 → 全部 的顺序切换
        if not any(r is record for r in self._filtered_records()):
            for key in ("pending", "completed", "unresolved", "all"):
                self._filter_key = key
                if any(r is record for r in self._filtered_records()):
                    break
        self.refresh_all()
        return True

    def _filtered_records(self) -> list[HistoryRecord]:
        key = self._filter_key

        def matches(record: HistoryRecord) -> bool:
            if key == "all":
                return True
            if key == "pending":
                return record.effective_status == "pending"
            if key == "completed":
                return record.review_state == "approved"
            if key == "unresolved":
                return record.effective_status == "unresolved"
            if key in ("P0", "P1", "P2", "P3"):
                return record.review_priority == key and record.effective_status == "pending"
            return True

        items = [r for r in self._records if matches(r)]

        def sort_key(record: HistoryRecord) -> tuple[Any, ...]:
            pending_rank = 0 if record.effective_status == "pending" else 1
            if key == "completed":
                return (0, record.review_time or "", record.index)
            return (
                pending_rank,
                PRIORITY_ORDER.get(record.review_priority, 9),
                -int(record.review_score or 0),
                int(record.index),
            )

        return sorted(items, key=sort_key)

    def _refresh_summary(self) -> None:
        stats = review_statistics(self._records)
        values = {
            "pending": stats["pending"],
            "high_risk": stats["high_risk"],
            "completed": stats["approved"],
            "unresolved": stats["unresolved"],
        }
        for key, value in values.items():
            self.summary_labels[key].setText(str(value))
        for key, btn in self._filter_buttons.items():
            btn.setChecked(key == self._filter_key)

    def _refresh_queue(self) -> None:
        queue = self._filtered_records()
        self._queue_records_cache = queue
        self.queue_table.blockSignals(True)
        self.queue_table.setRowCount(len(queue))
        selected_row = -1
        for row, record in enumerate(queue):
            if record is self._current:
                selected_row = row
            priority_text = PRIORITY_LABELS.get(record.review_priority, "自动通过")
            values = [
                priority_text,
                str(record.index),
                record.filename,
                record.auto_plate or "—",
                record.final_plate or "—",
                f"{record.effective_label} / {record.review_label}",
                str(record.review_score),
                record.review_reason_text,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(
                    f"{record.record_id} · {record.filename}\n"
                    f"自动：{record.auto_plate or '（空）'} · 最终：{record.final_plate or '（空）'}\n"
                    f"自动状态：{record.raw_status_label} · 复核：{record.review_label} · 处理：{record.effective_label}\n"
                    f"风险：{record.review_priority_label} / {record.review_score} 分\n"
                    f"原因：{record.review_reason_text}"
                )
                if col in (1, 3, 4, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 0:
                    color = {
                        "P0": COLORS["danger"],
                        "P1": COLORS["warning"],
                        "P2": COLORS["accent"],
                        "P3": COLORS["muted"],
                    }.get(record.review_priority, COLORS["success"])
                    item.setForeground(QColor(color))
                self.queue_table.setItem(row, col, item)
        self.queue_table.blockSignals(False)
        if selected_row >= 0:
            self.queue_table.selectRow(selected_row)
            item = self.queue_table.item(selected_row, 0)
            if item is not None:
                self.queue_table.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _refresh_stats(self) -> None:
        stats = review_statistics(self._records, load_ground_truth())
        avg = stats["avg_review_ms"]
        avg_text = "—" if avg is None else f"{avg / 1000:.1f} s"
        self.stats_label.setText(
            f"已复核 {stats['reviewed']} 条（通过 {stats['approved']} · 无法确认 {stats['rejected']} · 升级 {stats['escalated']}）\n"
            f"人工修正 {stats['corrected_count']} 条 · 修正率 {_format_ratio(stats['correction_rate'])} "
            f"（修正率 ≠ 自动错误率）\n"
            f"自动识别准确率 {_format_ratio(stats['auto_accuracy'])} · 最终识别准确率 {_format_ratio(stats['final_accuracy'])}\n"
            f"平均复核耗时 {avg_text} · 未解决比例 {_format_ratio(stats['unresolved_rate'])}"
        )
        reason_counts = stats["reason_counts"]
        if reason_counts:
            parts = [
                f"{REVIEW_REASON_LABELS.get(code, code)} {count}"
                for code, count in sorted(reason_counts.items(), key=lambda kv: -kv[1])
            ]
            self.reason_stats_label.setText("复核原因分布：" + "；".join(parts))
        else:
            self.reason_stats_label.setText("复核原因分布：暂无已提交的复核原因")

    def _present_current(self) -> None:
        record = self._current
        if record is None:
            self.auto_plate_label.setText("自动识别：—")
        else:
            detail = self._ground_truth_details.get(Path(str(record.filename or "")).name, {})
            gt_text = str(detail.get("text") or "—")
            gt_note = str(detail.get("note") or "该图片不在 ground_truth.csv 中")
            self.auto_plate_label.setText(
                f"自动识别：{record.auto_plate or '（空）'}  ·  真值(GT)：{gt_text}"
            )
            self.auto_plate_label.setToolTip(
                "自动识别结果只读，人工修改不会覆盖该字段\n"
                f"真值(GT)：{gt_text}（{gt_note}）"
            )
        self.plate_edit.blockSignals(True)
        self.plate_edit.setText(record.final_plate if record else "")
        self.plate_edit.setModified(False)
        self.plate_edit.blockSignals(False)
        self._set_plate_modified(bool(record and record.final_plate != record.auto_plate))
        if record is None:
            self.task_title.setText("未选择任务")
            self.priority_badge.setText("—")
            self.status_meta_label.setText("暂无识别记录，请先在主窗口导入并识别图片。")
            self.risk_label.setText("风险评分：—")
            self.reason_label.setText("风险原因：—")
            self.audit_table.setRowCount(0)
            self.canvas.clear_image()
            self.detection_view.clear("暂无检测结果")
            self.crop_view.clear("暂无车牌裁剪图")
            self.rect_view.clear("暂无透视矫正图")
            self.compare_view.clear()
            self._sync_controls()
            return

        record.start_review() if record.effective_status == "pending" else None
        self.task_title.setText(f"#{record.index} · {record.filename}")
        self.task_title.setToolTip(f"{record.record_id} · {record.image_path}")
        priority = record.review_priority
        self.priority_badge.setText(record.review_priority_label)
        style = {
            "P0": (COLORS["danger"], "#fee2e2", "#fca5a5"),
            "P1": (COLORS["warning"], "#fef3c7", "#fcd34d"),
            "P2": (COLORS["accent"], "#dbeafe", "#93c5fd"),
            "P3": (COLORS["muted"], "#f3f4f6", "#d1d5db"),
        }.get(priority, (COLORS["success"], "#dcfce7", "#86efac"))
        self.priority_badge.setStyleSheet(
            f"color: {style[0]}; background: {style[1]}; border: 1px solid {style[2]};"
            " border-radius: 10px; padding: 3px 8px; font-size: 11px; font-weight: 700;"
        )
        self.status_meta_label.setText(
            f"自动状态：{record.raw_status_label}  ·  复核状态：{record.review_label}  ·  处理状态：{record.effective_label}\n"
            f"检测置信度：{self._fmt_score(record.detection_confidence)}  ·  "
            f"识别置信度：{self._fmt_score(record.confidence)}  ·  "
            f"可信度：{self._fmt_score(record.trust_score)}  ·  地区：{record.region_label}\n"
            f"车牌类别：{record.plate_type or '未知'}  ·  格式校验：{'通过' if record.format_valid else '未通过'}"
        )
        self.risk_label.setText(
            f"风险评分：{record.review_score} / 100  ·  优先级：{record.review_priority_label}"
        )
        self.reason_label.setText(f"风险原因：{record.review_reason_text}")
        self.reason_combo.setCurrentIndex(0)
        if record.review_reason_code:
            idx = self.reason_combo.findData(record.review_reason_code)
            if idx >= 0:
                self.reason_combo.setCurrentIndex(idx)
        self.reason_note_edit.setText(record.review_reason_note or "")

        self._load_images(record)
        self._fill_audit_table(record)
        self._sync_controls()
        self.statusBar().showMessage(
            f"当前：{record.filename} · {record.review_priority_label} · "
            f"风险 {record.review_score} 分 · 队列 {len(self._queue_records_cache)} 条"
        )

    @staticmethod
    def _fmt_score(value: float | None) -> str:
        return "—" if value is None else f"{float(value):.3f}"

    def _load_images(self, record: HistoryRecord) -> None:
        result = record.result if isinstance(record.result, dict) else {}
        original_q = qimage_from_bgr_or_none(result.get("original_image"))
        if original_q.isNull():
            for saved_key in ("original", "annotated"):
                original_q = _load_qimage(record.saved_paths.get(saved_key, ""))
                if not original_q.isNull():
                    break
        if original_q.isNull():
            original_q = _load_qimage(record.image_path)
        self._base_original = original_q
        self._rotation = 0
        self._brightness = 1.0
        self._contrast = 1.0
        self._focus_original = False
        self._render_original(fit=True, keep_zoom=False)

        det_result: dict[str, Any] = dict(result) if result else {}
        if not det_result:
            bbox = None
            keypoints = None
            if record.detections:
                det = record.detections[0] if isinstance(record.detections[0], dict) else {}
                bbox = det.get("bbox")
                keypoints = det.get("keypoints")
            det_result = {
                "bbox": bbox,
                "keypoints": keypoints,
                "detection_confidence": record.detection_confidence,
            }
        self.detection_view.set_result(
            det_result if (det_result.get("bbox") is not None or record.detections) else None,
            fallback_image=original_q if not original_q.isNull() else None,
        )

        crop_q = qimage_from_bgr_or_none(result.get("cropped_plate"))
        if crop_q.isNull():
            crop_q = _load_qimage(record.saved_paths.get("cropped", ""))
        if crop_q.isNull():
            self.crop_view.set_missing("未生成车牌裁剪图")
        else:
            self.crop_view.set_image_qimage(crop_q, badge=f"{crop_q.width()}×{crop_q.height()}")

        rect_q = qimage_from_bgr_or_none(result.get("rectified_image"))
        if rect_q.isNull():
            rect_q = _load_qimage(record.saved_paths.get("rectified", ""))
        if rect_q.isNull():
            self.rect_view.set_missing("未生成透视矫正图")
        else:
            self.rect_view.set_image_qimage(rect_q, badge=f"{rect_q.width()}×{rect_q.height()}")

        enhanced_q = qimage_from_bgr_or_none(result.get("enhanced_image"))
        if enhanced_q.isNull():
            enhanced_q = _load_qimage(record.saved_paths.get("enhanced", ""))
        after_placeholder = "未启用增强" if (record.enhancement_mode in ("", "none") or not record.enhance_enabled) else "未生成增强图"
        self.compare_view.set_data(
            rect_q if not rect_q.isNull() else None,
            enhanced_q if not enhanced_q.isNull() else None,
            after_placeholder=after_placeholder,
        )

    def _render_original(self, *, fit: bool, keep_zoom: bool = True) -> None:
        adjusted = _adjust_qimage(
            self._base_original,
            rotation=self._rotation,
            brightness=self._brightness,
            contrast=self._contrast,
        )
        if adjusted.isNull():
            self.canvas.clear_image()
            self.canvas.set_placeholder("无法加载图片", self._current.filename if self._current else "")
            return
        self.canvas.set_image_qimage(adjusted, fit=fit)
        self._apply_overlay()
        self._update_view_hint()

    def _apply_overlay(self) -> None:
        record = self._current
        if record is None:
            self.canvas.clear_overlay()
            return
        if not self.show_bbox_btn.isChecked():
            self.canvas.clear_overlay()
            return
        result = record.result if isinstance(record.result, dict) else {}
        bbox = result.get("bbox")
        keypoints = result.get("keypoints")
        if bbox is None and record.detections:
            det = record.detections[0] if isinstance(record.detections[0], dict) else {}
            bbox = det.get("bbox")
            keypoints = keypoints or det.get("keypoints")
        if bbox is None:
            self.canvas.clear_overlay()
            return
        tag = "车牌"
        if record.detection_confidence is not None:
            tag = f"车牌 · 检测 {record.detection_confidence:.2f}"
        self.canvas.set_overlay(bbox=bbox, keypoints=keypoints, tag=tag, labels=True)

    def _update_view_hint(self) -> None:
        zoom = self.canvas.zoom_label() if self.canvas.has_image() else "—"
        self.view_hint.setText(
            f"缩放 {zoom} · 旋转 {self._rotation}° · 亮度 {self._brightness:.2f} · 对比度 {self._contrast:.2f}"
        )

    def _on_bbox_toggled(self, checked: bool) -> None:
        self.show_bbox_btn.setText("隐藏检测框" if checked else "显示检测框")
        self._apply_overlay()

    def _toggle_zoom(self) -> None:
        if not self.canvas.has_image():
            return
        if self._focus_original:
            self.canvas.fit_to_window()
            self._focus_original = False
        else:
            self.canvas.zoom_in()
            self.canvas.zoom_in()
            self._focus_original = True

    def _fit_original(self) -> None:
        self._focus_original = False
        self.canvas.fit_to_window()
        self._update_view_hint()

    def _rotate_original(self) -> None:
        self._rotation = (self._rotation + 90) % 360
        self._render_original(fit=True)
        self._apply_overlay()

    def _adjust_view(self, *, brightness: float = 0.0, contrast: float = 0.0) -> None:
        self._brightness = max(0.4, min(2.4, self._brightness + brightness))
        self._contrast = max(0.4, min(2.4, self._contrast + contrast))
        self._render_original(fit=True)

    def _reset_view_adjustments(self) -> None:
        self._rotation = 0
        self._brightness = 1.0
        self._contrast = 1.0
        self._focus_original = False
        if self._current is not None:
            self._render_original(fit=True)

    def _fill_audit_table(self, record: HistoryRecord) -> None:
        history = list(reversed(record.review_history))
        self.audit_table.setRowCount(len(history))
        for row, event in enumerate(history):
            time_text = str(event.get("review_time") or "")
            if len(time_text) >= 19 and "T" in time_text:
                time_text = time_text.replace("T", " ")[:19]
            reason_code = str(event.get("reason_code") or "")
            reason = REVIEW_REASON_LABELS.get(reason_code, reason_code or "—")
            note = str(event.get("reason_note") or "")
            values = [
                time_text,
                ACTION_LABELS.get(str(event.get("action")), str(event.get("action") or "")),
                str(event.get("before_plate") or "（空）"),
                str(event.get("after_plate") or "（空）"),
                f"{reason}" + (f" · {note}" if note else ""),
                str(event.get("reviewer_id") or ""),
            ]
            changed = event.get("changed_chars") or []
            tip = (
                f"event_id: {event.get('event_id')}\n"
                f"previous_event_id: {event.get('previous_event_id')}\n"
                f"字符变化: {json.dumps(changed, ensure_ascii=False)}\n"
                f"原因码: {reason_code}\n说明: {note}"
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                self.audit_table.setItem(row, col, item)
        for row in range(len(history)):
            self.audit_table.setRowHeight(row, 24)

    # ------------------------------------------------------------------
    # 队列与导航
    # ------------------------------------------------------------------
    def _set_filter(self, key: str) -> None:
        self._filter_key = key
        self._refresh_queue()
        if self._queue_records_cache and self._current not in self._queue_records_cache:
            self._current = self._queue_records_cache[0]
        self._refresh_summary()
        self._present_current()
        self._refresh_stats()

    def _on_queue_selection_changed(self) -> None:
        rows = self.queue_table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        if 0 <= row < len(self._queue_records_cache):
            record = self._queue_records_cache[row]
            if record is not self._current:
                self._current = record
                self._present_current()

    def _navigate(self, step: int) -> None:
        queue = self._filtered_records()
        if not queue:
            self._set_message("当前筛选条件下没有任务。", "warning")
            return
        try:
            idx = queue.index(self._current) if self._current in queue else 0
        except ValueError:
            idx = 0
        new_idx = (idx + step) % len(queue)
        self._current = queue[new_idx]
        self._refresh_queue()
        self._present_current()

    def _sync_controls(self) -> None:
        record = self._current
        has_record = record is not None
        raw_failed = bool(record and record.raw_status == "failed")
        unresolved = bool(record and record.effective_status == "unresolved")
        self.confirm_btn.setEnabled(has_record and not raw_failed and not unresolved)
        self.correct_btn.setEnabled(has_record and not unresolved)
        self.manual_btn.setEnabled(has_record and raw_failed)
        self.reject_btn.setEnabled(has_record)
        self.escalate_btn.setEnabled(has_record)
        self.undo_btn.setEnabled(bool(record and record.review_history))
        self.restore_auto_btn.setEnabled(
            bool(record and (record.final_plate != record.auto_plate or record.review_history))
        )
        self.reopen_btn.setEnabled(
            bool(record and record.review_state in ("approved", "rejected", "escalated"))
        )
        self.reason_combo.setEnabled(has_record)
        self.reason_note_edit.setEnabled(has_record)
        self.plate_edit.setEnabled(has_record)
        for btn in (
            self.zoom_btn,
            self.fit_btn,
            self.rotate_btn,
            self.bright_down_btn,
            self.bright_up_btn,
            self.contrast_down_btn,
            self.contrast_up_btn,
            self.reset_view_btn,
        ):
            btn.setEnabled(has_record and self.canvas.has_image())

    def _set_message(self, text: str, level: str = "info") -> None:
        color = {
            "success": COLORS["success"],
            "warning": COLORS["warning"],
            "error": COLORS["danger"],
            "info": COLORS["muted"],
        }.get(level, COLORS["muted"])
        self.message_label.setStyleSheet(f"color: {color}; font-size: 12px; background: transparent;")
        self.message_label.setText(text)
        self.statusBar().showMessage(text, 6000)

    def _on_plate_changed(self, text: str) -> None:
        record = self._current
        if record is None:
            return
        modified = normalize_review_plate(text) != normalize_review_plate(record.final_plate)
        self._set_plate_modified(modified)

    def _set_plate_modified(self, modified: bool) -> None:
        self.plate_edit.setProperty("modified", "true" if modified else "false")
        self.plate_edit.style().unpolish(self.plate_edit)
        self.plate_edit.style().polish(self.plate_edit)

    # ------------------------------------------------------------------
    # 提交与持久化
    # ------------------------------------------------------------------
    def _snapshot_record(self, record: HistoryRecord) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key == "result":
                continue
            try:
                snapshot[key] = copy.deepcopy(value)
            except Exception:
                snapshot[key] = value
        return snapshot

    @staticmethod
    def _restore_snapshot(record: HistoryRecord, snapshot: dict[str, Any]) -> None:
        for key, value in snapshot.items():
            setattr(record, key, value)

    def _persist_record_sidecar(self, record: HistoryRecord) -> None:
        """若记录已有保存目录，同步更新 record.json；写入失败抛出异常。"""
        parent = self.parent()
        if parent is None:
            return
        saved_dir_for = getattr(parent, "_saved_dir_for", None)
        write_sidecar = getattr(parent, "_write_record_sidecar", None)
        if not callable(saved_dir_for) or not callable(write_sidecar):
            return
        save_dir = saved_dir_for(record)
        if not save_dir:
            return
        if not write_sidecar(record, save_dir):
            detail = getattr(parent, "_last_save_error", "") or "record.json 写入失败"
            raise OSError(detail)

    def _submit(self, decision: str) -> bool:
        record = self._current
        if record is None:
            self._set_message("没有可复核的记录。", "warning")
            return False
        text = self.plate_edit.text().strip()
        reason_code = str(self.reason_combo.currentData() or "")
        reason_note = self.reason_note_edit.text().strip()
        reviewer = self.reviewer_edit.text().strip() or "local_reviewer"
        if decision == "confirm":
            if text and normalize_review_plate(text) != normalize_review_plate(record.auto_plate):
                self._set_message("号码已被修改，请点击「确认修正」提交修改后的号码。", "warning")
                return False
            if record.raw_status == "failed":
                self._set_message("自动识别失败不能确认无误；请输入号码使用「人工补录」，或标记无法确认。", "warning")
                return False
        if decision in ("correct", "manual_entry") and not normalize_review_plate(text):
            self._set_message("请先输入最终车牌号码。", "warning")
            self.plate_edit.setFocus()
            return False
        if decision == "confirm" and not text:
            text = record.auto_plate

        snapshot = self._snapshot_record(record)
        old_queue = list(self._filtered_records())
        old_pos = old_queue.index(record) if record in old_queue else -1
        try:
            result = record.submit_review(
                decision,
                text if decision in ("correct", "manual_entry") else None,
                reason_code=reason_code,
                reason_note=reason_note,
                reviewer_id=reviewer,
            )
            event = result.get("event") if isinstance(result, dict) else None
            if event:
                append_review_audit(event)
            self._persist_record_sidecar(record)
        except Exception as exc:  # noqa: BLE001 - 先持久化，失败则完整回滚且不切换任务
            self._restore_snapshot(record, snapshot)
            self._present_current()
            self._refresh_summary()
            self._refresh_queue()
            self._refresh_stats()
            self._set_message(f"提交失败，未切换任务：{exc}", "error")
            return False

        label = {
            "confirm": "确认无误",
            "correct": "确认修正",
            "manual_entry": "人工补录",
            "reject": "无法确认",
            "escalate": "转交高级复核",
        }.get(decision, decision)
        self._refresh_summary()
        self._refresh_stats()
        self._refresh_queue()
        self._set_message(
            f"{label}已保存：{record.auto_plate or '（空）'} → {record.final_plate or '（空）'} · {record.effective_label}",
            "success",
        )
        if self._on_record_changed is not None:
            try:
                self._on_record_changed(record)
            except Exception:
                traceback.print_exc()

        new_queue = self._filtered_records()
        next_record: HistoryRecord | None = None
        if self._filter_key == "pending":
            if old_pos >= 0:
                for candidate in old_queue[old_pos + 1 :] + old_queue[:old_pos]:
                    if candidate is not record and candidate in new_queue:
                        next_record = candidate
                        break
            if next_record is None and new_queue:
                next_record = new_queue[0]
        elif new_queue:
            if record in new_queue:
                pos = new_queue.index(record)
                next_record = new_queue[(pos + 1) % len(new_queue)]
                if next_record is record:
                    next_record = None
            else:
                next_record = new_queue[0]
        if next_record is not None:
            self._current = next_record
        else:
            self._current = record if record in self._records else (new_queue[0] if new_queue else None)
        self._refresh_queue()
        self._present_current()
        if next_record is None and self._filter_key == "pending":
            self._set_message(f"{label}已保存 · 当前筛选队列已完成，没有其他待复核任务。", "success")
        return True

    def _submit_enter(self) -> None:
        record = self._current
        if record is None:
            return
        text = self.plate_edit.text().strip()
        norm = normalize_review_plate(text)
        if record.raw_status == "failed" and norm:
            self._submit("manual_entry")
        elif norm and norm != normalize_review_plate(record.auto_plate):
            self._submit("correct")
        else:
            self._submit("confirm")

    def _save_current(self) -> None:
        record = self._current
        if record is None:
            self._set_message("没有可保存的复核任务。", "warning")
            return
        if record.effective_status == "pending":
            self._submit_enter()
            return
        try:
            self._persist_record_sidecar(record)
            self._set_message("当前复核结果已保存。", "success")
        except Exception as exc:  # noqa: BLE001
            self._set_message(f"保存失败：{exc}", "error")

    def _undo_last(self) -> None:
        record = self._current
        if record is None or not record.review_history:
            self._set_message("当前任务没有可撤销的复核操作。", "warning")
            return
        reviewer = self.reviewer_edit.text().strip() or "local_reviewer"
        snapshot = self._snapshot_record(record)
        try:
            result = record.undo_last_review(reviewer_id=reviewer)
            event = result.get("event")
            if event:
                append_review_audit(event)
            self._persist_record_sidecar(record)
        except Exception as exc:  # noqa: BLE001
            self._restore_snapshot(record, snapshot)
            self._present_current()
            self._set_message(f"撤销失败：{exc}", "error")
            return
        self._refresh_summary()
        self._refresh_queue()
        self._present_current()
        self._refresh_stats()
        self._set_message(
            f"已撤销上一次操作：最终号码恢复为 {record.final_plate or '（空）'}（已追加 revert 审计事件）。",
            "success",
        )
        if self._on_record_changed is not None:
            self._on_record_changed(record)

    def _restore_auto(self) -> None:
        record = self._current
        if record is None:
            return
        reviewer = self.reviewer_edit.text().strip() or "local_reviewer"
        snapshot = self._snapshot_record(record)
        try:
            result = record.restore_auto_result(reviewer_id=reviewer)
            event = result.get("event")
            if event:
                append_review_audit(event)
            self._persist_record_sidecar(record)
        except Exception as exc:  # noqa: BLE001
            self._restore_snapshot(record, snapshot)
            self._present_current()
            self._set_message(f"恢复失败：{exc}", "error")
            return
        self._refresh_summary()
        self._refresh_queue()
        self._present_current()
        self._refresh_stats()
        self._set_message("已恢复原始 AI 结果（自动号码未改，历史保留）。", "success")
        if self._on_record_changed is not None:
            self._on_record_changed(record)

    def _reopen(self) -> None:
        record = self._current
        if record is None:
            return
        reason, ok = QInputDialog.getText(self, "重新复核", "请填写重新复核原因：")
        if not ok:
            return
        reason = (reason or "").strip()
        if not reason:
            self._set_message("重新复核必须填写原因。", "warning")
            return
        reviewer = self.reviewer_edit.text().strip() or "local_reviewer"
        snapshot = self._snapshot_record(record)
        try:
            result = record.reopen_review(reason_note=reason, reviewer_id=reviewer)
            event = result.get("event")
            if event:
                append_review_audit(event)
            self._persist_record_sidecar(record)
        except Exception as exc:  # noqa: BLE001
            self._restore_snapshot(record, snapshot)
            self._present_current()
            self._set_message(f"重新复核失败：{exc}", "error")
            return
        self._refresh_summary()
        self._refresh_queue()
        self._present_current()
        self._refresh_stats()
        self._set_message(f"已重新打开任务，原因：{reason}", "success")
        if self._on_record_changed is not None:
            self._on_record_changed(record)

    # ------------------------------------------------------------------
    # 导出
    # ------------------------------------------------------------------
    def _export_json(self) -> None:
        if not self._records:
            self._set_message("暂无识别记录可导出。", "warning")
            return
        default = Path.cwd() / "results" / "review_export.json"
        path, _ = QFileDialog.getSaveFileName(self, "导出复核 JSON", str(default), "JSON 文件 (*.json)")
        if not path:
            return
        try:
            target = export_review_json(path, self._records)
            self._set_message(f"已导出 JSON：{target}", "success")
        except Exception as exc:  # noqa: BLE001
            self._set_message(f"导出 JSON 失败：{exc}", "error")

    def _export_csv(self) -> None:
        if not self._records:
            self._set_message("暂无识别记录可导出。", "warning")
            return
        default = Path.cwd() / "results" / "review_export.csv"
        path, _ = QFileDialog.getSaveFileName(self, "导出复核 CSV", str(default), "CSV 文件 (*.csv)")
        if not path:
            return
        try:
            target = export_records_csv(path, self._records)
            self._set_message(f"已导出 CSV：{target}", "success")
        except Exception as exc:  # noqa: BLE001
            self._set_message(f"导出 CSV 失败：{exc}", "error")
