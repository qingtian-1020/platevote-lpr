"""主窗口：车牌识别工具（PySide6 桌面端）。

界面结构（自上而下）
--------------------
1. 顶部工具栏：标题、导入图片 / 开始识别 / 批量识别 / 保存结果 / 导出 CSV / 清空记录、
   质量感知增强开关、地区提示下拉、模型状态徽章（模型加载中 / 就绪 / 失败）。
2. 中部：左侧「原始车辆图像」画布（缩放 / 平移 / 检测框 + 四角点叠加）；
   右侧滚动区：检测结果可视化、透视矫正车牌、增强前后对比、识别结果
   （可编辑号码 + 确认修正 + 状态徽章 + 类别/地区/格式 + 三项评分 + 提示 + 各阶段耗时）。
3. 底部：识别历史表（可点击回看）+ 成功 / 待复核 / 失败 / 已复核计数。
4. 最底状态栏：状态文字 + 批量进度条 + 增强/地区提示/记录数摘要。

线程模型
--------
界面只负责展示与交互；模型预热、单张识别、批量识别、保存落盘全部在 ``worker.py`` 的
QThread 中执行，通过 Signal 回传结果，主线程更新控件；关闭窗口时请求中断并等待线程退出。
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable, Sequence

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from .records import (  # noqa: E402
    CSV_FIELDS,
    REGION_HINT_ITEMS,
    STATUS_FULL_LABELS,
    HistoryRecord,
    append_review_audit,
    batch_display_label,
    compare_record_result,
    compute_accuracy,
    count_records,
    derive_timings,
    export_records_csv as write_records_csv,
    format_trace_summary,
    group_records_by_batch,
    image_identity_of,
    latest_version_map,
    latest_versions,
    load_ground_truth,
    load_ground_truth_details,
    now_iso,
    record_from_result,
    summarize_timings,
    timestamp_tag,
    version_role_map,
)
from .theme import (  # noqa: E402
    COLORS,
    apply_theme,
    mono_font,
    style_alert,
    ui_font,
)
from .widgets import (  # noqa: E402
    Card,
    CompareView,
    DetectionView,
    FitImageView,
    ImageCanvas,
    MetricChip,
    RegionComboBox,
    ScoreBar,
    StatusBadge,
    ToggleCheckBox,
    bgr_to_qimage,
    elide_text,
    make_button,
    qimage_from_bgr_or_none,
    qimage_from_path,
)
from .worker import (  # noqa: E402
    BatchWorker,
    RecognitionWorker,
    SaveWorker,
    WarmupWorker,
    read_image_bgr,
)

APP_TITLE = "车牌识别工具"
APP_SUBTITLE = "本地运行 · 检测 / 透视矫正 / 识别 / 人工复核"
PREDICTIONS_DIR = _ROOT / "results" / "predictions"
DEFAULT_CSV_PATH = _ROOT / "results" / "gui_records.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_FILTER = "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp);;所有文件 (*)"

# 历史表列：推理耗时（检测+透视+增强+识别）与端到端耗时（wall，含读图/原图质量/保存）分列展示
# 末尾追加「版本」（最新/历史）与「真值(GT)」（来自 ground_truth.csv 的真实号码）列，保持旧列索引不变
TABLE_HEADERS = [
    "序号", "文件名", "车牌号码", "原始OCR", "状态", "类别", "评分",
    "推理耗时", "端到端耗时", "时间", "版本", "真值(GT)",
]
TABLE_COL_WIDTHS = {
    0: 52, 2: 118, 3: 118, 4: 86, 5: 104, 6: 76, 7: 92, 8: 104, 9: 136,
    10: 58, 11: 108,
}

STATUS_COLORS = {
    "success": "#15803d",
    "warning": "#b45309",
    "failed": "#b91c1c",
    "reviewed": "#1d4ed8",
}

# 旧记录/夹具可能没有 batch_id：用哨兵值作为下拉框中的一个批次选项，
# 与""（= 全部最新版本）区分开。
UNMARKED_BATCH_KEY = "__unmarked__"
# 下拉框中的“全部记录（含历史版本）”选项：仅用于追溯查看，统计仍按每张图最新版本。
ALL_VERSIONS_KEY = "__all_versions__"


def batch_key_of(record: HistoryRecord) -> str:
    """记录的批次筛选键：batch_id，空批次归入「未标记批次」。"""
    return str(record.batch_id or "").strip() or UNMARKED_BATCH_KEY


class MainWindow(QMainWindow):
    """车牌识别工具主窗口。"""

    def __init__(
        self,
        preload_images: Sequence[str] | None = None,
        parent: QWidget | None = None,
        *,
        auto_warmup: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_TITLE} · 车牌检测与识别")
        self.setMinimumSize(1360, 860)
        self.resize(1480, 920)
        self.setAcceptDrops(True)

        # ---- 运行状态（先于界面初始化） ---------------------------------
        self._records: list[HistoryRecord] = []
        self._ground_truth = load_ground_truth()
        self._ground_truth_details = load_ground_truth_details()
        self._history_filter: str = "all"
        self._history_batch: str = ""  # 处理批次筛选："" = 全部批次；其余为 batch_id（未标记批次用 UNMARKED_BATCH_KEY）
        self._batch_filter_labels: dict[str, str] = {}
        self._batch_combo_refreshing: bool = False
        self._filter_buttons: dict[str, QPushButton] = {}
        self._accuracy_stats: dict[str, Any] = {}
        self._next_index: int = 1
        self._image_paths: list[str] = []
        self._queue_index: int = -1
        self._display_path: str = ""
        self._current_record: HistoryRecord | None = None
        self._selected_record_index: int | None = None
        self._current_canvas_image: QImage = QImage()
        self._tried_correction: bool = False
        self._history_refreshing: bool = False

        self._busy: bool = False
        self._busy_kind: str = ""  # "" / "recognize" / "batch" / "save"
        self._model_state: str = "loading"  # loading / ready / error
        self._warmup_ms: float | None = None
        self._warmup_error: str = ""

        self._warmup_worker: WarmupWorker | None = None
        self._worker: RecognitionWorker | None = None
        self._batch_worker: BatchWorker | None = None
        self._save_worker: SaveWorker | None = None

        self._request_id: int = 0
        self._batch_serial: int = 0
        self._single_serial: int = 0
        self._single_batch_id: str = ""
        self._history_row_to_record: dict[int, int] = {}
        self._history_record_to_row: dict[int, int] = {}
        self._save_serial: int = 0
        self._batch_id: str = ""
        self._batch_summary: dict[str, Any] | None = None
        self._batch_save_dir: str = ""
        self._save_target_record: HistoryRecord | None = None
        self._save_dir_current: str = ""
        self._last_save_error: str = ""
        self._last_export_path: str = ""
        self._closing: bool = False

        # ---- 界面 ---------------------------------------------------------
        self._build_ui()
        self._connect_signals()
        self._refresh_footer()
        self._sync_controls()

        # ---- 预载图片 / 启动预热 ------------------------------------------
        if preload_images:
            self.preload_images(list(preload_images))
        if auto_warmup:
            QTimer.singleShot(0, self._start_warmup)

    # =====================================================================
    # 只读属性（供冒烟脚本/测试断言）
    # =====================================================================
    @property
    def records(self) -> list[HistoryRecord]:
        return self._records

    @property
    def history_count(self) -> int:
        return len(self._records)

    @property
    def unique_image_count(self) -> int:
        """当前识别历史中按图片身份去重后的图片数量（每张图取最新版本计数）。"""
        return len(latest_versions(self._records))

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def busy_kind(self) -> str:
        return self._busy_kind

    @property
    def model_state(self) -> str:
        return self._model_state

    @property
    def warmup_elapsed_ms(self) -> float | None:
        return self._warmup_ms

    @property
    def warmup_error(self) -> str:
        return self._warmup_error

    @property
    def current_record(self) -> HistoryRecord | None:
        return self._current_record

    @property
    def selected_record(self) -> HistoryRecord | None:
        if self._selected_record_index is not None and 0 <= self._selected_record_index < len(self._records):
            return self._records[self._selected_record_index]
        return None

    @property
    def selected_index(self) -> int | None:
        return self._selected_record_index

    @property
    def batch_summary(self) -> dict[str, Any] | None:
        return self._batch_summary

    @property
    def batch_save_dir(self) -> str:
        return self._batch_save_dir

    @property
    def display_path(self) -> str:
        return self._display_path

    @property
    def image_paths(self) -> list[str]:
        return list(self._image_paths)

    @property
    def queue_index(self) -> int:
        return self._queue_index

    @property
    def tried_correction(self) -> bool:
        return self._tried_correction

    @property
    def saved_dir(self) -> str:
        record = self._current_record
        return self._saved_dir_for(record) or "" if record is not None else ""

    @property
    def last_save_error(self) -> str:
        return self._last_save_error

    @property
    def last_export_path(self) -> str:
        return self._last_export_path

    @property
    def status_text(self) -> str:
        return self.status_label.text()

    @property
    def counts(self) -> dict[str, int]:
        return count_records(self._records)

    # =====================================================================
    # 界面构建
    # =====================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("root")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)
        root.addWidget(self._build_top_bar())
        root.addLayout(self._build_main_area(), 1)
        root.addWidget(self._build_history_card())
        root.addLayout(self._build_status_row())

    # ---- 顶部工具栏 -------------------------------------------------------
    def _build_top_bar(self) -> QFrame:
        top = QFrame()
        top.setObjectName("topBar")
        layout = QHBoxLayout(top)
        layout.setContentsMargins(14, 8, 12, 8)
        layout.setSpacing(8)

        brand = QVBoxLayout()
        brand.setContentsMargins(0, 0, 0, 0)
        brand.setSpacing(0)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(5)
        mark = QLabel("▍")
        mark.setObjectName("appTitleMark")
        title = QLabel(APP_TITLE)
        title.setObjectName("appTitle")
        title_row.addWidget(mark)
        title_row.addWidget(title)
        title_row.addStretch(1)
        subtitle = QLabel(APP_SUBTITLE)
        subtitle.setObjectName("appSubtitle")
        brand.addLayout(title_row)
        brand.addWidget(subtitle)
        layout.addLayout(brand)

        divider = QFrame()
        divider.setObjectName("topDivider")
        divider.setFixedHeight(32)
        layout.addWidget(divider)

        self.import_btn = make_button(
            "导入图片",
            tooltip="导入一张或多张车辆图片（JPG / JPEG / PNG / BMP / WebP）；多选自动进入批量队列",
        )
        self.start_btn = make_button(
            "开始识别",
            variant="primary",
            tooltip="识别当前显示的车辆图片（Ctrl+Enter 亦可）",
        )
        self.batch_btn = make_button(
            "批量识别",
            variant="accent",
            tooltip="按队列顺序批量识别所有已导入图片，逐张更新结果与进度，并自动落盘到 results/predictions/batch_*",
        )
        self.review_btn = make_button(
            "人工复核中心",
            variant="accent",
            tooltip="打开独立复核工作台：风险队列、四视图对照、确认/修正/补录/无法确认、审计日志与质量统计",
        )
        self.save_btn = make_button(
            "保存结果",
            tooltip="保存当前结果的可视化图片（原始 / 标注 / 车牌 / 矫正 / 增强 / 对比）以及人工修正前后记录（record.json）",
        )
        self.export_btn = make_button(
            "导出 CSV",
            tooltip="把历史记录导出为 CSV（含自动识别号码、人工修正后的最终号码、评分、耗时、复核状态等）",
        )
        self.clear_btn = make_button(
            "清空记录",
            variant="danger",
            tooltip="清空识别历史、当前结果与图片队列（不影响已保存到磁盘的文件）",
        )
        for button in (
            self.import_btn,
            self.start_btn,
            self.batch_btn,
            self.review_btn,
            self.save_btn,
            self.export_btn,
            self.clear_btn,
        ):
            layout.addWidget(button)

        layout.addStretch(1)

        self.enhance_check = ToggleCheckBox("图像增强")
        self.enhance_check.setChecked(True)
        self.enhance_check.setToolTip(
            "开启：按图像质量自适应选择 Gamma / CLAHE / 亮度增强后再识别；关闭：直接使用透视矫正结果"
        )
        layout.addWidget(self.enhance_check)

        region_label = QLabel("地区提示")
        region_label.setObjectName("metaKey")
        layout.addWidget(region_label)
        self.region_combo = RegionComboBox()
        for key, label in REGION_HINT_ITEMS:
            self.region_combo.addItem(label, key)
        self.region_combo.setToolTip(
            "地区提示用于辅助判断港澳 / 外国车牌；「自动判断」使用内置启发式规则。修改后对下一次识别生效。"
        )
        layout.addWidget(self.region_combo)

        self.retry_btn = make_button("重试", variant="ghost", tooltip="重新加载模型", min_width=44)
        self.retry_btn.setVisible(False)
        layout.addWidget(self.retry_btn)

        self.model_badge = StatusBadge("loading")
        self.model_badge.setToolTip("后台加载并预热检测 / 识别模型")
        layout.addWidget(self.model_badge)
        return top

    # ---- 中部：左侧原图 + 右侧结果 ----------------------------------------
    def _build_main_area(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        row.addWidget(self._build_left_card(), 46)
        row.addWidget(self._build_right_scroll(), 54)
        return row

    def _build_left_card(self) -> Card:
        card = Card("原始车辆图像", margins=(12, 9, 12, 9), spacing=6)

        self.image_info_label = QLabel("未选择图片")
        self.image_info_label.setObjectName("caption")
        self.image_info_label.setMinimumWidth(110)
        self.image_info_label.setMaximumWidth(250)
        self.prev_btn = make_button("‹", variant="ghost", tooltip="上一张（队列）")
        self.prev_btn.setFixedWidth(28)
        self.next_btn = make_button("›", variant="ghost", tooltip="下一张（队列）")
        self.next_btn.setFixedWidth(28)
        self.fit_btn = make_button("适应", variant="ghost", tooltip="适应窗口（双击画布）", min_width=40)
        self.zoom_out_btn = make_button("−", variant="ghost", tooltip="缩小")
        self.zoom_out_btn.setFixedWidth(28)
        self.zoom_label = QLabel("—")
        self.zoom_label.setObjectName("monoCaption")
        self.zoom_label.setFont(mono_font(11, bold=False))
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setFixedWidth(42)
        self.zoom_in_btn = make_button("+", variant="ghost", tooltip="放大")
        self.zoom_in_btn.setFixedWidth(28)
        for widget in (
            self.image_info_label,
            self.prev_btn,
            self.next_btn,
            self.fit_btn,
            self.zoom_out_btn,
            self.zoom_label,
            self.zoom_in_btn,
        ):
            card.add_header_widget(widget)

        self.canvas = ImageCanvas()
        card.add_widget(self.canvas, 1)

        hint = QLabel("滚轮缩放 · 拖拽平移 · 双击适应窗口 · 识别后叠加检测框与四角点")
        hint.setObjectName("hint")
        card.add_widget(hint)
        return card

    def _build_right_scroll(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("rightScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        content = QWidget()
        content.setObjectName("rightContent")
        content.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(8)

        # ---- 行 1：检测结果可视化 + 透视矫正车牌 ----
        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(8)

        det_card = Card("检测结果可视化", margins=(10, 7, 10, 7), spacing=4)
        det_hint = QLabel("原图裁剪 · 框 + 四角点")
        det_hint.setObjectName("caption")
        det_card.add_header_widget(det_hint)
        self.detection_view = DetectionView()
        self.detection_view.setFixedHeight(96)
        det_card.add_widget(self.detection_view)

        rect_card = Card("透视矫正车牌", margins=(10, 7, 10, 7), spacing=4)
        self.rect_info_label = QLabel("—")
        self.rect_info_label.setObjectName("monoCaption")
        self.rect_info_label.setFont(mono_font(11, bold=False))
        rect_card.add_header_widget(self.rect_info_label)
        self.rect_view = FitImageView(placeholder="识别后显示透视矫正车牌（440×140）")
        self.rect_view.setFixedHeight(96)
        rect_card.add_widget(self.rect_view)

        row1.addWidget(det_card, 1)
        row1.addWidget(rect_card, 1)
        layout.addLayout(row1)

        # ---- 行 2：增强前后对比 ----
        compare_card = Card("增强前后对比", margins=(10, 7, 10, 7), spacing=4)
        self.compare_mode_label = QLabel("增强模式：—")
        self.compare_mode_label.setObjectName("caption")
        compare_card.add_header_widget(self.compare_mode_label)
        self.compare_view = CompareView()
        self.compare_view.setFixedHeight(104)
        compare_card.add_widget(self.compare_view)
        layout.addWidget(compare_card)

        # ---- 行 3：识别结果 ----
        layout.addWidget(self._build_result_card())
        layout.addStretch(1)

        scroll.setWidget(content)
        self.right_scroll = scroll
        self.right_content = content
        return scroll

    def _build_result_card(self) -> Card:
        card = Card("识别结果", margins=(10, 7, 10, 8), spacing=5)

        self.status_badge = StatusBadge("idle")
        card.add_header_widget(self.status_badge)
        self.meta_label = QLabel("类别：—  ·  地区：—  ·  格式校验：—")
        self.meta_label.setObjectName("caption")
        card.add_header_widget(self.meta_label)

        # 可编辑车牌号 + 确认修正
        plate_row = QHBoxLayout()
        plate_row.setContentsMargins(0, 0, 0, 0)
        plate_row.setSpacing(8)
        self.plate_edit = QLineEdit()
        self.plate_edit.setObjectName("plateEdit")
        self.plate_edit.setPlaceholderText("自动识别号码，可人工修改后确认")
        self.plate_edit.setFixedHeight(42)
        self.plate_edit.setMaxLength(16)
        self.plate_edit.setFont(ui_font(24, bold=True, letter_spacing=2.0))
        self.plate_edit.setToolTip("可编辑车牌号码：修改后点击「确认修正」（或按 Enter）→ 记录人工修正并标记为「已复核」")
        self.plate_edit.setEnabled(False)
        self.confirm_btn = make_button(
            "确认修正",
            variant="confirm",
            tooltip="应用人工修正并标记为「已复核」；未修改号码时对「待复核」结果视为人工确认无误（Enter）",
            min_width=104,
        )
        self.confirm_btn.setFixedHeight(42)
        self.confirm_btn.setEnabled(False)
        plate_row.addWidget(self.plate_edit, 1)
        plate_row.addWidget(self.confirm_btn)
        card.add_layout(plate_row)

        # 三项评分
        score_row = QHBoxLayout()
        score_row.setContentsMargins(0, 0, 0, 0)
        score_row.setSpacing(16)
        self.trust_bar = ScoreBar(
            "可信度评分 trust",
            thresholds=(0.55, 0.80),
            palette=("#dc2626", "#d97706", "#16a34a"),
            tooltip=(
                "启发式可信度评分（非校准概率）：综合检测置信度、识别置信度、格式/地区规则与图像质量。\n"
                "≥ 0.80 自动通过；0.55–0.80 待人工复核；< 0.55 或规则不通过视为失败/低可信。"
            ),
        )
        self.conf_bar = ScoreBar(
            "识别置信度 confidence",
            thresholds=(0.45, 0.65),
            palette=("#dc2626", "#d97706", "#2563eb"),
            tooltip="LPRNet 字符概率均值（0–1）；低于 0.65 触发待复核预警。",
        )
        self.det_conf_bar = ScoreBar(
            "检测置信度 detection",
            thresholds=(0.30, 0.60),
            palette=("#dc2626", "#d97706", "#2563eb"),
            tooltip="YOLOv11-Pose 车牌检测框置信度；低于 0.30 触发待复核预警。",
        )
        score_row.addWidget(self.trust_bar, 1)
        score_row.addWidget(self.conf_bar, 1)
        score_row.addWidget(self.det_conf_bar, 1)
        card.add_layout(score_row)

        note = QLabel("注：可信度评分为启发式评分，非校准概率，仅用于人工复核分流。")
        note.setObjectName("noteLabel")
        card.add_widget(note)

        # 追踪信息：原始 OCR / 规则修复前后 / 地区决策 / 字符置信度（只读消费 pipeline 结果）
        self.trace_label = QLabel("追踪信息：—")
        self.trace_label.setObjectName("traceLabel")
        self.trace_label.setWordWrap(True)
        self.trace_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.trace_label.setStyleSheet("color: #6b7280; font-size: 11px; background: transparent;")
        card.add_widget(self.trace_label)

        # 状态提示 / 问题列表
        self.alert_label = QLabel("")
        self.alert_label.setObjectName("alertLabel")
        self.alert_label.setWordWrap(True)
        self.alert_label.setVisible(False)
        card.add_widget(self.alert_label)

        self.issues_label = QLabel("")
        self.issues_label.setObjectName("issuesLabel")
        self.issues_label.setWordWrap(True)
        self.issues_label.setVisible(False)
        self.issues_label.setStyleSheet("color: #b45309; font-size: 12px; background: transparent;")
        card.add_widget(self.issues_label)

        # 各阶段耗时（分项）：检测 / 透视 / 质量分析 / 增强 / 识别
        # 注意：质量分析（原图+矫正车牌）不计入「推理耗时」，但计入「端到端耗时」。
        timing_row = QHBoxLayout()
        timing_row.setContentsMargins(0, 0, 0, 0)
        timing_row.setSpacing(6)
        self.timing_chips: dict[str, MetricChip] = {}
        for key, name, tip in (
            ("detect", "检测 YOLO", "YOLOv11-Pose 车牌检测耗时（detection_time_ms）"),
            ("perspective", "透视矫正", "角点排序 + 透视变换 + 车牌裁剪耗时（perspective_time_ms）"),
            ("quality", "质量分析", "原图 + 矫正车牌质量分析耗时（quality_time_ms）；不计入推理耗时，计入端到端耗时"),
            ("enhance", "质量增强", "质量感知增强耗时（enhancement_time_ms；未启用/未触发增强时为 0）"),
            ("recognition", "LPRNet 识别", "LPRNet 预处理 + 前向 + 解码耗时（recognition_time_ms）"),
        ):
            chip = MetricChip(name, tooltip=tip)
            self.timing_chips[key] = chip
            timing_row.addWidget(chip, 1)
        card.add_layout(timing_row)

        # 汇总行：明确区分「推理耗时」与「端到端耗时」（避免把失败路径 wall 误读为识别耗时）
        self.timing_summary_label = QLabel("")
        self.timing_summary_label.setObjectName("timingSummary")
        self.timing_summary_label.setWordWrap(False)
        card.add_widget(self.timing_summary_label)
        self._set_timing_summary(None, None)
        return card

    # ---- 底部历史卡 -------------------------------------------------------
    def _build_history_card(self) -> Card:
        card = Card("识别历史", margins=(12, 8, 12, 8), spacing=6)
        card.setFixedHeight(220)
        self.count_labels: dict[str, QPushButton] = {}
        self._filter_buttons = {}

        # 「全部」筛选改为处理批次下拉框：第一项为全部批次，其后为每个识别批次
        self.batch_combo = QComboBox()
        self.batch_combo.setObjectName("batchFilterCombo")
        self.batch_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.batch_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.batch_combo.setMinimumWidth(150)
        self.batch_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.batch_combo.setMinimumContentsLength(16)
        self.batch_combo.setMaxVisibleItems(18)
        self.batch_combo.setToolTip("选择统计范围：默认显示全部历史里每张图片的最新版本；选择某个批次只显示该批次的记录")
        self.batch_combo.addItem("全部 0", "")
        self.batch_combo.currentIndexChanged.connect(self._on_batch_filter_changed)
        card.add_header_widget(self.batch_combo)

        for key, name, obj in (
            ("success", "成功", "countChipOk"),
            ("warning", "待复核", "countChipWarn"),
            ("failed", "失败", "countChipBad"),
            ("reviewed", "已复核", "countChipDone"),
        ):
            btn = QPushButton(f"{name} 0")
            btn.setObjectName(obj)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"只显示「{name}」集合；再次点击取消筛选")
            btn.clicked.connect(
                lambda _checked=False, filter_key=key: self._on_history_filter_clicked(filter_key)
            )
            self.count_labels[key] = btn
            self._filter_buttons[key] = btn
            card.add_header_widget(btn)

        self.accuracy_label = QLabel("正确率 —")
        self.accuracy_label.setObjectName("accuracyLabel")
        self.accuracy_label.setToolTip("仅统计有可靠已知真值的记录")
        card.add_header_widget(self.accuracy_label)

        hint = QLabel("下拉选择处理批次 · 点击状态筛选 · 点击任意行回看结果")
        hint.setObjectName("hint")
        card.add_header_widget(hint)

        table = QTableWidget(0, len(TABLE_HEADERS))
        table.setObjectName("historyTable")
        table.setHorizontalHeaderLabels(TABLE_HEADERS)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(28)
        table.horizontalHeader().setFixedHeight(28)
        table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        table.horizontalHeader().setHighlightSections(False)
        table.horizontalHeader().setStretchLastSection(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setIconSize(QSize(0, 0))
        table.setWordWrap(False)
        for col, width in TABLE_COL_WIDTHS.items():
            table.setColumnWidth(col, width)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col in (0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11):
            table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
        for col, tip in {
            0: "记录序号（按识别完成顺序递增）",
            1: "图片文件名（悬停查看完整路径）",
            2: "最终号码（人工修正后）；规则修复后的自动号码见「原始OCR」列 tooltip",
            3: "LPRNet 原始 OCR 文本（规则修复前）；算法修复后的自动号码见「车牌号码」或追踪信息",
            4: "成功 / 待复核 / 失败 / 已复核",
            5: "车牌类别（蓝牌 / 新能源绿牌 / 黄牌 / 香港车牌 / 澳门车牌 / 外国车牌 / 未知）",
            6: "可信度评分（启发式评分，非校准概率）",
            7: "推理耗时（ms）= 检测 + 透视 + 增强 + 识别；不含读图/原图质量分析/保存",
            8: "端到端耗时（ms）= 读图 → 结果返回的 wall（含原图质量分析、推理、校验与保存落盘；失败行仅含已执行阶段）",
            9: "识别时间（悬停查看完整时间与复核时间）",
            10: "识别版本：最新（同图片当前有效版本）/ 历史（保留的旧识别版本，不计入默认统计）",
            11: "真值(GT)：来自 ground_truth.csv 的真实号码；无效=无有效车牌；参考=弱真值不参与正确率",
        }.items():
            item = table.horizontalHeaderItem(col)
            if item is not None:
                item.setToolTip(tip)
        card.add_widget(table, 1)

        self.history_table = table
        self.table = table
        return card

    # ---- 最底状态行 -------------------------------------------------------
    def _build_status_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(10)
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setMinimumWidth(140)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("batchProgress")
        self.progress_bar.setFixedSize(210, 16)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%v%")
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setToolTip("识别进度（单张 0–100%；批量按张计数，完成后保留最后一次进度）")
        self.footer_info_label = QLabel("")
        self.footer_info_label.setObjectName("footerInfo")
        self.footer_info_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.status_label, 1)
        row.addWidget(self.progress_bar, 0)
        row.addWidget(self.footer_info_label, 0)
        return row

    # =====================================================================
    # 信号连接
    # =====================================================================
    def _connect_signals(self) -> None:
        self.import_btn.clicked.connect(self.import_images)
        self.start_btn.clicked.connect(self.start_recognition)
        self.batch_btn.clicked.connect(self.start_batch)
        self.save_btn.clicked.connect(self.save_current_result)
        self.review_btn.clicked.connect(self.open_review_center)
        self.export_btn.clicked.connect(lambda: self.export_records_csv())
        self.clear_btn.clicked.connect(self.clear_history)
        self.retry_btn.clicked.connect(lambda: self._start_warmup(retry=True))

        self.enhance_check.toggled.connect(self._on_enhance_toggled)
        self.region_combo.currentIndexChanged.connect(self._on_region_changed)

        self.prev_btn.clicked.connect(self._on_prev_image)
        self.next_btn.clicked.connect(self._on_next_image)
        self.fit_btn.clicked.connect(self.canvas.fit_to_window)
        self.zoom_in_btn.clicked.connect(self.canvas.zoom_in)
        self.zoom_out_btn.clicked.connect(self.canvas.zoom_out)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom)

        self.plate_edit.textChanged.connect(self._on_plate_text_changed)
        self.plate_edit.returnPressed.connect(self.confirm_correction)
        self.confirm_btn.clicked.connect(self.confirm_correction)

        self.history_table.itemSelectionChanged.connect(self._on_table_selection_changed)

        # 快捷键
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.import_images)
        QShortcut(QKeySequence("Ctrl+E"), self, activated=lambda: self.export_records_csv())
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.start_recognition)
        QShortcut(QKeySequence("Ctrl+Shift+Return"), self, activated=self.start_batch)

    # =====================================================================
    # 通用界面状态
    # =====================================================================
    def _region_hint(self) -> str:
        data = self.region_combo.currentData()
        return str(data) if data else "auto"

    def _region_label(self) -> str:
        idx = self.region_combo.currentIndex()
        return self.region_combo.itemText(idx) if idx >= 0 else "自动判断"

    def _set_status(self, text: str, *, level: str = "info") -> None:
        colors = {
            "info": "#374151",
            "accent": "#1d4ed8",
            "success": "#15803d",
            "warning": "#b45309",
            "error": "#b91c1c",
        }
        self.status_label.setStyleSheet(f"color: {colors.get(level, colors['info'])}; font-size: 12px;")
        self.status_label.setText(str(text))
        self.status_label.setToolTip(str(text))

    def _refresh_footer(self) -> None:
        enhance = "自适应" if self.enhance_check.isChecked() else "关闭"
        total = len(self._records)
        unique = len(latest_versions(self._records))
        historical = total - unique
        text = f"增强：{enhance} · 地区提示：{self._region_label()} · 记录 {total} 条"
        if historical > 0:
            text += f" · 唯一图片 {unique} 张（历史版本 {historical} 条）"
        self.footer_info_label.setText(text)

    def _set_alert(self, level: str, text: str) -> None:
        if not text:
            self.alert_label.setText("")
            self.alert_label.setVisible(False)
            return
        style_alert(self.alert_label, level or "info")
        self.alert_label.setText(text)
        self.alert_label.setVisible(True)

    def _set_issues(self, text: str) -> None:
        if not text:
            self.issues_label.setText("")
            self.issues_label.setVisible(False)
            return
        self.issues_label.setText(text)
        self.issues_label.setVisible(True)

    def _set_plate_modified(self, modified: bool) -> None:
        # 注意：QLineEdit 自带 bool 型动态属性 modified（QSS 用 [modified="true"] 匹配），
        # setProperty 写入字符串 "true"/"false" 会被 Qt 归一化为 bool，读取时需按 bool 比较。
        value = "true" if modified else "false"
        if bool(self.plate_edit.property("modified")) == bool(modified) and self.plate_edit.property("modified") is not None:
            return
        self.plate_edit.setProperty("modified", value)
        try:
            self.plate_edit.style().unpolish(self.plate_edit)
            self.plate_edit.style().polish(self.plate_edit)
            self.plate_edit.update()
        except Exception:
            pass

    def _sync_controls(self) -> None:
        """根据模型状态、忙碌状态、当前图片与记录情况统一刷新控件可用性。"""
        busy = self._busy
        ready = self._model_state == "ready"
        has_image = bool(self._display_path)
        has_records = bool(self._records)
        has_current = self._current_record is not None
        record = self._current_record

        self.import_btn.setEnabled(not busy)
        self.start_btn.setEnabled(not busy and ready and has_image)
        self.batch_btn.setEnabled(not busy and ready and bool(self._image_paths))
        self.save_btn.setEnabled(
            not busy
            and ready
            and has_current
            and record is not None
            and (record.raw_status != "failed" or record.is_reviewed)
            and has_image
        )
        self.export_btn.setEnabled(not busy and has_records)
        self.review_btn.setEnabled(not busy)
        self.clear_btn.setEnabled(not busy and (has_records or has_image or bool(self._image_paths)))
        self.retry_btn.setVisible(self._model_state == "error")

        self.enhance_check.setEnabled(not busy)
        self.region_combo.setEnabled(not busy)

        multi = len(self._image_paths) > 1
        self.prev_btn.setEnabled(not busy and multi)
        self.next_btn.setEnabled(not busy and multi)
        self.fit_btn.setEnabled(has_image)
        self.zoom_in_btn.setEnabled(has_image)
        self.zoom_out_btn.setEnabled(has_image)

        self.plate_edit.setEnabled(not busy and has_current)
        # 确认修正需要非空号码：失败记录号码框为空时禁用；人工补录号码后自动启用。
        self.confirm_btn.setEnabled(not busy and has_current and bool(self.plate_edit.text().strip()))

    def _on_enhance_toggled(self, checked: bool) -> None:
        self._refresh_footer()
        if not self._busy:
            self._set_status(
                f"质量感知增强已{'开启' if checked else '关闭'}，对下一次识别生效。",
                level="info",
            )

    def _on_region_changed(self, _index: int) -> None:
        self._refresh_footer()
        if not self._busy:
            self._set_status(f"地区提示已设为「{self._region_label()}」，对下一次识别生效。", level="info")

    def _on_canvas_zoom(self, percent: float) -> None:
        if self.canvas.has_image():
            self.zoom_label.setText(f"{percent:.0f}%")
        else:
            self.zoom_label.setText("—")

    # =====================================================================
    # 模型预热
    # =====================================================================
    def _start_warmup(self, *, retry: bool = False) -> None:
        if self._closing:
            return
        if self._warmup_worker is not None and self._warmup_worker.isRunning():
            return
        self._model_state = "loading"
        self._warmup_error = ""
        self.model_badge.set_state("loading")
        self.model_badge.setToolTip("后台加载并预热检测 / 识别模型…")
        self.retry_btn.setVisible(False)
        self._set_status(
            "正在加载模型并预热，请稍候（首次加载约数秒）…" if not retry else "正在重新加载模型…",
            level="accent",
        )
        self._sync_controls()
        worker = WarmupWorker(self)
        worker.warmed.connect(self._on_warmed)
        worker.failed.connect(self._on_warmup_failed)
        worker.finished.connect(lambda w=worker: self._on_warmup_thread_finished(w))
        self._warmup_worker = worker
        worker.start()

    def _on_warmup_thread_finished(self, worker: WarmupWorker) -> None:
        if self._warmup_worker is worker:
            self._warmup_worker = None

    def _on_warmed(self, message: str, elapsed_ms: float) -> None:
        if self._closing:
            return
        self._warmup_ms = float(elapsed_ms or 0.0)
        self._model_state = "ready"
        self._warmup_error = ""
        self.model_badge.set_state("ready")
        self.model_badge.setToolTip(f"模型已加载并预热（{elapsed_ms:.0f} ms）")
        self.retry_btn.setVisible(False)
        self._set_status(f"就绪 · 模型已加载（{elapsed_ms / 1000.0:.1f} s）", level="success")
        self._refresh_footer()
        self._sync_controls()

    def _on_warmup_failed(self, message: str) -> None:
        if self._closing:
            return
        self._model_state = "error"
        self._warmup_error = str(message)
        self.model_badge.set_state("error")
        self.model_badge.setToolTip(f"模型加载失败：{message}")
        self.retry_btn.setVisible(True)
        self._set_status(f"模型加载失败：{message}（请检查模型文件，或点击「重试」）", level="error")
        self._sync_controls()

    # =====================================================================
    # 图片预载 / 队列切换
    # =====================================================================
    def _resolve_path(self, raw: Any) -> str:
        if raw is None:
            return ""
        try:
            path = Path(str(raw)).expanduser()
        except Exception:
            return ""
        if path.is_absolute():
            return str(path)
        for base in (Path.cwd(), _ROOT):
            candidate = base / path
            if candidate.is_file():
                return str(candidate.resolve())
        return ""

    def _load_qimage(self, path: str) -> QImage:
        """读取图片为 QImage；QImage 读不了时退回 OpenCV 解码（兼容 webp / 特殊编码）。"""
        if not path:
            return QImage()
        image = qimage_from_path(path)
        if not image.isNull():
            return image
        try:
            arr = read_image_bgr(path)
            if arr is not None:
                return bgr_to_qimage(arr)
        except Exception:
            pass
        return QImage()

    def _load_canvas_for_path(self, path: str) -> bool:
        name = Path(path).name if path else "（未知图片）"
        image = self._load_qimage(path)
        if image.isNull():
            self._current_canvas_image = QImage()
            self._display_path = ""
            self.canvas.clear_image()
            self.canvas.set_placeholder("无法加载图片", f"无法读取文件内容：{name}")
            self.image_info_label.setText(elide_text(f"{name} · 无法加载", 30))
            self.zoom_label.setText("—")
            self._set_status(f"无法读取图片内容：{name}", level="error")
            self._sync_controls()
            return False
        self._current_canvas_image = image
        self._display_path = path
        self.canvas.set_placeholder(ImageCanvas.PLACEHOLDER_TITLE, ImageCanvas.PLACEHOLDER_HINT)
        self.canvas.set_image_qimage(image)
        self.image_info_label.setText(elide_text(f"{name} · {image.width()}×{image.height()}", 30))
        self.image_info_label.setToolTip(str(path))
        self.zoom_label.setText(self.canvas.zoom_label())
        self._sync_controls()
        return True

    def preload_images(self, paths: Sequence[str] | str) -> bool:
        """预载图片队列并显示第一张（清空当前结果，但不自动识别）。"""
        if self._busy:
            self._set_status("正在处理中，请稍候再导入图片。", level="warning")
            return False
        if isinstance(paths, (str, Path)):
            raw_paths: list[Any] = [paths]
        else:
            raw_paths = list(paths or [])
        resolved: list[str] = []
        missing: list[str] = []
        for raw in raw_paths:
            resolved_path = self._resolve_path(raw)
            if resolved_path and Path(resolved_path).is_file():
                if resolved_path not in resolved:
                    resolved.append(resolved_path)
            else:
                missing.append(str(raw))
        if not resolved:
            self._set_status(
                f"未找到可用的图片文件：{missing[0] if missing else '（空）'}", level="error"
            )
            return False

        self._image_paths = resolved
        self._queue_index = 0
        self._display_path = resolved[0]
        self._current_record = None
        self._selected_record_index = None
        self._tried_correction = False
        self._reset_result_widgets()
        self._load_canvas_for_path(resolved[0])
        self._refresh_history()
        self._refresh_footer()
        self._sync_controls()
        if missing:
            self._set_status(
                f"已载入 {len(resolved)} 张图片（忽略 {len(missing)} 个不存在的路径），当前队列第 1/{len(resolved)} 张。",
                level="warning",
            )
        else:
            self._set_status(
                f"已载入 {len(resolved)} 张图片，当前队列第 1/{len(resolved)} 张；点击「开始识别」或「批量识别」。",
                level="info",
            )
        return True

    def show_image_at(self, index: int) -> bool:
        """切换队列中第 ``index`` 张图片（清空当前结果与选中态）。"""
        if self._busy:
            self._set_status("正在处理中，请稍候再切换图片。", level="warning")
            return False
        if not (0 <= index < len(self._image_paths)):
            return False
        self._queue_index = index
        self._current_record = None
        self._selected_record_index = None
        self._tried_correction = False
        self._reset_result_widgets()
        ok = self._load_canvas_for_path(self._image_paths[index])
        self._refresh_history()
        self._refresh_footer()
        self._sync_controls()
        if ok:
            self._set_status(
                f"队列第 {index + 1}/{len(self._image_paths)} 张：{Path(self._display_path).name}", level="info"
            )
        return ok

    def _on_prev_image(self) -> None:
        if self._busy or len(self._image_paths) <= 1:
            return
        index = (self._queue_index - 1) % len(self._image_paths)
        self.show_image_at(index)

    def _on_next_image(self) -> None:
        if self._busy or len(self._image_paths) <= 1:
            return
        index = (self._queue_index + 1) % len(self._image_paths)
        self.show_image_at(index)

    def import_images(self, paths: Sequence[str] | None = None) -> bool:
        """导入图片：``paths`` 为空时弹出文件选择框（支持多选）。"""
        if self._busy:
            self._set_status("正在处理中，请稍候再导入图片。", level="warning")
            return False
        selected: list[str]
        if paths is None or isinstance(paths, bool):
            # Qt 的 clicked 信号会把按钮的 checked 状态(bool)作为参数传进来，
            # 此时应弹出文件选择框，而不是把 bool 当路径列表遍历。
            start_dir = _ROOT / "dataset" / "vehicles"
            if not start_dir.is_dir():
                start_dir = _ROOT
            files, _ = QFileDialog.getOpenFileNames(self, "导入车辆图片", str(start_dir), IMAGE_FILTER)
            selected = list(files or [])
        elif isinstance(paths, (str, Path)):
            selected = [str(paths)]
        else:
            selected = [str(p) for p in paths]
        if not selected:
            return False
        return self.preload_images(selected)

    # ---- 拖放导入 ---------------------------------------------------------
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        try:
            mime = event.mimeData()
            if mime is not None and mime.hasUrls():
                urls = mime.urls()
                if any(Path(u.toLocalFile()).suffix.lower() in IMAGE_SUFFIXES for u in urls if u.isLocalFile()):
                    event.acceptProposedAction()
                    return
        except Exception:
            pass
        super().dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        try:
            files = [
                u.toLocalFile()
                for u in event.mimeData().urls()
                if u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in IMAGE_SUFFIXES
            ]
            if files and not self._busy:
                self.import_images(files)
                event.acceptProposedAction()
                return
        except Exception:
            traceback.print_exc()
        super().dropEvent(event)

    # =====================================================================
    # 结果视图
    # =====================================================================
    def _reset_result_widgets(self) -> None:
        self.detection_view.clear()
        self.rect_view.clear()
        self.compare_view.clear()
        self.compare_mode_label.setText("增强模式：—")
        self.rect_info_label.setText("—")
        self.status_badge.set_state("idle")
        self.plate_edit.setText("")
        self._set_plate_modified(False)
        self.meta_label.setText("类别：—  ·  地区：—  ·  格式校验：—")
        self.trace_label.setText("追踪信息：—")
        self.trace_label.setToolTip("")
        self.trust_bar.set_value(None)
        self.conf_bar.set_value(None)
        self.det_conf_bar.set_value(None)
        for chip in self.timing_chips.values():
            chip.set_value(None)
        self._set_timing_summary(None, None)
        self._set_alert("", "")
        self._set_issues("")

    def _apply_canvas_overlay(self, record: HistoryRecord) -> None:
        result = record.result if isinstance(record.result, dict) else {}
        bbox = result.get("bbox")
        keypoints = result.get("keypoints")
        if bbox is None:
            self.canvas.clear_overlay()
            return
        tag = "车牌"
        if record.detection_confidence is not None:
            tag = f"车牌 · 检测 {record.detection_confidence:.2f}"
        self.canvas.set_overlay(bbox=bbox, keypoints=keypoints, tag=tag, labels=True)

    def _apply_result_view(self, record: HistoryRecord) -> None:
        """把一条记录完整渲染到右侧检测 / 矫正 / 对比 / 结果区。"""
        result = record.result if isinstance(record.result, dict) else {}

        # 1) 检测结果可视化
        self.detection_view.set_result(
            result if result else None,
            fallback_image=self._current_canvas_image if not self._current_canvas_image.isNull() else None,
        )

        # 2) 透视矫正车牌
        rect_q = qimage_from_bgr_or_none(result.get("rectified_image"))
        if rect_q.isNull():
            self.rect_view.set_missing("未生成矫正车牌")
            self.rect_info_label.setText("—")
        else:
            badge = f"{rect_q.width()}×{rect_q.height()}"
            self.rect_view.set_image_qimage(rect_q, badge=badge)
            self.rect_info_label.setText(badge)

        # 3) 增强前后对比
        mode = record.enhancement_mode or "none"
        enhanced_q = qimage_from_bgr_or_none(result.get("enhanced_image"))
        cropped_q = qimage_from_bgr_or_none(result.get("cropped_plate"))
        if mode == "none" or not record.enhance_enabled:
            after_q = QImage()
            after_placeholder = "未启用增强"
        elif enhanced_q.isNull() and record.enhancement_applied is False:
            # 自适应增强按质量判定「无需增强」：画质已达标，原样送识别
            after_q = QImage()
            after_placeholder = "未触发增强（画质已达标）"
        else:
            after_q = enhanced_q if not enhanced_q.isNull() else cropped_q
            after_placeholder = "未生成增强图"
        self.compare_view.set_data(rect_q if not rect_q.isNull() else None, after_q if not after_q.isNull() else None, after_placeholder=after_placeholder)
        self.compare_mode_label.setText(f"增强模式：{record.enhancement_mode_label}")
        self.compare_mode_label.setToolTip(
            f"enhancement_mode = {mode}；applied = {record.enhancement_applied}；"
            f"质量感知增强{'开启' if record.enhance_enabled else '关闭'}"
        )

        # 4) 车牌号码与状态徽章
        self.status_badge.set_state(record.display_state)
        self.plate_edit.setText(record.final_plate)
        self._set_plate_modified(False)

        # 5) 类别 / 地区 / 格式（失败记录也展示兜底值 unknown/未知/不合法，不再用「—」隐藏）
        plate_type = record.plate_type or "未知"
        format_text = "合法" if record.format_valid else "不合法"
        self.meta_label.setText(f"类别：{plate_type}  ·  地区：{record.region_label}  ·  格式校验：{format_text}")

        # 5.1) 决策追踪信息（raw OCR / 修复前后 / 地区决策 / 字符置信度 / 保存一致性）
        trace_text, trace_tip = format_trace_summary(record)
        consistency = record.save_consistency if isinstance(record.save_consistency, dict) else None
        if consistency and not consistency.get("consistent", True):
            fields = "、".join(str(item.get("field") or "") for item in consistency.get("mismatches", []))
            trace_text += f"\n保存核对：界面记录与落盘结果存在差异（{fields or '未知字段'}）"
            trace_tip += f"\n保存核对：{consistency}"
        self.trace_label.setText(trace_text)
        self.trace_label.setToolTip(trace_tip)

        # 6) 评分与耗时
        self.trust_bar.set_value(record.trust_score)
        self.conf_bar.set_value(record.confidence)
        self.det_conf_bar.set_value(record.detection_confidence)
        self.timing_chips["detect"].set_value(record.detect_ms)
        self.timing_chips["perspective"].set_value(record.perspective_ms)
        self.timing_chips["quality"].set_value(record.quality_ms)
        self.timing_chips["enhance"].set_value(record.enhancement_ms)
        self.timing_chips["recognition"].set_value(record.recognition_ms)
        self._set_timing_summary(record.total_ms, record.wall_ms, record=record)

        # 7) 提示条与问题列表
        self._update_alerts(record)
        self._sync_controls()

    def _update_alerts(self, record: HistoryRecord) -> None:
        issues = "；".join(record.issues)
        warnings = "；".join(record.warnings)
        if record.review_state in ("rejected", "escalated"):
            label = "已转交高级复核" if record.review_state == "escalated" else "人工无法确认"
            self._set_alert("failed", f"{label}：{record.review_reason_note or record.error or '需要进一步处理'}")
            self._set_issues(f"问题：{issues}" if issues else "")
            return
        if record.is_failed and not record.is_reviewed:
            self._set_alert("failed", f"识别失败：{record.error or '未能定位或识别车牌'}")
            self._set_issues("")
            return
        if record.is_reviewed:
            note = record.correction_note or (
                f"人工修正：{record.auto_plate or '（空）'} → {record.final_plate}"
            )
            self._set_alert("reviewed", f"已人工复核 · {note}；最终号码以人工确认为准。")
            self._set_issues(f"问题：{issues}" if issues else "")
            return
        if record.effective_status == "pending":
            reason = warnings or issues or (
                f"{record.review_priority_label} · 风险 {record.review_score} 分 · {record.review_reason_text}"
            )
            self._set_alert("warning", f"待人工复核（{record.review_priority_label}｜风险 {record.review_score}）：{reason}")
            self._set_issues(f"问题：{issues}" if issues and issues != warnings else "")
            return
        # success：可能带「仅提示」类预警（如原车图画质偏暗/偏模糊：pipeline 判定不阻断自动通过）
        # 或校验问题；均以 info 提示条展示，不改变绿色「识别成功」徽章与成功计数。
        hint_parts: list[str] = []
        if warnings:
            hint_parts.append(warnings)
        if issues:
            hint_parts.append(issues)
        if hint_parts:
            self._set_alert("info", f"提示：{'；'.join(hint_parts)}")
        else:
            self._set_alert("", "")
        self._set_issues("")

    def _present_record(self, record: HistoryRecord) -> None:
        """显示一条历史记录：画布 + 右侧结果 + 历史表选中 + 控件状态。"""
        self._current_record = record
        self._selected_record_index = self._records.index(record) if record in self._records else None
        self._tried_correction = False
        path = record.image_path or ""
        self._display_path = path
        if path and path in self._image_paths:
            self._queue_index = self._image_paths.index(path)

        # 画布：优先用结果里的原图（与推理时完全一致），否则重新读文件
        canvas_img = qimage_from_bgr_or_none((record.result or {}).get("original_image"))
        if canvas_img.isNull():
            canvas_img = self._load_qimage(path)
        if canvas_img.isNull():
            self._current_canvas_image = QImage()
            self.canvas.clear_image()
            self.canvas.set_placeholder("无法加载图片", f"图片文件不可用：{record.filename}")
            self.image_info_label.setText(elide_text(f"{record.filename} · 文件不可用", 30))
            self.zoom_label.setText("—")
        else:
            self._current_canvas_image = canvas_img
            self.canvas.set_placeholder(ImageCanvas.PLACEHOLDER_TITLE, ImageCanvas.PLACEHOLDER_HINT)
            self.canvas.set_image_qimage(canvas_img)
            self.image_info_label.setText(
                elide_text(f"{record.filename} · {canvas_img.width()}×{canvas_img.height()}", 30)
            )
            self.image_info_label.setToolTip(path)
            self.zoom_label.setText(self.canvas.zoom_label())
            self._apply_canvas_overlay(record)

        self._apply_result_view(record)
        self._refresh_history()
        self._refresh_footer()
        self._sync_controls()

    def _select_record(self, index: int) -> None:
        if not (0 <= index < len(self._records)):
            return
        self._present_record(self._records[index])
        # 状态栏：保留结果摘要，便于确认回看的是哪一条
        record = self._records[index]
        if record.is_failed and not record.is_reviewed:
            self._set_status(
                f"回看第 {record.index} 条：识别失败 · {record.error or '未能定位车牌'}", level="error"
            )
        else:
            self._set_status(
                f"回看第 {record.index} 条：{record.final_plate or '—'} · {record.status_full_label} · "
                f"推理 {self._fmt_ms(record.total_ms)} · 端到端 {self._fmt_ms(record.wall_ms)}",
                level={
                    "reviewed": "info",
                    "success": "success",
                    "warning": "warning",
                    "failed": "error",
                }.get(record.display_state, "info"),
            )

    def select_record(self, index: int) -> bool:
        """外部调用：选中并回看第 ``index`` 条历史记录（0 基）。"""
        if not (0 <= index < len(self._records)):
            return False
        self._select_record(index)
        return True

    # =====================================================================
    # 历史表
    # =====================================================================
    @staticmethod
    def _fmt_ms(value: float | None) -> str:
        return "—" if value is None else f"{float(value):.1f} ms"

    # ---- 耗时口径展示（推理耗时 vs 端到端耗时） ---------------------------
    @staticmethod
    def _fmt_opt_ms(value: float | None) -> str:
        return "—" if value is None else f"{float(value):.1f} ms"

    def _timing_summary_text(self, inference: float | None, wall: float | None) -> str:
        """结果卡汇总行文案：推理耗时（四项合计）与端到端耗时（wall）分开口径。"""
        return (
            f"推理耗时 {self._fmt_opt_ms(inference)}（检测+透视+增强+识别）"
            f"　·　端到端耗时 {self._fmt_opt_ms(wall)}（读图+原图质量+保存）"
        )

    def _set_timing_summary(
        self, inference: float | None, wall: float | None, *, record: HistoryRecord | None = None
    ) -> None:
        self.timing_summary_label.setText(self._timing_summary_text(inference, wall))
        if record is None:
            self.timing_summary_label.setToolTip(
                "推理耗时 = 检测 + 透视 + 增强 + 识别（四项分项之和；不含读图、原图质量分析、保存落盘）\n"
                "端到端耗时 = 从读图到结果返回的 wall（含读图、原图质量分析、推理、校验与保存落盘；失败行仅含已执行阶段）"
            )
            return
        parts = [
            "推理耗时 "
            f"{self._fmt_opt_ms(record.total_ms)} = 检测 {self._fmt_opt_ms(record.detect_ms)} + "
            f"透视 {self._fmt_opt_ms(record.perspective_ms)} + 增强 {self._fmt_opt_ms(record.enhancement_ms)} + "
            f"识别 {self._fmt_opt_ms(record.recognition_ms)}"
        ]
        parts.append(
            f"端到端耗时 {self._fmt_opt_ms(record.wall_ms)}：读图 + 原图质量 {self._fmt_opt_ms(record.quality_ms)} + "
            "推理 + 校验 + 保存落盘（失败行仅含已执行阶段）"
        )
        if (
            record.pipeline_total_ms is not None
            and record.total_ms is not None
            and abs(float(record.pipeline_total_ms) - float(record.total_ms)) > 0.5
        ):
            parts.append(
                f"注：pipeline 返回的 total_inference_time_ms = {float(record.pipeline_total_ms):.1f} ms"
                "（失败路径旧口径可能含 wall）；界面/CSV 的「推理耗时」按四项分项之和计。"
            )
        self.timing_summary_label.setToolTip("\n".join(parts))

    @staticmethod
    def _apply_timings(record: HistoryRecord, result: dict[str, Any]) -> None:
        """保存/重跑后，用最新一次执行结果刷新记录的计时字段（口径同 ``derive_timings``）。"""
        timings = derive_timings(result)
        if timings["inference_ms"] is not None:
            record.total_ms = timings["inference_ms"]
        if timings["wall_ms"] is not None:
            record.wall_ms = timings["wall_ms"]
        for key in ("detect_ms", "perspective_ms", "enhancement_ms", "recognition_ms", "quality_ms"):
            if timings[key] is not None:
                setattr(record, key, timings[key])
        if timings["reported_total_ms"] is not None:
            record.pipeline_total_ms = timings["reported_total_ms"]
        record.inference_source = timings["inference_source"]
        record.wall_source = timings["wall_source"]

    def _make_item(
        self,
        text: str,
        *,
        color: str | None = None,
        bold: bool = False,
        mono: bool = False,
        align: Qt.AlignmentFlag | None = None,
        tooltip: str | None = None,
    ) -> QTableWidgetItem:
        item = QTableWidgetItem(str(text))
        if align is not None:
            item.setTextAlignment(align)
        item.setFont(mono_font(12, bold=bold) if mono else ui_font(12, bold=bold))
        if color:
            item.setForeground(QColor(color))
        if tooltip:
            item.setToolTip(str(tooltip))
        item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
        return item

    def _on_history_filter_clicked(self, filter_key: str) -> None:
        """点击状态按钮：切换到对应集合；再次点击当前筛选则回到全部。"""
        if filter_key != "all" and self._history_filter == filter_key:
            self._set_history_filter("all")
        else:
            self._set_history_filter(filter_key)

    # ---- 处理批次下拉筛选 -------------------------------------------------
    def _record_in_batch_scope(self, record: HistoryRecord, batch_key: str | None = None) -> bool:
        """记录是否属于当前选中的处理批次（全部/全部含历史版本时全部属于）。"""
        key = self._history_batch if batch_key is None else batch_key
        if not key or key == ALL_VERSIONS_KEY:
            return True
        return batch_key_of(record) == key

    def _stat_scope_records(self, batch_key: str | None = None) -> list[HistoryRecord]:
        """统计范围的记录：选定批次取该批次，否则取全部历史；每张图片只保留最新版本。"""
        key = self._history_batch if batch_key is None else batch_key
        scoped = [r for r in self._records if self._record_in_batch_scope(r, batch_key=key)]
        return latest_versions(scoped)

    def _display_scope_indices(self, status: str | None = None, batch_key: str | None = None) -> list[int]:
        """当前界面显示范围（批次 + 状态筛选）对应的记录下标。

        默认“全部/批次”只显示每张图片的最新版本；选择「全部记录（含历史版本）」
        时界面保留所有旧版本行用于追溯，但顶部统计仍按最新版本计算。
        """
        key = self._history_batch if batch_key is None else batch_key
        status_key = self._history_filter if status is None else status
        scoped = [
            (i, record)
            for i, record in enumerate(self._records)
            if self._record_in_batch_scope(record, batch_key=key)
        ]
        if key != ALL_VERSIONS_KEY:
            latest = latest_version_map(record for _, record in scoped)
            scoped = [
                (i, record)
                for i, record in scoped
                if latest.get(image_identity_of(record)) is record
            ]
        return [
            i
            for i, record in scoped
            if status_key == "all" or record.display_state == status_key
        ]

    def _record_matches_history_scope(self, record: HistoryRecord, *, status: str | None = None) -> bool:
        """兼容旧调用：判断记录是否在批次范围与状态筛选内（不负责去重版本）。"""
        status_key = self._history_filter if status is None else status
        if not self._record_in_batch_scope(record):
            return False
        return status_key == "all" or record.display_state == status_key

    def _batch_option_text(self, group: Any) -> str:
        """批次下拉项文案：批次类型 + 缩短的批次 ID + 唯一图片数（有重复时附总条数）。"""
        total = len(group.records)
        unique = len(latest_versions(group.records))
        count_text = f"{unique} 张" if unique == total else f"{unique} 张 / 共 {total} 条"
        bid = str(group.batch_id or "").strip()
        if not bid:
            return f"未标记批次（{count_text}）"
        short = bid
        for prefix in ("batch_dev_", "batch_", "single_"):
            if short.startswith(prefix):
                short = short[len(prefix):]
                break
        if len(short) > 30:
            short = short[:29] + "…"
        return f"{batch_display_label(bid)} · {short}（{count_text}）"

    def _rebuild_batch_combo(self) -> None:
        """重建处理批次下拉项（保持当前选中批次）；不触发筛选回调。"""
        combo = self.batch_combo
        total = len(self._records)
        unique_all = len(latest_versions(self._records))
        historical = total - unique_all
        groups = group_records_by_batch(self._records)
        all_text = f"全部 · 最新 {unique_all} 张（共 {total} 条）"
        items: list[tuple[str, str, str]] = [
            (
                all_text,
                "",
                f"统计范围=全部历史，每张图片只取最新版本：{unique_all} 张（历史版本 {historical} 条保留可追溯，不重复计入）；"
                f"共 {total} 条识别记录、{len(groups)} 个批次。选择某一项只统计该批次",
            )
        ]
        labels: dict[str, str] = {"": all_text}
        if historical > 0:
            versions_text = f"全部记录（含历史版本）· {total} 条（{unique_all} 张）"
            labels[ALL_VERSIONS_KEY] = versions_text
            items.append(
                (
                    versions_text,
                    ALL_VERSIONS_KEY,
                    f"追溯视图：显示全部 {total} 条记录（含 {historical} 条历史版本）；"
                    "顶部徽章与正确率仍按每张图片最新版本统计",
                )
            )
        for group in groups:
            key = group.batch_id or UNMARKED_BATCH_KEY
            text = self._batch_option_text(group)
            labels[key] = text
            items.append(
                (
                    text,
                    key,
                    f"识别批次：{group.batch_id or '未标记批次'}\n{group.summary_text()}\n"
                    "选择后只统计并显示该批次的记录（同批次同图片重复识别只计最新版本）",
                )
            )
        if self._history_batch and self._history_batch not in labels:
            self._history_batch = ""
        self._batch_filter_labels = labels
        self._batch_combo_refreshing = True
        combo.blockSignals(True)
        try:
            combo.clear()
            for text, key, tip in items:
                combo.addItem(text, key)
                combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
            index = combo.findData(self._history_batch)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.setToolTip(str(combo.itemData(combo.currentIndex(), Qt.ItemDataRole.ToolTipRole) or ""))
            view = combo.view()
            if view is not None:
                metrics = combo.fontMetrics()
                width = max((metrics.horizontalAdvance(text) for text, _, _ in items), default=160) + 56
                view.setMinimumWidth(max(combo.width(), width))
        finally:
            combo.blockSignals(False)
            self._batch_combo_refreshing = False

    def _on_batch_filter_changed(self, index: int) -> None:
        if self._batch_combo_refreshing or self._history_refreshing:
            return
        data = self.batch_combo.itemData(index)
        batch_key = "" if data is None else str(data)
        if batch_key == self._history_batch:
            return
        self._set_history_batch(batch_key)

    def _set_history_batch(self, batch_key: str) -> None:
        """切换处理批次筛选：更新历史表、状态计数与正确率统计。"""
        batch_key = str(batch_key or "")
        if batch_key not in self._batch_filter_labels:
            batch_key = ""
        previous = self._history_batch
        self._history_batch = batch_key
        matching = self._display_scope_indices()
        self._refresh_history()
        label = self._batch_filter_labels.get(batch_key, "全部")
        if matching:
            current_idx = (
                self._records.index(self._current_record)
                if self._current_record is not None and self._current_record in self._records
                else None
            )
            target_idx = current_idx if current_idx in matching else matching[0]
            if target_idx != current_idx or previous != batch_key:
                self._select_record(target_idx)
            row = self._history_record_to_row.get(target_idx)
            if row is not None:
                item = self.history_table.item(row, 0)
                if item is not None:
                    self.history_table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
            current = self._records[target_idx]
            self._set_status(
                f"已切换到「{label}」：当前显示 {len(matching)} 张 · 当前 {current.final_plate or current.filename}",
                level={
                    "success": "success",
                    "warning": "warning",
                    "failed": "error",
                    "reviewed": "info",
                    "all": "info",
                }.get(self._history_filter, "info"),
            )
        else:
            self._set_status(f"「{label}」中暂无记录。", level="info")

    def _set_history_filter(self, filter_key: str) -> None:
        names = {
            "all": "全部",
            "success": "成功",
            "warning": "待复核",
            "failed": "失败",
            "reviewed": "已复核",
        }
        if filter_key not in names:
            filter_key = "all"
        previous = self._history_filter
        self._history_filter = filter_key
        matching = self._display_scope_indices()
        self._refresh_history()
        label = names[filter_key]
        if matching:
            current_idx = (
                self._records.index(self._current_record)
                if self._current_record is not None and self._current_record in self._records
                else None
            )
            target_idx = current_idx if current_idx in matching else matching[0]
            if target_idx != current_idx or previous != filter_key:
                self._select_record(target_idx)
            row = self._history_record_to_row.get(target_idx)
            if row is not None:
                item = self.history_table.item(row, 0)
                if item is not None:
                    self.history_table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
            current = self._records[target_idx]
            self._set_status(
                f"已切换到「{label}」集合：当前显示 {len(matching)} 张 · 当前 {current.final_plate or current.filename}",
                level={
                    "success": "success",
                    "warning": "warning",
                    "failed": "error",
                    "reviewed": "info",
                    "all": "info",
                }.get(filter_key, "info"),
            )
        else:
            self._set_status(f"「{label}」集合中暂无记录。", level="info")

    def _ground_truth_text_for(self, record: HistoryRecord) -> tuple[str, str]:
        """返回该记录在界面显示的（真值文本，说明）。真值只读展示，不参与自动结果改写。"""
        filename = Path(str(record.filename or "")).name
        detail = self._ground_truth_details.get(filename)
        if detail:
            return str(detail.get("text") or "—"), str(detail.get("note") or "真值来自 ground_truth.csv")
        if filename in self._ground_truth:
            return self._ground_truth[filename], "真值标注：可靠（参与正确率）"
        return "—", "该图片不在 ground_truth.csv 中（无真值，不计入准确率）"

    def _refresh_history(self) -> None:
        """根据当前筛选与 ``self._records`` 重建历史表并保持选中行。

        未选择批次时显示全部历史中每张图片的最新版本（历史版本默认不重复显示，
        可在下拉框切到「全部记录（含历史版本）」追溯）；存在多个识别批次时在
        批次首行插入跨列批次标题（批量识别 / 单张识别）；仅有一个批次时保持平铺。
        顶部徽章与正确率始终按当前批次范围内每张图片的最新版本统计。
        """
        table = self.history_table
        self._history_refreshing = True
        self._rebuild_batch_combo()
        table.blockSignals(True)
        self._history_row_to_record = {}
        self._history_record_to_row = {}
        try:
            filtered_indices = self._display_scope_indices()
            filtered_records = [self._records[i] for i in filtered_indices]
            roles = version_role_map(self._records)
            latest_by_ident = latest_version_map(self._records)
            record_idx_by_identity = {id(record): i for i, record in zip(filtered_indices, filtered_records)}
            groups = group_records_by_batch(filtered_records)
            display: list[tuple[int | None, Any]] = []
            if len(groups) <= 1:
                display = [(i, None) for i in filtered_indices]
            else:
                for group in groups:
                    display.append((None, group))
                    for record in group.records:
                        display.append((record_idx_by_identity[id(record)], None))

            table.clearSpans()
            table.clearContents()
            table.setRowCount(len(display))
            left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            center = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
            for row, (record_idx, group) in enumerate(display):
                if record_idx is None:
                    header_item = self._make_item(
                        group.summary_text(),
                        color=COLORS["accent"],
                        bold=True,
                        align=left,
                        tooltip=(
                            f"识别批次：{group.batch_id or '未标记批次'}\n"
                            f"记录数：{len(group.records)} · 该批次标题不可点击选择\n"
                            "点击下方记录行可回看结果"
                        ),
                    )
                    header_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
                    header_item.setBackground(QColor(COLORS["card_soft"]))
                    table.setItem(row, 0, header_item)
                    table.setSpan(row, 0, 1, table.columnCount())
                    table.setRowHeight(row, 30)
                    continue
                self._history_row_to_record[row] = record_idx
                self._history_record_to_row[record_idx] = row
                record = self._records[record_idx]
                status = record.display_state
                status_color = STATUS_COLORS.get(status, COLORS["text_dim"])
                is_failed = status == "failed"
                final_text = record.final_plate or "—"
                auto_text = record.auto_plate or "—"
                raw_text = record.raw_plate_text or "—"
                time_text = record.recognized_at[11:] if len(record.recognized_at) >= 19 else record.recognized_at
                version_role = roles.get(id(record), "latest")
                version_text = "最新" if version_role == "latest" else "历史"
                gt_text, gt_note = self._ground_truth_text_for(record)
                tip_lines = [
                    f"图片路径：{record.image_path}",
                    f"识别时间：{record.recognized_at}",
                    f"真值(GT)：{gt_text}（{gt_note}）",
                ]
                if version_role == "historical":
                    latest_rec = latest_by_ident.get(image_identity_of(record))
                    if latest_rec is not None and latest_rec is not record:
                        tip_lines.append(
                            f"历史版本：同图片最新版本为 #{latest_rec.index}（{latest_rec.recognized_at}，批次 {latest_rec.batch_id or '未标记'}）"
                        )
                if record.batch_id:
                    tip_lines.append(f"识别批次：{record.batch_id}")
                if record.is_reviewed:
                    tip_lines.append(f"复核时间：{record.review_time}")
                if record.correction_note:
                    tip_lines.append(f"修正说明：{record.correction_note}")
                tip_lines.append(
                    f"推理耗时：{self._fmt_ms(record.total_ms)}（检测 {self._fmt_ms(record.detect_ms)} + "
                    f"透视 {self._fmt_ms(record.perspective_ms)} + 增强 {self._fmt_ms(record.enhancement_ms)} + "
                    f"识别 {self._fmt_ms(record.recognition_ms)}）"
                )
                tip_lines.append(
                    f"端到端耗时：{self._fmt_ms(record.wall_ms)}（含读图、原图质量 {self._fmt_ms(record.quality_ms)}、"
                    "推理、校验与保存落盘）"
                )
                tip = "\n".join(tip_lines)

                items = [
                    self._make_item(str(record.index), color=COLORS["muted"], mono=True, align=center, tooltip=tip),
                    self._make_item(
                        record.filename,
                        color=COLORS["text"],
                        align=left,
                        tooltip=f"{record.image_path}\n悬停可查看完整路径",
                    ),
                    self._make_item(
                        final_text,
                        color=COLORS["muted"] if is_failed and not record.is_reviewed else COLORS["text"],
                        bold=not (is_failed and not record.is_reviewed),
                        align=left,
                        tooltip=(
                            f"最终号码（人工修正后）：{final_text}"
                            + (f"\n规则处理后自动号码：{auto_text}" if record.auto_plate != record.final_plate else "")
                            + (f"\n原始 OCR：{raw_text}" if record.raw_plate_text and record.raw_plate_text != record.auto_plate else "")
                        ),
                    ),
                    self._make_item(
                        raw_text,
                        color=COLORS["muted"] if record.corrected or is_failed else COLORS["text_dim"],
                        align=left,
                        tooltip=(
                            f"LPRNet 原始 OCR 文本：{raw_text}\n规则处理后自动号码：{auto_text}"
                            + ("（与原始 OCR 不同，已触发修复）" if record.raw_plate_text and record.raw_plate_text != record.auto_plate else "")
                        ),
                    ),
                    self._make_item(
                        record.status_table_label,
                        color=status_color,
                        bold=True,
                        align=center,
                        tooltip=f"状态：{record.status_full_label} · 复核状态：{record.review_label}",
                    ),
                    self._make_item(
                        record.plate_type or "—",
                        color=COLORS["text_dim"],
                        align=left,
                        tooltip=f"车牌类别：{record.plate_type or '未知'} · 地区：{record.region_label}",
                    ),
                    self._make_item(
                        "—" if record.trust_score is None else f"{record.trust_score:.2f}",
                        color=status_color if not record.is_reviewed else COLORS["reviewed"],
                        mono=True,
                        align=center,
                        tooltip="可信度评分（启发式评分，非校准概率）",
                    ),
                    self._make_item(
                        "—" if record.total_ms is None else f"{record.total_ms:.1f} ms",
                        color=COLORS["text_dim"],
                        mono=True,
                        align=center,
                        tooltip=(
                            "推理耗时（ms）= 检测 + 透视 + 增强 + 识别\n"
                            f"检测 {self._fmt_ms(record.detect_ms)} + 透视 {self._fmt_ms(record.perspective_ms)} + "
                            f"增强 {self._fmt_ms(record.enhancement_ms)} + 识别 {self._fmt_ms(record.recognition_ms)}"
                        ),
                    ),
                    self._make_item(
                        "—" if record.wall_ms is None else f"{record.wall_ms:.1f} ms",
                        color=COLORS["text_dim"],
                        mono=True,
                        align=center,
                        tooltip=(
                            "端到端耗时（ms）= 读图 → 结果返回的 wall（含原图质量分析、推理、校验与保存落盘；失败行仅含已执行阶段）\n"
                            f"原图质量分析 {self._fmt_ms(record.quality_ms)}；是否已落盘："
                            f"{'是' if record.saved_paths else '否'}"
                        ),
                    ),
                    self._make_item(
                        time_text or "—",
                        color=COLORS["muted"],
                        mono=True,
                        align=left,
                        tooltip=tip,
                    ),
                    self._make_item(
                        version_text,
                        color=COLORS["success"] if version_role == "latest" else COLORS["muted"],
                        align=center,
                        tooltip=(
                            "最新版本：该图片当前有效识别结果（计入默认统计与复核队列）"
                            if version_role == "latest"
                            else "历史版本：同图片再次识别后保留的旧结果（不计入默认统计与复核队列，仅追溯）"
                        ),
                    ),
                    self._make_item(
                        gt_text,
                        color=COLORS["text_dim"] if gt_text != "—" else COLORS["muted"],
                        align=left,
                        tooltip=gt_note,
                    ),
                ]
                if version_role == "historical":
                    for item in items:
                        item.setForeground(QColor(COLORS["muted"]))
                for col, item in enumerate(items):
                    table.setItem(row, col, item)
                table.setRowHeight(row, 28)
        finally:
            table.blockSignals(False)
            self._history_refreshing = False

        self._update_counters(self._stat_scope_records())
        self._refresh_footer()

        index = self._selected_record_index
        if index is not None and 0 <= index < len(self._records):
            row = self._history_record_to_row.get(index)
            if row is not None:
                table.blockSignals(True)
                try:
                    table.selectRow(row)
                    item = table.item(row, 0)
                    if item is not None:
                        table.scrollToItem(item, QAbstractItemView.ScrollHint.EnsureVisible)
                finally:
                    table.blockSignals(False)

    def _update_counters(self, display_records: Sequence[HistoryRecord] | None = None) -> None:
        """统一统计口径：范围为当前批次（或全部历史），每张图片只取最新版本。"""
        scope = list(display_records) if display_records is not None else self._stat_scope_records()
        counts = count_records(scope)
        names = {"success": "成功", "warning": "待复核", "failed": "失败", "reviewed": "已复核"}
        batch_label = self._batch_filter_labels.get(self._history_batch, "全部")
        scope_label = (
            "全部历史（每图最新版本）"
            if not self._history_batch
            else ("全部历史（每图最新版本）" if self._history_batch == ALL_VERSIONS_KEY else f"当前批次「{batch_label}」")
        )
        for key, label in self.count_labels.items():
            label.setText(f"{names.get(key, key)} {counts.get(key, 0)}")
            label.setToolTip(
                f"统计范围：{scope_label}（{counts['total']} 张）；"
                f"点击只显示「{names.get(key, key)}」集合（{counts.get(key, 0)} 张）；再次点击取消筛选"
            )
            label.setChecked(self._history_filter == key)

        stats = compute_accuracy(scope, self._ground_truth)
        self._accuracy_stats = stats

        def pct(num: int, den: int) -> str:
            return f"{(num / den * 100.0):.1f}%" if den else "—"

        def frac(num: int, den: int) -> str:
            return f"{num}/{den}"

        if stats.known:
            auto_pct = (stats.auto_accuracy or 0.0) * 100.0
            self.accuracy_label.setText(
                f"整牌准确率 {pct(stats.auto_correct, stats.known)}（{frac(stats.auto_correct, stats.known)}）"
                f" · 自动覆盖 {pct(stats.auto_success_total, stats.total)}（{frac(stats.auto_success_total, stats.total)}）"
                f" · 自动成功准确率 {pct(stats.auto_success_correct, stats.auto_success_known)}"
                f"（{frac(stats.auto_success_correct, stats.auto_success_known)}）"
            )
            self.accuracy_label.setToolTip(
                f"统计范围：{scope_label} · 唯一图片 {stats.total} 张（历史版本保留但不重复计入）。\n"
                f"整牌准确率（自动识别）：{auto_pct:.1f}%（{stats.auto_correct}/{stats.known}，可靠真值图片）。\n"
                f"字符准确率：{pct(stats.char_correct, stats.char_total)}（{stats.char_correct}/{stats.char_total} 个字符）。\n"
                f"自动覆盖率：{pct(stats.auto_success_total, stats.total)}（自动成功 {stats.auto_success_total}/{stats.total} 张）。\n"
                f"自动成功准确率：{pct(stats.auto_success_correct, stats.auto_success_known)}"
                f"（{stats.auto_success_correct}/{stats.auto_success_known} 张有可靠真值的自动成功图片）。\n"
                f"错误自动成功率：{pct(stats.auto_success_known - stats.auto_success_correct, stats.auto_success_known)}"
                f"（{stats.auto_success_known - stats.auto_success_correct}/{stats.auto_success_known}）。\n"
                f"待复核率：{pct(stats.pending, stats.total)}（{stats.pending}/{stats.total} 张）。\n"
                f"人工复核后正确率：{pct(stats.final_correct, stats.known)}"
                f"（{stats.final_correct}/{stats.known}，已复核 {stats.reviewed} 张）。\n"
                f"推理耗时：均值 {self._fmt_ms(stats.timing_mean_ms)} · P95 {self._fmt_ms(stats.timing_p95_ms)}"
                f" · P99 {self._fmt_ms(stats.timing_p99_ms)}。\n"
                "口径：自动结果取规则处理后的 auto_plate；真值只取 ground_truth.csv 中 label_level=reliable 的样本，"
                "无可靠真值/无效样本不计入整牌与字符准确率分母，但计入覆盖率与待复核率的总图片数；"
                "同一张图片（SHA-256 或规范化路径相同）只取最新版本，不重复计入。"
            )
        else:
            self.accuracy_label.setText(
                f"整牌准确率 —（无可靠真值） · 自动覆盖 {pct(stats.auto_success_total, stats.total)}"
                f"（{frac(stats.auto_success_total, stats.total)}）"
            )
            self.accuracy_label.setToolTip(
                f"统计范围：{scope_label} · 唯一图片 {stats.total} 张。\n"
                f"当前范围内没有匹配到 ground_truth.csv 的可靠真值；自动覆盖率 {pct(stats.auto_success_total, stats.total)}、"
                f"待复核率 {pct(stats.pending, stats.total)}。\n"
                "导入 dataset 中的标注图片并完成识别后即可计算整牌/字符/自动成功准确率。"
            )

    def _on_table_selection_changed(self) -> None:
        if self._history_refreshing:
            return
        try:
            rows = self.history_table.selectionModel().selectedRows()
        except Exception:
            rows = []
        if not rows:
            return
        index = self._history_row_to_record.get(rows[0].row())
        if index is None or not (0 <= index < len(self._records)):
            return
        if self._selected_record_index == index and self._current_record is self._records[index]:
            return
        self._select_record(index)

    # =====================================================================
    # 单张识别
    # =====================================================================
    def _append_record(self, result: dict[str, Any], *, batch_id: str | None = None) -> HistoryRecord:
        res = dict(result) if isinstance(result, dict) else {}
        path = str(res.get("image_path") or self._display_path or "")
        enhance_used = bool(res.get("enhance_enabled", self.enhance_check.isChecked()))
        hint_used = str(res.get("region_hint_used") or self._region_hint())
        batch_id = str(batch_id or res.get("batch_id") or "")
        record = record_from_result(
            res,
            self._next_index,
            image_path=path,
            enhance_enabled=enhance_used,
            region_hint=hint_used,
            batch_id=batch_id,
        )
        self._records.append(record)
        self._next_index += 1
        # 新记录不属于当前筛选集合时自动回到「全部」，避免刚识别结果在历史表中被隐藏
        if self._history_filter != "all" and record.display_state != self._history_filter:
            self._history_filter = "all"
        if self._history_batch and batch_key_of(record) != self._history_batch:
            self._history_batch = ""
        return record

    def _status_for_record(self, record: HistoryRecord) -> tuple[str, str]:
        """返回 (状态栏文案, 级别)。"""
        if record.is_failed and not record.is_reviewed:
            return f"识别失败：{record.error or '未能定位或识别车牌'}", "error"
        if record.is_reviewed:
            return (
                f"已复核：{record.final_plate or '—'} · 原识别 {record.auto_plate or '（空）'} · 修正 {len(record.changed_chars)} 处",
                "success",
            )
        if record.raw_status == "warning":
            return (
                f"待人工复核：{record.final_plate or '—'}（{record.region_label}）· "
                f"推理 {self._fmt_ms(record.total_ms)} · 端到端 {self._fmt_ms(record.wall_ms)}",
                "warning",
            )
        return (
            f"识别成功：{record.final_plate or '—'} · 推理 {self._fmt_ms(record.total_ms)} · "
            f"端到端 {self._fmt_ms(record.wall_ms)}",
            "success",
        )

    def start_recognition(self) -> bool:
        """识别当前显示的车辆图片（后台线程）。"""
        if self._busy:
            return False
        if self._model_state != "ready":
            self._set_status(
                "模型尚未就绪，请稍候…" if self._model_state == "loading" else "模型加载失败，无法识别；请点击「重试」。",
                level="warning",
            )
            return False
        if not self._display_path or not Path(self._display_path).is_file():
            self._set_status("请先导入车辆图片（点击「导入图片」或拖入图片）。", level="warning")
            return False
        if self._worker is not None and self._worker.isRunning():
            return False

        path = self._display_path
        self._request_id += 1
        request_id = self._request_id
        self._single_serial += 1
        self._single_batch_id = f"single_{timestamp_tag()}_{self._single_serial:02d}"
        self._busy = True
        self._busy_kind = "recognize"
        self._current_record = None
        self._selected_record_index = None
        self._tried_correction = False
        self._reset_result_widgets()
        self.status_badge.set_state("running")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%v%")
        self._refresh_history()
        self._set_status(f"正在识别：{Path(path).name} …", level="accent")
        self._sync_controls()

        worker = RecognitionWorker(
            path,
            enhance=self.enhance_check.isChecked(),
            region_hint=self._region_hint(),
            request_id=request_id,
            save_dir=None,
            save_prediction=False,
            parent=self,
        )
        worker.result_ready.connect(self._on_single_result)
        worker.finished.connect(lambda w=worker: self._on_single_thread_finished(w))
        self._worker = worker
        worker.start()
        return True

    def _on_single_result(self, result: object) -> None:
        if self._closing or not isinstance(result, dict):
            return
        if not self._busy or self._busy_kind != "recognize":
            return
        request_id = result.get("request_id")
        if request_id is not None and request_id != self._request_id:
            return
        record = self._append_record(result, batch_id=self._single_batch_id or None)
        self._busy = False
        self._busy_kind = ""
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("%v%")
        self._present_record(record)
        text, level = self._status_for_record(record)
        self._set_status(text, level=level)
        self._refresh_footer()
        self._sync_controls()

    def _on_single_thread_finished(self, worker: RecognitionWorker) -> None:
        if self._worker is worker:
            self._worker = None
        if self._busy and self._busy_kind == "recognize":
            # 未收到结果（例如被中断）时的兜底：解除忙碌态并给出提示
            self._busy = False
            self._busy_kind = ""
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%v%")
            if self._current_record is None:
                self.status_badge.set_state("idle")
            self._set_status("识别线程已结束，但未收到结果（可能已中断）。", level="warning")
            self._sync_controls()

    # =====================================================================
    # 批量识别
    # =====================================================================
    def start_batch(self, batch_id: str | None = None) -> bool:
        """按队列批量识别（后台线程逐张回传）。

        ``batch_id`` 为可选显式批量 ID（如基准测试用 ``batch_dev210_<时间戳>``，落盘到
        ``results/predictions/batch_dev210_*/``）；缺省自动生成 ``batch_<时间戳>_<序号>``。
        """
        if self._busy:
            return False
        if self._model_state != "ready":
            self._set_status(
                "模型尚未就绪，请稍候…" if self._model_state == "loading" else "模型加载失败，无法批量识别；请点击「重试」。",
                level="warning",
            )
            return False
        if not self._image_paths:
            self._set_status("请先导入图片（支持多选），再开始批量识别。", level="warning")
            return False
        if self._batch_worker is not None and self._batch_worker.isRunning():
            return False

        total = len(self._image_paths)
        if batch_id:
            # 显式批量 ID：仅保留 ASCII 字母/数字/下划线/连字符，避免路径穿越或非法目录名
            raw = str(batch_id).strip()
            safe = "".join(ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_" for ch in raw).strip("_")
            batch_id = safe or "batch"
        else:
            self._batch_serial += 1
            batch_id = f"batch_{timestamp_tag()}_{self._batch_serial:02d}"
        save_dir = PREDICTIONS_DIR / batch_id
        self._batch_id = batch_id
        self._batch_save_dir = str(save_dir)
        self._batch_summary = None
        self._busy = True
        self._busy_kind = "batch"
        self._current_record = None
        self._selected_record_index = None
        self._tried_correction = False
        self._reset_result_widgets()
        self.status_badge.set_state("running")
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%v / %v")
        self._refresh_history()
        self._set_status(f"批量识别：0/{total} …", level="accent")
        self._sync_controls()

        worker = BatchWorker(
            self._image_paths,
            enhance=self.enhance_check.isChecked(),
            region_hint=self._region_hint(),
            save_dir=str(save_dir),
            batch_id=batch_id,
            parent=self,
        )
        worker.item_started.connect(self._on_batch_item_started)
        worker.item_done.connect(self._on_batch_item_done)
        worker.progress.connect(self._on_batch_progress)
        worker.batch_finished.connect(self._on_batch_finished)
        worker.finished.connect(lambda w=worker: self._on_batch_thread_finished(w))
        self._batch_worker = worker
        worker.start()
        return True

    def _on_batch_item_started(self, order: int, total: int, path: str) -> None:
        if self._closing or not self._busy or self._busy_kind != "batch":
            return
        # 批量期间主线程不做重活：不重新解码原图（C3/C4 可达 24MP）、不重建历史表、
        # 不做 QImage 转换/画布重绘；只更新队列索引、徽章、进度与状态栏，
        # 避免主线程与后台推理线程争抢 CPU（此前逐张重活导致 det 被拖慢 3–5 倍）。
        if path in self._image_paths:
            self._queue_index = self._image_paths.index(path)
        self._current_record = None
        self._selected_record_index = None
        self.status_badge.set_state("running")
        self.progress_bar.setRange(0, max(1, int(total)))
        self.progress_bar.setValue(max(0, min(int(order) - 1, int(total))))
        self.progress_bar.setFormat("%v / %v")
        self._set_status(f"批量识别：{order}/{total} … {Path(path).name}", level="accent")

    def _on_batch_item_done(self, order: int, total: int, result: object) -> None:
        if self._closing or not self._busy or self._busy_kind != "batch":
            return
        if not isinstance(result, dict):
            return
        # 批量期间只做轻量工作：记录追加到内存列表 + 计数/页脚/进度/状态栏；
        # 历史表整表刷新、画布与结果区渲染、控件状态统一推迟到 _on_batch_finished 一次完成
        # （避免逐张重建 210 行 QTableWidgetItem 的 O(n²) 与 24MP 原图重复解码）。
        record = self._append_record(result)
        self._update_counters()
        self._refresh_footer()
        self.progress_bar.setRange(0, max(1, int(total)))
        self.progress_bar.setValue(max(0, min(int(order), int(total))))
        self.progress_bar.setFormat("%v / %v")
        self._set_status(
            f"批量识别：{order}/{total} 完成 · {record.final_plate or '—'}（{record.status_table_label}）",
            level="accent",
        )

    def _on_batch_progress(self, done: int, total: int, message: str) -> None:
        if self._closing or not self._busy or self._busy_kind != "batch":
            return
        self.progress_bar.setRange(0, max(1, int(total)))
        self.progress_bar.setValue(max(0, min(int(done), int(total))))
        self.progress_bar.setFormat("%v / %v")
        if message:
            self._set_status(message, level="accent")

    def _on_batch_finished(self, summary: object) -> None:
        if self._closing:
            return
        data = dict(summary) if isinstance(summary, dict) else {}
        total = int(data.get("total") or 0)
        processed = int(data.get("processed") or 0)
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(max(0, min(processed, max(1, total))))
        self.progress_bar.setFormat("%v / %v")

        self._busy = False
        self._busy_kind = ""
        counts = {"success": 0, "warning": 0, "failed": 0}
        for key in counts:
            try:
                counts[key] = int(data.get(key) or 0)
            except (TypeError, ValueError):
                counts[key] = 0
        saved_dir = str(data.get("save_dir") or self._batch_save_dir or "")
        cancelled = bool(data.get("cancelled"))

        # 批量耗时统计：按 batch_id 取本次批量入表的记录（排除单张识别记录），
        # 给出推理耗时 / 端到端耗时的均值、中位、P95 与分项均值，并按状态分组。
        batch_id = str(data.get("batch_id") or self._batch_id or "")
        if batch_id:
            batch_records = [r for r in self._records if (r.batch_id or "") == batch_id]
        else:
            batch_records = list(self._records[-processed:]) if processed else []
        timing = summarize_timings(batch_records)
        data["timing"] = timing
        self._batch_summary = data

        inf_mean = timing["inference"]["mean"]
        wall_mean = timing["wall"]["mean"]
        stats_text = ""
        if inf_mean is not None or wall_mean is not None:
            stats_text = f" · 推理均值 {self._fmt_ms(inf_mean)} · 端到端均值 {self._fmt_ms(wall_mean)}"
        if cancelled:
            level = "warning"
            text = (
                f"批量识别已中断：完成 {processed}/{total} 张 · 成功 {counts['success']} · "
                f"待复核 {counts['warning']} · 失败 {counts['failed']}" + stats_text
            )
        else:
            level = "warning" if counts["failed"] > 0 else "success"
            text = (
                f"批量完成：共 {processed} 张 · 成功 {counts['success']} · "
                f"待复核 {counts['warning']} · 失败 {counts['failed']}" + stats_text
            )
        errors = data.get("errors") or []
        self._set_status(text, level=level)
        # 状态栏放「均值」；完整统计（中位/P95/分项均值/按状态/保存目录/错误）放 tooltip
        self.status_label.setToolTip(self._batch_tooltip(data, timing, saved_dir, errors, text))
        # 批量结束：一次性刷新历史表并展示代表性记录（优先「待复核 + 中国大陆」，其次 warning/failed，
        # 否则最后一条）。批量期间跳过的画布/结果区渲染只在这里做一次；历史表全量可点选回看
        # （点选时由 _on_table_selection_changed → _select_record → _present_record 按需渲染）。
        rep: HistoryRecord | None = None
        for _rec in batch_records:
            if _rec.display_state == "warning" and _rec.region == "mainland":
                rep = _rec
                break
        if rep is None:
            for _rec in reversed(batch_records):
                if _rec.display_state == "warning":
                    rep = _rec
                    break
        if rep is None:
            for _rec in reversed(batch_records):
                if _rec.display_state == "failed":
                    rep = _rec
                    break
        if rep is None and batch_records:
            rep = batch_records[-1]
        if rep is not None:
            # _present_record 内部会 _refresh_history（整表一次）、_refresh_footer、_sync_controls，
            # 且不修改状态栏，因此「批量完成：…」汇总文案与 tooltip 保留。
            self._present_record(rep)
        else:
            self._refresh_history()
            self._refresh_footer()
            self._sync_controls()

    def _batch_tooltip(
        self,
        data: dict[str, Any],
        timing: dict[str, Any],
        saved_dir: str,
        errors: Any,
        headline: str,
    ) -> str:
        """批量完成摘要的详细 tooltip：均值/中位/P95 + 分项均值 + 按状态 + 保存目录 + 错误。"""
        lines = [headline]
        inf = timing.get("inference") or {}
        wall = timing.get("wall") or {}
        if inf.get("n"):
            lines.append(
                f"推理耗时（检测+透视+增强+识别）：均值 {inf['mean']:.1f} ms · 中位 {inf['median']:.1f} ms · "
                f"P95 {inf['p95']:.1f} ms · 最大 {inf['max']:.1f} ms（n={inf['n']}）"
            )
        if wall.get("n"):
            lines.append(
                f"端到端耗时（读图+原图质量+保存）：均值 {wall['mean']:.1f} ms · 中位 {wall['median']:.1f} ms · "
                f"P95 {wall['p95']:.1f} ms · 最大 {wall['max']:.1f} ms（n={wall['n']}）"
            )
        comps = timing.get("components") or {}
        comp_labels = (
            ("detect", "检测"),
            ("perspective", "透视"),
            ("quality", "质量分析"),
            ("enhancement", "增强"),
            ("recognition", "识别"),
        )
        comp_parts = [
            f"{label} {comps[key]['mean']:.1f}" for key, label in comp_labels if (comps.get(key) or {}).get("n")
        ]
        if comp_parts:
            lines.append("分项均值（ms）：" + " · ".join(comp_parts))
        by = timing.get("by_status") or {}
        status_parts: list[str] = []
        for key, label in (("success", "成功"), ("warning", "待复核"), ("failed", "失败")):
            grp = by.get(key) or {}
            if grp.get("count"):
                status_parts.append(
                    f"{label} {grp['count']} 张：推理均值 {self._fmt_ms((grp.get('inference') or {}).get('mean'))} / "
                    f"端到端均值 {self._fmt_ms((grp.get('wall') or {}).get('mean'))}"
                )
        if status_parts:
            lines.append("按状态：" + "；".join(status_parts))
        if saved_dir and int(data.get("processed") or 0):
            lines.append(f"保存目录：{saved_dir}")
        if errors:
            shown = [str(e) for e in errors[:8]]
            more = f"（其余 {len(errors) - len(shown)} 条略）" if len(errors) > len(shown) else ""
            lines.append("错误：" + "；".join(shown) + more)
        return "\n".join(lines)

    def _on_batch_thread_finished(self, worker: BatchWorker) -> None:
        if self._batch_worker is worker:
            self._batch_worker = None
        if self._busy and self._busy_kind == "batch":
            # 极端兜底：线程结束但未收到 batch_finished
            self._busy = False
            self._busy_kind = ""
            self._set_status("批量识别线程已结束。", level="warning")
            self._sync_controls()

    # =====================================================================
    # 人工修正
    # =====================================================================
    def _on_plate_text_changed(self, _text: str) -> None:
        record = self._current_record
        if record is None:
            self._set_plate_modified(False)
            self._sync_controls()
            return
        self._set_plate_modified(self.plate_edit.text().strip() != record.final_plate)
        # 号码框非空/为空会改变「确认修正」可用性（失败记录补录号码的场景）。
        self._sync_controls()

    def _next_pending_index_after(self, current_index: int) -> int | None:
        """返回当前记录之后（必要时回绕）的下一条待复核记录索引；没有则 None。"""
        total = len(self._records)
        if total <= 0 or not (0 <= current_index < total):
            return None
        for offset in range(1, total + 1):
            idx = (current_index + offset) % total
            record = self._records[idx]
            if record.effective_status == "pending":
                return idx
        return None

    def open_review_center(self) -> None:
        """打开独立人工复核中心（与主窗口共享同一批 HistoryRecord 对象）。"""
        from .review_center import ReviewCenterWindow

        existing = getattr(self, "_review_window", None)
        if existing is not None:
            try:
                existing.set_records(self._records)
                existing.focus_record(self._current_record)
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                self._review_window = None
        try:
            window = ReviewCenterWindow(
                self._records,
                parent=self,
                on_record_changed=self._on_review_record_changed,
                initial_record=self._current_record,
            )
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._set_status(f"无法打开人工复核中心：{type(exc).__name__}: {exc}", level="error")
            return
        self._review_window = window
        window.show()
        window.raise_()
        window.activateWindow()

    def _on_review_record_changed(self, record: HistoryRecord | None = None) -> None:
        """复核中心修改记录后同步刷新主界面（历史筛选/计数/当前结果）。"""
        if record is not None and record in self._records:
            self._present_record(record)
        else:
            self._refresh_history()
            self._refresh_footer()
            self._sync_controls()

    def confirm_correction(self) -> dict[str, Any] | None:
        """确认人工修正：更新最终号码、复核状态、历史表，并跳转到下一条待复核。"""
        if self._busy:
            self._set_status("正在处理中，请稍候再确认修正。", level="warning")
            return None
        record = self._current_record
        if record is None:
            self._set_status("当前没有可修正的识别结果。", level="warning")
            return None
        new_text = self.plate_edit.text().strip()
        if not new_text:
            self._set_status("请输入车牌号码后再确认修正（空号码无法复核）。", level="warning")
            return None
        was_pending = record.effective_status == "pending"
        current_idx = self._records.index(record) if record in self._records else None
        before_events = len(record.review_history)
        had_event = False
        try:
            info = record.apply_correction(new_text)
        except ValueError as exc:
            self._set_status(f"无法提交复核：{exc}", level="warning")
            return None
        if len(record.review_history) > before_events:
            # 先持久化审计事件，成功后才刷新界面并跳转；保存失败时不切换任务
            try:
                append_review_audit(record.review_history[-1])
                had_event = True
            except Exception as exc:  # noqa: BLE001
                self._set_status(f"复核日志持久化失败，未自动跳转：{exc}", level="error")
        self._present_record(record)
        self._tried_correction = True
        if record.is_reviewed:
            if record.corrected:
                confirmed_text = (
                    f"已确认修正：{record.auto_plate or '（空）'} → {record.final_plate} · 状态：已复核"
                )
            else:
                confirmed_text = f"已复核确认无误：{record.final_plate}（未修改号码）"
            # 从待复核确认后自动跳到下一条待复核（按当前历史顺序，末尾回绕到最早的待复核）
            next_idx = (
                self._next_pending_index_after(current_idx)
                if (was_pending and current_idx is not None and had_event)
                else None
            )
            if next_idx is not None:
                next_rec = self._records[next_idx]
                self._select_record(next_idx)
                self._set_status(
                    f"{confirmed_text} · 已跳转到下一条待复核：{next_rec.final_plate or next_rec.filename}"
                    f"（待复核还剩 {sum(1 for r in self._records if r.effective_status == 'pending')} 条）",
                    level="success",
                )
            elif was_pending and had_event:
                self._set_status(f"{confirmed_text} · 当前没有其他待复核记录", level="success")
            elif had_event:
                self._set_status(confirmed_text, level="success")
        elif not had_event and not record.review_history:
            self._set_status("号码未发生变化，未标记为人工修正。", level="info")
        return info

    # =====================================================================
    # 保存结果
    # =====================================================================
    @staticmethod
    def _safe_name(text: str, max_len: int = 40) -> str:
        stem = Path(str(text)).stem if text else "image"
        cleaned = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in stem).strip("._") or "image"
        return cleaned[:max_len]

    def _saved_dir_for(self, record: HistoryRecord | None) -> str | None:
        if record is None:
            return None
        paths = [str(p) for p in record.saved_paths.values() if p]
        if not paths:
            return None
        existing = [Path(p) for p in paths if Path(p).exists()]
        if not existing:
            return None
        parents = {p.parent for p in existing}
        if len(parents) == 1:
            return str(next(iter(parents)))
        return str(existing[0].parent)

    def _write_record_sidecar(self, record: HistoryRecord, save_dir: str) -> bool:
        """在保存目录写入 record.json：记录修改前后的号码、修正说明与完整 CSV 行。"""
        try:
            target = Path(save_dir) / "record.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "app": APP_TITLE,
                "version": "1.0.0",
                "saved_at": now_iso(),
                "csv_row": record.to_csv_row(),
                "auto_plate": record.auto_plate,
                "raw_plate_text": record.raw_plate_text,
                "final_plate": record.final_plate,
                "raw_char_confidences": record.raw_char_confidences,
                "char_confidences": record.char_confidences,
                "postprocess": record.postprocess,
                "region_decision": record.region_decision,
                "plate_style": record.plate_style,
                "confidence_source": record.confidence_source,
                "suggestion": record.suggestion,
                "save_consistency": record.save_consistency,
                "corrected": record.corrected,
                "changed_chars": record.changed_chars,
                "correction_note": record.correction_note,
                "review_state": record.review_state,
                "review_label": record.review_label,
                "review_time": record.review_time,
                "effective_status": record.effective_status,
                "review_score": record.review_score,
                "review_priority": record.review_priority,
                "review_reasons": record.review_reasons,
                "reviewer_id": record.reviewer_id,
                "review_reason_code": record.review_reason_code,
                "review_reason_note": record.review_reason_note,
                "correction_count": record.correction_count,
                "review_history": record.review_history,
                "record_id": record.record_id,
                "recognized_at": record.recognized_at,
                "enhancement_mode": record.enhancement_mode,
                "saved_paths": record.saved_paths,
                "batch_id": record.batch_id,
            }
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return True
        except Exception as exc:  # noqa: BLE001 - 落盘失败不应崩溃
            traceback.print_exc()
            self._last_save_error = f"写入修正记录失败：{type(exc).__name__}: {exc}"
            return False

    def save_current_result(self) -> bool:
        """保存当前结果：已有落盘目录则更新修正记录；否则后台重新识别并落盘 6 张图 + record.json。"""
        if self._busy:
            return False
        if self._model_state != "ready":
            self._set_status(
                "模型尚未就绪，无法保存结果；请稍候。" if self._model_state == "loading" else "模型加载失败，无法保存结果。",
                level="warning",
            )
            return False
        record = self._current_record
        if record is None:
            self._set_status("当前没有可保存的识别结果。", level="warning")
            return False
        if record.raw_status == "failed" and not record.is_reviewed:
            self._set_status("识别失败的结果没有可保存的可视化文件。", level="warning")
            return False

        existing_dir = self._saved_dir_for(record)
        if existing_dir is not None:
            ok = self._write_record_sidecar(record, existing_dir)
            self._refresh_history()
            if ok:
                self._set_status(f"结果已保存：{existing_dir}（已更新 record.json 修正记录）", level="success")
            else:
                self._set_status(
                    f"结果目录已存在，但修正记录写入失败：{existing_dir}（{self._last_save_error}）", level="warning"
                )
            return ok

        path = record.image_path
        if not path or not Path(path).is_file():
            self._set_status("原图文件不存在，无法保存结果。", level="error")
            return False
        if self._save_worker is not None and self._save_worker.isRunning():
            return False

        self._save_serial += 1
        save_dir = PREDICTIONS_DIR / f"single_{timestamp_tag()}_{self._save_serial:02d}_{self._safe_name(record.filename)}"
        self._busy = True
        self._busy_kind = "save"
        self._save_target_record = record
        self._save_dir_current = str(save_dir)
        self._last_save_error = ""
        self.progress_bar.setRange(0, 0)  # 保存落盘期间显示忙碌指示
        self._set_status(f"正在保存结果并落盘：{Path(path).name} …", level="accent")
        self._sync_controls()

        worker = SaveWorker(
            path,
            enhance=bool(record.enhance_enabled),
            region_hint=record.region_hint,
            save_dir=str(save_dir),
            save_prediction=True,
            request_id=record.index,
            parent=self,
        )
        worker.saved.connect(self._on_save_saved)
        worker.failed.connect(self._on_save_failed)
        worker.finished.connect(lambda w=worker: self._on_save_thread_finished(w))
        self._save_worker = worker
        worker.start()
        return True

    def _on_save_saved(self, result: object) -> None:
        if self._closing or not isinstance(result, dict):
            return
        if not self._busy or self._busy_kind != "save":
            return
        target = self._save_target_record
        save_dir = str(result.get("save_dir") or self._save_dir_current or "")
        paths = {str(k): str(v) for k, v in (result.get("saved_paths") or {}).items() if v}
        self._busy = False
        self._busy_kind = ""
        self._save_target_record = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("%v%")

        if target is not None:
            # 第五阶段：核对界面记录与重跑落盘结果的核心字段，避免静默不一致
            consistency = compare_record_result(target, result)
            target.save_consistency = consistency
            if isinstance(result, dict):
                result["save_consistency"] = consistency
            if paths:
                target.saved_paths = paths
                if isinstance(target.result, dict):
                    target.result["saved_paths"] = paths
                    target.result["save_consistency"] = consistency
                elif result:
                    target.result = result
                if result.get("image_path"):
                    target.image_path = str(result["image_path"])
            # 保存动作会带落盘重跑一次识别：刷新该记录的推理/端到端耗时（端到端含保存落盘）
            if isinstance(result, dict):
                self._apply_timings(target, result)
            eff_dir = self._saved_dir_for(target) or save_dir
            ok = self._write_record_sidecar(target, eff_dir) if eff_dir else False
            if not ok:
                self._last_save_error = self._last_save_error or "写入 record.json 失败"
            self._refresh_history()
            self._refresh_footer()
            if paths:
                # saved_paths 含 metadata（result_meta.json），文案只统计图像文件数
                image_count = len([k for k in paths if k != "metadata"])
                if not consistency.get("consistent", True):
                    fields = "、".join(str(item.get("field") or "") for item in consistency.get("mismatches", []))
                    self._set_status(
                        f"结果已保存：{eff_dir}，但界面记录与落盘结果不一致（{fields or '未知字段'}）；"
                        "请以落盘结果为准并人工复核。",
                        level="warning",
                    )
                elif ok:
                    self._set_status(
                        f"结果已保存：{eff_dir}（{image_count} 个图像文件 + record.json；界面与落盘一致）", level="success"
                    )
                else:
                    self._set_status(
                        f"结果已保存：{eff_dir}（{image_count} 个图像文件；record.json 写入失败）", level="warning"
                    )
            else:
                self._set_status(
                    f"保存完成，但 pipeline 未返回 saved_paths（目录：{save_dir}）；请检查保存配置。", level="warning"
                )
        else:
            self._set_status("保存完成，但当前记录已变化，未关联到历史记录。", level="warning")
        self._sync_controls()

    def _on_save_failed(self, message: str) -> None:
        if self._closing:
            return
        if not self._busy or self._busy_kind != "save":
            return
        self._busy = False
        self._busy_kind = ""
        self._save_target_record = None
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%v%")
        self._last_save_error = str(message)
        self._set_status(f"保存失败：{message}", level="error")
        self._sync_controls()

    def _on_save_thread_finished(self, worker: SaveWorker) -> None:
        if self._save_worker is worker:
            self._save_worker = None
        if self._busy and self._busy_kind == "save":
            self._busy = False
            self._busy_kind = ""
            self._save_target_record = None
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%v%")
            self._set_status("保存线程已结束，但未收到结果（可能已中断）。", level="warning")
            self._sync_controls()

    # =====================================================================
    # 导出 CSV / 清空
    # =====================================================================
    def _ask_export_path(self) -> str | None:
        default = DEFAULT_CSV_PATH
        try:
            default.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        path, _ = QFileDialog.getSaveFileName(self, "导出识别记录", str(default), "CSV 文件 (*.csv)")
        return path or None

    def export_records_csv(self, path: str | Path | None = None) -> str | None:
        """导出历史记录为 CSV；``path`` 为空时弹出保存对话框（默认 results/gui_records.csv）。"""
        if not self._records:
            self._set_status("暂无可导出的识别记录。", level="warning")
            return None
        target: str | Path | None = path
        if target is None:
            target = self._ask_export_path()
            if not target:
                return None
        try:
            written = write_records_csv(target, list(self._records))
            written = Path(written)
            self._last_export_path = str(written)
            self._set_status(f"已导出 {len(self._records)} 条记录 → {written}", level="success")
            return str(written)
        except Exception as exc:  # noqa: BLE001 - 导出失败提示而非崩溃
            traceback.print_exc()
            self._set_status(f"导出失败：{type(exc).__name__}: {exc}", level="error")
            return None

    def clear_history(self) -> None:
        """清空历史记录、当前结果、图片队列与进度（不影响磁盘文件）。"""
        if self._busy:
            self._set_status("正在处理中，请稍候再清空。", level="warning")
            return
        self._records.clear()
        self._next_index = 1
        self._history_filter = "all"
        self._history_batch = ""
        self._selected_record_index = None
        self._current_record = None
        self._tried_correction = False
        self._batch_summary = None
        self._batch_save_dir = ""
        self._batch_id = ""
        self._single_serial = 0
        self._single_batch_id = ""
        self._image_paths = []
        self._queue_index = -1
        self._display_path = ""
        self._current_canvas_image = QImage()
        self.canvas.clear_image()
        self.canvas.set_placeholder(ImageCanvas.PLACEHOLDER_TITLE, ImageCanvas.PLACEHOLDER_HINT)
        self.image_info_label.setText("未选择图片")
        self.image_info_label.setToolTip("")
        self.zoom_label.setText("—")
        self._reset_result_widgets()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%v%")
        self._refresh_history()
        self._refresh_footer()
        self._set_status("已清空识别记录、当前结果与图片队列。", level="info")
        self._sync_controls()

    # =====================================================================
    # 关闭窗口：请求中断并等待后台线程退出
    # =====================================================================
    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        threads: list[Any] = []
        for worker in (self._warmup_worker, self._worker, self._batch_worker, self._save_worker):
            if worker is not None:
                try:
                    worker.requestInterruption()
                except Exception:
                    pass
                threads.append(worker)
        for worker in threads:
            try:
                if worker.isRunning():
                    worker.wait(6000)
            except Exception:
                pass
        for worker in threads:
            try:
                if worker.isRunning():
                    worker.terminate()
                    worker.wait(800)
            except Exception:
                pass
        self._warmup_worker = None
        self._worker = None
        self._batch_worker = None
        self._save_worker = None
        super().closeEvent(event)


# ===========================================================================
# 入口
# ===========================================================================
def _resolve_preload(raw_paths: Iterable[str]) -> list[str]:
    """把命令行 ``--image`` 路径解析为绝对路径（相对路径依次尝试 cwd 与项目根）。"""
    resolved: list[str] = []
    for raw in raw_paths or []:
        if not raw:
            continue
        try:
            path = Path(str(raw)).expanduser()
        except Exception:
            continue
        candidates = [path] if path.is_absolute() else [Path.cwd() / path, _ROOT / path]
        found = next((c for c in candidates if c.is_file()), None)
        if found is not None:
            full = str(found.resolve())
            if full not in resolved:
                resolved.append(full)
        else:
            print(f"[warn] 未找到预载图片（已忽略）：{raw}", file=sys.stderr)
    return resolved


def _install_sigint_handler(app: QApplication, window: MainWindow) -> QTimer | None:
    """让终端 Ctrl+C 优雅关闭桌面窗口，而不是在 Qt paintEvent 中反复抛 KeyboardInterrupt。"""
    def _on_sigint(signum, frame) -> None:  # noqa: ARG001
        if getattr(window, "_closing", False):
            app.quit()
            return
        print("\n[run] 收到 Ctrl+C，正在关闭桌面端…", flush=True)
        QTimer.singleShot(0, window.close)

    try:
        signal.signal(signal.SIGINT, _on_sigint)
    except (ValueError, OSError):
        return None
    # Qt 事件循环阻塞在 C++ 时 Python 信号处理器不会立即执行；周期性空定时器让解释器获得唤醒机会
    timer = QTimer(app)
    timer.setInterval(200)
    timer.timeout.connect(lambda: None)
    timer.start()
    return timer


def main(argv: Sequence[str] | None = None, *, images: Sequence[str] | None = None) -> int:
    """桌面端入口：解析参数 → 创建 QApplication → 应用主题 → 显示主窗口。"""
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="车牌识别工具（PySide6 桌面端）：本地检测 + 透视矫正 + 质量增强 + 识别 + 人工复核",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="PATH",
        help="启动时预载的车辆图片路径，可重复指定（如 --image a.jpg --image b.jpg）",
    )
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)

    preload_raw: list[str] = []
    if images:
        preload_raw.extend(str(p) for p in images)
    preload_raw.extend(str(p) for p in (args.image or []))
    preload = _resolve_preload(preload_raw)

    qt_argv = [sys.argv[0] if sys.argv else "run.py"] + [a for a in unknown if a not in ("--offscreen-smoke",)]
    app = QApplication.instance()
    if app is None:
        app = QApplication(qt_argv)
    try:
        app.setApplicationDisplayName(APP_TITLE)
        app.setApplicationName("SmartPlateRecognition")
    except Exception:
        pass
    apply_theme(app)

    window = MainWindow(preload_images=preload)
    window.show()
    sigint_timer = _install_sigint_handler(app, window)
    try:
        return int(app.exec())
    finally:
        if sigint_timer is not None:
            sigint_timer.stop()
        try:
            signal.signal(signal.SIGINT, signal.default_int_handler)
        except (ValueError, OSError):
            pass


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
