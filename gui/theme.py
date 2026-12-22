"""深色科技风主题：配色表、全局 QSS 与字体选择。

所有界面颜色集中在 ``COLORS``，QSS 通过 ``_qss()`` 在导入后生成一次。
字体优先使用「Microsoft YaHei UI / 微软雅黑」，等宽数字优先 Cascadia Mono / Consolas。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------------------
# 配色（深色科技风：深蓝底 + 青色主强调 + 蓝紫辅助 + 语义色）
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "bg": "#070d18",
    "bg_deep": "#050a13",
    "bg_grad_end": "#0a1526",
    "panel": "#0b1424",
    "card": "#101c31",
    "card_alt": "#0c1628",
    "card_soft": "#0b1628",
    "card_border": "#1d3352",
    "card_border_hi": "#2b4c78",
    "input_bg": "#081120",
    "text": "#e9f1ff",
    "text_dim": "#a9bdd9",
    "muted": "#7f97b8",
    "muted_soft": "#6f86a6",
    "accent": "#22d3ee",
    "accent_soft": "#0ea5e9",
    "blue": "#3b82f6",
    "violet": "#8b5cf6",
    "success": "#34d399",
    "warning": "#fbbf24",
    "danger": "#f87171",
    "reviewed": "#60a5fa",
    "track": "#0a1424",
    "white": "#ffffff",
}

# 状态徽章配色：(文字色, 背景色, 边框色)
BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "idle": ("#9fb2cc", "#101c31", "#223a5c"),
    "loading": ("#fde68a", "#2a2413", "#6b5518"),
    "ready": ("#86efac", "#0f2b24", "#1c5a47"),
    "error": ("#fca5a5", "#2e1519", "#6b2a33"),
    "running": ("#7de9ff", "#0c2637", "#1d5b78"),
    "success": ("#6ee7b7", "#0e2a24", "#1e6b56"),
    "warning": ("#fcd34d", "#2b2412", "#6f5a1b"),
    "failed": ("#fca5a5", "#2e1519", "#6b2a33"),
    "reviewed": ("#93c5fd", "#12233f", "#2b4f8a"),
}

# 徽章默认文案
BADGE_TEXT: dict[str, str] = {
    "idle": "待识别",
    "loading": "模型加载中…",
    "ready": "模型就绪",
    "error": "模型加载失败",
    "running": "识别中…",
    "success": "识别成功",
    "warning": "待人工复核",
    "failed": "识别失败",
    "reviewed": "已复核",
}

UI_FONT_CANDIDATES = (
    "Microsoft YaHei UI",
    "Microsoft YaHei",
    "微软雅黑",
    "DengXian",
    "PingFang SC",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "SimHei",
    "WenQuanYi Micro Hei",
)
MONO_FONT_CANDIDATES = (
    "Cascadia Mono",
    "Cascadia Code",
    "JetBrains Mono",
    "Consolas",
    "DejaVu Sans Mono",
    "Courier New",
)

# 无字体平台的兜底：``QT_QPA_PLATFORM=offscreen`` 下 QFontDatabase.families() 为空，
# 需要显式 addApplicationFont 加载系统字体文件（按优先级依次尝试，存在才加载）。
UI_FONT_FILE_CANDIDATES = (
    "msyh.ttc",  # Microsoft YaHei / Microsoft YaHei UI（首选，与桌面模式一致）
    "msyh.ttf",
    "msyhbd.ttc",
    "simhei.ttf",  # SimHei
    "NotoSansSC-VF.ttf",  # Noto Sans SC（可变字体）
    "NotoSansSC-Regular.otf",
    "Deng.ttf",  # DengXian
    "simsun.ttc",
    "simkai.ttf",
    "simfang.ttf",
)
MONO_FONT_FILE_CANDIDATES = (
    "consola.ttf",
    "consolab.ttf",
    "CascadiaMono.ttf",
    "CascadiaCode.ttf",
)

_UI_FAMILY: str = "Microsoft YaHei UI"
_MONO_FAMILY: str = "Consolas"


def _font_dirs() -> tuple[Path, ...]:
    """系统字体目录候选（Windows 下为 %WINDIR%\\Fonts 与 C:\\Windows\\Fonts）。"""
    dirs: list[Path] = []
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if windir:
        dirs.append(Path(windir) / "Fonts")
    dirs.append(Path("C:/Windows/Fonts"))
    seen: set[str] = set()
    unique: list[Path] = []
    for directory in dirs:
        key = str(directory).lower()
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return tuple(unique)


def _load_font_files(file_names: tuple[str, ...], families: set[str]) -> list[str]:
    """把存在的系统字体文件注册进 Qt 字体库，返回新增的可用 family 名列表。"""
    loaded: list[str] = []
    for name in file_names:
        for directory in _font_dirs():
            path = directory / name
            try:
                if not path.is_file():
                    continue
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id < 0:
                    continue
                for family in QFontDatabase.applicationFontFamilies(font_id) or []:
                    if family and family not in families:
                        families.add(family)
                        loaded.append(family)
                break
            except Exception:  # pragma: no cover - 单个字体文件损坏时继续尝试下一个
                continue
    return loaded


def _pick_family(candidates: tuple[str, ...], fallback: str, families: set[str] | None = None) -> str:
    """从候选列表里挑选系统已安装的第一个字体族（未命中时退回 fallback）。"""
    if families is None:
        try:
            families = set(QFontDatabase.families())
        except Exception:  # pragma: no cover - 无 QApplication 时
            return fallback
    for name in candidates:
        if name in families:
            return name
    return fallback


def ensure_fonts() -> None:
    """解析实际可用的中文字体与等宽字体（需要 QApplication 已创建）。

    正常桌面模式下系统字体库已含 ``Microsoft YaHei UI`` 等候选，直接命中，不额外加载文件；
    在 ``QT_QPA_PLATFORM=offscreen``（无窗口系统字体库，``families()`` 为空）或候选均未命中时，
    依次 ``addApplicationFont`` 加载 ``C:/Windows/Fonts`` 下的 CJK/等宽字体文件（msyh / simhei /
    NotoSansSC / Deng / consola 等），把加载出的 family 名加入候选后再挑选，避免中文显示为方框。
    """
    global _UI_FAMILY, _MONO_FAMILY
    try:
        families = set(QFontDatabase.families())
    except Exception:  # pragma: no cover - 无 QApplication 时保留默认值
        return
    ui_hit = any(name in families for name in UI_FONT_CANDIDATES)
    mono_hit = any(name in families for name in MONO_FONT_CANDIDATES)
    if not families or not ui_hit:
        loaded_ui = _load_font_files(UI_FONT_FILE_CANDIDATES, families)
        if loaded_ui:
            extra = tuple(name for name in loaded_ui if name not in UI_FONT_CANDIDATES)
            _UI_FAMILY = _pick_family(UI_FONT_CANDIDATES + extra, "Microsoft YaHei UI", families)
        else:
            _UI_FAMILY = _pick_family(UI_FONT_CANDIDATES, "Microsoft YaHei UI", families)
    else:
        _UI_FAMILY = _pick_family(UI_FONT_CANDIDATES, "Microsoft YaHei UI", families)
    if not families or not mono_hit:
        loaded_mono = _load_font_files(MONO_FONT_FILE_CANDIDATES, families)
        extra_mono = tuple(name for name in loaded_mono if name not in MONO_FONT_CANDIDATES)
        _MONO_FAMILY = _pick_family(MONO_FONT_CANDIDATES + extra_mono, "Consolas", families)
    else:
        _MONO_FAMILY = _pick_family(MONO_FONT_CANDIDATES, "Consolas", families)


def ui_family() -> str:
    return _UI_FAMILY


def mono_family() -> str:
    return _MONO_FAMILY


def ui_font(size: int = 13, *, bold: bool = False, weight: int | None = None, letter_spacing: float = 0.0) -> QFont:
    """构造界面字体（默认微软雅黑）。"""
    font = QFont(_UI_FAMILY)
    font.setPixelSize(int(size))
    if weight is not None:
        font.setWeight(QFont.Weight(weight))
    elif bold:
        font.setBold(True)
    if letter_spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(letter_spacing))
    return font


def mono_font(size: int = 13, *, bold: bool = True, letter_spacing: float = 0.0) -> QFont:
    """构造等宽字体（耗时/置信度等数字）。"""
    font = QFont(_MONO_FAMILY)
    font.setPixelSize(int(size))
    font.setBold(bool(bold))
    if letter_spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(letter_spacing))
    return font


def rgba(color: str, alpha: float = 1.0) -> QColor:
    """十六进制颜色 + 透明度 → QColor。"""
    c = QColor(color)
    c.setAlphaF(max(0.0, min(1.0, float(alpha))))
    return c


def style_alert(label, level: str) -> None:
    """根据提示级别（warning / failed / reviewed / info）设置提示条内联样式。"""
    palette = {
        "warning": ("#fde68a", "rgba(251, 191, 36, 22)", "#7a601c"),
        "failed": ("#fecaca", "rgba(248, 113, 113, 30)", "#7f2d36"),
        "reviewed": ("#bfdbfe", "rgba(96, 165, 250, 26)", "#2f5a94"),
        "info": ("#bae6fd", "rgba(34, 211, 238, 18)", "#1d5b78"),
    }
    fg, bg, border = palette.get(level, palette["info"])
    label.setStyleSheet(
        "QLabel#alertLabel {"
        f" color: {fg}; background-color: {bg}; border: 1px solid {border};"
        " border-radius: 8px; padding: 5px 10px; font-size: 12px;"
        "}"
    )


# ---------------------------------------------------------------------------
# 全局 QSS
# ---------------------------------------------------------------------------
def _qss() -> str:
    c = COLORS
    return f"""
/* ---------- 基础 ---------- */
QMainWindow, QDialog {{
    background-color: {c['bg']};
}}
QWidget {{
    color: {c['text']};
    font-family: "{_UI_FAMILY}", "Microsoft YaHei", "PingFang SC", sans-serif;
    font-size: 13px;
}}
QWidget#root {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 {c['bg']}, stop:0.55 #081120, stop:1 {c['bg_grad_end']});
}}
QToolTip {{
    background-color: #0d1a2e;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 12px;
}}

/* ---------- 顶部栏 ---------- */
QFrame#topBar {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0c1729, stop:0.5 #0d1a30, stop:1 #0b1628);
    border: 1px solid {c['card_border']};
    border-radius: 14px;
}}
QLabel#appTitle {{
    color: #f4f9ff;
    font-size: 20px;
    font-weight: 800;
}}
QLabel#appTitleMark {{
    color: {c['accent']};
    font-size: 20px;
    font-weight: 800;
}}
QLabel#appSubtitle {{
    color: {c['muted']};
    font-size: 11px;
}}
QFrame#topDivider {{
    background-color: {c['card_border']};
    max-width: 1px;
    min-width: 1px;
}}

/* ---------- 卡片 ---------- */
QFrame#card {{
    background-color: {c['card']};
    border: 1px solid {c['card_border']};
    border-radius: 12px;
}}
QFrame#accentBar {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 {c['accent']}, stop:1 {c['blue']});
    border-radius: 1px;
}}
QLabel#sectionTitle {{
    color: {c['text']};
    font-size: 13px;
    font-weight: 700;
}}
QLabel#caption {{
    color: {c['muted']};
    font-size: 11px;
}}
QLabel#monoCaption {{
    color: {c['muted']};
    font-size: 11px;
}}
QLabel#hint {{
    color: {c['muted_soft']};
    font-size: 11px;
}}
QLabel#muted {{
    color: {c['muted']};
    font-size: 12px;
}}
QLabel#metaKey {{
    color: {c['muted']};
    font-size: 12px;
}}
QLabel#metaVal {{
    color: {c['text']};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#footerInfo {{
    color: #8aa0bd;
    font-size: 12px;
}}
QLabel#statusLabel {{
    color: #cfe0f7;
    font-size: 12px;
}}
QLabel#errorLabel {{
    color: {c['danger']};
    font-size: 12px;
}}
QLabel#noteLabel {{
    color: {c['muted_soft']};
    font-size: 11px;
}}
/* 耗时口径汇总行：推理耗时（检测+透视+增强+识别） vs 端到端耗时（读图+原图质量+保存） */
QLabel#timingSummary {{
    color: #a9c7e8;
    background-color: #0b1628;
    border: 1px solid #1b3050;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
}}
QLabel#alertLabel {{
    color: {c['text_dim']};
    font-size: 12px;
    border-radius: 8px;
    padding: 5px 10px;
}}
QLabel#errorBox {{
    color: #fecaca;
    background-color: rgba(248, 113, 113, 22);
    border: 1px solid #5a2630;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
}}
QLabel#countChip {{
    color: {c['text_dim']};
    background-color: #0c1628;
    border: 1px solid {c['card_border']};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}
QLabel#countChipOk {{
    color: #6ee7b7;
    background-color: #0e2a24;
    border: 1px solid #1e6b56;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}
QLabel#countChipWarn {{
    color: #fcd34d;
    background-color: #2b2412;
    border: 1px solid #6f5a1b;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}
QLabel#countChipBad {{
    color: #fca5a5;
    background-color: #2e1519;
    border: 1px solid #6b2a33;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}
QLabel#countChipDone {{
    color: #93c5fd;
    background-color: #12233f;
    border: 1px solid #2b4f8a;
    border-radius: 10px;
    padding: 3px 10px;
    font-size: 11px;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background-color: #14233c;
    color: #dbe8ff;
    border: 1px solid #284468;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    min-height: 18px;
}}
QPushButton:hover {{
    background-color: #1a2d4c;
    border-color: #3a6194;
    color: #ffffff;
}}
QPushButton:pressed {{
    background-color: #10203a;
}}
QPushButton:disabled {{
    color: #566b88;
    background-color: #0d1729;
    border-color: #1a2c45;
}}
QPushButton[variant="primary"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0ea5e9, stop:1 #2563eb);
    color: #ffffff;
    border: 1px solid #38bdf8;
}}
QPushButton[variant="primary"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #22d3ee, stop:1 #3b82f6);
    border-color: #7dd3fc;
}}
QPushButton[variant="primary"]:pressed {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0284c7, stop:1 #1d4ed8);
}}
QPushButton[variant="primary"]:disabled {{
    background: #14283f;
    color: #5b7a9e;
    border: 1px solid #1e3a5a;
}}
QPushButton[variant="accent"] {{
    background-color: #0e2a3d;
    color: #7de9ff;
    border: 1px solid #1d5b78;
}}
QPushButton[variant="accent"]:hover {{
    background-color: #123a52;
    border-color: #22d3ee;
    color: #c9f7ff;
}}
QPushButton[variant="accent"]:disabled {{
    color: #4c6a80;
    background-color: #0c1a26;
    border-color: #162e3d;
}}
QPushButton[variant="danger"] {{
    background-color: #2a1620;
    color: #ffb4b4;
    border: 1px solid #5a2a33;
}}
QPushButton[variant="danger"]:hover {{
    background-color: #3a1b27;
    border-color: #f87171;
    color: #ffe0e0;
}}
QPushButton[variant="danger"]:disabled {{
    color: #6b4a52;
    background-color: #150e14;
    border-color: #2a1e24;
}}
QPushButton[variant="ghost"] {{
    background-color: transparent;
    color: #9fb6d6;
    border: 1px solid #1f3657;
    padding: 4px 9px;
    font-size: 12px;
}}
QPushButton[variant="ghost"]:hover {{
    background-color: #10203a;
    border-color: #35577f;
    color: #e9f1ff;
}}
QPushButton[variant="ghost"]:disabled {{
    color: #4c6280;
    border-color: #16263c;
}}
QPushButton[variant="confirm"] {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0d9488, stop:1 #059669);
    color: #ffffff;
    border: 1px solid #2dd4bf;
    padding: 8px 16px;
    font-size: 13px;
}}
QPushButton[variant="confirm"]:hover {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #14b8a6, stop:1 #10b981);
    border-color: #99f6e4;
}}
QPushButton[variant="confirm"]:disabled {{
    background: #122a2a;
    color: #5b7f7c;
    border: 1px solid #1d3d3c;
}}

/* ---------- 输入框 ---------- */
QLineEdit#plateEdit {{
    background-color: {c['input_bg']};
    border: 1px solid #24436b;
    border-radius: 9px;
    padding: 6px 12px;
    color: #7de9ff;
    font-size: 24px;
    font-weight: 800;
    selection-background-color: #1d4ed8;
    selection-color: #ffffff;
}}
QLineEdit#plateEdit:focus {{
    border: 1px solid {c['accent']};
    background-color: #0a1628;
}}
QLineEdit#plateEdit:disabled {{
    color: #5b7393;
    border-color: #1a2c45;
}}
QLineEdit#plateEdit[modified="true"] {{
    border: 1px solid {c['warning']};
    color: #fde68a;
}}

/* ---------- 下拉框 ---------- */
QComboBox {{
    background-color: #0c1729;
    color: {c['text']};
    border: 1px solid #284468;
    border-radius: 7px;
    padding: 4px 10px;
    padding-right: 22px;
    font-size: 12px;
    min-height: 22px;
}}
QComboBox:hover {{
    border-color: #3a6194;
}}
QComboBox:disabled {{
    color: #566b88;
    border-color: #1a2c45;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
    background: transparent;
}}
QComboBox QAbstractItemView {{
    background-color: #0e1a2e;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 8px;
    selection-background-color: #173a5e;
    selection-color: #ffffff;
    outline: 0;
    padding: 4px;
}}

/* ---------- 复选框 ---------- */
QCheckBox {{
    color: #cfe0f7;
    font-size: 12px;
    spacing: 7px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 18px;
    height: 18px;
    border-radius: 5px;
    border: 1px solid #35537c;
    background-color: #0a1424;
}}
QCheckBox::indicator:hover {{
    border-color: {c['accent']};
}}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #22d3ee, stop:1 #0ea5e9);
    border: 1px solid #67e8f9;
}}
QCheckBox:disabled {{
    color: #566b88;
}}

/* ---------- 表格 ---------- */
QTableWidget {{
    background-color: #0c1628;
    alternate-background-color: #0e1a2e;
    border: 1px solid {c['card_border']};
    border-radius: 9px;
    gridline-color: transparent;
    color: #dbe8ff;
    font-size: 12px;
    selection-background-color: #173a5e;
    selection-color: #ffffff;
    outline: 0;
}}
QTableWidget::item {{
    padding: 3px 8px;
    border: none;
}}
QTableWidget::item:selected {{
    background-color: #173a5e;
    color: #ffffff;
}}
QTableWidget::item:hover {{
    background-color: #12233c;
}}
QHeaderView::section {{
    background-color: #0b1526;
    color: #8fa7c6;
    border: none;
    border-bottom: 1px solid {c['card_border']};
    padding: 5px 8px;
    font-size: 12px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background-color: #0b1526;
    border: none;
}}

/* ---------- 滚动条 ---------- */
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 9px;
    margin: 2px 1px 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: #243a5c;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #34527f;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    width: 0px;
    background: transparent;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 1px 2px 1px 2px;
}}
QScrollBar::handle:horizontal {{
    background: #243a5c;
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #34527f;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    height: 0px;
    width: 0px;
    background: transparent;
}}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}

/* ---------- 进度条 ---------- */
QProgressBar {{
    background-color: #0a1424;
    border: 1px solid #223a5c;
    border-radius: 6px;
    min-height: 13px;
    text-align: center;
    color: #cfe3ff;
    font-size: 10px;
    font-weight: 700;
}}
QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #0ea5e9, stop:1 #22d3ee);
    border-radius: 5px;
}}

/* ---------- 分隔 ---------- */
QFrame#hDivider {{
    background-color: {c['card_border']};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QSplitter::handle {{
    background: transparent;
}}
"""


def apply_theme(app: QApplication) -> None:
    """应用字体与全局样式（在创建 QApplication 之后调用一次）。"""
    ensure_fonts()
    app.setStyle("Fusion")
    app.setFont(ui_font(13))
    app.setStyleSheet(_qss())
