"""清爽浅色主题：配色表、全局 QSS 与字体选择。

以中性灰白底、低饱和蓝色强调和清晰的边框层级为主，避免深色霓虹/渐变等
模板化视觉效果，接近常见的本地桌面工具。所有界面颜色集中在 ``COLORS``。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------------------
# 配色（浅色桌面工具：灰白底 + 白卡片 + 蓝色主操作 + 语义色）
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "bg": "#f3f4f6",
    "bg_deep": "#e5e7eb",
    "bg_grad_end": "#eef1f5",
    "panel": "#ffffff",
    "card": "#ffffff",
    "card_alt": "#f9fafb",
    "card_soft": "#f3f4f6",
    "card_border": "#d1d5db",
    "card_border_hi": "#9ca3af",
    "input_bg": "#ffffff",
    "text": "#111827",
    "text_dim": "#374151",
    "muted": "#6b7280",
    "muted_soft": "#8a94a3",
    "accent": "#2563eb",
    "accent_soft": "#3b82f6",
    "blue": "#1d4ed8",
    "violet": "#6d28d9",
    "success": "#15803d",
    "warning": "#b45309",
    "danger": "#b91c1c",
    "reviewed": "#1d4ed8",
    "track": "#e5e7eb",
    "white": "#ffffff",
}

# 状态徽章配色：(文字色, 背景色, 边框色)
BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "idle": ("#4b5563", "#f3f4f6", "#d1d5db"),
    "loading": ("#92400e", "#fef3c7", "#fcd34d"),
    "ready": ("#166534", "#dcfce7", "#86efac"),
    "error": ("#991b1b", "#fee2e2", "#fca5a5"),
    "running": ("#1e40af", "#dbeafe", "#93c5fd"),
    "success": ("#166534", "#dcfce7", "#86efac"),
    "warning": ("#92400e", "#fef3c7", "#fcd34d"),
    "failed": ("#991b1b", "#fee2e2", "#fca5a5"),
    "reviewed": ("#1e40af", "#dbeafe", "#93c5fd"),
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
        "warning": ("#92400e", "#fffbeb", "#fcd34d"),
        "failed": ("#991b1b", "#fef2f2", "#fca5a5"),
        "reviewed": ("#1e40af", "#eff6ff", "#93c5fd"),
        "info": ("#1e40af", "#f0f7ff", "#bfdbfe"),
    }
    fg, bg, border = palette.get(level, palette["info"])
    label.setStyleSheet(
        "QLabel#alertLabel {"
        f" color: {fg}; background-color: {bg}; border: 1px solid {border};"
        " border-radius: 6px; padding: 5px 9px; font-size: 12px;"
        "}"
    )


# ---------------------------------------------------------------------------
# 全局 QSS
# ---------------------------------------------------------------------------
def _qss() -> str:
    """浅色桌面工具样式：白卡片、细灰边框、纯色按钮、无霓虹渐变。"""
    c = COLORS
    return f"""
QMainWindow, QDialog {{
    background-color: {c['bg']};
}}
QWidget {{
    color: {c['text']};
    font-family: "{_UI_FAMILY}", "Microsoft YaHei", "PingFang SC", sans-serif;
    font-size: 13px;
}}
QWidget#root {{
    background-color: {c['bg']};
}}
QToolTip {{
    background-color: #ffffff;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 4px;
    padding: 5px 8px;
    font-size: 12px;
}}

/* ---------- 顶部栏 ---------- */
QFrame#topBar {{
    background-color: {c['panel']};
    border: 1px solid {c['card_border']};
    border-radius: 8px;
}}
QLabel#appTitle {{
    color: {c['text']};
    font-size: 19px;
    font-weight: 700;
}}
QLabel#appTitleMark {{
    color: {c['accent']};
    font-size: 17px;
    font-weight: 700;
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
    border-radius: 8px;
}}
QFrame#accentBar {{
    background-color: {c['accent']};
    border-radius: 1px;
}}
QLabel#sectionTitle {{
    color: {c['text']};
    font-size: 13px;
    font-weight: 700;
}}
QLabel#caption, QLabel#monoCaption {{
    color: {c['muted']};
    font-size: 11px;
}}
QLabel#hint {{
    color: {c['muted_soft']};
    font-size: 11px;
}}
QLabel#muted, QLabel#metaKey {{
    color: {c['muted']};
    font-size: 12px;
}}
QLabel#metaVal {{
    color: {c['text']};
    font-size: 12px;
    font-weight: 600;
}}
QLabel#footerInfo, QLabel#statusLabel {{
    color: {c['text_dim']};
    font-size: 12px;
}}
QLabel#errorLabel {{
    color: {c['danger']};
    font-size: 12px;
}}
QLabel#noteLabel {{
    color: {c['muted']};
    font-size: 11px;
}}
QLabel#timingSummary {{
    color: {c['text_dim']};
    background-color: {c['card_alt']};
    border: 1px solid {c['card_border']};
    border-radius: 4px;
    padding: 4px 8px;
    font-size: 12px;
}}
QLabel#alertLabel {{
    color: {c['text_dim']};
    font-size: 12px;
    border-radius: 6px;
    padding: 5px 9px;
}}
QLabel#errorBox {{
    color: {c['danger']};
    background-color: #fef2f2;
    border: 1px solid #fca5a5;
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}}
QLabel#accuracyLabel {{
    color: {c['text_dim']};
    background-color: {c['card_alt']};
    border: 1px solid {c['card_border']};
    border-radius: 4px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}}

/* ---------- 状态筛选按钮（原计数徽章） ---------- */
QPushButton#filterChipAll,
QPushButton#countChipOk,
QPushButton#countChipWarn,
QPushButton#countChipBad,
QPushButton#countChipDone {{
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
    min-height: 16px;
}}
QPushButton#filterChipAll {{
    color: {c['text_dim']};
    background-color: #ffffff;
    border: 1px solid {c['card_border']};
}}
QPushButton#filterChipAll:hover {{ background-color: #f9fafb; }}
QPushButton#filterChipAll:checked {{
    color: #ffffff;
    background-color: #374151;
    border: 1px solid #374151;
}}
/* 处理批次下拉框（替代原「全部」筛选按钮） */
QComboBox#batchFilterCombo {{
    color: {c['text_dim']};
    background-color: #ffffff;
    border: 1px solid {c['card_border']};
    border-radius: 5px;
    padding: 3px 22px 3px 9px;
    font-size: 11px;
    font-weight: 600;
    min-height: 16px;
}}
QComboBox#batchFilterCombo:hover {{
    background-color: #f9fafb;
    border-color: #6b7280;
}}
QComboBox#batchFilterCombo:focus {{ border-color: #6b7280; }}
QComboBox#batchFilterCombo QAbstractItemView {{
    font-size: 12px;
    font-weight: 500;
    min-height: 22px;
    padding: 4px;
}}
QPushButton#countChipOk {{
    color: #166534;
    background-color: #f0fdf4;
    border: 1px solid #bbf7d0;
}}
QPushButton#countChipOk:hover {{ background-color: #dcfce7; }}
QPushButton#countChipOk:checked {{
    color: #ffffff;
    background-color: #15803d;
    border: 1px solid #15803d;
}}
QPushButton#countChipWarn {{
    color: #92400e;
    background-color: #fffbeb;
    border: 1px solid #fde68a;
}}
QPushButton#countChipWarn:hover {{ background-color: #fef3c7; }}
QPushButton#countChipWarn:checked {{
    color: #ffffff;
    background-color: #b45309;
    border: 1px solid #b45309;
}}
QPushButton#countChipBad {{
    color: #991b1b;
    background-color: #fef2f2;
    border: 1px solid #fecaca;
}}
QPushButton#countChipBad:hover {{ background-color: #fee2e2; }}
QPushButton#countChipBad:checked {{
    color: #ffffff;
    background-color: #b91c1c;
    border: 1px solid #b91c1c;
}}
QPushButton#countChipDone {{
    color: #1e40af;
    background-color: #eff6ff;
    border: 1px solid #bfdbfe;
}}
QPushButton#countChipDone:hover {{ background-color: #dbeafe; }}
QPushButton#countChipDone:checked {{
    color: #ffffff;
    background-color: #1d4ed8;
    border: 1px solid #1d4ed8;
}}

/* ---------- 按钮 ---------- */
QPushButton {{
    background-color: #ffffff;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 5px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 500;
    min-height: 18px;
}}
QPushButton:hover {{
    background-color: #f3f4f6;
    border-color: #6b7280;
}}
QPushButton:pressed {{ background-color: #e5e7eb; }}
QPushButton:disabled {{
    color: #9ca3af;
    background-color: #f3f4f6;
    border-color: #e5e7eb;
}}
QPushButton[variant="primary"] {{
    background-color: {c['accent']};
    color: #ffffff;
    border: 1px solid {c['accent']};
}}
QPushButton[variant="primary"]:hover {{
    background-color: #1d4ed8;
    border-color: #1d4ed8;
}}
QPushButton[variant="primary"]:pressed {{ background-color: #1e40af; }}
QPushButton[variant="primary"]:disabled {{
    background-color: #bfdbfe;
    color: #eff6ff;
    border-color: #bfdbfe;
}}
QPushButton[variant="accent"] {{
    background-color: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
}}
QPushButton[variant="accent"]:hover {{
    background-color: #dbeafe;
    border-color: #93c5fd;
}}
QPushButton[variant="accent"]:disabled {{
    color: #93c5fd;
    background-color: #f8fafc;
    border-color: #e5e7eb;
}}
QPushButton[variant="danger"] {{
    background-color: #fef2f2;
    color: #b91c1c;
    border: 1px solid #fecaca;
}}
QPushButton[variant="danger"]:hover {{
    background-color: #fee2e2;
    border-color: #fca5a5;
}}
QPushButton[variant="danger"]:disabled {{
    color: #d1a3a3;
    background-color: #faf5f5;
    border-color: #f3e1e1;
}}
QPushButton[variant="ghost"] {{
    background-color: transparent;
    color: {c['text_dim']};
    border: 1px solid {c['card_border']};
    padding: 4px 9px;
    font-size: 12px;
}}
QPushButton[variant="ghost"]:hover {{
    background-color: #f3f4f6;
    border-color: {c['card_border_hi']};
    color: {c['text']};
}}
QPushButton[variant="ghost"]:disabled {{
    color: #9ca3af;
    border-color: #e5e7eb;
}}
QPushButton[variant="confirm"] {{
    background-color: #15803d;
    color: #ffffff;
    border: 1px solid #15803d;
    padding: 8px 16px;
    font-size: 13px;
}}
QPushButton[variant="confirm"]:hover {{
    background-color: #166534;
    border-color: #166534;
}}
QPushButton[variant="confirm"]:disabled {{
    background-color: #bbf7d0;
    color: #f0fdf4;
    border: 1px solid #bbf7d0;
}}

/* ---------- 输入框 ---------- */
QLineEdit#plateEdit {{
    background-color: {c['input_bg']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 5px;
    padding: 6px 12px;
    color: {c['text']};
    font-size: 24px;
    font-weight: 700;
    selection-background-color: #2563eb;
    selection-color: #ffffff;
}}
QLineEdit#plateEdit:focus {{
    border: 1px solid {c['accent']};
}}
QLineEdit#plateEdit:disabled {{
    color: #9ca3af;
    background-color: #f3f4f6;
    border-color: #e5e7eb;
}}
QLineEdit#plateEdit[modified="true"] {{
    border: 1px solid #d97706;
    color: #92400e;
}}

/* ---------- 下拉框 ---------- */
QComboBox {{
    background-color: #ffffff;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 5px;
    padding: 4px 10px;
    padding-right: 22px;
    font-size: 12px;
    min-height: 22px;
}}
QComboBox:hover {{ border-color: #6b7280; }}
QComboBox:disabled {{
    color: #9ca3af;
    background-color: #f3f4f6;
    border-color: #e5e7eb;
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
    background: transparent;
}}
QComboBox QAbstractItemView {{
    background-color: #ffffff;
    color: {c['text']};
    border: 1px solid {c['card_border_hi']};
    border-radius: 4px;
    selection-background-color: #dbeafe;
    selection-color: {c['text']};
    outline: 0;
    padding: 4px;
}}

/* ---------- 复选框 ---------- */
QCheckBox {{
    color: {c['text_dim']};
    font-size: 12px;
    spacing: 7px;
    background: transparent;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 3px;
    border: 1px solid {c['card_border_hi']};
    background-color: #ffffff;
}}
QCheckBox::indicator:hover {{ border-color: {c['accent']}; }}
QCheckBox::indicator:checked {{
    background-color: {c['accent']};
    border: 1px solid {c['accent']};
}}
QCheckBox:disabled {{ color: #9ca3af; }}

/* ---------- 表格 ---------- */
QTableWidget {{
    background-color: #ffffff;
    alternate-background-color: #f9fafb;
    border: 1px solid {c['card_border']};
    border-radius: 5px;
    gridline-color: #e5e7eb;
    color: {c['text']};
    font-size: 12px;
    selection-background-color: #dbeafe;
    selection-color: {c['text']};
    outline: 0;
}}
QTableWidget::item {{
    padding: 3px 8px;
    border: none;
}}
QTableWidget::item:selected {{
    background-color: #dbeafe;
    color: {c['text']};
}}
QTableWidget::item:hover {{
    background-color: #f3f4f6;
}}
QHeaderView::section {{
    background-color: #f3f4f6;
    color: {c['text_dim']};
    border: none;
    border-bottom: 1px solid {c['card_border']};
    padding: 5px 8px;
    font-size: 12px;
    font-weight: 600;
}}
QTableCornerButton::section {{
    background-color: #f3f4f6;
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
    width: 10px;
    margin: 2px 1px 2px 1px;
}}
QScrollBar::handle:vertical {{
    background: #cbd5e1;
    border-radius: 3px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{ background: #94a3b8; }}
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
    height: 9px;
    margin: 1px 2px 1px 2px;
}}
QScrollBar::handle:horizontal {{
    background: #cbd5e1;
    border-radius: 3px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{ background: #94a3b8; }}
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
    background-color: #e5e7eb;
    border: 1px solid {c['card_border']};
    border-radius: 4px;
    min-height: 13px;
    text-align: center;
    color: {c['text_dim']};
    font-size: 10px;
    font-weight: 600;
}}
QProgressBar::chunk {{
    background-color: {c['accent']};
    border-radius: 3px;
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
