"""生成技术报告插图（架构图 / 流程图 / 模块依赖图 / GUI 线程图 / 结果总览图）。

用法：
    .venv/Scripts/python.exe scripts/make_report_figures.py

输出（docs/figures/）：
    report_architecture.png     图 3-1 系统总体架构
    report_pipeline_flow.png    图 3-2 单张识别主流程与失败回退
    report_module_graph.png     图 3-3 代码模块依赖关系
    report_gui_threads.png      图 7-5 GUI 线程与数据流
    report_results_overview.png 图 9-1 多场景实验结果总览（读取 experiment_results.json；缺失时跳过）

说明：全部使用 matplotlib 自绘（FancyBboxPatch + 箭头 + 文本），
中文字体优先 Microsoft YaHei / SimHei，避免乱码；不依赖 graphviz。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 配色（与 GUI 主题一致的蓝青系 + 语义色）
C_BG = "#f7f9fc"
C_INK = "#1e293b"
C_MUTED = "#64748b"
C_BLUE = "#1d4ed8"
C_BLUE_BG = "#dbeafe"
C_CYAN = "#0e7490"
C_CYAN_BG = "#cffafe"
C_GREEN = "#047857"
C_GREEN_BG = "#d1fae5"
C_AMBER = "#b45309"
C_AMBER_BG = "#fef3c7"
C_RED = "#b91c1c"
C_RED_BG = "#fee2e2"
C_PURPLE = "#6d28d9"
C_PURPLE_BG = "#ede9fe"
C_GRAY = "#334155"
C_GRAY_BG = "#e2e8f0"
C_WHITE = "#ffffff"


def new_canvas(w=14.0, h=9.0):
    fig, ax = plt.subplots(figsize=(w, h), dpi=170)
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=C_WHITE, ec=C_GRAY, tc=C_INK, fs=10.5,
        bold=False, lw=1.4, rounding=1.2, va="center", ha="center", z=2):
    """画圆角矩形并在中心写字。text 可含 \n。"""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", zorder=z + 1,
            linespacing=1.45)
    return patch


def arrow(ax, p1, p2, color=C_GRAY, lw=1.6, style="-|>", rad=0.0, ls="-", z=3):
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=13, linewidth=lw,
        color=color, connectionstyle=f"arc3,rad={rad}", linestyle=ls,
        shrinkA=2, shrinkB=2, zorder=z,
    )
    ax.add_patch(a)
    return a


def label(ax, x, y, text, fs=9.5, color=C_MUTED, ha="center", va="center", bold=False, z=5,
          bbox=False):
    kw = {}
    if bbox:
        kw["bbox"] = dict(boxstyle="round,pad=0.25", fc=C_BG, ec="none", alpha=0.95)
    ax.text(x, y, text, fontsize=fs, color=color, ha=ha, va=va,
            fontweight="bold" if bold else "normal", zorder=z, **kw)


def title(ax, text, sub=None):
    ax.text(50, 97.2, text, ha="center", va="center", fontsize=15.5,
            fontweight="bold", color=C_INK)
    if sub:
        ax.text(50, 93.2, sub, ha="center", va="center", fontsize=9.5, color=C_MUTED)


# ══════════════════════════════════════════════════════════════
# 图 3-1 系统总体架构
# ══════════════════════════════════════════════════════════════
def fig_architecture():
    fig, ax = new_canvas(14.2, 9.6)
    title(ax, "图 3-1  系统总体架构", "分层设计：交互层 / 服务层 / 算法层 / 校验层 / 支撑层 + 离线数据与评估支路")

    layers = [
        # (y, h, 层名, 层色, 层底, 模块列表[(文字, 宽, 底色, 边框色)])
        (81.5, 11.0, "交互层", C_BLUE, C_BLUE_BG, [
            ("run.py 统一入口\n桌面端 / 预载 / 冒烟", 21, C_WHITE, C_BLUE),
            ("gui/  PySide6 桌面端\n主窗口·画布·结果区·历史表", 27, C_WHITE, C_BLUE),
            ("src/pipeline.py CLI\n单张识别 / 模式切换", 20, C_WHITE, C_BLUE),
        ]),
        (66.0, 11.5, "服务层", C_CYAN, C_CYAN_BG, [
            ("PlateRecognitionPipeline（src/pipeline.py）\n模式解析 · 阶段编排 · 异常处理 · 耗时汇总 · 结果落盘 · 单例缓存", 72, C_WHITE, C_CYAN),
        ]),
        (48.0, 13.5, "算法层", C_GREEN, C_GREEN_BG, [
            ("detector.py\nYOLOv11-Pose\n检测 + 4 角点", 15, C_WHITE, C_GREEN),
            ("perspective.py\n角点校验 · 透视矫正\n空白检测 · bbox 回退", 17, C_WHITE, C_GREEN),
            ("image_quality.py\n亮度/对比度/锐度/噪声\n质量标签 + 质量分", 17, C_WHITE, C_GREEN),
            ("image_enhancement.py\n自适应增强（去噪/Gamma/\nCLAHE/非锐化）\n+ 固定增强对照", 19, C_WHITE, C_GREEN),
            ("recognizer.py\nLPRNet 前向\nCTC 贪心解码 + 字符评分", 17, C_WHITE, C_GREEN),
        ]),
        (30.0, 11.0, "校验层", C_PURPLE, C_PURPLE_BG, [
            ("plate_region.py\n地区判定 · 大陆 7/8 位 · 港澳/外国规则\n非法字符 · 颜色/类别提示 · RegionSpec 扩展", 39, C_WHITE, C_PURPLE),
            ("plate_validator.py\n检测框/角点校验 · 可信度评分\n三态状态机 · 人工修正比较", 39, C_WHITE, C_PURPLE),
        ]),
        (14.0, 9.0, "支撑层", C_GRAY, C_GRAY_BG, [
            ("config.py\n路径 · 65 字符集 · 阈值 · 展示常量", 30, C_WHITE, C_GRAY),
            ("visualize.py\n中文路径读写 · 检测叠加 · 增强对比图", 30, C_WHITE, C_GRAY),
        ]),
    ]

    for (y, h, name, lc, lbg, mods) in layers:
        # 左侧层标签
        box(ax, 9.0, y, 12.0, h - 2.2, name, fc=lc, ec=lc, tc=C_WHITE, fs=11.5, bold=True)
        # 层底
        box(ax, 60.5, y, 88.0, h, "", fc=lbg, ec=lc, lw=1.0, rounding=1.6, z=1)
        n = len(mods)
        span = 78.0
        gap = 2.0
        widths = [m[1] for m in mods]
        total = sum(widths) + gap * (n - 1)
        scale = min(1.0, span / total)
        widths = [w * scale for w in widths]
        gap = (span - sum(widths)) / max(1, n - 1) if n > 1 else 0
        x = 60.5 - (sum(widths) + gap * (n - 1)) / 2
        for (txt, w, fc, ec), ww in zip(mods, widths):
            box(ax, x + ww / 2, y, ww, h - 3.4, txt, fc=fc, ec=ec, fs=9.2, lw=1.2)
            x += ww + gap

    # 层间箭头
    for (y1, y2) in [(81.5 - 5.5, 66.0 + 5.75), (66.0 - 5.75, 48.0 + 6.75),
                     (48.0 - 6.75, 30.0 + 5.5), (30.0 - 5.5, 14.0 + 4.5)]:
        for xx in (45.0, 60.5, 76.0):
            arrow(ax, (xx, y1), (xx, y2), color=C_MUTED, lw=1.3)

    # 底部离线数据与评估支路（全宽）
    box(ax, 57.0, 5.0, 84.0, 7.6, "", fc="#fff7ed", ec=C_AMBER, lw=1.1, rounding=1.4, z=1)
    box(ax, 8.5, 5.0, 11.0, 4.6, "离线评估", fc=C_AMBER, ec=C_AMBER, tc=C_WHITE, fs=10.2, bold=True, z=3)
    label(ax, 57.0, 7.3, "scripts/：数据准备 · 原演示复现 · 12 项实验 · 性能基准 · GUI 冒烟 · 报告构建", fs=8.7, color=C_INK)
    label(ax, 57.0, 5.2, "dataset/：图像 + 标注 + manifest      results/：实验与性能产物      docs/：契约 · 分析 · 报告 · 图", fs=8.7, color=C_INK)
    label(ax, 57.0, 3.1, "全部实验数字来自 results/ 下的实际产物，可追溯、可复现；模型权重来自原仓库，未重新训练", fs=8.3, color=C_MUTED)

    fig.savefig(FIG_DIR / "report_architecture.png", bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# 图 3-2 单张识别主流程与失败回退
# ══════════════════════════════════════════════════════════════
def fig_pipeline_flow():
    fig, ax = new_canvas(15.2, 10.6)
    title(ax, "图 3-2  单张识别主流程与失败回退", "对应 PlateRecognitionPipeline.recognize_vehicle()：失败返回结构化 failed，单张失败不中断批量")

    def step(x, y, w, h, num, txt, fc=C_WHITE, ec=C_BLUE, fs=9.4):
        box(ax, x, y, w, h, txt, fc=fc, ec=ec, fs=fs, lw=1.4)
        ax.text(x - w / 2 + 1.9, y + h / 2 - 1.9, num, ha="center", va="center",
                fontsize=8.4, color=C_WHITE, fontweight="bold", zorder=8,
                bbox=dict(boxstyle="circle,pad=0.18", fc=ec, ec=ec))

    def node(x, y, w, h, txt, fc=C_WHITE, ec=C_GREEN, fs=9.0):
        box(ax, x, y, w, h, txt, fc=fc, ec=ec, fs=fs, lw=1.5, rounding=1.6)

    def fail(x, y, txt, w=15.0, h=6.2):
        box(ax, x, y, w, h, txt, fc=C_RED_BG, ec=C_RED, fs=8.4, lw=1.3)

    # 左列主流程
    cx = 36.0
    spec = [
        (87.0, 7.0, "1", "输入车辆图（原图 BGR）", C_BLUE),
        (75.6, 7.4, "2", "原图质量分析（创新一感知层）\n亮度/对比度/锐度/噪声 → 标签 + 质量分", C_GREEN),
        (64.2, 7.4, "3", "YOLOv11-Pose 检测\n框 + 4 角点 + 置信度，候选按分排序", C_GREEN),
        (52.8, 7.4, "4", "检测框与角点校验\n面积占比 · 宽高比 · 越界 · 退化", C_PURPLE),
        (42.2, 6.0, "5", "透视矫正（3× 放大 → 440×140）", C_GREEN),
        (31.2, 7.2, "6", "车牌质量分析 → 增强\nadaptive / legacy_fixed / none", C_GREEN),
        (20.0, 7.4, "7", "LPRNet 前向 + CTC 贪心解码\n文本 + 字符评分 + 识别评分", C_GREEN),
        (8.0, 7.6, "8", "地区 → 格式 → 可信度 → 三态\nsuccess / warning / failed + 建议", C_PURPLE),
    ]
    for y, h, num, txt, ec in spec:
        step(cx, y, 32.0, h, num, txt, ec=ec)

    # 主流程向下箭头
    for y1, y2 in [(83.5, 79.3), (71.9, 67.9), (60.5, 56.5), (49.1, 45.2), (39.2, 34.8), (27.6, 23.7), (16.3, 11.8)]:
        arrow(ax, (cx, y1), (cx, y2), color=C_BLUE, lw=1.6)

    # 失败分支（左侧）
    fx = 8.8
    fail(fx, 64.2, "failed\n未检测到车牌\n（附原因）")
    arrow(ax, (cx - 16.0, 64.2), (fx + 7.6, 64.2), color=C_RED, lw=1.35, style="-|>")
    fail(fx, 42.2, "failed\n透视矫正失败\n（回退后仍失败）")
    arrow(ax, (cx - 16.0, 42.2), (fx + 7.6, 42.2), color=C_RED, lw=1.35, style="-|>")

    # 回退分支（右侧，位于步骤 5 与步骤 6 之间）
    rx = 82.0
    node(rx, 36.2, 23.0, 7.6, "回退：检测框四角\n重做透视矫正\nmethod=bbox_fallback · 成功则继续步骤 6", fc=C_AMBER_BG, ec=C_AMBER, fs=8.2)
    arrow(ax, (cx + 16.0, 42.2), (rx - 11.6, 37.6), color=C_AMBER, lw=1.4, rad=-0.18)
    label(ax, 61.0, 43.6, "角点无效 / 空白", fs=8.2, color=C_AMBER, bold=True)
    arrow(ax, (rx - 11.6, 34.8), (cx + 16.2, 32.4), color=C_AMBER, lw=1.4, rad=-0.15)

    # 右侧阶段耗时 / 产物标注
    def trail(y, txt, color=C_MUTED, fs=8.4):
        arrow(ax, (52.4, y), (56.2, y), color=color, lw=1.1)
        label(ax, 57.2, y, txt, fs=fs, color=color, ha="left")

    trail(87.0, "读图失败 → failed", C_RED)
    trail(75.6, "quality_time_ms（不计入核心推理总耗时）")
    trail(64.2, "detection_time_ms")
    trail(52.8, "warnings：检测框 / 角点异常")
    trail(29.2, "perspective_time_ms + enhancement_time_ms")
    trail(20.0, "recognition_time_ms")
    trail(8.0, "total_inference_time_ms = 四项之和\n（不含质量分析 / 读图 / 绘图 / 写盘）")

    fig.savefig(FIG_DIR / "report_pipeline_flow.png", bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# 图 3-3 代码模块依赖关系
# ══════════════════════════════════════════════════════════════
def fig_module_graph():
    fig, ax = new_canvas(14.4, 9.6)
    title(ax, "图 3-3  代码模块依赖关系", "分层单向依赖：入口 → GUI / 流水线 → 算法与校验模块 → 配置；箭头 A → B 表示 A 导入或调用 B")

    # 入口层
    box(ax, 50, 86.0, 26.0, 6.8, "run.py  统一入口\n参数解析 · 转发 GUI / 离屏冒烟", fc=C_WHITE, ec=C_BLUE, fs=8.8, lw=1.4)

    # GUI 层
    box(ax, 27.0, 72.0, 24.0, 7.6, "gui/main.py  主窗口\n工具栏 · 画布 · 结果区 · 历史表", fc=C_BLUE_BG, ec=C_BLUE, fs=8.6)
    box(ax, 72.0, 72.0, 44.0, 12.0, "", fc=C_BLUE_BG, ec=C_BLUE, lw=1.2, rounding=1.6, z=1)
    label(ax, 72.0, 76.2, "gui/ 子模块", fs=9.4, color=C_BLUE, bold=True)
    label(ax, 72.0, 72.4, "widgets.py 自定义控件 · theme.py 主题 / QSS", fs=8.5, color=C_INK)
    label(ax, 72.0, 69.4, "worker.py 后台线程（QThread）· records.py 记录 / CSV", fs=8.5, color=C_INK)

    # 服务层
    box(ax, 50, 55.0, 34.0, 8.0, "src/pipeline.py  PlateRecognitionPipeline\n模式解析 · 阶段编排 · 异常处理 · 耗时汇总 · 结果落盘", fc=C_CYAN_BG, ec=C_CYAN, fs=8.8)

    # 算法与校验层（band 内 2 行 × 4 盒）
    box(ax, 50, 32.8, 92.0, 25.6, "", fc="#f0fdf4", ec=C_GREEN, lw=1.0, rounding=1.8, z=1)
    label(ax, 6.2, 44.4, "算法层与校验层（src/，8 个模块）", fs=9.4, color=C_GREEN, bold=True, ha="left")
    xs = [16.5, 39.1, 61.7, 84.3]
    bw = 21.0
    row_a = [
        ("src/detector.py\nYOLOv11-Pose 检测\n框 + 4 角点", C_GREEN_BG, C_GREEN),
        ("src/perspective.py\n角点排序 / 校验\n透视矫正 · bbox 回退", C_GREEN_BG, C_GREEN),
        ("src/image_quality.py\n亮度/对比度/锐度/噪声\n质量标签 + 质量分", C_GREEN_BG, C_GREEN),
        ("src/image_enhancement.py\n自适应增强（创新一）\n+ 固定增强对照", C_GREEN_BG, C_GREEN),
    ]
    row_b = [
        ("src/recognizer.py\nLPRNet 前向\nCTC 贪心解码 + 字符评分", C_GREEN_BG, C_GREEN),
        ("src/plate_region.py\n地区判定 · 7/8 位 / 港澳 / 外国\n颜色 / 类别提示", C_PURPLE_BG, C_PURPLE),
        ("src/plate_validator.py\n可信度评分 · 三态状态机\n人工修正比较", C_PURPLE_BG, C_PURPLE),
        ("src/visualize.py\n中文路径读写\n检测叠加 · 增强对比图", C_GRAY_BG, C_GRAY),
    ]
    for x, (txt, fc, ec) in zip(xs, row_a):
        box(ax, x, 38.8, bw, 7.8, txt, fc=fc, ec=ec, fs=8.3, lw=1.25)
    for x, (txt, fc, ec) in zip(xs, row_b):
        box(ax, x, 27.6, bw, 7.8, txt, fc=fc, ec=ec, fs=8.3, lw=1.25)
    label(ax, 50, 21.8, "模块间依赖：detector → perspective（sort_corners）· image_enhancement → image_quality · plate_validator → plate_region",
          fs=7.9, color=C_MUTED)

    # 配置层
    box(ax, 50, 12.4, 92.0, 9.4, "", fc=C_GRAY_BG, ec=C_GRAY, lw=1.0, rounding=1.6, z=1)
    label(ax, 50, 14.9, "src/config.py  全局配置（只读）", fs=9.4, color=C_INK, bold=True)
    label(ax, 50, 12.1, "路径 · 65 字符集 · 检测 / 可信度 / 质量阈值 · 权重路径 · 展示常量 —— 各模块只读引用，箭头省略", fs=8.3, color=C_INK)

    # 边
    arrow(ax, (44.0, 82.6), (29.0, 76.1), color=C_BLUE, lw=1.3, rad=0.10)
    label(ax, 34.2, 80.7, "启动 GUI", fs=7.8, color=C_BLUE)
    arrow(ax, (39.0, 72.0), (50.0, 72.0), color=C_GRAY, lw=1.3)
    label(ax, 44.5, 73.9, "导入", fs=7.8, color=C_MUTED)
    arrow(ax, (59.6, 66.4), (53.0, 59.2), color=C_AMBER, lw=1.4, rad=-0.14)
    label(ax, 67.0, 62.0, "worker 延迟导入", fs=7.8, color=C_AMBER)
    arrow(ax, (50.0, 51.0), (50.0, 45.9), color=C_CYAN, lw=1.5)
    label(ax, 52.0, 48.5, "按阶段调用 8 个模块", fs=8.0, color=C_MUTED, ha="left")
    arrow(ax, (50.0, 20.0), (50.0, 17.3), color=C_MUTED, lw=1.2, ls="--")
    label(ax, 52.0, 18.6, "只读引用 config 常量", fs=7.8, color=C_MUTED, ha="left")

    label(ax, 50, 4.4, "注：run.py --offscreen-smoke 通过子进程调用 scripts/gui_smoke.py；gui/records.py 在人工修正比较时延迟导入 src.plate_validator.compare_correction；", fs=7.8, color=C_MUTED)
    label(ax, 50, 1.9, "src/pipeline.py 不直接导入 plate_region，而是经 plate_validator 间接使用；实际依赖以源码 import 为准。", fs=7.8, color=C_MUTED)

    fig.savefig(FIG_DIR / "report_module_graph.png", bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# 图 7-5 GUI 线程与数据流
# ══════════════════════════════════════════════════════════════
def fig_gui_threads():
    fig, ax = new_canvas(14.4, 8.6)
    title(ax, "图 7-5  GUI 线程与数据流", "主线程只做界面；工作线程只做计算；跨线程通过 Qt 信号（队列连接）传递结果，工作线程不直接操作控件")

    # 主线程区
    box(ax, 29.0, 51.0, 46.0, 76.0, "", fc="#eff6ff", ec=C_BLUE, lw=1.2, rounding=1.8, z=1)
    label(ax, 29.0, 86.4, "主线程（Qt 事件循环）", fs=11.0, color=C_BLUE, bold=True)
    mw = 29.0
    box(ax, mw, 78.4, 40.0, 8.0, "MainWindow（gui/main.py）\n工具栏 · 画布 · 结果区 · 历史表 · 状态栏", fc=C_WHITE, ec=C_BLUE, fs=9.0)
    box(ax, 17.5, 65.6, 22.0, 7.4, "ImageCanvas / DetectionView\nCompareView / StatusBadge / ScoreBar", fc=C_WHITE, ec=C_BLUE, fs=8.2)
    box(ax, 40.5, 65.6, 22.0, 7.4, "HistoryRecord 表\n计数：成功 / 待复核 / 失败 / 已复核", fc=C_WHITE, ec=C_BLUE, fs=8.2)
    box(ax, mw, 51.6, 42.0, 8.6, "槽函数（主线程）\n_on_result_ready / _on_batch_item / _on_progress / _on_warmup_done\n_on_saved / _on_correction_confirmed / _on_export_csv", fc=C_WHITE, ec=C_BLUE, fs=7.8)
    box(ax, mw, 31.8, 42.0, 10.6, "q-signals 投递结果（跨线程队列连接）\nRecognitionWorker.result_ready(object)\nBatchWorker.item_done / progress / batch_finished\nWarmupWorker.warmed / SaveWorker.saved / failed(str)", fc=C_AMBER_BG, ec=C_AMBER, fs=7.9)

    # 工作线程区
    box(ax, 78.0, 51.0, 38.0, 76.0, "", fc="#f0fdf4", ec=C_GREEN, lw=1.2, rounding=1.8, z=1)
    label(ax, 78.0, 86.4, "工作线程（QThread）", fs=11.0, color=C_GREEN, bold=True)
    box(ax, 78.0, 78.4, 32.0, 7.6, "WarmupWorker\n加载模型 + 预热（默认 3 次）", fc=C_WHITE, ec=C_GREEN, fs=8.8)
    box(ax, 78.0, 67.0, 32.0, 7.6, "RecognitionWorker\n单张识别", fc=C_WHITE, ec=C_GREEN, fs=8.8)
    box(ax, 78.0, 55.6, 32.0, 7.6, "BatchWorker\n逐张识别（顺序执行）", fc=C_WHITE, ec=C_GREEN, fs=8.8)
    box(ax, 78.0, 44.2, 32.0, 7.6, "SaveWorker\n保存图片 / 产物到磁盘", fc=C_WHITE, ec=C_GREEN, fs=8.8)
    box(ax, 78.0, 28.0, 32.0, 10.0, "src.pipeline.get_pipeline()\nPlateRecognitionPipeline（单例）\nrecognize_vehicle() → 统一结果字典", fc=C_CYAN_BG, ec=C_CYAN, fs=8.8)
    for y1, y2 in [(74.6, 70.8), (63.2, 59.4), (51.8, 48.0), (40.4, 33.0)]:
        arrow(ax, (78.0, y1), (78.0, y2), color=C_GREEN, lw=1.2)

    # 跨线程：主线程构造 Worker 并 moveToThread/start
    arrow(ax, (52.0, 66.8), (61.8, 66.8), color=C_AMBER, lw=1.5)
    label(ax, 56.4, 71.8, "构造 Worker\nmoveToThread\nstart()", fs=7.0, color=C_AMBER)
    # 跨线程：工作线程 emit 信号 → 主线程队列连接
    arrow(ax, (62.0, 40.8), (50.4, 33.6), color=C_AMBER, lw=1.7, rad=-0.22)
    label(ax, 56.6, 43.6, "emit 信号\n（队列连接）", fs=7.4, color=C_AMBER, bold=True, bbox=True)

    # 底部说明
    label(ax, 50, 8.2, "约束：① 工作线程内不调用任何 QWidget 方法；② 结果对象只读传递，主线程负责写回控件与历史表；", fs=8.6, color=C_INK)
    label(ax, 50, 4.4, "③ 批量 / 识别进行中禁用重复触发；④ 预热与识别共享同一流水线单例，避免重复加载模型。", fs=8.6, color=C_INK)

    fig.savefig(FIG_DIR / "report_gui_threads.png", bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# 图 9-1 多场景实验结果总览（依赖 experiment_results.json）
# ══════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════
# 结果总览与性能图（读取 results/reports/experiment_results.json）
# ══════════════════════════════════════════════════════════════
def _load_results():
    jp = ROOT / "results" / "reports" / "experiment_results.json"
    if not jp.is_file():
        print("[figures] 未找到", jp, "，跳过结果类图")
        return None
    try:
        return json.loads(jp.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print("[figures] 读取结果 JSON 失败：", exc)
        return None


def _grp(data, exp_key, group_key):
    """取 group_bundle 的 (whole, char)；缺字段返回 (None, None)。"""
    try:
        g = data["experiments"][exp_key]["groups"][group_key]
        r = g.get("recognition") or {}
        w = r.get("whole") or {}
        c = r.get("char") or {}
    except Exception:  # noqa: BLE001
        return None, None
    if not w.get("n"):
        return None, None
    return w, c


def fig_results_overview(data):
    specs = [
        ("C1 正常光照（车）", "exp01", "C1"),
        ("P1 蓝牌裁剪", "exp01", "P1"),
        ("C2 倾斜（Rotate+Tilt）", "exp04", "combined"),
        ("P2 绿牌 8 位裁剪", "exp07", "P2_green"),
        ("C3 夜间（CCPD-DB）", "exp02", "CCPD_DB"),
        ("C5 模糊/远距", "exp05", "combined"),
        ("C6 反光/遮挡/复杂", "exp06", "Challenge"),
    ]
    rows = []
    for label, ek, gk in specs:
        w, c = _grp(data, ek, gk)
        if w:
            rows.append((label, w, c))
    try:
        m250 = data["experiments"]["exp12"]["pass1"]["recognition_mainland_250"]
        if (m250.get("whole") or {}).get("n"):
            rows.append(("全部可评 250（exp12 单遍）", m250["whole"], m250["char"]))
    except Exception:  # noqa: BLE001
        pass
    if not rows:
        print("[figures] 结果 JSON 中无可用整牌/字符数据，跳过 report_results_overview")
        return

    fig, ax = plt.subplots(figsize=(12.8, 0.74 * len(rows) + 2.3))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    y = list(range(len(rows)))[::-1]
    h = 0.34
    whole = [r[1]["acc"] * 100 for r in rows]
    char = [((r[2] or {}).get("acc_micro") or 0) * 100 for r in rows]
    ax.barh([v + h / 2 + 0.03 for v in y], whole, height=h, color=C_BLUE, label="整牌完全正确率", zorder=3)
    ax.barh([v - h / 2 - 0.03 for v in y], char, height=h, color=C_GREEN, label="字符准确率（micro）", zorder=3)
    for yi, (label, w, c) in zip(y, rows):
        wh = w["acc"] * 100
        ax.text(wh + 1.2, yi + h / 2 + 0.03, f"{w['correct']}/{w['n']}（{wh:.1f}%）", va="center", ha="left", fontsize=8.7, color=C_INK)
        ch = (c or {}).get("acc_micro")
        if ch is not None:
            ax.text(ch * 100 + 1.2, yi - h / 2 - 0.03, f"{(c or {}).get('correct')}/{(c or {}).get('total')}（{ch * 100:.1f}%）",
                    va="center", ha="left", fontsize=8.7, color=C_INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlim(0, 130)
    ax.set_xlabel("准确率（%）", fontsize=9.5)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="x", color="#dde3ea", lw=0.7, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#b9c3cf")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.suptitle("图 9-1 各场景整牌与字符准确率总览（大陆可靠真值，标注分子/分母）", fontsize=15.5, fontweight="bold", color=C_INK, y=0.985)
    fig.text(0.5, 0.925,
             "数据来源：results/reports/experiment_results.json；整牌=归一化后完全一致，字符=1-Σ编辑距离/Σ字符数；C3 只含 CCPD-DB 可评 20 行；P3/P4/C7 港澳/外国不报准确率",
             ha="center", fontsize=8.6, color=C_MUTED)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.875, bottom=0.115)
    out = FIG_DIR / "report_results_overview.png"
    fig.savefig(out, dpi=170, facecolor=C_BG)
    plt.close(fig)
    print("[figures] 已生成 report_results_overview.png")


PERF_STAGE_KEYS = [
    ("detection_ms", "YOLOv11-Pose 检测"),
    ("perspective_ms", "透视矫正"),
    ("enhancement_ms", "车牌质量分析 + 增强"),
    ("recognition_ms", "LPRNet 识别"),
    ("quality_ms", "原图质量分析（另计）"),
]


def _speedup_text(sp):
    if not sp:
        return ""
    return f"均值加速比 {sp.get('speedup_mean')}×（CPU {sp.get('cpu_mean')} ms → GPU {sp.get('gpu_mean')} ms；P95 {sp.get('cpu_p95')} → {sp.get('gpu_p95')} ms）"


def fig_perf_timing(data):
    """perf_timing_stages.png：各阶段 GPU/CPU 均值（对数刻度）+ 端到端 wall/total 的均值/中位/P95。"""
    try:
        dev = data["experiments"]["exp11"]["devices"]
        g = (dev.get("gpu") or {}).get("all_280") or {}
        c = (dev.get("cpu") or {}).get("all_280") or {}
    except Exception:  # noqa: BLE001
        g = c = None
    if not g or not c:
        print("[figures] exp11 数据不完整，跳过 perf_timing_stages.png")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor(C_BG)

    # —— 左：各阶段均值（对数横轴） ——
    keys = [("wall_ms", "端到端 wall（含质量分析）")] + PERF_STAGE_KEYS
    gv = [((g.get(k) or {}).get("mean") or 0.5) for k, _ in keys]
    cv = [((c.get(k) or {}).get("mean") or 0.5) for k, _ in keys]
    y = list(range(len(keys)))[::-1]
    ax1.set_facecolor(C_BG)
    ax1.barh([v + 0.19 for v in y], [max(x - 0.4, 0.02) for x in gv], left=0.4, height=0.36, color=C_GREEN, label="GPU（RTX 5060 Laptop）", zorder=3)
    ax1.barh([v - 0.19 for v in y], [max(x - 0.4, 0.02) for x in cv], left=0.4, height=0.36, color=C_BLUE, label="CPU（默认线程）", zorder=3)
    for yi, a, b in zip(y, gv, cv):
        ax1.text(a * 1.14, yi + 0.19, f"{a:.1f}", va="center", ha="left", fontsize=8.2, color=C_INK)
        ax1.text(b * 1.14, yi - 0.19, f"{b:.1f}", va="center", ha="left", fontsize=8.2, color=C_INK)
    ax1.set_xscale("log")
    ax1.set_xlim(0.4, max(max(gv), max(cv)) * 6.5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lab for _, lab in keys], fontsize=9.4)
    ax1.set_xlabel("平均耗时（ms，对数刻度）", fontsize=9.3)
    ax1.grid(axis="x", color="#dde3ea", lw=0.7, zorder=0, which="major")
    for s in ("top", "right", "left"):
        ax1.spines[s].set_visible(False)
    ax1.spines["bottom"].set_color("#b9c3cf")
    ax1.legend(loc="lower right", frameon=False, fontsize=8.6)
    ax1.set_title("（a）各阶段平均耗时（每图 3 次重复取均值，n=280）", fontsize=10.6, color=C_INK, pad=8)

    # —— 右：端到端 wall/total 的 mean/median/P95 ——
    ax2.set_facecolor(C_BG)
    metrics = [("wall_ms", "wall_ms（端到端含质量分析）"), ("total_ms", "total_ms（检测+透视+增强+识别）")]
    stats = [("mean", "均值"), ("median", "中位"), ("p95", "P95")]
    x = 0.0
    xs, labels = [], []
    for mk, mlab in metrics:
        for sk, slab in stats:
            gs = ((g.get(mk) or {}).get(sk) or 0)
            cs = ((c.get(mk) or {}).get(sk) or 0)
            ax2.bar(x - 0.19, gs, width=0.36, color=C_GREEN, zorder=3)
            ax2.bar(x + 0.19, cs, width=0.36, color=C_BLUE, zorder=3)
            ax2.text(x - 0.19, gs * 1.02, f"{gs:.0f}", ha="center", va="bottom", fontsize=7.8, color=C_INK)
            ax2.text(x + 0.19, cs * 1.02, f"{cs:.0f}", ha="center", va="bottom", fontsize=7.8, color=C_INK)
            xs.append(x)
            labels.append(f"{mk.split('_')[0]}\n{slab}")
            x += 1.0
        x += 0.25
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, fontsize=8.4)
    ax2.set_ylabel("耗时（ms）", fontsize=9.3)
    ax2.set_ylim(0, max((c.get("wall_ms") or {}).get("p95") or 1, (c.get("total_ms") or {}).get("p95") or 1) * 1.22)
    ax2.grid(axis="y", color="#dde3ea", lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.spines["left"].set_color("#b9c3cf")
    ax2.spines["bottom"].set_color("#b9c3cf")
    ax2.legend([plt.Rectangle((0, 0), 1, 1, color=C_GREEN), plt.Rectangle((0, 0), 1, 1, color=C_BLUE)],
               ["GPU", "CPU"], loc="upper left", frameon=False, fontsize=8.6)
    ax2.set_title("（b）端到端耗时分布：均值 / 中位 / P95", fontsize=10.6, color=C_INK, pad=8)

    fig.suptitle("图 9-2 CPU 与 GPU 各阶段耗时对比（dev 280：车辆 210 + 车牌裁剪 70；warmup + 3 次重复）",
                 fontsize=14.8, fontweight="bold", color=C_INK, y=0.975)
    fig.text(0.5, 0.915,
             "数据来源：results/reports/experiment_results.json → experiments.exp11；GPU 为 NVIDIA GeForce RTX 5060 Laptop GPU（torch 2.9.1+cu128），CPU 为 PyTorch 默认线程；wall 不含磁盘读图",
             ha="center", fontsize=8.5, color=C_MUTED)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.855, bottom=0.115, wspace=0.22)
    out = FIG_DIR / "perf_timing_stages.png"
    fig.savefig(out, dpi=170, facecolor=C_BG)
    plt.close(fig)
    print("[figures] 已生成 perf_timing_stages.png")


def fig_perf_speedup(data):
    """perf_speedup.png：GPU 相对 CPU 的加速比（全部 280 各阶段 + 分类别 wall/total）。"""
    try:
        sp = data["experiments"]["exp11"]["speedup"]
    except Exception:  # noqa: BLE001
        sp = {}
    allsp = sp.get("all") or {}
    if not allsp:
        print("[figures] exp11 加速比数据缺失，跳过 perf_speedup.png")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor(C_BG)

    keys = [("wall_ms", "端到端 wall"), ("total_ms", "核心推理 total"), ("detection_ms", "YOLO 检测"),
            ("perspective_ms", "透视矫正"), ("enhancement_ms", "质量分析+增强"), ("recognition_ms", "LPRNet 识别"),
            ("quality_ms", "原图质量分析")]
    ys = list(range(len(keys)))[::-1]
    ax1.set_facecolor(C_BG)
    for yi, (k, lab) in enumerate(zip([k for k, _ in keys], [l for _, l in keys])):
        v = (allsp.get(k) or {}).get("speedup_mean")
        if v is None:
            continue
        ax1.barh(ys[yi], v, height=0.56, color=C_AMBER if v >= 2 else C_CYAN, zorder=3)
        ax1.text(v + 0.25, ys[yi], f"{v:.2f}×", va="center", ha="left", fontsize=9.6, color=C_INK, fontweight="bold")
    ax1.set_yticks(ys)
    ax1.set_yticklabels([l for _, l in keys], fontsize=9.6)
    ax1.set_xlim(0, max([((allsp.get(k) or {}).get("speedup_mean") or 0) for k, _ in keys] + [1]) * 1.28)
    ax1.set_xlabel("加速比（CPU 均值 ÷ GPU 均值，倍）", fontsize=9.3)
    ax1.axvline(1.0, color="#9aa7b5", lw=0.9, ls="--", zorder=2)
    ax1.grid(axis="x", color="#dde3ea", lw=0.7, zorder=0)
    for s in ("top", "right", "left"):
        ax1.spines[s].set_visible(False)
    ax1.spines["bottom"].set_color("#b9c3cf")
    ax1.set_title("（a）全部 280 张：各阶段平均加速比", fontsize=10.6, color=C_INK, pad=8)

    # —— 右：wall/total 按类别 ——
    ax2.set_facecolor(C_BG)
    cats = [("all", "全部 280"), ("cars", "车辆 210"), ("crops", "裁剪 70")]
    x = 0.0
    xs, labs = [], []
    for mk, mlab in [("wall_ms", "wall"), ("total_ms", "total")]:
        for ck, clab in cats:
            v = ((sp.get(ck) or {}).get(mk) or {}).get("speedup_mean")
            if v is None:
                v = 0
            ax2.bar(x, v, width=0.62, color=C_BLUE if mk == "wall_ms" else C_CYAN, zorder=3)
            ax2.text(x, v + 0.12, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.6, color=C_INK)
            xs.append(x)
            labs.append(f"{mlab}\n{clab}")
            x += 1.0
        x += 0.35
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labs, fontsize=8.2)
    ax2.set_ylabel("加速比（倍）", fontsize=9.3)
    ax2.set_ylim(0, max([((sp.get(ck) or {}).get(mk) or {}).get("speedup_mean") or 0 for ck, _ in cats for mk in ("wall_ms", "total_ms")] + [1]) * 1.28)
    ax2.axhline(1.0, color="#9aa7b5", lw=0.9, ls="--", zorder=2)
    ax2.grid(axis="y", color="#dde3ea", lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.spines["left"].set_color("#b9c3cf")
    ax2.spines["bottom"].set_color("#b9c3cf")
    ax2.set_title("（b）按输入类型：wall / total 加速比", fontsize=10.6, color=C_INK, pad=8)

    fig.suptitle("图 9-3 GPU 相对 CPU 的加速比（同一 dev 280 集，配置一致仅 device 不同）",
                 fontsize=14.8, fontweight="bold", color=C_INK, y=0.975)
    fig.text(0.5, 0.905,
             "数据来源：results/reports/experiment_results.json → experiments.exp11.speedup；加速比=CPU 均值/GPU 均值；虚线=1×（无加速）；CPU 未做线程/批处理/ONNX 调优，结论仅限本机默认配置",
             ha="center", fontsize=8.4, color=C_MUTED)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.845, bottom=0.145, wspace=0.24)
    out = FIG_DIR / "perf_speedup.png"
    fig.savefig(out, dpi=170, facecolor=C_BG)
    plt.close(fig)
    print("[figures] 已生成 perf_speedup.png")


def fig_perf_stability(data):
    """perf_stability.png：exp12 连续两遍的耗时漂移 + 内存占用 + 一致性。"""
    try:
        e12 = data["experiments"]["exp12"]
        p1 = e12["pass1"]
        p2 = e12.get("pass2") or {}
    except Exception:  # noqa: BLE001
        print("[figures] exp12 数据缺失，跳过 perf_stability.png")
        return
    if not p1:
        print("[figures] exp12 pass1 为空，跳过 perf_stability.png")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.patch.set_facecolor(C_BG)

    # —— 左：每 100 张 wall 均值（pass1 / pass2） ——
    ax1.set_facecolor(C_BG)
    # 直接读取 pass1 / pass2 原始逐图 CSV，按 seq_index 每 100 张分段取 wall 均值。
    # 说明：最终 JSON 的 experiments.exp12.pass1.timing/drift 取自 FINAL（master 370 + blind 30），
    # 并非 exp12 pass1 的 400 行；本图以 pass1/pass2_per_sample.csv 为准确认（见 docs/performance.md 注）。
    c1 = ROOT / "results" / "experiments" / "exp12" / "pass1_per_sample.csv"
    c2 = ROOT / "results" / "experiments" / "exp12" / "pass2_per_sample.csv"
    d1 = pd.read_csv(c1).sort_values("seq_index").reset_index(drop=True)
    d2 = pd.read_csv(c2).sort_values("seq_index").reset_index(drop=True)
    L = min(len(d1), len(d2))
    m1 = [round(float(d1.iloc[i * 100:(i + 1) * 100]["wall_ms"].mean()), 1) for i in range(4)]
    m2 = [round(float(d2.iloc[i * 100:(i + 1) * 100]["wall_ms"].mean()), 1) for i in range(4)]
    segs = [{"range": f"{i * 100 + 1}-{(i + 1) * 100}"} for i in range(4)]
    x = list(range(4))
    # 首 50 / 车辆末 50 / 斜率（pass1）
    f50_1 = float(d1.iloc[:50]["wall_ms"].mean())
    l50_1 = float(d1.iloc[250:300]["wall_ms"].mean())
    l50_all = float(d1.iloc[-50:]["wall_ms"].mean())
    slope_1 = float(pd.Series(d1.iloc[:300]["wall_ms"].values).cov(pd.Series(range(300))) / pd.Series(range(300)).var())
    ax1.bar([i - 0.19 for i in x], m1, width=0.36, color=C_BLUE, label="pass1（计指标）", zorder=3)
    if m2:
        ax1.bar([i + 0.19 for i in x], m2, width=0.36, color=C_CYAN, label="pass2（重复一致性）", zorder=3)
    top = max(m1 + m2 + [1])
    for i, v in enumerate(m1):
        ax1.text(i - 0.19, v + top * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, color=C_INK)
    for i, v in enumerate(m2):
        ax1.text(i + 0.19, v + top * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, color=C_INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["第 1–100 张\nC1+C2 车辆", "第 101–200 张\nC3 夜间 + C4 极端", "第 201–300 张\nC5/C6/C7 车辆", "第 301–400 张\nP 类裁剪图"], fontsize=8.2)
    ax1.set_ylabel("wall_ms 分段均值（ms）", fontsize=9.3)
    ax1.set_ylim(0, top * 1.26)
    ax1.grid(axis="y", color="#dde3ea", lw=0.7, zorder=0)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    ax1.spines["left"].set_color("#b9c3cf")
    ax1.spines["bottom"].set_color("#b9c3cf")
    ax1.legend(loc="upper left", frameon=False, fontsize=8.6, ncol=2)
    note = (f"pass1：首 50 张（C1）{f50_1:.1f} ms → 车辆末 50 张（C7）{l50_1:.1f} ms；段均值受场景构成影响、非单调退化；"
            f"车辆段线性斜率 {slope_1 * 100:.1f} ms/100 张")
    ax1.text(0.5, -0.30, note, transform=ax1.transAxes, ha="center", fontsize=7.6, color=C_MUTED)
    ax1.set_title("（a）按执行顺序的 wall_ms 漂移（每 100 张一段）", fontsize=10.6, color=C_INK, pad=8)

    # —— 右：内存占用（工作集/提交） ——
    ax2.set_facecolor(C_BG)
    mem = e12.get("memory") or {}
    base = mem.get("baseline") or {}
    items = []
    if base:
        items.append(("基线（warmup 后）", base.get("ws_mb")))
    if mem.get("pass1_max_ws_mb") is not None:
        items.append(("pass1 最大\n工作集", mem.get("pass1_max_ws_mb")))
    if mem.get("pass2_max_ws_mb") is not None:
        items.append(("pass2 最大\n工作集", mem.get("pass2_max_ws_mb")))
    if mem.get("pass1_peak_ws_mb") is not None:
        items.append(("pass1 峰值\n工作集", mem.get("pass1_peak_ws_mb")))
    if mem.get("commit_peak_mb") is not None:
        items.append(("峰值提交\n(commit)", mem.get("commit_peak_mb")))
    if items:
        xs = list(range(len(items)))
        vals = [v or 0 for _, v in items]
        ax2.bar(xs, vals, width=0.58, color=[C_BLUE, C_CYAN, C_CYAN, C_GREEN, C_AMBER][:len(xs)], zorder=3)
        for xi, v in zip(xs, vals):
            ax2.text(xi, v * 1.02, f"{v:.0f}", ha="center", va="bottom", fontsize=8.8, color=C_INK)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([n for n, _ in items], fontsize=8.5)
        ax2.set_ylabel("内存（MB）", fontsize=9.3)
        ax2.set_ylim(0, max(vals) * 1.24)
        ax2.grid(axis="y", color="#dde3ea", lw=0.7, zorder=0)
        for s in ("top", "right"):
            ax2.spines[s].set_visible(False)
        ax2.spines["left"].set_color("#b9c3cf")
        ax2.spines["bottom"].set_color("#b9c3cf")
        ax2.set_title("（b）进程内存占用（Windows psapi，MB）", fontsize=10.6, color=C_INK, pad=8)
    # 一致性注记
    cons = e12.get("consistency_pass1_pass2") or {}
    mcons = e12.get("consistency_master_vs_pass1") or {}
    lines = []
    if cons:
        lines.append(f"pass1 vs pass2：预测一致 {cons.get('pred_identical')}/{cons.get('n')}，状态一致 {cons.get('status_identical')}/{cons.get('n')}，"
                     f"bbox 最大差 {cons.get('bbox_max_abs_diff')}，置信度均值差 {cons.get('conf_mean_abs_diff')}")
    if mcons:
        lines.append(f"master vs pass1（两次独立运行）：预测一致 {mcons.get('pred_identical')}/{mcons.get('n')}（非 blind 370 行）")
    if lines:
        fig.text(0.5, 0.045, "；".join(lines), ha="center", fontsize=8.4, color=C_MUTED)

    fig.suptitle("图 9-4 批量稳定性：全量 400 张连续两遍的耗时漂移、内存与重复一致性",
                 fontsize=14.8, fontweight="bold", color=C_INK, y=0.975)
    fig.text(0.5, 0.908,
             "数据来源：results/experiments/exp12/{pass1,pass2}_per_sample.csv（按 seq_index 分段；与 experiment_results.json → experiments.exp12 的准确率/内存/一致性字段一致）；pass2 为第二遍重复运行",
             ha="center", fontsize=8.4, color=C_MUTED)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.845, bottom=0.27, wspace=0.2)
    out = FIG_DIR / "perf_stability.png"
    fig.savefig(out, dpi=170, facecolor=C_BG)
    plt.close(fig)
    print("[figures] 已生成 perf_stability.png")



# ══════════════════════════════════════════════════════════════
# 图 2-1 系统功能结构
# ══════════════════════════════════════════════════════════════
def fig_function_structure():
    fig, ax = new_canvas(14.8, 9.8)
    title(ax, "图 2-1  系统功能结构", "六大功能子系统：输入展示 / 检测矫正 / 增强识别 / 校验复核 / 批量导出 / 实验评估")

    def card(x, y, w, h, name, bullets, color, bg):
        ax.add_patch(FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0,rounding_size=1.2",
            linewidth=1.5, edgecolor=color, facecolor=bg, zorder=2))
        ax.text(x - w / 2 + 1.7, y + h / 2 - 2.9, name, ha="left", va="center",
                fontsize=10.6, color=color, fontweight="bold", zorder=4)
        ax.text(x - w / 2 + 1.7, y - 2.6, bullets, ha="left", va="center",
                fontsize=8.5, color=C_INK, zorder=4, linespacing=1.58)

    box(ax, 50, 86.6, 68, 5.6,
        "智能车牌识别系统（YOLOv11-Pose 检测 + LPRNet 识别 + 质量感知增强 + 可解释校验）",
        fc="#16324f", ec="#16324f", tc=C_WHITE, fs=10.2, bold=True)

    ax.plot([17, 83], [80.4, 80.4], color=C_GRAY, lw=1.4, zorder=2)
    arrow(ax, (50, 83.8), (50, 80.4), color=C_GRAY, lw=1.4)

    W, H = 29.4, 17.6
    r1, r2 = 63.6, 41.2
    cards = [
        (17, r1, "输入与展示", "· 车辆图 / 车牌裁剪图（兼容中文路径）\n· 单张、多选、拖拽、命令行预载\n· 原图、检测叠加、矫正车牌、增强对比\n· 批量进度、历史表回看与计数", C_BLUE, C_BLUE_BG),
        (50, r1, "检测与矫正", "· YOLOv11-Pose：检测框 + 4 角点 + 置信度\n· 角点排序与面积 / 宽高比 / 越界校验\n· 3× 放大透视变换 → 440×140\n· 角点无效回退检测框四角（bbox_fallback）", C_GREEN, C_GREEN_BG),
        (83, r1, "增强与识别", "· 亮度 / 对比度 / 锐度 / 噪声 → 质量标签\n· 自适应增强：去噪→Gamma→CLAHE→非锐化\n· 固定增强 / 不增强对照模式\n· LPRNet 前向 + CTC 贪心解码 + 字符评分", C_GREEN, C_GREEN_BG),
        (17, r2, "校验与复核", "· 地区判定：大陆 7/8 位、港澳、外国规则\n· 非法字符与格式问题逐条说明\n· 可信度评分 + 三态状态机 + 待复核\n· 人工修正比较、已复核闭环与追溯字段", C_PURPLE, C_PURPLE_BG),
        (50, r2, "批量与导出", "· 批量队列：单张失败不中断后续图片\n· 历史计数：成功 / 待复核 / 失败 / 已复核\n· 保存原图、检测叠加、矫正、增强对比\n· CSV 24 列（UTF-8-SIG）导出与清空", C_AMBER, "#fff7ed"),
        (83, r2, "实验与评估", "· 12 项实验、BGR/RGB 通道消融、增强 A/B\n· 检测阶段、CPU/GPU 耗时、稳定性与内存\n· 失败案例与盲测 30 单列\n· 报告构建、性能图与自动化测试", C_GRAY, "#f1f5f9"),
    ]
    for x, y, name, bullets, color, bg in cards:
        card(x, y, W, H, name, bullets, color, bg)
    for x in (17, 50, 83):
        arrow(ax, (x, 80.4), (x, r1 + H / 2 + 0.3), color=C_GRAY, lw=1.4)
        arrow(ax, (x, r1 - H / 2 - 0.2), (x, r2 + H / 2 + 0.3), color=C_GRAY, lw=1.4)

    ax.add_patch(FancyBboxPatch((5.5, 12.6), 89, 16.8,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                linewidth=1.0, edgecolor=C_GRAY, facecolor="#f8fafc", zorder=1))
    label(ax, 50, 26.2,
          "在线主链路：输入 → 原图质量分析 → 检测 → 角点校验 → 透视矫正（失败回退 bbox）→ 车牌质量分析 / 增强 → LPRNet 识别",
          fs=8.2, color=C_INK)
    label(ax, 50, 21.6,
          "→ 地区 / 格式 / 可信度 → 三态与建议 → 展示 / 人工复核 / 保存 / 导出；离线支路：数据准备 → 12 项实验与性能基准 → results/ → 报告图表",
          fs=8.2, color=C_INK)
    label(ax, 50, 16.6,
          "单张失败返回结构化 failed（附原因），不抛出异常、不中断批量；离线评估不参与在线推理，全部数字可追溯到 results/ 下的实际文件",
          fs=8.2, color=C_MUTED)
    label(ax, 50, 7.8,
          "注：输入与展示、检测与矫正、增强与识别、校验与复核构成单张主链路；批量与导出复用同一流水线；实验与评估仅读取 results/ 产物。",
          fs=8.2, color=C_MUTED)
    out = FIG_DIR / "report_function.png"
    fig.savefig(out, bbox_inches="tight", facecolor=C_BG)
    plt.close(fig)
    print("[figures] 已生成 report_function.png")


def main():
    fig_function_structure()
    fig_architecture()
    print("[figures] 已生成 report_architecture.png")
    fig_pipeline_flow()
    print("[figures] 已生成 report_pipeline_flow.png")
    fig_module_graph()
    print("[figures] 已生成 report_module_graph.png")
    fig_gui_threads()
    print("[figures] 已生成 report_gui_threads.png")
    data = _load_results()
    if data is not None:
        fig_results_overview(data)
        fig_perf_timing(data)
        fig_perf_speedup(data)
        fig_perf_stability(data)
    print("[figures] 全部完成，输出目录：", FIG_DIR)


if __name__ == "__main__":
    main()
