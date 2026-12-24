#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""GUI 冒烟测试（offscreen 真实启动 + 真实推理 + 真实导出/落盘 + 截图）。

用法::

    QT_QPA_PLATFORM=offscreen .venv/Scripts/python.exe scripts/gui_smoke.py
    .venv/Scripts/python.exe run.py --offscreen-smoke

测试内容（全部通过 ``QTimer`` 驱动事件循环、``QEventLoop`` 等待，禁止 sleep 死等）：

1. 启动 ``MainWindow``，等待后台 ``WarmupWorker`` 把模型预热到 ready；
2. 预载 5 张真实车辆图（4 张大陆车牌 + 1 张 C7 港澳/外国车牌），点击「开始识别」；
3. 断言结果区 / 评分 / 耗时 / 状态徽章 / 历史记录 / 控件可用性，截 ``gui_main.png``、``gui_result.png``；
4. 点击「批量识别」，逐张回传历史记录与进度，断言批量汇总；截 ``gui_batch.png``（C7 黄色待复核）；
5. 点击历史表回看第 1 条与 C7 条目，断言视图随记录恢复；
6. 把 C7 号码人工修正为目标值并「确认修正」，断言复核状态 / 提示条 / 表格 / 计数；截 ``gui_correction.png``；
7. 「保存结果」：已有落盘目录时同步更新 ``record.json``，否则后台重新识别落盘；
8. 导出 CSV（修正前、修正后、默认路径 ``results/gui_records.csv``），逐行对照 ``HistoryRecord.to_csv_row()``；
9. 点击「清空」，断言界面回到初始态；
10. 将全部断言、耗时、记录明细、截图与产物路径写入 ``results/gui_smoke/smoke_summary.json``。

产物：
- ``docs/figures/gui_main.png``、``gui_result.png``、``gui_batch.png``、``gui_correction.png``（+ 有失败记录时 ``gui_failed.png``）
- ``results/gui_smoke/{records_before_correction.csv,records.csv,smoke_summary.json}``
- ``results/gui_records.csv``（经界面「导出 CSV」默认路径写出）
- ``results/predictions/batch_*``（批处理逐张落盘目录）

默认先清理 ``results/gui_smoke/`` 与上述固定截图（不触碰 ``results/predictions`` 与其他图）；
``--keep-artifacts`` 可跳过预清理，仅覆盖同名截图 / CSV。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# offscreen 平台必须在导入 PySide6 之前设置；允许外部环境变量覆盖。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 本脚本断言质量分析/自适应增强等完整功能控件，默认用 C 完整版做 GUI 回归；
# 应用默认 B 平衡版不受影响。外部显式设置 PLATE_PROFILE 时以外部设置为准。
os.environ.setdefault("PLATE_PROFILE", "C")

from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.main import (  # noqa: E402
    APP_TITLE,
    DEFAULT_CSV_PATH,
    PREDICTIONS_DIR,
    TABLE_HEADERS,
    MainWindow,
)
from gui.records import (  # noqa: E402
    CSV_FIELDS,
    STATUS_FULL_LABELS,
    count_records,
    read_records_csv,
    summarize_timings,
)
from gui.theme import apply_theme  # noqa: E402

# ===========================================================================
# 常量
# ===========================================================================
SAMPLE_DIR = ROOT / "dataset" / "vehicles" / "dev"
SMOKE_DIR = ROOT / "results" / "gui_smoke"
FIG_DIR = ROOT / "docs" / "figures"
SUMMARY_PATH = SMOKE_DIR / "smoke_summary.json"
# 真实 210 张 dev 批量基准（--dev-batch）产物
DEV_DIR = SAMPLE_DIR
DEV_RECORDS_CSV = SMOKE_DIR / "dev210_records.csv"
DEV_SUMMARY_PATH = SMOKE_DIR / "dev210_summary.json"
DEV_SCREENSHOT = FIG_DIR / "gui_batch_dev.png"

# 3 张 C1 大陆车牌（v003/v004 正常亮度 → success；v001 偏暗 → success + 原车图「仅提示」画质预警）
# + 1 张 C4 雨雾（v141 → failed：未检测到车牌，用于演示失败提示、红色徽章与失败行计时）
# + 1 张 C7 港澳/外国（放最后 → 批量结束后当前记录即 C7；切地区提示=外国后重识别触发地区不支持）
SAMPLE_FILES = [
    "v003_c1_normal.jpg",
    "v004_c1_normal.jpg",
    "v001_c1_normal.jpg",
    "v141_c4_rainfog.jpg",
    "v251_c7_hkmacao_foreign.jpg",
]
SAMPLE_PATHS = [SAMPLE_DIR / name for name in SAMPLE_FILES]
FIRST_FILE = SAMPLE_FILES[0]
EXPECTED_FIRST_PLATE = "皖AU101K"  # v003_c1_normal.jpg（正常亮度成功样本）的实测自动识别号码
V004_FILE = "v004_c1_normal.jpg"
V004_EXPECTED_PLATE = "皖AA5V29"  # 批量中的第二个成功样本
V001_FILE = "v001_c1_normal.jpg"
V001_EXPECTED_PLATE = "皖AM195A"  # 原图偏暗：pipeline 判 success + 原车图画质「仅提示」（不阻断自动通过）
FAILED_FILE = "v141_c4_rainfog.jpg"  # C4 雨雾：未检测到车牌 → failed（失败提示 / 红色徽章 / 失败行分项计时）
C7_FILE = SAMPLE_FILES[-1]
C7_FIRST_TARGET = "MH01AY8866"  # C7 人工修正目标（人工辨读值，仅用于验证修正/复核流程）
C7_FALLBACK_TARGET = "MH01AY8868"  # 若自动识别恰好等于目标值，改用此差异值

GENERATED_FIGURES = [
    "gui_main.png",
    "gui_result.png",
    "gui_batch.png",
    "gui_correction.png",
    "gui_failed.png",
    "gui_c7_foreign_pending.png",
    "gui_batch_dev.png",
]

# 契约/任务要求的 CSV 字段（允许实现额外追加列，如增强模式/预警信息/问题信息）
REQUIRED_CSV_FIELDS = [
    "序号",
    "文件名",
    "图片路径",
    "自动识别号码",
    "最终号码（人工修正后）",
    "是否人工修正",
    "车牌类别",
    "地区",
    "状态",
    "可信度评分",
    "识别置信度评分",
    "检测置信度",
    "检测耗时ms",
    "透视耗时ms",
    "增强耗时ms",
    "识别耗时ms",
    "总耗时ms",
    "端到端耗时ms",
    "原图质量耗时ms",
    "复核状态",
    "复核时间",
    "识别时间",
    "错误信息",
]


# ===========================================================================
# 工具函数
# ===========================================================================
class SmokeFailure(RuntimeError):
    """断言失败 / 流程无法继续。"""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _rel(path: str | Path) -> str:
    """相对项目根的 POSIX 风格路径（写进 summary 便于报告引用）。"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(path)


def clean_artifacts() -> list[str]:
    """运行前清理固定产物（只清 results/gui_smoke/* 与固定截图名，不碰 predictions 与其他图）。"""
    removed: list[str] = []
    if SMOKE_DIR.is_dir():
        for child in sorted(SMOKE_DIR.iterdir()):
            try:
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed.append(_rel(child))
            except OSError as exc:  # pragma: no cover - 清理失败不致命
                print(f"[warn] 清理失败 {child}: {exc}")
    for name in GENERATED_FIGURES:
        target = FIG_DIR / name
        if target.is_file():
            try:
                target.unlink()
                removed.append(_rel(target))
            except OSError as exc:  # pragma: no cover
                print(f"[warn] 清理失败 {target}: {exc}")
    return removed


# ===========================================================================
# 冒烟主流程
# ===========================================================================
class GuiSmoke:
    """用真实主窗口跑通「预热 → 单张 → 批量 → 回看 → 修正 → 保存 → 导出 → 清空」。"""

    def __init__(self, args: argparse.Namespace, cleaned: list[str] | None = None) -> None:
        self.args = args
        self.timeout_s = float(args.timeout)
        self.deadline = time.monotonic() + self.timeout_s
        self.cleaned = list(cleaned or [])
        self.started_at = _now_iso()
        self.finished_at = ""
        self.platform = os.environ.get("QT_QPA_PLATFORM", "")
        self.ok = False
        self.error_text = ""

        self.checks: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self.notes: list[str] = []
        self.shots: list[dict[str, Any]] = []
        self.timings: dict[str, Any] = {}
        self.artifacts: dict[str, Any] = {}
        self.records_info: list[dict[str, Any]] = []
        self.counts_before_clear: dict[str, int] = {}
        self.status_before_clear = ""

        self.app: QApplication | None = None
        self.window: MainWindow | None = None
        self._ticks = 0
        self._ticker: QTimer | None = None

        self.rec0 = None  # 单张识别记录（v003 成功样本）
        self.c7_auto = ""  # C7 在「外国」地区提示下重识别的自动号码（被人工修正那条）
        self.c7_auto_hint = ""  # C7 在「自动判断」下的自动号码（批处理第 5 条）
        self.c7_target = C7_FIRST_TARGET
        self.foreign_index: int | None = None  # 第 7 条（foreign 重识别）在 records 中的下标
        self.c7_hint_index: int | None = None  # 第 6 条（自动判断 C7）在 records 中的下标
        self.failed_index: int | None = None
        self.batch_summary: dict[str, Any] = {}
        self.batch_save_dir = ""
        self.foreign_saved_dir = ""
        self.final_saved_dir = ""
        self.sync_saved_dir = ""
        self.save_mode = ""
        self.export_paths: dict[str, str] = {}

    # ---- 断言与输出 -------------------------------------------------------
    def section(self, title: str) -> None:
        print(f"\n== {title} ==", flush=True)

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        entry = {"name": name, "ok": ok, "detail": str(detail)}
        self.checks.append(entry)
        mark = "PASS" if ok else "FAIL"
        line = f"  [{mark}] {name}"
        if detail and (not ok or self.args.verbose):
            line += f"  —— {detail}"
        print(line, flush=True)
        if not ok:
            self.failures.append({"name": name, "detail": str(detail), "time": _now_iso()})
        return ok

    def require(self, name: str, ok: bool, detail: str = "") -> None:
        if not self.check(name, ok, detail):
            raise SmokeFailure(f"{name}：{detail}" if detail else name)

    def note(self, text: str) -> None:
        self.notes.append(str(text))
        print(f"  [NOTE] {text}", flush=True)

    def fail(self, message: str) -> None:
        raise SmokeFailure(message)

    def _diag(self) -> str:
        w = self.window
        if w is None:
            return "window=None"
        return (
            f"model_state={w.model_state!r} busy={w.is_busy}/{w.busy_kind!r} "
            f"history={w.history_count} selected={w.selected_index!r} "
            f"status={w.status_text!r} progress={w.progress_bar.value()}/{w.progress_bar.maximum()} "
            f"badge={w.status_badge.state!r} warmup_error={w.warmup_error!r} "
            f"last_save_error={w.last_save_error!r} last_export={w.last_export_path!r}"
        )

    # ---- 事件循环（QTimer / QEventLoop，无 sleep 死等）---------------------
    def _on_tick(self) -> None:
        self._ticks += 1

    def pump(self, ms: int = 50) -> None:
        """运行事件循环 ``ms`` 毫秒（处理绘制、定时器、跨线程队列信号）。"""
        ms = max(1, int(ms))
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec()

    def _remaining(self) -> float:
        return self.deadline - time.monotonic()

    def require_budget(self, what: str) -> None:
        if self._remaining() <= 0:
            self.fail(f"总超时 {self.timeout_s:.0f}s 已用尽，尚未完成：{what}；当前状态：{self._diag()}")

    def wait(self, predicate: Callable[[], bool], timeout_s: float, poll_ms: int = 40) -> bool:
        """在事件循环中轮询 ``predicate`` 直到为真或超时。"""
        budget = max(0.0, min(float(timeout_s), self._remaining()))
        deadline = time.monotonic() + budget
        while True:
            try:
                if predicate():
                    return True
            except Exception:  # pragma: no cover - 谓词里的属性访问异常留待上层诊断
                traceback.print_exc()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self.pump(min(poll_ms, max(1, int(remaining * 1000))))

    def wait_for(self, what: str, predicate: Callable[[], bool], timeout_s: float) -> None:
        ok = self.wait(predicate, timeout_s)
        if not ok:
            self.fail(
                f"等待「{what}」超时（上限 {float(timeout_s):.0f}s，总剩余 {max(0.0, self._remaining()):.1f}s）；"
                f"当前状态：{self._diag()}"
            )

    def shot(self, name: str, description: str) -> None:
        """抓取窗口截图（offscreen 下由 Qt 真实渲染）并记录尺寸 / 大小。"""
        w = self.window
        if w is None:
            self.fail("窗口不存在，无法截图")
        self.pump(140)
        path = FIG_DIR / name
        pixmap = w.grab()
        if pixmap.isNull():
            self.fail(f"截图 {name} 失败：QPixmap 为空")
        if not pixmap.save(str(path), "PNG"):
            self.fail(f"截图 {name} 保存失败：{path}")
        self.pump(60)
        size = path.stat().st_size if path.is_file() else 0
        entry = {
            "name": name,
            "path": _rel(path),
            "description": description,
            "width": int(pixmap.width()),
            "height": int(pixmap.height()),
            "bytes": int(size),
            "captured_at": _now_iso(),
        }
        self.shots.append(entry)
        self.check(
            f"截图 {name} 已保存（{pixmap.width()}×{pixmap.height()}，{size / 1024:.1f} KB）",
            path.is_file() and size > 10_000,
            _rel(path),
        )

    # ---- 记录快照 ---------------------------------------------------------
    @staticmethod
    def _record_brief(record: Any) -> dict[str, Any]:
        if record is None:
            return {}
        return {
            "index": record.index,
            "filename": record.filename,
            "image_path": record.image_path,
            "auto_plate": record.auto_plate,
            "final_plate": record.final_plate,
            "corrected": record.corrected,
            "changed_chars": list(record.changed_chars),
            "correction_note": record.correction_note,
            "raw_status": record.raw_status,
            "effective_status": record.effective_status,
            "status_table_label": record.status_table_label,
            "review_state": record.review_state,
            "review_label": record.review_label,
            "review_time": record.review_time,
            "region": record.region,
            "region_label": record.region_label,
            "region_supported": record.region_supported,
            "plate_type": record.plate_type,
            "format_valid": record.format_valid,
            "trust_score": record.trust_score,
            "confidence": record.confidence,
            "detection_confidence": record.detection_confidence,
            "detect_ms": record.detect_ms,
            "perspective_ms": record.perspective_ms,
            "enhancement_ms": record.enhancement_ms,
            "recognition_ms": record.recognition_ms,
            "total_ms": record.total_ms,
            "wall_ms": record.wall_ms,
            "quality_ms": record.quality_ms,
            "inference_source": record.inference_source,
            "wall_source": record.wall_source,
            "enhancement_mode": record.enhancement_mode,
            "enhancement_applied": record.enhancement_applied,
            "warnings": list(record.warnings),
            "issues": list(record.issues),
            "error": record.error,
            "recognized_at": record.recognized_at,
            "batch_id": record.batch_id,
            "saved_paths": dict(record.saved_paths),
        }

    # ---- 运行入口 ---------------------------------------------------------
    def run(self) -> bool:
        try:
            self.app = QApplication.instance() or QApplication(sys.argv[:1])
            apply_theme(self.app)
            self.window = MainWindow()
            self.window.show()
            self._ticker = QTimer()
            self._ticker.setInterval(25)
            self._ticker.timeout.connect(self._on_tick)
            self._ticker.start()
            self.pump(140)

            self.phase_startup()
            self.phase_single()
            self.phase_export_before()
            self.phase_batch()
            self.phase_recall()
            self.phase_foreign()
            self.phase_correction()
            self.phase_save()
            self.phase_export_after()
            self.phase_clear()
            # 只有「无流程中断 + 无任何 FAIL 断言」才算通过；check() 失败不抛异常，需在此汇总判定。
            self.ok = not self.failures and not self.error_text
            if not self.ok and not self.error_text:
                failed = [c["name"] for c in self.checks if not c["ok"]]
                self.error_text = f"存在 {len(failed)} 项断言失败：" + "；".join(failed[:6])
        except SmokeFailure as exc:
            self.error_text = str(exc)
            self.failures.append({"name": "流程中断", "detail": self.error_text, "time": _now_iso()})
            print(f"\n[FAIL] 流程中断：{exc}", flush=True)
        except Exception as exc:  # noqa: BLE001 - 冒烟脚本兜底：记录堆栈并写 summary
            self.error_text = f"{type(exc).__name__}: {exc}"
            tb = traceback.format_exc()
            self.failures.append({"name": "未捕获异常", "detail": self.error_text, "time": _now_iso()})
            print(f"\n[FAIL] 未捕获异常：{self.error_text}\n{tb}", flush=True)
        finally:
            self.finished_at = _now_iso()
            try:
                if self.window is not None:
                    self.window.close()
                    self.pump(400)
            except Exception:  # pragma: no cover
                traceback.print_exc()
            if self._ticker is not None:
                self._ticker.stop()
            self._write_summary()
            self._print_footer()
        return self.ok

    # =====================================================================
    # 阶段 1：启动、预载与模型预热
    # =====================================================================
    def phase_startup(self) -> None:
        w = self.window
        assert w is not None
        self.section("1. 启动与模型预热")

        self.check("窗口标题含「智能车牌识别系统」", APP_TITLE in w.windowTitle(), w.windowTitle())
        self.check("窗口已显示", w.isVisible(), f"isVisible={w.isVisible()}")
        self.check(
            "最小尺寸 = 1360×860",
            w.minimumWidth() == 1360 and w.minimumHeight() == 860,
            f"{w.minimumWidth()}×{w.minimumHeight()}",
        )
        self.check(
            "初始窗口尺寸 ≥ 1360×860",
            w.width() >= 1360 and w.height() >= 860,
            f"{w.width()}×{w.height()}",
        )
        self.timings["window_size"] = f"{w.width()}x{w.height()}"

        missing = [p.name for p in SAMPLE_PATHS if not p.is_file()]
        self.require(
            "5 张真实样本图片存在（3 张 C1 大陆 + 1 张 C4 雨雾 + 1 张 C7 港澳/外国）",
            not missing,
            f"缺失：{missing}" if missing else ", ".join(SAMPLE_FILES),
        )

        ok = w.preload_images([str(p) for p in SAMPLE_PATHS])
        self.require(
            "preload_images 载入 5 张图片",
            bool(ok) and len(w.image_paths) == 5,
            f"ok={ok} image_paths={len(w.image_paths)} status={w.status_text!r}",
        )
        self.check(
            "队列首张为 v003_c1_normal.jpg（正常亮度成功样本）",
            w.queue_index == 0 and Path(w.display_path).name == FIRST_FILE,
            f"queue_index={w.queue_index} display_path={w.display_path!r}",
        )
        self.check("左侧原图已加载", w.canvas.has_image(), f"image_info={w.image_info_label.text()!r}")
        self.check(
            "图片信息标签显示文件名与尺寸",
            FIRST_FILE in w.image_info_label.text() and "×" in w.image_info_label.text(),
            w.image_info_label.text(),
        )
        self.check(
            "预载后无历史记录、无当前结果",
            w.history_count == 0 and w.current_record is None and w.selected_index is None and w.tried_correction is False,
            f"history={w.history_count} current={w.current_record!r}",
        )
        self.check(
            "预载后状态徽章=待识别",
            w.status_badge.state == "idle" and w.status_badge.plain_text == STATUS_FULL_LABELS["idle"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "预载后「清空」可用，「保存/导出/确认」不可用",
            w.clear_btn.isEnabled()
            and not w.save_btn.isEnabled()
            and not w.export_btn.isEnabled()
            and not w.confirm_btn.isEnabled(),
            f"clear={w.clear_btn.isEnabled()} save={w.save_btn.isEnabled()} "
            f"export={w.export_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()}",
        )
        self.check(
            "预载后队列翻页可用",
            w.prev_btn.isEnabled() and w.next_btn.isEnabled(),
            f"prev={w.prev_btn.isEnabled()} next={w.next_btn.isEnabled()}",
        )
        self.check(
            "增强开关默认开启、地区提示默认「自动判断」",
            w.enhance_check.isChecked()
            and w.region_combo.currentData() == "auto"
            and w.region_combo.currentText() == "自动判断",
            f"enhance={w.enhance_check.isChecked()} region={w.region_combo.currentData()!r}/{w.region_combo.currentText()!r}",
        )
        self.check(
            "地区提示下拉项齐全（自动/大陆/香港/澳门/外国）",
            [w.region_combo.itemData(i) for i in range(w.region_combo.count())]
            == ["auto", "mainland", "hongkong", "macau", "foreign"],
            str([w.region_combo.itemData(i) for i in range(w.region_combo.count())]),
        )
        self.check(
            "预载后状态栏提示已载入 5 张",
            "已载入 5 张图片" in w.status_text and "第 1/5 张" in w.status_text,
            w.status_text,
        )
        self.check(
            "预载后页脚信息正确",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：自动判断 · 记录 0 条",
            w.footer_info_label.text(),
        )

        # ---- 等待后台预热完成（不阻塞事件循环）--------------------------
        self.require_budget("模型预热")
        ticks0 = self._ticks
        t0 = time.perf_counter()
        finished = self.wait(lambda: w.model_state in ("ready", "error"), 90.0)
        self.timings["warmup_wait_s"] = round(time.perf_counter() - t0, 2)
        self.timings["event_loop_ticks_warmup"] = self._ticks - ticks0
        if not finished:
            self.fail(f"等待模型预热超时（{self.timings['warmup_wait_s']}s）；当前状态：{self._diag()}")
        if w.model_state == "error":
            self.fail(f"模型预热失败：{w.warmup_error!r}；状态栏：{w.status_text!r}")
        self.require("模型状态=ready", w.model_state == "ready", w.model_state)
        self.timings["warmup_ms"] = round(float(w.warmup_elapsed_ms or 0.0), 1)
        self.timings["warmup_elapsed_s"] = round(float(w.warmup_elapsed_ms or 0.0) / 1000.0, 2)
        self.check("预热耗时已记录（> 0）", (w.warmup_elapsed_ms or 0) > 0, f"{w.warmup_elapsed_ms!r} ms")
        self.check(
            "预热期间事件循环持续响应（后台线程不冻结界面）",
            self.timings["event_loop_ticks_warmup"] >= 2,
            f"ticks={self.timings['event_loop_ticks_warmup']}",
        )
        self.check(
            "模型徽章=「模型就绪」",
            w.model_badge.state == "ready" and w.model_badge.plain_text == STATUS_FULL_LABELS["ready"],
            f"{w.model_badge.state!r}/{w.model_badge.plain_text!r}",
        )
        self.check(
            "就绪状态栏文案含「模型已加载」",
            "就绪" in w.status_text and "模型已加载" in w.status_text,
            w.status_text,
        )
        self.check(
            "就绪后开始/批量/导入/清空可用",
            w.start_btn.isEnabled() and w.batch_btn.isEnabled() and w.import_btn.isEnabled() and w.clear_btn.isEnabled(),
            f"start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} "
            f"import={w.import_btn.isEnabled()} clear={w.clear_btn.isEnabled()}",
        )
        self.check("就绪后「重试」按钮隐藏", not w.retry_btn.isVisible(), f"visible={w.retry_btn.isVisible()}")
        self.check("就绪后状态徽章仍为待识别", w.status_badge.state == "idle", w.status_badge.state)

        self.pump(180)
        self.shot(
            "gui_main.png",
            "启动就绪主界面：模型预热完成、5 张样本图片已预载（v003/v004/v001/v141/v251），左侧原图 + 右侧待识别结果区 + 底部历史表/状态栏",
        )

    # =====================================================================
    # 阶段 2：单张识别（v003_c1_normal.jpg：正常亮度 → success）
    # =====================================================================
    def phase_single(self) -> None:
        w = self.window
        assert w is not None
        self.section("2. 单张识别（v003_c1_normal.jpg：正常亮度 → success）")
        self.require("开始前模型就绪且空闲", w.model_state == "ready" and not w.is_busy, self._diag())

        self.require_budget("单张识别")
        ticks0 = self._ticks
        t0 = time.perf_counter()
        w.start_btn.click()  # 走真实按钮信号 → start_recognition
        # 点击后应立刻进入忙碌态（证明推理不在 UI 线程执行）
        self.require("点击「开始识别」后进入忙碌态", w.is_busy and w.busy_kind == "recognize", self._diag())
        self.check(
            "识别中徽章=「识别中…」",
            w.status_badge.state == "running" and w.status_badge.plain_text == STATUS_FULL_LABELS["running"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "识别中进度条为 0/100（%v%）",
            w.progress_bar.minimum() == 0 and w.progress_bar.maximum() == 100 and w.progress_bar.value() == 0
            and w.progress_bar.format() == "%v%",
            f"{w.progress_bar.minimum()}/{w.progress_bar.maximum()}/{w.progress_bar.value()} fmt={w.progress_bar.format()!r}",
        )
        self.check(
            "识别中按钮/号码框禁用",
            not w.start_btn.isEnabled()
            and not w.batch_btn.isEnabled()
            and not w.clear_btn.isEnabled()
            and not w.plate_edit.isEnabled()
            and not w.confirm_btn.isEnabled()
            and not w.import_btn.isEnabled(),
            f"start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} clear={w.clear_btn.isEnabled()} "
            f"edit={w.plate_edit.isEnabled()} confirm={w.confirm_btn.isEnabled()} import={w.import_btn.isEnabled()}",
        )
        self.check(
            "识别中状态栏提示正在识别该文件",
            "正在识别" in w.status_text and FIRST_FILE in w.status_text,
            w.status_text,
        )

        self.wait_for("单张识别完成", lambda: not w.is_busy, 80.0)
        self.timings["single_wall_s"] = round(time.perf_counter() - t0, 2)
        self.timings["event_loop_ticks_single"] = self._ticks - ticks0
        self.pump(160)

        self.require("单张识别后历史记录数=1", w.history_count == 1, self._diag())
        rec = self.rec0 = w.records[0]
        self.require(
            "v003 原始状态=success（正常亮度样本识别成功）",
            rec.raw_status == "success",
            f"raw_status={rec.raw_status!r} auto={rec.auto_plate!r} error={rec.error!r} "
            f"warnings={rec.warnings} issues={rec.issues}",
        )
        self.check("v003 自动识别号码 == 皖AU101K", rec.auto_plate == EXPECTED_FIRST_PLATE, f"实际={rec.auto_plate!r}")
        self.check(
            "v003 正常亮度样本无预警、无问题（自适应增强可跳过）",
            rec.warnings == [] and rec.issues == [],
            f"warnings={rec.warnings} issues={rec.issues} applied={rec.enhancement_applied!r}",
        )
        self.check(
            "最终号码=自动号码且未人工修正",
            rec.final_plate == rec.auto_plate and rec.corrected is False and rec.review_state == "none",
            f"final={rec.final_plate!r} corrected={rec.corrected} review={rec.review_state!r}",
        )
        self.check(
            "复核状态=无需复核、复核时间为空",
            rec.review_label == "无需复核" and rec.review_time == "",
            f"{rec.review_label!r}/{rec.review_time!r}",
        )
        self.check(
            "识别元信息：地区=中国大陆 / 格式合法 / 类别非空",
            rec.region == "mainland"
            and rec.region_label == "中国大陆"
            and rec.region_supported is True
            and rec.format_valid is True
            and bool(rec.plate_type),
            f"region={rec.region!r} supported={rec.region_supported} format={rec.format_valid} type={rec.plate_type!r}",
        )

        # 评分
        self.require("可信度评分存在", rec.trust_score is not None, f"trust={rec.trust_score!r}")
        self.check("可信度评分 ∈ [0,1]", 0.0 <= float(rec.trust_score) <= 1.0, str(rec.trust_score))
        self.check(
            "识别置信度 / 检测置信度 ∈ [0,1]",
            rec.confidence is not None
            and rec.detection_confidence is not None
            and 0.0 <= float(rec.confidence) <= 1.0
            and 0.0 <= float(rec.detection_confidence) <= 1.0,
            f"recog={rec.confidence!r} det={rec.detection_confidence!r}",
        )
        # 耗时（新口径：推理耗时 = 检测+透视+增强+识别；端到端耗时 = worker 实测 wall，含读图/原图质量/校验/保存）
        parts = {
            "detect": rec.detect_ms,
            "perspective": rec.perspective_ms,
            "enhance": rec.enhancement_ms,
            "recognition": rec.recognition_ms,
        }
        self.check(
            "四项分项耗时均有值且非负",
            all(v is not None and float(v) >= 0.0 for v in parts.values()),
            f"{ {k: v for k, v in parts.items()} } total={rec.total_ms!r}",
        )
        self.check(
            "推理耗时（total_ms）= 四项分项之和，且 ≥ 各分项",
            rec.total_ms is not None
            and float(rec.total_ms) > 0.0
            and abs(float(rec.total_ms) - sum(float(v) for v in parts.values())) < 0.01
            and all(float(rec.total_ms) >= float(v) for v in parts.values()),
            f"total={rec.total_ms!r} parts={parts} sum={sum(float(v) for v in parts.values()):.3f}",
        )
        self.check(
            "端到端耗时（wall_ms）有值、≥ 推理耗时（含读图/原图质量/校验/保存）",
            rec.wall_ms is not None
            and float(rec.wall_ms) > 0.0
            and float(rec.wall_ms) >= float(rec.total_ms),
            f"wall={rec.wall_ms!r} inference={rec.total_ms!r} quality={rec.quality_ms!r}",
        )
        self.check(
            "原图质量耗时（quality_ms）有值且非负（不计入推理，计入端到端）",
            rec.quality_ms is not None and float(rec.quality_ms) >= 0.0,
            f"quality={rec.quality_ms!r}",
        )
        self.check(
            "增强模式=adaptive（质量感知增强）",
            rec.enhancement_mode == "adaptive" and rec.enhance_enabled is True,
            f"mode={rec.enhancement_mode!r} enabled={rec.enhance_enabled} applied={rec.enhancement_applied!r}",
        )
        self.check(
            "识别时间已记录、错误信息为空",
            len(rec.recognized_at) >= 19 and rec.error == "",
            f"{rec.recognized_at!r} / {rec.error!r}",
        )

        # 结果区 / 画布
        self.check("当前记录即新记录，selected_index=0", w.current_record is rec and w.selected_record is rec and w.selected_index == 0, f"selected={w.selected_index!r}")
        self.check("tried_correction=False", w.tried_correction is False)
        self.check(
            "状态徽章=绿色「识别成功」",
            w.status_badge.state == "success" and w.status_badge.plain_text == STATUS_FULL_LABELS["success"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "号码框显示自动识别结果且可编辑、modified=false",
            w.plate_edit.text() == EXPECTED_FIRST_PLATE
            and w.plate_edit.isEnabled()
            and w.plate_edit.isReadOnly() is False
            and w.plate_edit.property("modified") is False,
            f"text={w.plate_edit.text()!r} enabled={w.plate_edit.isEnabled()} ro={w.plate_edit.isReadOnly()} "
            f"modified={w.plate_edit.property('modified')!r}",
        )
        self.check(
            "类别/地区/格式元信息行",
            w.meta_label.text() == f"类别：{rec.plate_type}  ·  地区：中国大陆  ·  格式校验：合法",
            w.meta_label.text(),
        )
        self.check(
            "评分条与记录一致（可信度/识别置信度/检测置信度）",
            w.trust_bar.value() is not None
            and abs(float(w.trust_bar.value()) - float(rec.trust_score)) < 1e-9
            and w.conf_bar.value() is not None
            and abs(float(w.conf_bar.value()) - float(rec.confidence)) < 1e-9
            and w.det_conf_bar.value() is not None
            and abs(float(w.det_conf_bar.value()) - float(rec.detection_confidence)) < 1e-9,
            f"bars=({w.trust_bar.value()}, {w.conf_bar.value()}, {w.det_conf_bar.value()})",
        )
        chips = w.timing_chips
        self.check(
            "耗时 chip 与记录一致（检测/透视/质量分析/增强/识别，共 5 项）",
            set(chips.keys()) == {"detect", "perspective", "quality", "enhance", "recognition"}
            and chips["detect"].value_ms() == rec.detect_ms
            and chips["perspective"].value_ms() == rec.perspective_ms
            and chips["quality"].value_ms() == rec.quality_ms
            and chips["enhance"].value_ms() == rec.enhancement_ms
            and chips["recognition"].value_ms() == rec.recognition_ms
            and all(chips[k].value_text().endswith(" ms") for k in chips),
            f"chips={ {k: v.value_ms() for k, v in chips.items()} }",
        )
        summary_text = w.timing_summary_label.text()
        self.check(
            "耗时汇总行区分「推理耗时（检测+透视+增强+识别）」与「端到端耗时（读图+原图质量+保存）」",
            summary_text.startswith("推理耗时 ")
            and "（检测+透视+增强+识别）" in summary_text
            and "端到端耗时 " in summary_text
            and "（读图+原图质量+保存）" in summary_text
            and f"{rec.total_ms:.1f} ms" in summary_text
            and f"{rec.wall_ms:.1f} ms" in summary_text,
            summary_text,
        )
        summary_tip = w.timing_summary_label.toolTip()
        self.check(
            "耗时汇总行 tooltip 给出分项拆解与端到端构成（含原图质量与保存）",
            all(k in summary_tip for k in ("推理耗时", "检测", "透视", "增强", "识别", "端到端耗时", "原图质量", "保存", "失败行仅含已执行阶段")),
            summary_tip.replace("\n", " | "),
        )
        self.check(
            "检测视图已绘制检测框/四角点",
            w.detection_view.has_detection() and w.canvas.overlay() is not None,
            f"has_detection={w.detection_view.has_detection()} overlay={w.canvas.overlay() is not None}",
        )
        overlay = w.canvas.overlay() or {}
        self.check(
            "画布叠加层含 bbox 与检测置信度标签",
            bool(overlay.get("bbox")) and "车牌" in str(overlay.get("tag") or ""),
            f"bbox={overlay.get('bbox')!r} tag={overlay.get('tag')!r}",
        )
        self.check("透视矫正车牌已显示", w.rect_view.has_image(), f"rect_info={w.rect_info_label.text()!r}")
        self.check(
            "矫正车牌信息标签为「宽×高」",
            "×" in w.rect_info_label.text() and w.rect_info_label.text() == w.rect_info_label.text().strip(),
            w.rect_info_label.text(),
        )
        self.check(
            "增强对比区已加载（左：矫正 / 右：增强）",
            w.compare_view.has_data(),
            f"has_data={w.compare_view.has_data()} has_after={w.compare_view.has_after()}",
        )
        if rec.enhancement_mode == "none" or not rec.enhance_enabled:
            self.check("未启用增强时对比区无增强图", not w.compare_view.has_after(), "after 应为占位")
        elif rec.enhancement_applied is False:
            self.check("自适应判定无需增强时对比区无增强图（占位说明）", not w.compare_view.has_after(), f"applied={rec.enhancement_applied}")
        else:
            self.check("增强图已显示（对比区右图非占位）", w.compare_view.has_after(), f"applied={rec.enhancement_applied}")
        self.check(
            "增强模式标签与记录一致",
            w.compare_mode_label.text() == f"增强模式：{rec.enhancement_mode_label}",
            f"{w.compare_mode_label.text()!r} vs {rec.enhancement_mode_label!r}",
        )
        self.check(
            "画布缩放标签与图片信息已刷新",
            w.zoom_label.text() != "—" and FIRST_FILE in w.image_info_label.text(),
            f"zoom={w.zoom_label.text()!r} info={w.image_info_label.text()!r}",
        )
        self.check(
            "成功且无预警/问题时提示条与问题区隐藏",
            not w.alert_label.isVisible() and not w.issues_label.isVisible() and not rec.warnings and not rec.issues,
            f"alert={w.alert_label.isVisible()}/{w.alert_label.text()!r} issues={w.issues_label.isVisible()}/{w.issues_label.text()!r} warnings={rec.warnings}",
        )
        self.check(
            "成功状态栏含最终号码，并按「推理 x ms · 端到端 y ms」分开口径（不再写「总耗时」）",
            w.status_text.startswith("识别成功：")
            and EXPECTED_FIRST_PLATE in w.status_text
            and "推理 " in w.status_text
            and "端到端 " in w.status_text
            and f"{rec.total_ms:.1f} ms" in w.status_text
            and f"{rec.wall_ms:.1f} ms" in w.status_text
            and "总耗时" not in w.status_text,
            w.status_text,
        )
        self.check(
            "单张完成后进度条=100%",
            w.progress_bar.maximum() == 100 and w.progress_bar.value() == 100 and w.progress_bar.format() == "%v%",
            f"{w.progress_bar.value()}/{w.progress_bar.maximum()} fmt={w.progress_bar.format()!r}",
        )
        self.check(
            "单张完成后按钮恢复可用（开始/批量/保存/导出/清空/确认/导入）",
            w.start_btn.isEnabled()
            and w.batch_btn.isEnabled()
            and w.save_btn.isEnabled()
            and w.export_btn.isEnabled()
            and w.clear_btn.isEnabled()
            and w.confirm_btn.isEnabled()
            and w.import_btn.isEnabled(),
            f"start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} save={w.save_btn.isEnabled()} "
            f"export={w.export_btn.isEnabled()} clear={w.clear_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()} import={w.import_btn.isEnabled()}",
        )
        self.check(
            "识别期间事件循环持续响应（QThread 不冻结 UI）",
            self.timings["event_loop_ticks_single"] >= 2,
            f"ticks={self.timings['event_loop_ticks_single']} wall={self.timings['single_wall_s']}s",
        )
        self.check(
            "页脚计数=记录 1 条",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：自动判断 · 记录 1 条",
            w.footer_info_label.text(),
        )

        # 历史表
        table = w.history_table
        self.check("历史表 10 列且表头正确（…评分/推理耗时/端到端耗时/时间）", table.columnCount() == len(TABLE_HEADERS) == 10, f"{table.columnCount()} 列")
        self.check(
            "历史表表头文本与 TABLE_HEADERS 一致",
            [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())] == TABLE_HEADERS,
            str([table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]),
        )
        self.require("历史表 1 行", table.rowCount() == 1, f"rowCount={table.rowCount()}")
        row_texts = [table.item(0, c).text() if table.item(0, c) else "" for c in range(10)]
        expected_row = [
            str(rec.index),
            rec.filename,
            rec.final_plate,
            rec.auto_plate,
            "成功",
            rec.plate_type,
            f"{rec.trust_score:.2f}",
            f"{rec.total_ms:.1f} ms",
            f"{rec.wall_ms:.1f} ms",
            rec.recognized_at[11:],
        ]
        self.check("历史表首行内容正确（推理耗时=总耗时列，端到端耗时单列）", row_texts == expected_row, f"实际={row_texts} 期望={expected_row}")
        row_tip = table.item(0, 8).toolTip() if table.item(0, 8) else ""
        self.check(
            "历史表端到端列 tooltip 给出构成（读图/原图质量/推理/保存）",
            "端到端" in row_tip and "原图质量" in row_tip and "保存" in row_tip,
            row_tip.replace("\n", " | ")[:240],
        )
        self.check(
            "历史表选中第 0 行",
            [i.row() for i in table.selectionModel().selectedRows()] == [0],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )
        expected_counts = {"success": 1, "warning": 0, "failed": 0, "reviewed": 0, "total": 1}
        self.check("计数统计正确", w.counts == expected_counts, f"{w.counts} vs {expected_counts}")
        self.check(
            "计数徽标文本正确（成功 1 / 待复核 0 / 失败 0 / 已复核 0）",
            w.count_labels["success"].text() == "成功 1"
            and w.count_labels["warning"].text() == "待复核 0"
            and w.count_labels["failed"].text() == "失败 0"
            and w.count_labels["reviewed"].text() == "已复核 0",
            " / ".join(f"{k}={v.text()}" for k, v in w.count_labels.items()),
        )

        self.pump(240)
        self.shot(
            "gui_result.png",
            "单张识别结果：v003_c1_normal.jpg 识别成功（皖AU101K），右侧检测框/矫正车牌/增强对比区（自适应判定无需增强→右图占位说明）/评分/耗时 + 历史表首行",
        )

    # =====================================================================
    # 阶段 3：人工修正前导出 CSV（核对「未修正」写入）
    # =====================================================================
    def phase_export_before(self) -> None:
        w = self.window
        assert w is not None
        rec0 = self.rec0
        assert rec0 is not None
        self.section("3. 修正前导出 CSV（1 条，未人工修正）")
        self.require("导出前历史记录数=1", w.history_count == 1 and w.records[0] is rec0, self._diag())

        path = SMOKE_DIR / "records_before_correction.csv"
        result = w.export_records_csv(path)
        self.require("export_records_csv 返回导出路径", result is not None, f"result={result!r} status={w.status_text!r}")
        self.check("返回路径=目标路径", Path(str(result)).resolve() == path.resolve(), f"{result!r} vs {path}")
        self.check("导出文件已生成", path.is_file() and path.stat().st_size > 0, _rel(path))
        self.check("last_export_path 已记录", w.last_export_path == str(path), w.last_export_path)
        self.check(
            "状态栏提示已导出 1 条",
            f"已导出 1 条记录" in w.status_text and "records_before_correction.csv" in w.status_text,
            w.status_text,
        )
        self.export_paths["before"] = _rel(path)

        header, rows = read_records_csv(path)
        self.check("CSV 表头与 CSV_FIELDS 完全一致", header == CSV_FIELDS, f"表头={header}")
        self.check(
            "CSV 含全部契约要求字段（23 项）",
            all(field in header for field in REQUIRED_CSV_FIELDS),
            f"缺失：{[f for f in REQUIRED_CSV_FIELDS if f not in header]}",
        )
        self.require("CSV 行数=1", len(rows) == 1, f"rows={len(rows)}")
        row = rows[0]
        self.check("CSV 行与 rec0.to_csv_row() 完全一致", row == rec0.to_csv_row(), f"差异：{ {k: (row.get(k), rec0.to_csv_row().get(k)) for k in CSV_FIELDS if row.get(k) != rec0.to_csv_row().get(k)} }")
        self.check(
            "未修正行：是否人工修正=否、状态=成功、复核状态=无需复核、复核时间空",
            row["是否人工修正"] == "否"
            and row["状态"] == "成功"
            and row["复核状态"] == "无需复核"
            and row["复核时间"] == ""
            and row["自动识别号码"] == EXPECTED_FIRST_PLATE
            and row["最终号码（人工修正后）"] == EXPECTED_FIRST_PLATE
            and row["错误信息"] == "",
            f"修正={row['是否人工修正']!r} 状态={row['状态']!r} 复核={row['复核状态']!r} 复核时间={row['复核时间']!r}",
        )

    # =====================================================================
    # 阶段 4：批量识别 5 张（v003/v004/v001 成功（v001 带画质提示）+ v141 失败 + C7 待复核）
    # =====================================================================
    def phase_batch(self) -> None:
        w = self.window
        assert w is not None
        self.section("4. 批量识别（5 张：v003/v004/v001 成功（v001 带画质提示）+ v141 失败 + C7 待复核）")
        self.require("批量开始前模型就绪且空闲", w.model_state == "ready" and not w.is_busy, self._diag())
        self.require("批量队列=5 张", len(w.image_paths) == 5 and [Path(p).name for p in w.image_paths] == SAMPLE_FILES, str(w.image_paths))

        self.require_budget("批量识别")
        ticks0 = self._ticks
        t0 = time.perf_counter()
        w.batch_btn.click()
        self.require("点击「批量识别」后进入忙碌态（batch）", w.is_busy and w.busy_kind == "batch", self._diag())
        self.check(
            "批量识别中徽章=「识别中…」",
            w.status_badge.state == "running" and w.status_badge.plain_text == STATUS_FULL_LABELS["running"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "批量进度条：0/5 且格式为 %v / %v",
            w.progress_bar.maximum() == 5 and w.progress_bar.value() == 0 and w.progress_bar.format() == "%v / %v",
            f"{w.progress_bar.value()}/{w.progress_bar.maximum()} fmt={w.progress_bar.format()!r}",
        )
        self.check(
            "批量时按钮/号码框禁用",
            not w.start_btn.isEnabled()
            and not w.batch_btn.isEnabled()
            and not w.save_btn.isEnabled()
            and not w.clear_btn.isEnabled()
            and not w.plate_edit.isEnabled()
            and not w.confirm_btn.isEnabled()
            and not w.import_btn.isEnabled(),
            f"start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} save={w.save_btn.isEnabled()} "
            f"clear={w.clear_btn.isEnabled()} edit={w.plate_edit.isEnabled()} confirm={w.confirm_btn.isEnabled()} import={w.import_btn.isEnabled()}",
        )
        self.check("批量初始状态栏含「批量识别：0/5」", "批量识别：0/5" in w.status_text, w.status_text)

        self.wait_for("批量识别完成", lambda: not w.is_busy, 110.0)
        self.timings["batch_wall_s"] = round(time.perf_counter() - t0, 2)
        self.timings["event_loop_ticks_batch"] = self._ticks - ticks0
        self.pump(220)

        bs = self.batch_summary = dict(w.batch_summary or {})
        self.batch_save_dir = w.batch_save_dir
        self.require("batch_summary 已生成", bool(bs), f"batch_summary={bs!r}")
        recs = w.records
        self.require(
            "历史记录数=6（1 单张 + 5 批量）",
            w.history_count == 6 and len(recs) == 6,
            f"history={w.history_count} status={w.status_text!r}",
        )
        self.check("单张记录保持为第 0 条", recs[0] is self.rec0, "records[0] 应为单张 v001 记录")
        for i, name in enumerate(SAMPLE_FILES):
            rec = recs[1 + i]
            self.check(
                f"批量第 {i + 1} 条对应 {name}（序号 {rec.index}）",
                rec.filename == name and Path(rec.image_path).name == name and rec.index == i + 2,
                f"filename={rec.filename!r} index={rec.index}",
            )
            self.check(
                f"批量第 {i + 1} 条绑定 batch_id 与增强/地区设置",
                rec.batch_id == bs.get("batch_id") and rec.enhance_enabled is True and rec.region_hint == "auto",
                f"batch_id={rec.batch_id!r} enhance={rec.enhance_enabled} hint={rec.region_hint!r}",
            )
            self.check(
                f"批量第 {i + 1} 条未人工修正、final==auto、耗时/评分有效",
                rec.corrected is False
                and rec.final_plate == rec.auto_plate
                and rec.recognized_at != ""
                and rec.total_ms is not None
                and float(rec.total_ms) > 0
                and rec.trust_score is not None
                and 0.0 <= float(rec.trust_score) <= 1.0,
                f"auto={rec.auto_plate!r} raw={rec.raw_status!r} total={rec.total_ms!r} trust={rec.trust_score!r}",
            )

        # 批处理汇总
        exp_raw = {k: sum(1 for r in recs[1:] if r.raw_status == k) for k in ("success", "warning", "failed")}
        self.check("batch_summary.total=5", bs.get("total") == 5, repr(bs.get("total")))
        self.check("batch_summary.processed=5", bs.get("processed") == 5, repr(bs.get("processed")))
        self.check("batch_summary.cancelled=False", bs.get("cancelled") is False, repr(bs.get("cancelled")))
        self.check(
            "batch_summary 计数与记录原始状态一致",
            all(int(bs.get(k) or 0) == exp_raw[k] for k in ("success", "warning", "failed")),
            f"summary={ {k: bs.get(k) for k in ('success', 'warning', 'failed')} } exp={exp_raw}",
        )
        self.check("batch_summary.errors 条数=失败数", len(bs.get("errors") or []) == exp_raw["failed"], f"errors={bs.get('errors')}")
        self.check("batch_summary.failed_paths 条数=失败数", len(bs.get("failed_paths") or []) == exp_raw["failed"], str(bs.get("failed_paths")))
        self.check(
            "batch_summary.paths 为 5 张原图路径",
            [Path(p).name for p in (bs.get("paths") or [])] == SAMPLE_FILES,
            str(bs.get("paths")),
        )
        self.check("batch_id 以 batch_ 开头", str(bs.get("batch_id") or "").startswith("batch_"), str(bs.get("batch_id")))
        self.check("batch_summary.save_dir=界面 batch_save_dir", str(bs.get("save_dir") or "") == self.batch_save_dir, f"{bs.get('save_dir')!r} vs {self.batch_save_dir!r}")

        # 批量耗时统计（新口径）：推理耗时 = 四项分项之和；端到端 = worker 实测 wall（含读图/原图质量/保存）
        timing = bs.get("timing") or {}
        inf_stat = timing.get("inference") or {}
        wall_stat = timing.get("wall") or {}
        batch_recs = recs[1:]
        self.check(
            "batch_summary.timing：推理/端到端统计 n=5，均值=批量记录均值，且端到端均值 > 推理均值",
            inf_stat.get("n") == 5
            and wall_stat.get("n") == 5
            and inf_stat.get("mean") is not None
            and wall_stat.get("mean") is not None
            and abs(float(inf_stat["mean"]) - sum(float(r.total_ms) for r in batch_recs) / 5.0) < 0.05
            and abs(float(wall_stat["mean"]) - sum(float(r.wall_ms) for r in batch_recs) / 5.0) < 0.05
            and float(wall_stat["mean"]) > float(inf_stat["mean"])
            and all(inf_stat.get(k) is not None for k in ("median", "p95", "max"))
            and all(wall_stat.get(k) is not None for k in ("median", "p95", "max")),
            f"inf={inf_stat} wall={wall_stat}",
        )
        comps = timing.get("components") or {}
        self.check(
            "batch_summary.timing：分项均值齐全（检测/透视/质量分析/增强/识别）",
            all(
                (comps.get(k) or {}).get("n") == 5 and (comps.get(k) or {}).get("mean") is not None
                for k in ("detect", "perspective", "quality", "enhancement", "recognition")
            ),
            f"components={ {k: (v or {}).get('mean') for k, v in comps.items()} }",
        )
        by = timing.get("by_status") or {}
        self.check(
            "batch_summary.timing.by_status：成功/待复核/失败 分组计数与推理/端到端均值齐全",
            (by.get("success") or {}).get("count") == exp_raw["success"]
            and (by.get("warning") or {}).get("count") == exp_raw["warning"]
            and (by.get("failed") or {}).get("count") == exp_raw["failed"]
            and all(
                ((by.get(k) or {}).get("inference") or {}).get("mean") is not None
                and ((by.get(k) or {}).get("wall") or {}).get("mean") is not None
                for k in ("success", "warning", "failed")
                if ((by.get(k) or {}).get("count") or 0) > 0
            ),
            f"by_status counts={ {k: (v or {}).get('count') for k, v in by.items()} }",
        )
        self.require("批量结果目录存在", bool(self.batch_save_dir) and Path(self.batch_save_dir).is_dir(), self.batch_save_dir)
        self.check(
            "批量结果目录位于 results/predictions 下",
            Path(self.batch_save_dir).resolve().is_relative_to(PREDICTIONS_DIR.resolve()),
            self.batch_save_dir,
        )
        item_dirs = sorted(p for p in Path(self.batch_save_dir).iterdir() if p.is_dir())
        self.check(
            "批量结果目录含逐张子目录（≥ 成功+待复核 数）",
            len(item_dirs) >= exp_raw["success"] + exp_raw["warning"] and len(item_dirs) >= 1,
            f"{len(item_dirs)} 个：{[p.name for p in item_dirs]}",
        )

        # 大陆样本结果：v003/v004 → success（无预警）；v001 原图偏暗 → success + 原车图「仅提示」画质预警
        for i in (0, 1):
            rec = recs[1 + i]
            expected_plate = EXPECTED_FIRST_PLATE if i == 0 else V004_EXPECTED_PLATE
            self.check(
                f"大陆样本 {rec.filename} 成功：地区=大陆 / 格式合法 / 号码={expected_plate} / 无预警",
                rec.raw_status == "success"
                and rec.region == "mainland"
                and rec.region_supported is True
                and rec.format_valid is True
                and rec.auto_plate == expected_plate
                and rec.warnings == []
                and rec.issues == [],
                f"raw={rec.raw_status!r} auto={rec.auto_plate!r} region={rec.region!r} format={rec.format_valid} warnings={rec.warnings} issues={rec.issues}",
            )
            self.check(
                f"大陆样本 {rec.filename} 复核状态=无需复核、表格状态=成功",
                rec.review_state == "none"
                and rec.review_label == "无需复核"
                and rec.review_time == ""
                and rec.status_table_label == "成功",
                f"{rec.review_state!r}/{rec.review_label!r} table={rec.status_table_label!r}",
            )
        batch_v003 = recs[1]
        self.check(
            "批量中 v003 与单张识别结果一致（同一 pipeline 确定性）",
            batch_v003.auto_plate == self.rec0.auto_plate,
            f"batch={batch_v003.auto_plate!r} single={self.rec0.auto_plate!r}",
        )

        # v001：原图偏暗（平均亮度 56.6 < 70）→ 新 validator「原车图仅提示」：仍为 success，但带画质预警；
        # GUI 以蓝色 info 提示条展示，徽章保持绿色「识别成功」、计数计入成功、复核状态仍为无需复核。
        batch_v001 = recs[3]
        self.require(
            "批量中 v001（原图偏暗）原始状态=success（原车图仅提示，不阻断自动通过）",
            batch_v001.raw_status == "success" and batch_v001.effective_status == "success",
            f"raw={batch_v001.raw_status!r} auto={batch_v001.auto_plate!r} warnings={batch_v001.warnings} issues={batch_v001.issues} error={batch_v001.error!r}",
        )
        self.check(
            "v001 自动识别=皖AM195A、地区=大陆、预警含「图像偏暗」、问题为空",
            batch_v001.auto_plate == V001_EXPECTED_PLATE
            and batch_v001.region == "mainland"
            and batch_v001.region_supported is True
            and batch_v001.format_valid is True
            and any("图像偏暗" in s for s in batch_v001.warnings)
            and batch_v001.issues == [],
            f"auto={batch_v001.auto_plate!r} region={batch_v001.region!r} format={batch_v001.format_valid} warnings={batch_v001.warnings} issues={batch_v001.issues}",
        )
        self.check(
            "v001 成功但带预警：复核状态=无需复核、表格状态=成功、有效状态=success（原车图仅提示不转待复核）",
            batch_v001.review_state == "none"
            and batch_v001.review_label == "无需复核"
            and batch_v001.corrected is False
            and batch_v001.review_time == ""
            and batch_v001.status_table_label == "成功"
            and batch_v001.effective_status == "success",
            f"review={batch_v001.review_state!r}/{batch_v001.review_label!r} table={batch_v001.status_table_label!r} effective={batch_v001.effective_status!r}",
        )

        # v141：C4 雨雾、未检测到车牌 → failed（用于失败提示、红色徽章与「失败行也能看分项计时」）
        failed = recs[4]
        self.require(
            "批量中 v141（C4 雨雾）原始状态=failed（失败记录）",
            failed.raw_status == "failed" and failed.is_failed,
            f"raw={failed.raw_status!r} auto={failed.auto_plate!r} error={failed.error!r} issues={failed.issues} warnings={failed.warnings}",
        )
        self.check(
            "v141 失败记录：自动号码为空、错误信息非空（含「未检测到车牌」）、复核状态=未通过、表格状态=失败",
            failed.auto_plate == ""
            and bool(failed.error)
            and any("未检测到车牌" in s for s in failed.issues)
            and failed.review_state == "failed"
            and failed.review_label == "未通过"
            and failed.status_table_label == "失败"
            and failed.effective_status == "failed",
            f"auto={failed.auto_plate!r} error={failed.error!r} issues={failed.issues} review={failed.review_state!r}/{failed.review_label!r} table={failed.status_table_label!r}",
        )
        self.check(
            "v141 失败记录：地区=未知；失败分项可解释——检测已执行、透视/增强/识别未执行（0 或空），推理=分项之和、端到端≥推理",
            failed.region == "unknown"
            and failed.region_label == "未知"
            and failed.detect_ms is not None
            and float(failed.detect_ms) > 0.0
            and (failed.perspective_ms is None or float(failed.perspective_ms) == 0.0)
            and (failed.enhancement_ms is None or float(failed.enhancement_ms) == 0.0)
            and (failed.recognition_ms is None or float(failed.recognition_ms) == 0.0)
            and failed.total_ms is not None
            and abs(
                float(failed.total_ms)
                - sum(float(v or 0.0) for v in (failed.detect_ms, failed.perspective_ms, failed.enhancement_ms, failed.recognition_ms))
            )
            < 0.01
            and failed.wall_ms is not None
            and float(failed.wall_ms) >= float(failed.total_ms),
            f"region={failed.region!r}/{failed.region_label!r} parts=({failed.detect_ms}, {failed.perspective_ms}, {failed.enhancement_ms}, {failed.recognition_ms}) total={failed.total_ms!r} wall={failed.wall_ms!r} error={failed.error!r}",
        )

        # C7 港澳/外国样本（「自动判断」提示下）：自动文本以中文省字开头 → 落入大陆规则，
        # 因矫正车牌画质预警呈黄色待复核；「地区不支持」需切「外国」提示重识别才会触发（见阶段 5b）。
        c7_hint = recs[5]
        self.c7_hint_index = 5
        self.c7_auto_hint = c7_hint.auto_plate
        self.require(
            "C7（自动判断）原始状态=warning（黄色待复核）",
            c7_hint.raw_status == "warning",
            f"raw_status={c7_hint.raw_status!r} auto={c7_hint.auto_plate!r} error={c7_hint.error!r} warnings={c7_hint.warnings} issues={c7_hint.issues}",
        )
        self.require("C7（自动判断）自动识别号码非空", bool(c7_hint.auto_plate), f"auto={c7_hint.auto_plate!r}")
        c7_mainland_ok = (
            c7_hint.region == "mainland"
            and c7_hint.region_label == "中国大陆"
            and c7_hint.region_supported is True
            and c7_hint.issues == []
            and bool(c7_hint.warnings)
            and any(
                ("画质" in s) or ("格式" in s) or ("置信" in s) or ("可信度" in s) or ("字符集" in s) or ("检测框" in s)
                for s in c7_hint.warnings
            )
        )
        c7_blocked_ok = (
            c7_hint.region_supported is False
            and bool(c7_hint.issues)
            and any("地区不支持" in s for s in c7_hint.issues)
            and bool(c7_hint.warnings or c7_hint.issues)
        )
        self.check(
            "C7（自动判断）待复核原因可解释：大陆规则（地区=中国大陆、问题为空、含画质/格式/置信度类预警）或地区不支持（region_supported=False、issues 含地区不支持）",
            c7_mainland_ok or c7_blocked_ok,
            f"auto={c7_hint.auto_plate!r} region={c7_hint.region!r} type={c7_hint.plate_type!r} format={c7_hint.format_valid} "
            f"supported={c7_hint.region_supported} issues={c7_hint.issues} warnings={c7_hint.warnings}",
        )
        self.check(
            "C7（自动判断）表格/复核状态=待复核、未人工修正",
            c7_hint.status_table_label == "待复核"
            and c7_hint.review_state == "pending"
            and c7_hint.review_label == "待复核"
            and c7_hint.corrected is False
            and c7_hint.review_time == "",
            f"table={c7_hint.status_table_label!r} review={c7_hint.review_state!r}/{c7_hint.review_label!r} corrected={c7_hint.corrected}",
        )
        self.check(
            "C7（自动判断）可信度评分有效",
            c7_hint.trust_score is not None and 0.0 <= float(c7_hint.trust_score) <= 1.0,
            f"trust={c7_hint.trust_score!r}",
        )
        self.check("C7（自动判断）已落盘 saved_paths 非空（批处理逐张落盘）", bool(c7_hint.saved_paths), str(c7_hint.saved_paths))

        # 批量结束后的界面状态：当前记录=最后一条 C7（自动判断 → 画质预警黄灯）
        self.check("批量结束后当前记录=最后一条（C7）", w.current_record is c7_hint and w.selected_index == 5, f"current={getattr(w.current_record, 'filename', None)!r} selected={w.selected_index!r}")
        self.check(
            "批量结束后徽章=黄色「待人工复核」",
            w.status_badge.state == "warning" and w.status_badge.plain_text == STATUS_FULL_LABELS["warning"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "批量结束后提示条=待人工复核文案",
            w.alert_label.isVisible() and w.alert_label.text().startswith("待人工复核："),
            f"visible={w.alert_label.isVisible()} text={w.alert_label.text()!r}",
        )
        self.check(
            "C7（自动判断）问题区与 issues 一致：无地区不支持时隐藏；带地区不支持时显示对应文案",
            (not w.issues_label.isVisible() and c7_hint.issues == [])
            or (w.issues_label.isVisible() and all(s in w.issues_label.text() for s in c7_hint.issues)),
            f"visible={w.issues_label.isVisible()} text={w.issues_label.text()!r} issues={c7_hint.issues}",
        )
        self.check(
            "C7 号码框显示自动识别结果且未修改",
            w.plate_edit.text() == c7_hint.auto_plate
            and w.plate_edit.isEnabled()
            and w.plate_edit.property("modified") is False,
            f"text={w.plate_edit.text()!r} modified={w.plate_edit.property('modified')!r}",
        )
        self.check(
            "C7 可确认修正/保存/导出，且批量已结束可再次识别",
            w.confirm_btn.isEnabled()
            and w.save_btn.isEnabled()
            and w.export_btn.isEnabled()
            and w.start_btn.isEnabled()
            and w.batch_btn.isEnabled()
            and w.clear_btn.isEnabled(),
            f"confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()} export={w.export_btn.isEnabled()} "
            f"start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} clear={w.clear_btn.isEnabled()}",
        )
        self.check("批量结束后进度条=5/5", w.progress_bar.maximum() == 5 and w.progress_bar.value() == 5, f"{w.progress_bar.value()}/{w.progress_bar.maximum()}")
        self.check(
            "批量结束状态栏=批量完成汇总（含推理均值/端到端均值；保存路径移到 tooltip）",
            w.status_text.startswith("批量完成：共 5 张")
            and f"成功 {exp_raw['success']}" in w.status_text
            and f"待复核 {exp_raw['warning']}" in w.status_text
            and f"失败 {exp_raw['failed']}" in w.status_text
            and "推理均值" in w.status_text
            and "端到端均值" in w.status_text
            and "已保存至" not in w.status_text,
            w.status_text,
        )
        bt = w.status_label.toolTip()
        self.check(
            "批量完成 tooltip：推理/端到端 均值·中位·P95 + 分项均值 + 按状态 + 保存目录 + 错误",
            all(
                k in bt
                for k in (
                    "推理耗时（检测+透视+增强+识别）",
                    "端到端耗时（读图+原图质量+保存）",
                    "中位",
                    "P95",
                    "分项均值（ms）",
                    "检测 ",
                    "透视 ",
                    "质量分析 ",
                    "增强 ",
                    "识别 ",
                    "按状态：",
                    "成功 3 张",
                    "待复核 1 张",
                    "失败 1 张",
                    "保存目录：",
                    self.batch_save_dir,
                    "错误：",
                )
            ),
            bt.replace("\n", " | ")[:1200],
        )
        self.check(
            "批量期间事件循环持续响应",
            self.timings["event_loop_ticks_batch"] >= 2,
            f"ticks={self.timings['event_loop_ticks_batch']} wall={self.timings['batch_wall_s']}s",
        )

        # 历史表 6 行
        table = w.history_table
        self.require("历史表 6 行", table.rowCount() == 6, f"rowCount={table.rowCount()}")
        table_ok = True
        table_diff: list[str] = []
        for i, rec in enumerate(recs):
            expected = [
                str(rec.index),
                rec.filename,
                rec.final_plate or "—",
                rec.auto_plate or "—",
                rec.status_table_label,
                rec.plate_type or "—",
                f"{rec.trust_score:.2f}" if rec.trust_score is not None else "—",
                f"{rec.total_ms:.1f} ms" if rec.total_ms is not None else "—",
                f"{rec.wall_ms:.1f} ms" if rec.wall_ms is not None else "—",
                rec.recognized_at[11:],
            ]
            actual = [table.item(i, c).text() if table.item(i, c) else "" for c in range(10)]
            if actual != expected:
                table_ok = False
                table_diff.append(f"row{i}: {actual} != {expected}")
        self.check("历史表 6 行内容与记录逐列一致（推理/端到端分列，含 C7 行=待复核）", table_ok, "；".join(table_diff))
        self.check(
            "历史表选中第 5 行（C7）",
            [i.row() for i in table.selectionModel().selectedRows()] == [5],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )
        self.check("C7（自动判断）行状态列=待复核", table.item(5, 4).text() == "待复核", table.item(5, 4).text())
        self.check("v141 失败行状态列=失败", table.item(4, 4).text() == "失败", table.item(4, 4).text())
        self.check("v001 成功行状态列=成功（原车图画质仅提示，不转待复核）", table.item(3, 4).text() == "成功", table.item(3, 4).text())
        self.check(
            "v141 失败行仍显示推理/端到端耗时（失败也能看分项；端到端 ≥ 推理且含原图质量；推理=四项分项之和，不再把失败 wall 当推理）",
            table.item(4, 7).text() not in ("", "—")
            and table.item(4, 8).text() not in ("", "—")
            and recs[4].total_ms is not None
            and recs[4].wall_ms is not None
            and float(recs[4].wall_ms) >= float(recs[4].total_ms)
            and float(recs[4].wall_ms) - float(recs[4].total_ms) < 60.0
            and recs[4].quality_ms is not None
            and abs(
                float(recs[4].total_ms)
                - sum(float(v) for v in (recs[4].detect_ms, recs[4].perspective_ms, recs[4].enhancement_ms, recs[4].recognition_ms))
            )
            < 0.01
            and table.item(4, 7).text() == f"{recs[4].total_ms:.1f} ms"
            and table.item(4, 8).text() == f"{recs[4].wall_ms:.1f} ms",
            f"total={recs[4].total_ms!r} wall={recs[4].wall_ms!r} row=({table.item(4, 7).text()!r}, {table.item(4, 8).text()!r}) "
            f"parts=({recs[4].detect_ms}, {recs[4].perspective_ms}, {recs[4].enhancement_ms}, {recs[4].recognition_ms})",
        )

        all_counts = count_records(recs)
        self.check("计数统计=全部 6 条记录", w.counts == all_counts, f"{w.counts} vs {all_counts}")
        self.check(
            "计数徽标文本与统计一致",
            w.count_labels["success"].text() == f"成功 {all_counts['success']}"
            and w.count_labels["warning"].text() == f"待复核 {all_counts['warning']}"
            and w.count_labels["failed"].text() == f"失败 {all_counts['failed']}"
            and w.count_labels["reviewed"].text() == "已复核 0",
            " / ".join(f"{k}={v.text()}" for k, v in w.count_labels.items()),
        )
        self.check(
            "页脚计数=记录 6 条",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：自动判断 · 记录 6 条",
            w.footer_info_label.text(),
        )

        self.pump(260)
        self.shot(
            "gui_batch.png",
            "批量识别完成：5 张队列全部入历史表（v003/v004 成功、v001 成功带画质提示、v141 失败、C7 待复核），第 6 条 C7 呈黄色「待人工复核」并显示待复核预警与增强对比（右图=增强后），进度 5/5；历史表分列「推理耗时 / 端到端耗时」，状态栏含推理/端到端均值",
        )

    # =====================================================================
    # 阶段 5：历史回看（点击表格行）
    # =====================================================================
    def phase_recall(self) -> None:
        w = self.window
        assert w is not None
        self.section("5. 历史记录回看（点击历史表）")
        recs = w.records
        self.require("回看前历史记录数=6", len(recs) == 6, f"len={len(recs)}")
        rec0 = recs[0]
        table = w.history_table

        # ---- 点击第 1 行 → 回到单张 v003 成功结果 -------------------------
        table.selectRow(0)
        self.pump(120)
        self.require(
            "点击第 1 行后选中记录=第 0 条（v003 单张记录）",
            w.selected_index == 0 and w.current_record is rec0 and w.selected_record is rec0,
            f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r}",
        )
        self.check(
            "回看第 1 条：徽章恢复绿色「识别成功」",
            w.status_badge.state == "success" and w.status_badge.plain_text == STATUS_FULL_LABELS["success"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "回看第 1 条：号码框恢复为 皖AM195A、modified=false",
            w.plate_edit.text() == EXPECTED_FIRST_PLATE and w.plate_edit.property("modified") is False,
            f"text={w.plate_edit.text()!r} modified={w.plate_edit.property('modified')!r}",
        )
        self.check(
            "回看第 1 条：提示条与问题区隐藏",
            not w.alert_label.isVisible() and not w.issues_label.isVisible(),
            f"alert={w.alert_label.isVisible()} issues={w.issues_label.isVisible()}",
        )
        self.check(
            "回看第 1 条：检测/矫正/对比视图与画布叠加层恢复",
            w.detection_view.has_detection()
            and w.rect_view.has_image()
            and w.compare_view.has_data()
            and w.canvas.overlay() is not None
            and w.canvas.has_image(),
            f"det={w.detection_view.has_detection()} rect={w.rect_view.has_image()} cmp={w.compare_view.has_data()} "
            f"overlay={w.canvas.overlay() is not None} canvas={w.canvas.has_image()}",
        )
        self.check(
            "回看第 1 条：状态栏含「回看第 1 条」与识别成功摘要（推理/端到端分开口径）",
            w.status_text.startswith("回看第 1 条：")
            and EXPECTED_FIRST_PLATE in w.status_text
            and "识别成功" in w.status_text
            and "推理 " in w.status_text
            and "端到端 " in w.status_text
            and f"{rec0.total_ms:.1f} ms" in w.status_text
            and f"{rec0.wall_ms:.1f} ms" in w.status_text
            and "总耗时" not in w.status_text,
            w.status_text,
        )
        self.check(
            "回看第 1 条：结果卡恢复 推理/端到端 汇总行、历史表端到端列=记录 wall",
            f"{rec0.total_ms:.1f} ms" in w.timing_summary_label.text()
            and f"{rec0.wall_ms:.1f} ms" in w.timing_summary_label.text()
            and table.item(0, 8).text() == f"{rec0.wall_ms:.1f} ms",
            f"summary={w.timing_summary_label.text()!r} col8={table.item(0, 8).text()!r}",
        )
        self.check("回看第 1 条：tried_correction 重置为 False", w.tried_correction is False)
        self.check(
            "回看第 1 条：历史表选中第 0 行",
            [i.row() for i in table.selectionModel().selectedRows()] == [0],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )

        # ---- 点击 v001 行 → 成功 + 原车图「仅提示」（蓝 info 提示条，绿色徽章不变） ----
        v001_row = next(i for i, r in enumerate(recs) if r.filename == V001_FILE)
        table.selectRow(v001_row)
        self.pump(140)
        v001_rec = recs[v001_row]
        self.require(
            "点击 v001 行后选中 v001 记录",
            w.selected_index == v001_row and w.current_record is v001_rec,
            f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r}",
        )
        self.check(
            "回看 v001：绿色「识别成功」徽章（原车图画质仅提示，不改成功状态）",
            w.status_badge.state == "success" and w.status_badge.plain_text == STATUS_FULL_LABELS["success"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "回看 v001：提示条为蓝色 info「提示：<warnings>」（含「图像偏暗」）、问题区隐藏",
            w.alert_label.isVisible()
            and w.alert_label.text() == "提示：" + "；".join(v001_rec.warnings)
            and any("图像偏暗" in s for s in v001_rec.warnings)
            and not w.issues_label.isVisible(),
            f"alert={w.alert_label.text()!r} issues_visible={w.issues_label.isVisible()} warnings={v001_rec.warnings}",
        )
        self.check(
            "回看 v001：号码框=皖AM195A、状态栏=回看第 N 条 + 识别成功 + 推理/端到端（不写「总耗时」）",
            w.plate_edit.text() == V001_EXPECTED_PLATE
            and w.status_text.startswith(f"回看第 {v001_row + 1} 条：")
            and V001_EXPECTED_PLATE in w.status_text
            and "识别成功" in w.status_text
            and "推理 " in w.status_text
            and "端到端 " in w.status_text
            and f"{v001_rec.total_ms:.1f} ms" in w.status_text
            and f"{v001_rec.wall_ms:.1f} ms" in w.status_text
            and "总耗时" not in w.status_text,
            f"edit={w.plate_edit.text()!r} status={w.status_text!r}",
        )
        self.check(
            "回看 v001：历史表选中 v001 行",
            [i.row() for i in table.selectionModel().selectedRows()] == [v001_row],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )

        # ---- 若批处理中出现失败记录：回看并截 gui_failed.png --------------
        failed_rows = [i for i, r in enumerate(recs) if r.is_failed]
        if failed_rows:
            fi = self.failed_index = failed_rows[0]
            frec = recs[fi]
            table.selectRow(fi)
            self.pump(140)
            self.require(
                f"点击第 {fi + 1} 行后选中失败记录",
                w.selected_index == fi and w.current_record is frec,
                f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r}",
            )
            self.check(
                "失败记录回看：红色「识别失败」徽章",
                w.status_badge.state == "failed" and w.status_badge.plain_text == STATUS_FULL_LABELS["failed"],
                f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
            )
            self.check(
                "失败记录回看：提示条显示识别失败与错误信息",
                w.alert_label.isVisible()
                and w.alert_label.text().startswith("识别失败：")
                and (frec.error[:12] in w.alert_label.text() if frec.error else True),
                f"alert={w.alert_label.text()!r} error={frec.error!r}",
            )
            self.check(
                "失败记录回看：问题区隐藏",
                not w.issues_label.isVisible(),
                f"issues={w.issues_label.text()!r}",
            )
            self.check(
                "失败记录回看：号码框为空、确认/保存禁用",
                w.plate_edit.text() == ""
                and not w.confirm_btn.isEnabled()
                and not w.save_btn.isEnabled(),
                f"text={w.plate_edit.text()!r} confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()}",
            )
            self.check(
                "失败记录回看：状态栏含「回看第 N 条：识别失败」",
                w.status_text.startswith(f"回看第 {frec.index} 条：识别失败"),
                w.status_text,
            )
            self.shot(
                "gui_failed.png",
                f"识别失败状态：{frec.filename} 红色失败徽章、错误提示与历史表「失败」行（批处理中真实出现的失败记录）",
            )
            self.note(f"批处理出现失败记录：{frec.filename} —— {frec.error!r}")
        else:
            self.note("批处理 5 张均未出现 failed 记录，未生成 gui_failed.png。")

        # ---- 点击第 6 行 → C7 黄色待复核 -----------------------------------
        table.selectRow(5)
        self.pump(140)
        c7 = recs[5]
        self.require(
            "点击第 6 行后选中 C7 记录",
            w.selected_index == 5 and w.current_record is c7 and w.selected_record is c7,
            f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r}",
        )
        self.check(
            "回看 C7：黄色「待人工复核」徽章恢复",
            w.status_badge.state == "warning" and w.status_badge.plain_text == STATUS_FULL_LABELS["warning"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "回看 C7：提示条恢复待人工复核文案",
            w.alert_label.isVisible() and w.alert_label.text().startswith("待人工复核："),
            f"visible={w.alert_label.isVisible()} text={w.alert_label.text()!r}",
        )
        self.check(
            "回看 C7（自动判断）：问题区与 issues 一致、预警与 issues 均与记录一致（至少一项待复核原因）",
            (
                (not w.issues_label.isVisible() and c7.issues == [])
                or (w.issues_label.isVisible() and all(s in w.issues_label.text() for s in c7.issues))
            )
            and bool(c7.warnings or c7.issues)
            and (c7.region == "mainland" or c7.region_supported is False),
            f"visible={w.issues_label.isVisible()} issues={c7.issues} warnings={c7.warnings} region={c7.region!r}",
        )
        self.check(
            "回看 C7（自动判断）：号码框=自动识别号码、modified=false",
            w.plate_edit.text() == c7.auto_plate and w.plate_edit.property("modified") is False,
            f"text={w.plate_edit.text()!r} modified={w.plate_edit.property('modified')!r}",
        )
        self.check("回看 C7：tried_correction=False", w.tried_correction is False)
        self.check(
            "回看 C7：状态栏含「回看第 6 条」与「待人工复核」",
            w.status_text.startswith("回看第 6 条：") and "待人工复核" in w.status_text and c7.auto_plate in w.status_text,
            w.status_text,
        )
        self.check(
            "回看 C7：历史表选中第 5 行",
            [i.row() for i in table.selectionModel().selectedRows()] == [5],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )
        self.check(
            "回看 C7：确认/保存按钮可用、历史表无变化",
            w.confirm_btn.isEnabled() and w.save_btn.isEnabled() and w.history_count == 6,
            f"confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()} history={w.history_count}",
        )

    # =====================================================================
    # 阶段 5b：地区提示=「外国」→ 对 C7 真实重识别 → 黄色待复核 + 地区不支持
    # =====================================================================
    def phase_foreign(self) -> None:
        w = self.window
        assert w is not None
        self.section("5b. 地区提示=「外国」→ 重识别 C7（港澳/外国）→ 地区不支持待复核")
        self.require("切换地区提示前模型就绪且空闲", w.model_state == "ready" and not w.is_busy, self._diag())
        recs = w.records
        self.require("切换前历史记录数=6", len(recs) == 6, f"len={len(recs)}")
        c7_hint = recs[5]

        # 1) 切换地区提示下拉为「外国」（不自动重识别）
        idx = w.region_combo.findData("foreign")
        if idx < 0:
            idx = w.region_combo.findText("外国")
        self.require(
            "地区提示下拉含「外国」",
            idx >= 0,
            f"idx={idx} items={[w.region_combo.itemText(i) for i in range(w.region_combo.count())]}",
        )
        w.region_combo.setCurrentIndex(idx)
        self.pump(160)
        self.check(
            "地区提示已切换为「外国」",
            w.region_combo.currentData() == "foreign" and w.region_combo.currentText() == "外国",
            f"data={w.region_combo.currentData()!r} text={w.region_combo.currentText()!r}",
        )
        self.check(
            "切换地区提示仅对下一次识别生效：状态栏提示、已有记录/当前结果不变",
            "地区提示已设为「外国」" in w.status_text
            and "下一次识别" in w.status_text
            and w.history_count == 6
            and w.records[5] is c7_hint
            and w.current_record is c7_hint
            and w.selected_index == 5,
            f"status={w.status_text!r} history={w.history_count} current={getattr(w.current_record, 'filename', None)!r} selected={w.selected_index!r}",
        )
        self.check(
            "页脚地区提示=外国、记录 6 条",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：外国 · 记录 6 条",
            w.footer_info_label.text(),
        )
        self.check(
            "当前队列图片仍为 C7（索引 4）；识别可用，确认/保存仍针对当前待复核 C7 记录可用",
            Path(w.display_path).name == C7_FILE
            and w.queue_index == 4
            and w.start_btn.isEnabled()
            and w.confirm_btn.isEnabled()
            and w.save_btn.isEnabled()
            and w.current_record is c7_hint,
            f"display={w.display_path!r} queue={w.queue_index!r} start={w.start_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()}",
        )

        # 2) 点击「开始识别」：对当前队列图片 C7 在「外国」提示下重识别
        self.require_budget("外国提示重识别")
        ticks0 = self._ticks
        t0 = time.perf_counter()
        w.start_btn.click()
        self.require("点击「开始识别」后进入忙碌态（recognize）", w.is_busy and w.busy_kind == "recognize", self._diag())
        self.check(
            "外国提示重识别中：开始/确认/保存/导出/清空/批量/地区 禁用",
            not w.start_btn.isEnabled()
            and not w.confirm_btn.isEnabled()
            and not w.save_btn.isEnabled()
            and not w.export_btn.isEnabled()
            and not w.clear_btn.isEnabled()
            and not w.batch_btn.isEnabled()
            and not w.region_combo.isEnabled(),
            f"start={w.start_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()} "
            f"export={w.export_btn.isEnabled()} clear={w.clear_btn.isEnabled()} batch={w.batch_btn.isEnabled()} "
            f"region={w.region_combo.isEnabled()}",
        )
        self.check(
            "重识别中徽章=「识别中…」",
            w.status_badge.state == "running" and w.status_badge.plain_text == STATUS_FULL_LABELS["running"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.wait_for("外国提示重识别完成", lambda: not w.is_busy, 80.0)
        self.timings["foreign_wall_s"] = round(time.perf_counter() - t0, 2)
        self.timings["event_loop_ticks_foreign"] = self._ticks - ticks0
        self.pump(180)
        self.check(
            "外国提示重识别期间主线程未冻结（QTimer 心跳 ≥ 2 次）",
            self._ticks - ticks0 >= 2,
            f"ticks={self._ticks - ticks0}",
        )

        recs = w.records
        self.require("历史记录累加到 7 条（1 单张 + 5 批量 + 1 外国提示重识别）", len(recs) == 7, f"len={len(recs)}")
        frec = recs[6]
        self.foreign_index = 6
        self.c7_auto = frec.auto_plate
        self.timings["foreign_record_elapsed_ms"] = frec.total_ms
        # 保存前（未带落盘重跑）的 C7 外国提示记录计时，供文档 §9.4 与保存后数值区分
        self.c7_foreign_inference_ms = frec.total_ms
        self.c7_foreign_wall_ms = frec.wall_ms

        self.require(
            "C7（外国提示）重识别自动号码非空",
            bool(frec.auto_plate),
            f"auto={frec.auto_plate!r} error={frec.error!r}",
        )
        self.check(
            "C7（外国提示）自动号码非空（同一张图同一模型；允许模型在提示切换后出现个别字符抖动差异）",
            bool(frec.auto_plate),
            f"foreign_auto={frec.auto_plate!r} hint_auto={self.c7_auto_hint!r} equal={frec.auto_plate == self.c7_auto_hint}",
        )
        self.check(
            "C7（外国提示）为第 7 条记录：序号 7、文件名=原文件、batch_id 为空（单张重识别）",
            frec.index == 7 and frec.filename == c7_hint.filename and frec.batch_id == "",
            f"index={frec.index} file={frec.filename!r} batch_id={frec.batch_id!r}",
        )
        self.check(
            "C7（外国提示）自动结果=warning（黄色待人工复核，非 failed/success）",
            frec.raw_status == "warning" and not frec.is_failed and frec.effective_status == "warning",
            f"raw_status={frec.raw_status!r} effective={frec.effective_status!r} auto={frec.auto_plate!r} warnings={frec.warnings} issues={frec.issues}",
        )
        self.check(
            "C7（外国提示）地区=外国、不受支持、类别=外国车牌、格式校验不合法",
            frec.region == "foreign"
            and frec.region_label == "外国"
            and frec.region_supported is False
            and frec.plate_type == "外国车牌"
            and frec.format_valid is False,
            f"region={frec.region!r} label={frec.region_label!r} supported={frec.region_supported} type={frec.plate_type!r} format={frec.format_valid}",
        )
        self.check(
            "C7（外国提示）issues 含「地区不支持：外国车牌」（地区提示真实生效）",
            any("地区不支持" in s and "外国车牌" in s for s in frec.issues),
            f"issues={frec.issues} warnings={frec.warnings}",
        )
        self.check(
            "C7（外国提示）记录为待复核：failed=False、corrected=False、review_state=pending、review_time 为空",
            not frec.is_failed
            and frec.corrected is False
            and frec.review_state == "pending"
            and frec.review_label == "待复核"
            and frec.review_time == "",
            f"failed={frec.is_failed} corrected={frec.corrected} review={frec.review_state!r}/{frec.review_label!r} review_time={frec.review_time!r}",
        )
        self.check(
            "C7（外国提示）有效状态=warning（地区不支持按预警类处理，不强制 failed）",
            frec.effective_status == "warning",
            f"effective={frec.effective_status!r} raw={frec.raw_status!r}",
        )
        self.check(
            "C7（外国提示）可信度/置信度/耗时字段齐全",
            frec.trust_score is not None
            and 0.0 <= float(frec.trust_score) <= 1.0
            and frec.confidence is not None
            and 0.0 <= float(frec.confidence) <= 1.0
            and frec.detection_confidence is not None
            and frec.total_ms is not None
            and float(frec.total_ms) > 0.0
            and frec.recognition_ms is not None,
            f"trust={frec.trust_score!r} conf={frec.confidence!r} det_conf={frec.detection_confidence!r} total={frec.total_ms!r} rec={frec.recognition_ms!r}",
        )
        self.check(
            "C7（外国提示）记录 region_hint=foreign、saved_paths 暂为空（尚未保存）、saved_dir 为空",
            frec.region_hint == "foreign" and frec.saved_paths == {} and w.saved_dir == "",
            f"region_hint={frec.region_hint!r} saved_paths={frec.saved_paths!r} saved_dir={w.saved_dir!r}",
        )
        self.check(
            "C7（外国提示）为当前选中记录：current=第 7 条、selected_index=6、display_path=C7",
            w.current_record is frec and w.selected_index == 6 and Path(w.display_path).name == C7_FILE,
            f"current={getattr(w.current_record, 'filename', None)!r} selected={w.selected_index!r} display={w.display_path!r}",
        )
        self.check(
            "C7（外国提示）状态徽章=「待人工复核」、提示条=预警文案（画质/字符集，自动号码见号码框与状态栏）",
            w.status_badge.state == "warning"
            and w.status_badge.plain_text == STATUS_FULL_LABELS["warning"]
            and w.alert_label.isVisible()
            and w.alert_label.text() == "待人工复核：" + "；".join(frec.warnings),
            f"badge={w.status_badge.state!r}/{w.status_badge.plain_text!r} alert={w.alert_label.text()!r} warnings={frec.warnings}",
        )
        self.check(
            "C7（外国提示）问题区可见且含「地区不支持：外国车牌」（与预警分开显示）",
            w.issues_label.isVisible()
            and w.issues_label.text() == "问题：" + "；".join(frec.issues)
            and "地区不支持" in w.issues_label.text()
            and "外国车牌" in w.issues_label.text()
            and "地区不支持" not in w.alert_label.text(),
            f"visible={w.issues_label.isVisible()} text={w.issues_label.text()!r} alert={w.alert_label.text()!r}",
        )
        self.check(
            "C7（外国提示）号码框=自动识别号码、modified=false、确认按钮可用（可进入人工修正）",
            w.plate_edit.text() == frec.auto_plate
            and w.plate_edit.property("modified") is False
            and w.confirm_btn.isEnabled(),
            f"edit={w.plate_edit.text()!r} modified={w.plate_edit.property('modified')!r} confirm={w.confirm_btn.isEnabled()}",
        )
        self.check(
            "C7（外国提示）元信息=类别：外国车牌 · 地区：外国 · 格式校验：不合法",
            w.meta_label.text() == "类别：外国车牌  ·  地区：外国  ·  格式校验：不合法",
            w.meta_label.text(),
        )
        self.check(
            "C7（外国提示）状态栏=待人工复核文案（含自动号码/外国/推理/端到端，不写「总耗时」）",
            w.status_text.startswith("待人工复核：")
            and frec.auto_plate in w.status_text
            and "外国" in w.status_text
            and "推理 " in w.status_text
            and "端到端 " in w.status_text
            and f"{frec.total_ms:.1f} ms" in w.status_text
            and f"{frec.wall_ms:.1f} ms" in w.status_text
            and "总耗时" not in w.status_text,
            w.status_text,
        )
        if w.history_table.rowCount() == 7:
            self.check(
                "历史表第 7 行（序号 7）：最终号码=自动识别、状态=待复核，且选中第 7 行（索引 6）",
                w.history_table.item(6, 2).text() == frec.auto_plate
                and w.history_table.item(6, 4).text() == "待复核"
                and [i.row() for i in w.history_table.selectionModel().selectedRows()] == [6],
                f"col2={w.history_table.item(6, 2).text()!r} col4={w.history_table.item(6, 4).text()!r} "
                f"sel={[i.row() for i in w.history_table.selectionModel().selectedRows()]}",
            )
        else:
            self.fail(f"历史表应有 7 行，实际 {w.history_table.rowCount()} 行")
        exp_counts = {"success": 4, "warning": 2, "failed": 1, "reviewed": 0, "total": 7}
        self.check(
            "计数：成功 4（单张 v003 + 批量 v003/v004/v001）、待复核 2（C7 自动 + C7 外国提示）、失败 1（v141）、已复核 0、共 7",
            w.counts == exp_counts
            and w.count_labels["success"].text() == "成功 4"
            and w.count_labels["warning"].text() == "待复核 2"
            and w.count_labels["failed"].text() == "失败 1"
            and w.count_labels["reviewed"].text() == "已复核 0",
            f"counts={w.counts} labels={ {k: v.text() for k, v in w.count_labels.items()} }",
        )
        self.check(
            "外国提示重识别进度条=100%（%v%）",
            w.progress_bar.value() == w.progress_bar.maximum() and w.progress_bar.format() == "%v%",
            f"value={w.progress_bar.value()} max={w.progress_bar.maximum()} fmt={w.progress_bar.format()!r}",
        )
        self.check(
            "C7（外国提示）后按钮恢复：start/confirm/save/export/clear/batch/region 均可用",
            w.start_btn.isEnabled()
            and w.confirm_btn.isEnabled()
            and w.save_btn.isEnabled()
            and w.export_btn.isEnabled()
            and w.clear_btn.isEnabled()
            and w.batch_btn.isEnabled()
            and w.region_combo.isEnabled(),
            f"start={w.start_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()} save={w.save_btn.isEnabled()} "
            f"export={w.export_btn.isEnabled()} clear={w.clear_btn.isEnabled()} batch={w.batch_btn.isEnabled()} "
            f"region={w.region_combo.isEnabled()}",
        )
        self.check(
            "页脚：增强：自适应 · 地区提示：外国 · 记录 7 条",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：外国 · 记录 7 条",
            w.footer_info_label.text(),
        )
        self.shot(
            "gui_c7_foreign_pending.png",
            "C7 在地区提示=「外国」下重识别：黄色待人工复核、问题区「地区不支持：外国车牌」（尚未人工修正；修正后见 gui_correction.png）",
        )
        self.note(
            f"外国提示重识别：auto={frec.auto_plate!r} region={frec.region!r} type={frec.plate_type!r} "
            f"issues={frec.issues} warnings={frec.warnings}"
        )

    # =====================================================================
    # 阶段 6：人工修正 C7 车牌并确认复核
    # =====================================================================
    def phase_correction(self) -> None:
        w = self.window
        assert w is not None
        self.section("6. 人工修正与复核（C7 港澳/外国车牌）")
        recs = w.records
        c7 = recs[6]
        self.c7_auto = auto_before = c7.auto_plate
        target = C7_FIRST_TARGET
        if c7.auto_plate == target:
            target = C7_FALLBACK_TARGET
            self.note(
                f"C7 自动识别恰为 {C7_FIRST_TARGET}，改用人造差异号码 {target} 验证修正流程"
                "（仅用于界面冒烟，不代表真实识别结果）。"
            )
        self.c7_target = target
        self.require(
            "修正前 C7 为待复核、未修正",
            c7.raw_status == "warning" and c7.review_state == "pending" and c7.corrected is False,
            f"raw={c7.raw_status!r} review={c7.review_state!r} corrected={c7.corrected}",
        )
        self.require("修正前历史记录数=7", w.history_count == 7, f"history={w.history_count}")

        # 1) 在号码框输入修正值（未确认）
        w.plate_edit.setText(target)
        self.pump(90)
        self.check(
            "编辑号码后 modified=true",
            w.plate_edit.property("modified") is True,
            f"property={w.plate_edit.property('modified')!r} text={w.plate_edit.text()!r}",
        )
        self.check(
            "修改未确认前：记录不变、tried_correction 仍为 False",
            c7.final_plate == auto_before
            and c7.corrected is False
            and c7.review_state == "pending"
            and c7.review_label == "待复核"
            and w.tried_correction is False,
            f"final={c7.final_plate!r} corrected={c7.corrected} review={c7.review_state!r} tried={w.tried_correction}",
        )
        self.check(
            "修改未确认前：历史表第 7 行与状态徽章尚未变化",
            w.history_table.item(6, 2).text() == auto_before
            and w.history_table.item(6, 4).text() == "待复核"
            and w.status_badge.state == "warning",
            f"col2={w.history_table.item(6, 2).text()!r} col4={w.history_table.item(6, 4).text()!r} badge={w.status_badge.state!r}",
        )

        # 2) 点击「确认修正」
        info = w.confirm_correction()
        self.pump(120)
        self.require("confirm_correction 返回修正信息 dict", isinstance(info, dict) and bool(info), repr(info))
        self.check(
            "修正信息：corrected=True、changed_chars 非空、note 含修改说明",
            bool(info.get("corrected"))
            and isinstance(info.get("changed_chars"), list)
            and len(info.get("changed_chars") or []) >= 1
            and "人工修正" in str(info.get("note") or ""),
            json.dumps(info, ensure_ascii=False, default=str),
        )
        self.require(
            f"最终号码=人工修正值 {target}",
            c7.final_plate == target,
            f"final={c7.final_plate!r} auto={c7.auto_plate!r}",
        )
        self.check("自动识别号码保持不变", c7.auto_plate == auto_before, f"auto={c7.auto_plate!r} before={auto_before!r}")
        self.check(
            "修正标记：corrected=True、changed_chars 非空、correction_note 含前后号码",
            c7.corrected is True
            and len(c7.changed_chars) >= 1
            and bool(c7.correction_note)
            and auto_before in c7.correction_note
            and target in c7.correction_note,
            f"changed={c7.changed_chars} note={c7.correction_note!r}",
        )
        self.check(
            "复核状态=reviewed / 已复核；有效状态=reviewed",
            c7.review_state == "reviewed"
            and c7.review_label == "已复核"
            and c7.effective_status == "reviewed"
            and c7.is_reviewed is True
            and c7.is_failed is False,
            f"review={c7.review_state!r}/{c7.review_label!r} effective={c7.effective_status!r}",
        )
        self.check(
            "复核时间已记录（ISO 8601 含 T 与时区偏移）",
            "T" in c7.review_time and len(c7.review_time) >= 19 and ("+" in c7.review_time[10:] or c7.review_time.endswith("Z")),
            c7.review_time,
        )
        self.check("tried_correction=True", w.tried_correction is True)
        self.check(
            "状态徽章=「已复核」",
            w.status_badge.state == "reviewed" and w.status_badge.plain_text == STATUS_FULL_LABELS["reviewed"],
            f"{w.status_badge.state!r}/{w.status_badge.plain_text!r}",
        )
        self.check(
            "提示条=已人工复核文案（含修正说明与「最终号码以人工确认为准」）",
            w.alert_label.isVisible()
            and w.alert_label.text().startswith("已人工复核 · ")
            and "→" in w.alert_label.text()
            and target in w.alert_label.text()
            and "最终号码以人工确认为准" in w.alert_label.text(),
            w.alert_label.text(),
        )
        self.check(
            "问题区仍保留「地区不支持」提示",
            w.issues_label.isVisible() and "地区不支持" in w.issues_label.text(),
            f"visible={w.issues_label.isVisible()} text={w.issues_label.text()!r}",
        )
        self.check(
            "号码框显示最终号码且 modified=false",
            w.plate_edit.text() == target and w.plate_edit.property("modified") is False,
            f"text={w.plate_edit.text()!r} modified={w.plate_edit.property('modified')!r}",
        )
        self.check(
            "状态栏=「已确认修正：自动 → 人工 · 状态：已复核」",
            w.status_text.startswith("已确认修正：")
            and auto_before in w.status_text
            and "→" in w.status_text
            and target in w.status_text
            and "已复核" in w.status_text,
            w.status_text,
        )

        # 3) 历史表 / 计数同步
        table = w.history_table
        self.check(
            "历史表第 7 行：最终号码列=修正值、原始识别列=自动号码、状态列=已复核",
            table.item(6, 2).text() == target
            and table.item(6, 3).text() == auto_before
            and table.item(6, 4).text() == "已复核",
            f"col2={table.item(6, 2).text()!r} col3={table.item(6, 3).text()!r} col4={table.item(6, 4).text()!r}",
        )
        self.check(
            "历史表仍选中第 7 行（C7 外国提示记录）",
            [i.row() for i in table.selectionModel().selectedRows()] == [6],
            str([i.row() for i in table.selectionModel().selectedRows()]),
        )
        exp_counts = count_records(recs)
        self.check(
            "计数：已复核 1、待复核 1（C7 自动仍待复核）、失败 1、成功 4、总数 7",
            exp_counts["reviewed"] == 1
            and exp_counts["warning"] == 1
            and exp_counts["failed"] == 1
            and exp_counts["success"] == 4
            and exp_counts["total"] == 7
            and w.counts == exp_counts,
            f"counts={w.counts} exp={exp_counts}",
        )
        self.check(
            "计数徽标更新为「已复核 1 / 待复核 1 / 失败 1 / 成功 4」",
            w.count_labels["reviewed"].text() == "已复核 1"
            and w.count_labels["warning"].text() == "待复核 1"
            and w.count_labels["failed"].text() == "失败 1"
            and w.count_labels["success"].text() == "成功 4",
            f"{w.count_labels['reviewed'].text()} / {w.count_labels['warning'].text()} / {w.count_labels['failed'].text()} / {w.count_labels['success'].text()}",
        )
        self.check(
            "当前选中与 current_record 仍为 C7（外国提示重识别记录）",
            w.selected_index == 6 and w.current_record is c7,
            f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r}",
        )
        self.check(
            "修正后「保存结果」可用",
            w.save_btn.isEnabled(),
            f"save={w.save_btn.isEnabled()} status={w.status_text!r}",
        )

        self.pump(240)
        self.shot(
            "gui_correction.png",
            f"人工复核闭环：C7 在「外国」提示下自动识别 {auto_before} → 人工修正为 {target}，徽章变「已复核」，问题区保留「地区不支持」，提示条/历史表/计数同步更新",
        )

    # =====================================================================
    # 阶段 7：保存结果（record.json + 图像文件；异步新目录 + 同步更新既有目录）
    # =====================================================================
    def phase_save(self) -> None:
        w = self.window
        assert w is not None
        self.section("7. 保存结果（C7 外国提示记录异步新落盘 + C7 自动判断记录同步更新 record.json）")
        self.require("保存前模型就绪且空闲", w.model_state == "ready" and not w.is_busy, self._diag())
        self.require("保存前历史记录数=7", w.history_count == 7, f"history={w.history_count}")
        recs = w.records
        c7 = recs[6]  # C7 外国提示重识别记录（已复核，尚无落盘目录）
        c7_hint = recs[5]  # C7 自动判断记录（待复核，已随批量落盘）
        self.require(
            "当前记录=C7 外国提示记录（已复核、saved_paths 为空）",
            w.current_record is c7 and c7.is_reviewed and c7.saved_paths == {},
            f"current={getattr(w.current_record, 'filename', None)!r} saved_paths={c7.saved_paths!r}",
        )
        self.require(
            "C7 自动判断记录（第 6 条）已有批量落盘目录且待复核",
            bool(c7_hint.saved_paths) and c7_hint.review_state == "pending",
            f"saved_paths={c7_hint.saved_paths!r} review={c7_hint.review_state!r}",
        )

        # ---------- 7a) 当前记录（C7 外国提示）无既有落盘目录 → 后台异步保存 ----------
        self.require("当前记录尚无既有落盘目录（saved_dir 为空）", w.saved_dir == "", f"saved_dir={w.saved_dir!r}")
        self.require_budget("保存结果")
        t0 = time.perf_counter()
        w.save_btn.click()

        self.save_mode = "async"
        self.check(
            "无既有落盘目录：进入后台保存忙碌态（busy_kind=save）",
            w.is_busy and w.busy_kind == "save",
            self._diag(),
        )
        self.check(
            "保存中进度条为忙碌指示（0/0）",
            w.progress_bar.minimum() == 0 and w.progress_bar.maximum() == 0,
            f"{w.progress_bar.minimum()}/{w.progress_bar.maximum()}",
        )
        self.check(
            "保存中按钮禁用（开始/保存/清空/导出/批量/地区）",
            not w.start_btn.isEnabled()
            and not w.save_btn.isEnabled()
            and not w.clear_btn.isEnabled()
            and not w.export_btn.isEnabled()
            and not w.batch_btn.isEnabled()
            and not w.region_combo.isEnabled(),
            f"start={w.start_btn.isEnabled()} save={w.save_btn.isEnabled()} clear={w.clear_btn.isEnabled()} "
            f"export={w.export_btn.isEnabled()} batch={w.batch_btn.isEnabled()} region={w.region_combo.isEnabled()}",
        )
        self.check("保存中状态栏提示正在落盘", "正在保存结果并落盘" in w.status_text, w.status_text)
        self.wait_for("后台保存完成", lambda: not w.is_busy, 70.0)
        self.pump(160)
        self.timings["save_wall_s"] = round(time.perf_counter() - t0, 2)

        foreign_dir = self.foreign_saved_dir = self.final_saved_dir = w.saved_dir
        self.require(
            "异步保存完成且无错误",
            not w.is_busy and w.last_save_error == "",
            f"busy={w.is_busy}/{w.busy_kind!r} last_save_error={w.last_save_error!r} status={w.status_text!r}",
        )
        self.require(
            "saved_dir 指向已存在的结果目录",
            bool(foreign_dir) and Path(foreign_dir).is_dir(),
            f"saved_dir={foreign_dir!r} status={w.status_text!r}",
        )
        self.check(
            "保存状态栏含「结果已保存」与「N 个图像文件 + record.json」",
            "结果已保存" in w.status_text
            and "个图像文件 + record.json" in w.status_text
            and "record.json" in w.status_text,
            w.status_text,
        )
        self.check(
            "异步保存目录为独立 single_* 目录（位于 results/predictions 下，与批量目录不同）",
            Path(foreign_dir).name.startswith("single_")
            and Path(foreign_dir).resolve().is_relative_to(PREDICTIONS_DIR.resolve())
            and Path(foreign_dir).resolve() != Path(self.batch_save_dir).resolve(),
            f"foreign_dir={foreign_dir!r} batch_dir={self.batch_save_dir!r}",
        )

        # record.json 与 C7 外国提示记录一致
        sidecar = Path(foreign_dir) / "record.json"
        self.require("record.json 已写入结果目录", sidecar.is_file(), f"missing {sidecar}; status={w.status_text!r}")
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        self.check(
            "record.json 关键字段与 C7 外国提示记录一致（自动=重识别号码、最终=修正值、已复核）",
            payload.get("auto_plate") == c7.auto_plate
            and payload.get("final_plate") == self.c7_target
            and payload.get("corrected") is True
            and payload.get("review_state") == "reviewed"
            and payload.get("review_label") == "已复核"
            and payload.get("review_time") == c7.review_time
            and payload.get("changed_chars") == c7.changed_chars
            and payload.get("correction_note") == c7.correction_note,
            json.dumps(payload, ensure_ascii=False)[:700],
        )
        self.check(
            "record.json 的 csv_row 与重新导出应写入的行一致",
            payload.get("csv_row") == c7.to_csv_row(),
            f"csv_row keys={list((payload.get('csv_row') or {}).keys())[:5]}…",
        )
        self.check(
            "record.json 含 saved_at / saved_paths / batch_id（单张记录 batch_id 为空）",
            bool(payload.get("saved_at"))
            and isinstance(payload.get("saved_paths"), dict)
            and bool(payload.get("saved_paths"))
            and payload.get("saved_paths") == c7.saved_paths
            and payload.get("batch_id") == c7.batch_id == "",
            f"saved_at={payload.get('saved_at')!r} saved_paths={list((payload.get('saved_paths') or {}).keys())} batch_id={payload.get('batch_id')!r}",
        )

        names = sorted(p.name for p in Path(foreign_dir).iterdir() if p.is_file())
        self.timings["saved_files"] = names
        self.check(
            "结果目录含核心图像：original / rectified_plate / cropped_plate / enhancement_compare",
            {"original.jpg", "rectified_plate.jpg", "cropped_plate.jpg", "enhancement_compare.jpg"} <= set(names),
            str(names),
        )
        self.check("结果目录含 result_meta.json（pipeline 元数据）", "result_meta.json" in names, str(names))
        self.check("结果目录含 record.json（人工复核记录）", "record.json" in names, str(names))
        self.check("结果目录含 3 个以上图像文件", len([n for n in names if n.endswith(".jpg")]) >= 3, str(names))
        self.check(
            "C7 外国提示记录 saved_paths 指向的文件均存在",
            bool(c7.saved_paths) and all(Path(p).is_file() for p in c7.saved_paths.values()),
            str({k: (Path(v).is_file(), v) for k, v in c7.saved_paths.items()}),
        )
        self.check(
            "异步保存后：按钮恢复、进度条 100%、当前仍为第 7 条、历史 7 条",
            w.start_btn.isEnabled()
            and w.save_btn.isEnabled()
            and w.export_btn.isEnabled()
            and w.clear_btn.isEnabled()
            and w.progress_bar.maximum() == 100
            and w.progress_bar.value() == 100
            and w.current_record is c7
            and w.selected_index == 6
            and w.history_count == 7,
            f"start={w.start_btn.isEnabled()} save={w.save_btn.isEnabled()} export={w.export_btn.isEnabled()} "
            f"clear={w.clear_btn.isEnabled()} progress={w.progress_bar.value()}/{w.progress_bar.maximum()} "
            f"current={getattr(w.current_record, 'filename', None)!r} selected={w.selected_index!r} history={w.history_count}",
        )

        # ---------- 7b) 回看 C7 自动判断记录（已有批量子目录）→ 同步更新 record.json ----------
        self.require_budget("同步更新既有落盘目录")
        w.history_table.selectRow(5)
        self.pump(160)
        self.require(
            "选中第 6 行（C7 自动判断记录，待复核）",
            w.selected_index == 5 and w.current_record is c7_hint and c7_hint.review_state == "pending",
            f"selected={w.selected_index!r} current={getattr(w.current_record, 'filename', None)!r} review={c7_hint.review_state!r}",
        )
        sync_dir = w.saved_dir
        self.check(
            "C7 自动判断记录的 saved_dir=批量目录下的该张子目录（含 C7 文件名）",
            bool(sync_dir)
            and Path(sync_dir).resolve().parent == Path(self.batch_save_dir).resolve()
            and "v251" in Path(sync_dir).name.lower(),
            f"saved_dir={sync_dir!r} batch_dir={self.batch_save_dir!r}",
        )
        self.check(
            "同步更新前该子目录尚无 record.json（批处理只落盘图像与 meta）",
            not (Path(sync_dir) / "record.json").exists(),
            f"sync_dir={sync_dir!r} files={sorted(p.name for p in Path(sync_dir).iterdir())}",
        )

        t0 = time.perf_counter()
        w.save_btn.click()
        self.pump(160)
        self.sync_saved_dir = w.saved_dir
        self.timings["save_sync_wall_s"] = round(time.perf_counter() - t0, 2)

        self.check(
            "已有落盘目录：同步写入 record.json（不进入忙碌态，状态栏含「已更新 record.json 修正记录」）",
            not w.is_busy
            and "已更新 record.json 修正记录" in w.status_text
            and "结果已保存" in w.status_text
            and Path(self.sync_saved_dir).resolve() == Path(sync_dir).resolve(),
            f"busy={w.is_busy}/{w.busy_kind!r} status={w.status_text!r} saved_dir={w.saved_dir!r}",
        )
        self.require(
            "同步保存无错误、未新增记录",
            w.last_save_error == "" and w.history_count == 7 and w.current_record is c7_hint,
            f"last_save_error={w.last_save_error!r} history={w.history_count} current={getattr(w.current_record, 'filename', None)!r}",
        )

        h_sidecar = Path(sync_dir) / "record.json"
        self.require("C7 自动判断记录的 record.json 已写入其批量子目录", h_sidecar.is_file(), f"missing {h_sidecar}")
        h_payload = json.loads(h_sidecar.read_text(encoding="utf-8"))
        self.timings["sync_sidecar"] = _rel(h_sidecar)
        self.check(
            "C7 自动判断记录 record.json 为未修正/待复核（auto=final=自动识别号码、review_time 为空、batch_id 归属批量）",
            h_payload.get("auto_plate") == c7_hint.auto_plate
            and h_payload.get("final_plate") == c7_hint.auto_plate
            and h_payload.get("corrected") is False
            and h_payload.get("review_state") == "pending"
            and h_payload.get("review_label") == "待复核"
            and h_payload.get("review_time") == ""
            and h_payload.get("batch_id") == c7_hint.batch_id,
            json.dumps(
                {k: h_payload.get(k) for k in ("auto_plate", "final_plate", "corrected", "review_state", "review_label", "review_time", "batch_id")},
                ensure_ascii=False,
            ),
        )
        self.check(
            "C7 自动判断记录 record.json 的 csv_row 与当前记录一致（未修正行）",
            h_payload.get("csv_row") == c7_hint.to_csv_row(),
            f"csv_row 状态列={((h_payload.get('csv_row') or {}).get('状态'))!r}",
        )
        self.check(
            "C7 自动判断记录 record.json 保留 batch 落盘的 saved_paths 与 saved_at",
            h_payload.get("saved_paths") == c7_hint.saved_paths and bool(h_payload.get("saved_at")),
            f"saved_paths={list((h_payload.get('saved_paths') or {}).keys())} saved_at={h_payload.get('saved_at')!r}",
        )
        all_sidecars = sorted(p for p in Path(self.batch_save_dir).glob("*/record.json"))
        self.check(
            "同步更新后批量目录下恰好 1 份 record.json（仅回看保存的那张）",
            len(all_sidecars) == 1 and all_sidecars[0].resolve() == h_sidecar.resolve(),
            f"record.json 列表={[_rel(p) for p in all_sidecars]}",
        )
        self.check(
            "同步更新后：历史仍 7 条、当前=C7 自动判断记录、选中第 6 行、徽章=待复核、saved_dir=该子目录",
            w.history_count == 7
            and w.current_record is c7_hint
            and w.selected_index == 5
            and w.status_badge.state == "warning"
            and [i.row() for i in w.history_table.selectionModel().selectedRows()] == [5]
            and Path(w.saved_dir).resolve() == Path(sync_dir).resolve(),
            f"history={w.history_count} current={getattr(w.current_record, 'filename', None)!r} selected={w.selected_index!r} "
            f"badge={w.status_badge.state!r} sel={[i.row() for i in w.history_table.selectionModel().selectedRows()]} saved_dir={w.saved_dir!r}",
        )
        self.note(
            f"保存方式：C7 外国提示记录 → 后台异步落盘（独立 single_* 目录 {_rel(foreign_dir)}，文件 {names}）；"
            f"C7 自动判断记录 → 复用批量子目录同步更新（{_rel(h_sidecar)}）"
        )

    # =====================================================================
    # 阶段 8：导出 CSV（修正后 7 条 + 默认路径）
    # =====================================================================
    def _assert_csv_matches_records(self, path: Path, label: str) -> list[dict[str, str]]:
        w = self.window
        assert w is not None
        header, rows = read_records_csv(path)
        self.check(f"{label}：表头与 CSV_FIELDS 完全一致", header == CSV_FIELDS, f"表头={header}")
        self.check(
            f"{label}：含全部契约要求字段（23 项）",
            all(field in header for field in REQUIRED_CSV_FIELDS),
            f"缺失：{[f for f in REQUIRED_CSV_FIELDS if f not in header]}",
        )
        self.require(f"{label}：行数=历史记录数 {len(w.records)}", len(rows) == len(w.records), f"rows={len(rows)} records={len(w.records)}")
        diffs: list[str] = []
        for i, rec in enumerate(w.records):
            expected = rec.to_csv_row()
            if rows[i] != expected:
                diffs.append(
                    f"row{i}: " + str({k: (rows[i].get(k), expected.get(k)) for k in CSV_FIELDS if rows[i].get(k) != expected.get(k)})
                )
        self.check(f"{label}：每行与 HistoryRecord.to_csv_row() 完全一致（UTF-8 BOM + 26 列）", not diffs, "；".join(diffs[:3]))
        return rows

    def phase_export_after(self) -> None:
        w = self.window
        assert w is not None
        self.section("8. 修正后导出 CSV（7 条）+ 默认路径 results/gui_records.csv")
        recs = w.records
        self.require("导出前历史记录数=7", w.history_count == 7, f"history={w.history_count}")

        path = SMOKE_DIR / "records.csv"
        result = w.export_records_csv(path)
        self.require("export_records_csv 返回路径", result is not None, f"result={result!r} status={w.status_text!r}")
        self.check("返回路径=目标路径", Path(str(result)).resolve() == path.resolve(), f"{result!r} vs {path}")
        self.check("last_export_path 更新", w.last_export_path == str(path), w.last_export_path)
        self.check(
            "状态栏提示已导出 7 条",
            "已导出 7 条记录" in w.status_text and "records.csv" in w.status_text,
            w.status_text,
        )
        self.export_paths["after"] = _rel(path)
        rows = self._assert_csv_matches_records(path, "修正后 CSV")

        # 关键行语义（不依赖 to_row 自洽）
        c7 = recs[6]
        row6 = rows[6]
        self.check(
            "第 7 行 C7（外国提示重识别 + 人工修正）：自动=重识别号码、最终=人工修正值、是否修正=是、状态=已复核",
            row6["序号"] == "7"
            and row6["文件名"] == C7_FILE
            and row6["自动识别号码"] == c7.auto_plate
            and row6["最终号码（人工修正后）"] == self.c7_target
            and row6["是否人工修正"] == "是"
            and row6["状态"] == "已复核"
            and row6["复核状态"] == "已复核"
            and row6["复核时间"] == c7.review_time
            and row6["复核时间"] != ""
            and row6["错误信息"] == "",
            json.dumps(
                {k: row6[k] for k in ("序号", "自动识别号码", "最终号码（人工修正后）", "是否人工修正", "状态", "复核状态", "复核时间")},
                ensure_ascii=False,
            ),
        )
        self.check(
            "第 7 行 C7 地区/类别/问题信息（地区=外国、类别=外国车牌、问题含「地区不支持：外国车牌」）",
            row6["地区"] == "外国"
            and row6["车牌类别"] == "外国车牌"
            and "地区不支持：外国车牌" in row6["问题信息"],
            f"地区={row6['地区']!r} 类别={row6['车牌类别']!r} 问题={row6['问题信息']!r}",
        )

        row4 = rows[4]
        self.check(
            "CSV 计时口径：失败行（v141）推理耗时=四项分项之和、端到端 ≥ 推理、原图质量耗时非空（失败不把 wall 当推理）",
            abs(
                float(row4["总耗时ms"])
                - sum(float(row4[k]) for k in ("检测耗时ms", "透视耗时ms", "增强耗时ms", "识别耗时ms"))
            )
            <= 0.25
            and float(row4["总耗时ms"]) > 0.0
            and float(row4["端到端耗时ms"]) >= float(row4["总耗时ms"])
            and row4["原图质量耗时ms"] != ""
            and row4["错误信息"] != "",
            json.dumps(
                {k: row4[k] for k in ("总耗时ms", "端到端耗时ms", "原图质量耗时ms", "检测耗时ms", "透视耗时ms", "增强耗时ms", "识别耗时ms", "错误信息")},
                ensure_ascii=False,
            ),
        )
        self.check(
            "CSV 计时口径：第 7 行 C7（人工修正 + 异步保存重跑）端到端 ≥ 推理、原图质量非空、与记录 wall/inference 一致",
            float(row6["端到端耗时ms"]) >= float(row6["总耗时ms"])
            and row6["原图质量耗时ms"] != ""
            and abs(float(row6["端到端耗时ms"]) - float(c7.wall_ms)) <= 0.11
            and abs(float(row6["总耗时ms"]) - float(c7.total_ms)) <= 0.11,
            json.dumps({k: row6[k] for k in ("总耗时ms", "端到端耗时ms", "原图质量耗时ms")}, ensure_ascii=False)
            + f" | rec: inference={c7.total_ms!r} wall={c7.wall_ms!r}",
        )

        c7_hint = recs[5]
        row5 = rows[5]
        self.check(
            "第 6 行 C7（自动判断、待复核、未修正）：自动=最终=自动号码、是否修正=否、状态=待复核、地区=中国大陆、问题信息为空",
            row5["序号"] == "6"
            and row5["文件名"] == C7_FILE
            and row5["自动识别号码"] == c7_hint.auto_plate == self.c7_auto_hint
            and row5["最终号码（人工修正后）"] == c7_hint.auto_plate
            and row5["是否人工修正"] == "否"
            and row5["状态"] == "待复核"
            and row5["复核状态"] == "待复核"
            and row5["复核时间"] == ""
            and (
                (row5["地区"] == "中国大陆" and row5["问题信息"] == "" and row5["预警信息"] != "")
                or (row5["地区"] in ("外国", "香港", "澳门") and "地区不支持" in row5["问题信息"])
            )
            and row5["错误信息"] == "",
            json.dumps(
                {k: row5[k] for k in ("序号", "自动识别号码", "最终号码（人工修正后）", "是否人工修正", "状态", "复核状态", "地区", "预警信息", "问题信息")},
                ensure_ascii=False,
            ),
        )

        row0 = rows[0]
        self.check(
            "第 1 行（单张 v003）：未修正、成功、复核状态=无需复核",
            row0["序号"] == "1"
            and row0["文件名"] == FIRST_FILE
            and row0["自动识别号码"] == EXPECTED_FIRST_PLATE
            and row0["最终号码（人工修正后）"] == EXPECTED_FIRST_PLATE
            and row0["是否人工修正"] == "否"
            and row0["状态"] == "成功"
            and row0["复核状态"] == "无需复核"
            and row0["复核时间"] == ""
            and row0["问题信息"] == "",
            json.dumps(
                {k: row0[k] for k in ("序号", "文件名", "自动识别号码", "最终号码（人工修正后）", "是否人工修正", "状态", "复核状态")},
                ensure_ascii=False,
            ),
        )
        self.check(
            "CSV 计时口径：第 1 行（单张 v003）推理>0、端到端 ≥ 推理、原图质量非空、推理=四项分项之和",
            float(row0["总耗时ms"]) > 0.0
            and float(row0["端到端耗时ms"]) >= float(row0["总耗时ms"])
            and row0["原图质量耗时ms"] != ""
            and abs(
                float(row0["总耗时ms"])
                - sum(float(row0[k]) for k in ("检测耗时ms", "透视耗时ms", "增强耗时ms", "识别耗时ms"))
            )
            <= 0.25,
            json.dumps({k: row0[k] for k in ("总耗时ms", "端到端耗时ms", "原图质量耗时ms")}, ensure_ascii=False),
        )
        for i, rec in enumerate(recs[1:], start=1):
            if rec.is_reviewed:
                self.check(
                    f"第 {i + 1} 行（人工复核记录 {rec.filename}）：状态=已复核、复核状态=已复核、是否修正=是、最终=修正值",
                    rows[i]["状态"] == "已复核"
                    and rows[i]["复核状态"] == "已复核"
                    and rows[i]["是否人工修正"] == "是"
                    and rows[i]["最终号码（人工修正后）"] == self.c7_target
                    and rows[i]["复核时间"] != ""
                    and rows[i]["错误信息"] == "",
                    f"状态={rows[i]['状态']!r} 复核={rows[i]['复核状态']!r} 修正={rows[i]['是否人工修正']!r} 最终={rows[i]['最终号码（人工修正后）']!r}",
                )
            elif rec.raw_status == "failed":
                self.check(
                    f"第 {i + 1} 行（失败记录 {rec.filename}）：状态=失败、错误信息非空、是否修正=否",
                    rows[i]["状态"] == "失败"
                    and rows[i]["错误信息"] != ""
                    and rows[i]["是否人工修正"] == "否"
                    and rows[i]["复核状态"] == "未通过",
                    f"状态={rows[i]['状态']!r} 错误={rows[i]['错误信息']!r} 复核={rows[i]['复核状态']!r}",
                )
            elif rec.raw_status == "warning":
                self.check(
                    f"第 {i + 1} 行（待复核记录 {rec.filename}）：状态=待复核、复核状态=待复核",
                    rows[i]["状态"] == "待复核" and rows[i]["复核状态"] == "待复核",
                    f"状态={rows[i]['状态']!r} 复核={rows[i]['复核状态']!r}",
                )
            else:
                self.check(
                    f"第 {i + 1} 行（成功记录 {rec.filename}）：状态=成功、复核状态=无需复核",
                    rows[i]["状态"] == "成功" and rows[i]["复核状态"] == "无需复核",
                    f"状态={rows[i]['状态']!r} 复核={rows[i]['复核状态']!r}",
                )

        # 默认路径导出（results/gui_records.csv）
        before_count = len(w.records)
        default_result = w.export_records_csv(DEFAULT_CSV_PATH)
        self.require("默认路径导出返回路径", default_result is not None, f"result={default_result!r} status={w.status_text!r}")
        self.check(
            "默认导出路径=results/gui_records.csv",
            Path(str(default_result)).resolve() == DEFAULT_CSV_PATH.resolve() and DEFAULT_CSV_PATH.is_file(),
            f"{default_result!r} vs {DEFAULT_CSV_PATH}",
        )
        self.check("last_export_path=默认路径", w.last_export_path == str(DEFAULT_CSV_PATH), w.last_export_path)
        self.check(
            "状态栏提示已导出 7 条到默认路径",
            "已导出 7 条记录" in w.status_text and "gui_records.csv" in w.status_text,
            w.status_text,
        )
        self.export_paths["default"] = _rel(DEFAULT_CSV_PATH)
        default_rows = self._assert_csv_matches_records(DEFAULT_CSV_PATH, "默认 CSV")
        self.check("默认 CSV 与 records.csv 内容一致", default_rows == rows, "两份 CSV 应逐行一致")
        self.check("导出不改变历史记录", w.history_count == before_count == 7, f"{w.history_count}/{before_count}")

    # =====================================================================
    # 阶段 9：清空
    # =====================================================================
    def phase_clear(self) -> None:
        w = self.window
        assert w is not None
        self.section("9. 清空（记录 / 结果 / 队列 / 进度）")

        # 清空前快照（供 summary 记录）
        self.records_info = [self._record_brief(r) for r in w.records]
        self.counts_before_clear = dict(w.counts)
        self.status_before_clear = w.status_text

        self.require_budget("清空")
        w.clear_btn.click()
        self.pump(180)

        self.check("清空后历史记录数=0", w.history_count == 0 and w.records == [], f"history={w.history_count}")
        self.check("清空后无当前/选中记录", w.current_record is None and w.selected_record is None and w.selected_index is None, self._diag())
        self.check("清空后 tried_correction=False", w.tried_correction is False)
        self.check("清空后队列为空、画布回到占位", w.image_paths == [] and w.queue_index == -1 and w.display_path == "" and not w.canvas.has_image() and w.canvas.overlay() is None, f"queue={w.image_paths} idx={w.queue_index} canvas={w.canvas.has_image()}")
        self.check("清空后图片信息=未选择图片、缩放=—", w.image_info_label.text() == "未选择图片" and w.zoom_label.text() == "—", f"{w.image_info_label.text()!r}/{w.zoom_label.text()!r}")
        self.check(
            "清空后结果区复位（徽章待识别、号码框空、评分/耗时/视图清空）",
            w.status_badge.state == "idle"
            and w.status_badge.plain_text == STATUS_FULL_LABELS["idle"]
            and w.plate_edit.text() == ""
            and w.plate_edit.property("modified") is False
            and w.meta_label.text() == "类别：—  ·  地区：—  ·  格式校验：—"
            and w.trust_bar.value() is None
            and w.conf_bar.value() is None
            and w.det_conf_bar.value() is None
            and all(c.value_ms() is None for c in w.timing_chips.values())
            and set(w.timing_chips.keys()) == {"detect", "perspective", "quality", "enhance", "recognition"}
            and w.timing_summary_label.text() == "推理耗时 —（检测+透视+增强+识别）　·　端到端耗时 —（读图+原图质量+保存）"
            and w.compare_mode_label.text() == "增强模式：—"
            and w.rect_info_label.text() == "—"
            and not w.detection_view.has_detection()
            and not w.rect_view.has_image()
            and not w.compare_view.has_data(),
            f"badge={w.status_badge.state!r} edit={w.plate_edit.text()!r} meta={w.meta_label.text()!r} "
            f"trust={w.trust_bar.value()!r} cmp={w.compare_mode_label.text()!r}",
        )
        self.check("清空后提示条/问题区隐藏", not w.alert_label.isVisible() and not w.issues_label.isVisible(), f"alert={w.alert_label.isVisible()} issues={w.issues_label.isVisible()}")
        self.check("清空后历史表 0 行", w.history_table.rowCount() == 0, f"rowCount={w.history_table.rowCount()}")
        self.check("清空后计数全 0", w.counts == {"success": 0, "warning": 0, "failed": 0, "reviewed": 0, "total": 0}, str(w.counts))
        self.check(
            "清空后计数徽标全 0",
            w.count_labels["success"].text() == "成功 0"
            and w.count_labels["warning"].text() == "待复核 0"
            and w.count_labels["failed"].text() == "失败 0"
            and w.count_labels["reviewed"].text() == "已复核 0",
            " / ".join(f"{k}={v.text()}" for k, v in w.count_labels.items()),
        )
        self.check("清空后进度条复位 0/100（%v%）", w.progress_bar.maximum() == 100 and w.progress_bar.value() == 0 and w.progress_bar.format() == "%v%", f"{w.progress_bar.value()}/{w.progress_bar.maximum()} fmt={w.progress_bar.format()!r}")
        self.check(
            "清空后状态栏=已清空提示",
            w.status_text == "已清空识别记录、当前结果与图片队列。",
            w.status_text,
        )
        self.check(
            "清空后页脚计数=记录 0 条（地区提示保持「外国」，清空不重置下拉）",
            w.footer_info_label.text() == "增强：自适应 · 地区提示：外国 · 记录 0 条",
            w.footer_info_label.text(),
        )
        self.check(
            "清空后按钮状态：导入可用；开始/批量/保存/确认/导出/翻页/清空禁用",
            w.import_btn.isEnabled()
            and not w.start_btn.isEnabled()
            and not w.batch_btn.isEnabled()
            and not w.save_btn.isEnabled()
            and not w.confirm_btn.isEnabled()
            and not w.export_btn.isEnabled()
            and not w.prev_btn.isEnabled()
            and not w.next_btn.isEnabled()
            and not w.clear_btn.isEnabled()
            and not w.plate_edit.isEnabled(),
            f"import={w.import_btn.isEnabled()} start={w.start_btn.isEnabled()} batch={w.batch_btn.isEnabled()} "
            f"save={w.save_btn.isEnabled()} confirm={w.confirm_btn.isEnabled()} export={w.export_btn.isEnabled()} "
            f"prev={w.prev_btn.isEnabled()} next={w.next_btn.isEnabled()} clear={w.clear_btn.isEnabled()} edit={w.plate_edit.isEnabled()}",
        )
        self.check("清空不影响已落盘文件与 CSV", Path(self.final_saved_dir).is_dir() and Path(DEFAULT_CSV_PATH).is_file() and Path(self.export_paths["after"] if not Path(self.export_paths["after"]).is_absolute() else self.export_paths["after"]).exists() if self.export_paths.get("after") else True, f"saved_dir={self.final_saved_dir!r}")

    # =====================================================================
    # summary / 控制台输出
    # =====================================================================
    def _write_summary(self) -> None:
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        failed_checks = [c for c in self.checks if not c["ok"]]
        passed = sum(1 for c in self.checks if c["ok"])
        summary = {
            "ok": bool(self.ok),
            "error": self.error_text,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "platform": self.platform,
            "python": sys.version.split()[0],
            "timeout_s": self.timeout_s,
            "checks_total": len(self.checks),
            "checks_passed": passed,
            "checks_failed": len(failed_checks),
            "failed_checks": failed_checks,
            "failures": self.failures,
            "notes": self.notes,
            "timings": self.timings,
            "screenshots": self.shots,
            "artifacts": {
                "smoke_dir": _rel(SMOKE_DIR),
                "summary_json": _rel(SUMMARY_PATH),
                "csv_before": self.export_paths.get("before", ""),
                "csv_after": self.export_paths.get("after", ""),
                "csv_default": self.export_paths.get("default", ""),
                "batch_save_dir": _rel(self.batch_save_dir) if self.batch_save_dir else "",
                "final_saved_dir": _rel(self.final_saved_dir) if self.final_saved_dir else "",
                "foreign_saved_dir": _rel(self.foreign_saved_dir) if self.foreign_saved_dir else "",
                "sync_saved_dir": _rel(self.sync_saved_dir) if self.sync_saved_dir else "",
                "predictions_dir": _rel(PREDICTIONS_DIR),
                "pre_cleaned": self.cleaned,
            },
            "timing_semantics": {
                "inference": "推理耗时（CSV 总耗时ms / 历史表推理耗时列 / batch timing.inference）= detection_time_ms + perspective_time_ms + enhancement_time_ms + recognition_time_ms（四项分项之和；不含读图、原图质量、校验、保存）",
                "wall": "端到端耗时（CSV 端到端耗时ms / 历史表端到端耗时列 / batch timing.wall）= GUI worker 实测 wall_ms（读图开始→结果返回/落盘完成）；缺失时回退 pipeline 的 wall_time_ms",
                "quality": "原图质量耗时（CSV 原图质量耗时ms）= quality_time_ms（原图质量 + 车牌质量分析；不计入推理，计入端到端）",
                "save": "单张识别默认不落盘（端到端不含保存）；点「保存结果」会带落盘重跑并刷新该记录计时；批量逐张落盘（端到端含保存）；失败行端到端仅含已执行阶段",
            },
            "default_csv": _rel(DEFAULT_CSV_PATH),
            "sample_files": SAMPLE_FILES,
            "batch_summary": self.batch_summary,
            "c7": {
                "file": C7_FILE,
                "auto_plate": self.c7_auto,
                "auto_plate_hint": self.c7_auto_hint,
                "foreign_inference_ms": getattr(self, "c7_foreign_inference_ms", None),
                "foreign_wall_ms": getattr(self, "c7_foreign_wall_ms", None),
                "corrected_to": self.c7_target,
                "note": "人工修正值仅用于验证界面修正/复核/导出流程，不代表真实识别结果；auto_plate 为地区提示=外国时的自动识别号码，auto_plate_hint 为自动判断时的自动识别号码",
            },
            "save": {
                "mode": self.save_mode,
                "foreign_saved_dir": _rel(self.foreign_saved_dir) if self.foreign_saved_dir else "",
                "sync_saved_dir": _rel(self.sync_saved_dir) if self.sync_saved_dir else "",
            },
            "counts_before_clear": self.counts_before_clear,
            "status_before_clear": self.status_before_clear,
            "records": self.records_info,
            "checks": self.checks,
        }
        try:
            SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # pragma: no cover
            traceback.print_exc()

    def _print_footer(self) -> None:
        passed = sum(1 for c in self.checks if c["ok"])
        failed = len(self.checks) - passed
        print("\n" + "=" * 68, flush=True)
        print(f"GUI 冒烟结果：{'PASS' if self.ok else 'FAIL'}（断言 {passed}/{len(self.checks)} 通过，{failed} 失败）", flush=True)
        if self.error_text:
            print(f"中断原因：{self.error_text}", flush=True)
        print(f"平台：QT_QPA_PLATFORM={self.platform!r}；总耗时 {self.timings.get('total_wall_s', '—')} s", flush=True)
        if self.shots:
            print("截图：", flush=True)
            for shot in self.shots:
                print(f"  - {shot['path']}  ({shot['width']}×{shot['height']}, {shot['bytes'] / 1024:.1f} KB) —— {shot['description']}", flush=True)
        print("产物：", flush=True)
        for key in ("before", "after", "default"):
            if self.export_paths.get(key):
                print(f"  - CSV[{key}]: {self.export_paths[key]}", flush=True)
        if self.batch_save_dir:
            print(f"  - 批量落盘目录: {_rel(self.batch_save_dir)}", flush=True)
        if self.final_saved_dir:
            print(f"  - 最终结果目录: {_rel(self.final_saved_dir)}", flush=True)
        if self.sync_saved_dir:
            print(f"  - 同步更新 record.json 目录: {_rel(self.sync_saved_dir)}", flush=True)
        print(f"  - 汇总: {_rel(SUMMARY_PATH)}", flush=True)
        print("=" * 68, flush=True)


# ===========================================================================
# 真实 210 张 dev 批量基准（--dev-batch）
# ===========================================================================
def _pump(ms: int) -> None:
    """运行事件循环 ms 毫秒（QTimer 驱动，禁止 sleep 死等）。"""
    loop = QEventLoop()
    QTimer.singleShot(max(1, int(ms)), loop.quit)
    loop.exec()


def _wait_until(predicate: Callable[[], bool], timeout_s: float, what: str, tick_ms: int = 25) -> None:
    deadline = time.perf_counter() + float(timeout_s)
    while time.perf_counter() < deadline:
        if predicate():
            return
        _pump(tick_ms)
    raise RuntimeError(f"等待超时（{timeout_s:.0f}s）：{what}")


def _fmt_stat(stat: dict[str, Any] | None) -> str:
    stat = stat or {}
    if not stat.get("n"):
        return "—"
    return (
        f"mean {stat['mean']:.1f} / median {stat['median']:.1f} / "
        f"P95 {stat['p95']:.1f} / max {stat['max']:.1f} ms (n={stat['n']})"
    )


_COMPONENT_LABELS = (
    ("detect", "检测"),
    ("perspective", "透视"),
    ("quality", "质量分析"),
    ("enhancement", "增强"),
    ("recognition", "识别"),
)


def _fmt_components(components: dict[str, Any] | None) -> str:
    comp = components or {}
    return " · ".join(
        f"{label} {float((comp.get(key) or {}).get('mean') or 0.0):.1f}"
        for key, label in _COMPONENT_LABELS
    )


def run_dev_batch(args: argparse.Namespace) -> int:
    """210 张 dev 真实批量基准（MainWindow 离屏运行，同一套 GUI 线程模型）。

    产物：
    * ``results/predictions/<dev-batch-id>_<时间戳>/<序号>_<文件名>/`` 逐张落盘（图像 + record.json）；
    * ``results/gui_smoke/dev210_records.csv``（26 列，与 GUI 导出同格式）；
    * ``results/gui_smoke/dev210_summary.json``（按 成功/待复核/失败 分组：推理/端到端 mean/median/P95、分项均值、记录明细）；
    * ``docs/figures/gui_batch_dev.png``（批量完成后的主窗口截图）。
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover
        pass
    os.chdir(ROOT)
    images = sorted(
        str(p)
        for p in DEV_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )
    if args.dev_limit and args.dev_limit > 0:
        images = images[: args.dev_limit]
    if not images:
        print(f"[FAIL] 未找到 dev 图片：{DEV_DIR}", flush=True)
        return 1
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    apply_theme(app)
    w = MainWindow()
    w.show()
    _pump(150)
    result: dict[str, Any] = {
        "ok": False,
        "mode": "dev_batch",
        "generated_at": _now_iso(),
        "platform": os.environ.get("QT_QPA_PLATFORM", ""),
        "python": sys.version.split()[0],
        "dev_dir": _rel(DEV_DIR),
        "n_images": len(images),
        "image_list": [_rel(p) for p in images],
        "timing_semantics": {
            "inference": "推理耗时 = detection_time_ms + perspective_time_ms + enhancement_time_ms + recognition_time_ms（不含读图/原图质量/校验/保存）",
            "wall": "端到端耗时 = GUI worker 实测 wall_ms（读图开始→结果返回/落盘完成；批量逐张落盘，故含保存）",
            "quality": "原图质量耗时 = quality_time_ms（原图质量 + 车牌质量分析；不计入推理，计入端到端）",
        },
    }
    try:
        w.preload_images(images)
        _pump(120)
        _wait_until(lambda: w.model_state in ("ready", "error"), 240.0, "模型预热结束")
        if w.model_state != "ready":
            raise RuntimeError(f"模型预热失败：{w.warmup_error or w.model_badge.toolTip() or '未知原因'}")
        result["warmup_ms"] = round(float(w.warmup_elapsed_ms or 0.0), 1)
        print(f"模型就绪：预热 {result['warmup_ms']:.1f} ms；开始批量识别 {len(images)} 张 …", flush=True)
        batch_id = f"{args.dev_batch_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        t0 = time.perf_counter()
        started_ok = w.start_batch(batch_id=batch_id)
        if not started_ok:
            raise RuntimeError(f"start_batch 返回 False；status={w.status_text!r} model={w.model_state!r}")
        _wait_until(lambda: not w.is_busy, args.dev_timeout, "dev 批量识别完成")
        batch_wall = time.perf_counter() - t0
        _pump(350)
        recs = list(w.records)
        counts = count_records(recs)
        counts_raw = {k: sum(1 for r in recs if r.raw_status == k) for k in ("success", "warning", "failed")}
        timing = summarize_timings(recs)
        # 选一条有代表性的待复核记录（优先画质类预警的大陆车牌）再截图
        select_index: int | None = None
        for i, r in enumerate(recs):
            if r.effective_status == "warning" and r.region == "mainland":
                select_index = i
                break
        if select_index is None:
            for i, r in enumerate(recs):
                if r.effective_status in ("warning", "failed"):
                    select_index = i
                    break
        # _on_batch_finished 已自动展示代表性记录（优先「待复核 + 中国大陆」，与上面 select_index 规则一致）；
        # 只有自动选择不是目标记录时才显式点选，以保留状态栏「批量完成：…」汇总用于截图。
        if select_index is not None and 0 <= select_index < w.history_count and w.selected_index != select_index:
            w.select_record(select_index)
            _pump(280)
        elif select_index is not None:
            _pump(280)
        pix = w.grab()
        shot_ok = bool(pix.save(str(DEV_SCREENSHOT)))
        csv_path = w.export_records_csv(DEV_RECORDS_CSV)
        result.update(
            {
                "batch_id": batch_id,
                "batch_save_dir": _rel(w.batch_save_dir) if w.batch_save_dir else "",
                "counts": counts,
                "counts_raw": counts_raw,
                "timing": timing,
                "batch_wall_s": round(batch_wall, 2),
                "elapsed_s": round(time.perf_counter() - started, 2),
                "screenshot": {
                    "path": _rel(DEV_SCREENSHOT),
                    "width": int(pix.width()),
                    "height": int(pix.height()),
                    "bytes": DEV_SCREENSHOT.stat().st_size if DEV_SCREENSHOT.is_file() else 0,
                    "selected_index": select_index,
                },
                "csv": _rel(DEV_RECORDS_CSV),
                "csv_export_ok": csv_path is not None,
                "records": [
                    {
                        "index": r.index,
                        "file": r.filename,
                        "auto": r.auto_plate,
                        "final": r.final_plate,
                        "status": r.effective_status,
                        "raw_status": r.raw_status,
                        "region": r.region,
                        "plate_type": r.plate_type,
                        "trust": r.trust_score,
                        "inference_ms": r.total_ms,
                        "wall_ms": r.wall_ms,
                        "quality_ms": r.quality_ms,
                        "detect_ms": r.detect_ms,
                        "perspective_ms": r.perspective_ms,
                        "enhancement_ms": r.enhancement_ms,
                        "recognition_ms": r.recognition_ms,
                        "inference_source": r.inference_source,
                        "wall_source": r.wall_source,
                        "warnings": list(r.warnings),
                        "issues": list(r.issues),
                        "error": r.error,
                        "saved": bool(r.saved_paths),
                        "saved_dir": _rel(Path(next(iter(r.saved_paths.values()))).parent) if r.saved_paths else "",
                    }
                    for r in recs
                ],
                "batch_summary": w.batch_summary,
            }
        )
        result["ok"] = bool(
            shot_ok
            and csv_path is not None
            and len(recs) == len(images)
            and w.history_count == len(images)
            and counts.get("total") == len(images)
            and all(r.inference_ms is not None and r.wall_ms is not None for r in recs)
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["ok"] = False
        print(f"[FAIL] dev 批量异常：{result['error']}\n{result['traceback']}", flush=True)
    finally:
        try:
            w.close()
            _pump(450)
        except Exception:  # pragma: no cover
            pass
        try:
            DEV_SUMMARY_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # pragma: no cover
            traceback.print_exc()

    ok = bool(result.get("ok"))
    print("\n" + "=" * 70, flush=True)
    print(
        f"dev 批量结果：{'PASS' if ok else 'FAIL'} · {result.get('n_images')} 张 · "
        f"批量 wall {result.get('batch_wall_s', '—')} s · 总耗时 {result.get('elapsed_s', '—')} s",
        flush=True,
    )
    if result.get("error"):
        print(f"错误：{result['error']}", flush=True)
    counts = result.get("counts") or {}
    print(
        f"计数：成功 {counts.get('success', 0)} · 待复核 {counts.get('warning', 0)} · "
        f"失败 {counts.get('failed', 0)} · 已复核 {counts.get('reviewed', 0)} · 共 {counts.get('total', 0)}",
        flush=True,
    )
    timing = result.get("timing") or {}
    print(f"整体 推理耗时：{_fmt_stat(timing.get('inference'))}", flush=True)
    print(f"整体 端到端耗时：{_fmt_stat(timing.get('wall'))}", flush=True)
    print(f"整体 分项均值（ms）：{_fmt_components(timing.get('components'))}", flush=True)
    for key, label in (("success", "成功"), ("warning", "待复核"), ("failed", "失败")):
        grp = (timing.get("by_status") or {}).get(key) or {}
        if not grp.get("count"):
            continue
        print(f"  {label} {grp['count']} 张：推理 {_fmt_stat(grp.get('inference'))}", flush=True)
        print(f"    端到端 {_fmt_stat(grp.get('wall'))}", flush=True)
        print(f"    分项均值（ms）：{_fmt_components(grp.get('components'))}", flush=True)
    shot = result.get("screenshot") or {}
    print(
        f"截图：{shot.get('path', '—')}（{shot.get('width', '—')}×{shot.get('height', '—')}，{float(shot.get('bytes') or 0) / 1024:.1f} KB）；"
        f"CSV：{result.get('csv', '—')}；汇总：{_rel(DEV_SUMMARY_PATH)}；落盘：{result.get('batch_save_dir', '—')}",
        flush=True,
    )
    print("=" * 70, flush=True)
    return 0 if ok else 1


# ===========================================================================
# CLI
# ===========================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="智能车牌识别系统 GUI 冒烟测试（offscreen 真实启动 + 真实推理 + 截图 + CSV）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="整个冒烟流程的总超时秒数（默认 120；首次加载模型较慢时可调大）",
    )
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="保留 results/gui_smoke/ 与既有截图（跳过运行前清理；同名截图/CSV 仍会被覆盖）",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="打印每条断言（含通过项）的细节",
    )
    parser.add_argument(
        "--dev-batch",
        action="store_true",
        help="真实 210 张 dev 批量基准模式（MainWindow 离屏全量识别 + 统计 + CSV/JSON/截图）",
    )
    parser.add_argument(
        "--dev-limit",
        "--dev-batch-limit",
        dest="dev_limit",
        type=int,
        default=0,
        help="--dev-batch 模式下仅取前 N 张（0=全部 210 张；别名 --dev-batch-limit）",
    )
    parser.add_argument(
        "--dev-batch-id",
        type=str,
        default="batch_dev210",
        help="--dev-batch 批量 ID 前缀（落盘目录 results/predictions/<前缀>_<时间戳>）",
    )
    parser.add_argument(
        "--dev-timeout",
        "--dev-batch-timeout",
        dest="dev_timeout",
        type=float,
        default=900.0,
        help="--dev-batch 等待批量完成的总超时秒数（默认 900；别名 --dev-batch-timeout）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # pragma: no cover
        pass
    args = parse_args(argv)
    if args.dev_batch:
        return run_dev_batch(args)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    cleaned: list[str] = []
    if not args.keep_artifacts:
        cleaned = clean_artifacts()
        print(f"清理旧产物 {len(cleaned)} 项：{cleaned}", flush=True)

    os.chdir(ROOT)  # 保证相对路径（如 results/...）都相对项目根解析
    print(f"项目根：{ROOT}", flush=True)
    print(f"平台：QT_QPA_PLATFORM={os.environ.get('QT_QPA_PLATFORM', '')!r}；超时：{args.timeout:.0f}s", flush=True)
    print("样本：" + "、".join(SAMPLE_FILES), flush=True)

    smoke = GuiSmoke(args, cleaned=cleaned)
    started = time.perf_counter()
    ok = smoke.run()
    smoke.timings["total_wall_s"] = round(time.perf_counter() - started, 2)
    # run() 的 finally 已写 summary；这里把总耗时补写回 summary（若窗口创建前即失败则再写一次）
    try:
        if SUMMARY_PATH.is_file():
            data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
            data["timings"] = smoke.timings
            SUMMARY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # pragma: no cover
        traceback.print_exc()
    print(f"总耗时（含清理/解释器退出前）：{smoke.timings['total_wall_s']} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
