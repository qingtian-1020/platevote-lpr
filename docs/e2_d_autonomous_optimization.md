# E2-D：车牌识别扫描系统自主性能优化报告

- 日期：2026-12-23
- 分支：`feat/round5-traceability`
- 基线 commit：`e6e753bd800a548ae7839450e2f1965cd3e97547`
- 任务：在不降低识别准确率、GT 候选覆盖和 E1 可追溯性的前提下，对滑窗扫描、legacy 协同、TopK、GPU 批量和困难样本策略做自主实验与优化。

## 0. 结论摘要

本轮最终**只保留一个已通过 shadow 审计与全量回归的优化组合**，名称为 `adaptive_v1`：

1. 新滑窗粗扫宽度从 7 档 `(0.075, 0.10, 0.16, 0.21, 0.27, 0.34, 0.42)` 收敛为 4 档 `(0.075, 0.10, 0.16, 0.27)`；小尺度仍走 `(2.4, 4.4)`/step `0.90`，大尺度仍走 `(2.6, 3.4, 4.3, 5.2)`/step `0.72`、`y_start=0.22`。即只删除没有独立贡献的 `0.21/0.34/0.42` 宽度，**保留 aspect 2.6 以保护 v262 的原有效候选 `02CB4545`**。
2. 新滑窗扫描与 legacy 扫描的 LPRNet OCR batch 都由固定的大 batch（384/192）改为可配置的 **batch=32（FP32）**；保留原始 batch 作为 `baseline` 回退。
3. 新增 `SCAN_STRATEGY` 策略开关与环境变量 `PLATE_SCAN_STRATEGY=baseline` 完整回退路径；未修改 E1、CTC、模型权重/结构、原始数据/GT、legacy 生成算法和调用条件。
4. 33 个 `recognition_scan` 样本的 shadow 审计结果：**最终 status/plate_text/bbox/confidence 0 差异，E1 决策/文本/bbox/置信度/原因码 0 差异，legacy 返回 0 差异，GT 选中覆盖无任何 `gt_text_in_selected` 变化**；仅 v262/v272/v275 的支持数元数据发生变化（见 §4、§5）。
5. 全量 dev 280 张、5 轮性能结果：平均耗时均值 `195.551 → 163.903 ms`（**-16.18%**），P95 `1512.377 → 1271.131 ms`（**-15.95%**），P99 `2120.534 → 1696.074 ms`（**-20.02%**）；33 个 scan 子集的单轮 shadow 为 `53.5 → 41.75 s`（**-22.0%**）。
6. 195 reliable 验证集准确率与基线逐项完全一致：整牌 `162/195 = 83.08%`（≥82.56% 底线）、字符 `1294/1357 = 95.36%`（≥95.02% 底线）。全量 pytest：**533 passed, 11 warnings, 70.83 s**（基线 530 passed，新增 3 条策略回归测试）。

**目标达成说明（如实披露）**：功能、准确率、E1 审计、重点样本底线全部通过；P99 改善约 20%，但全量 280 张的平均耗时和 P95 改善约 16%，**没有达到 20%～30% 的目标下限**。未为追指标放宽 E1、置信度、支持数门槛或跳过任何样本；33 个 scan 子集已达到 -22.0%，全量被 247 张非 scan 图片的固定开销稀释。

---

## 1. 基线与测量设置

### 1.1 评估口径

- **准确率集合**：`195 reliable dev` = 175 张 mainland_truth + 20 张 hk_macau_truth；筛选条件为 `ground_truth.csv` 中 `label_level == reliable` 且 `plate_text_norm` 非空。原 `e2d_eval.py` 曾误用字段 `plate_text` 导致只统计部分样本，已修正为 `pred` 并重算。
- **scan 审计集合**：33 个 `fallback_mode == recognition_scan` 的样本，逐样本与 `tools/tmp/e2_experiment_checkpoint.pkl` 的 baseline 快照比较（E1 reason code 统一规范为 code 列表后再比较）。
- **全量性能集合**：dev 280 张图，调用 `recognize_vehicle` 的单图 wall time（ms），每个策略跑 5 轮；先 warmup，再统计每轮 mean/median/P95/P99/max 及 5 轮的均值/中位数。
- **基线数值说明**：任务描述给定验收底线为整牌 82.56%、字符 95.02%；在本次固定的 195 reliable 口径下，本地基线实测为 83.08%/95.36%。优化后在**完全相同口径**下与本地基线逐项一致，无任何准确率下降，且高于任务底线。

### 1.2 基线性能（5 轮，dev 280，`PLATE_SCAN_STRATEGY=baseline`）

| 轮次 | mean (ms) | median (ms) | P95 (ms) | P99 (ms) | max (ms) | 整牌/字符 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 198.267 | 13.735 | 1518.487 | 2129.300 | 2437.392 | 162/195；1294/1357 |
| 2 | 195.143 | 13.313 | 1503.739 | 2134.509 | 2383.313 | 同上 |
| 3 | 195.022 | 13.242 | 1510.676 | 2115.640 | 2398.401 | 同上 |
| 4 | 194.796 | 13.866 | 1518.190 | 2109.725 | 2390.674 | 同上 |
| 5 | 194.525 | 13.348 | 1510.794 | 2113.498 | 2398.384 | 同上 |
| **均值** | **195.551** | **13.501** | **1512.377** | **2120.534** | **2401.633** | **83.08% / 95.36%** |
| **中位数** | **195.022** | **13.348** | **1510.794** | **2115.640** | **2398.384** | 同上 |

### 1.3 基线 33 scan 样本工作负载

- coarse 窗口：`79,195`
- fine 窗口：`18,002`
- 新滑窗 OCR patch：`97,197`
- legacy OCR patch：`53,629`
- 总 OCR patch：`150,826`
- legacy 调用：`29/33`（小图强制调用 + 大图新滑窗为空时调用）
- 单轮 33 样本 shadow wall：`53.5 s`（`e2d_shadow_combo.json` 的 `base_repeat`）；`e2d_shadow_scan.json` 的 `base` 单轮为 `53.76 s`，差异属运行波动。

---

## 2. 优化前后架构与实现

### 2.1 优化前

- `src/config.py` 使用固定 7 档粗扫宽度和固定 4 档 aspect；`src/scan_candidates.py` 与 `src/pipeline.py` 在模块导入时按值读取这些常量。
- `generate_coarse_windows` 固定遍历：
  - 宽度：`(0.075, 0.10, 0.16, 0.21, 0.27, 0.34, 0.42)`
  - 小尺度（`wf <= 0.105`）：aspect `(2.4, 4.4)`，step `0.90/0.90`，`y_start=0.15`
  - 大尺度：aspect `(2.6, 3.4, 4.3, 5.2)`，step `0.72/0.72`，`y_start=0.22`
- 新滑窗 `_scan_plate_with_intl` 的 `score_windows` 固定按 `384` 分批；legacy `_scan_plate_with_intl_legacy` 内 `score_windows` 固定按 `192` 分批。
- 所有图片使用完全相同的粗扫网格；legacy 调用条件与新滑窗为空判断保持不变。

### 2.2 优化后

新增 `adaptive_v1` 策略（默认开启，可回退）：

| 维度 | baseline | adaptive_v1 |
|---|---|---|
| 粗扫宽度档数 | `(0.075, 0.10, 0.16, 0.21, 0.27, 0.34, 0.42)` | `(0.075, 0.10, 0.16, 0.27)` |
| 小尺度 aspect / step / y_start | `(2.4, 4.4)` / `0.90` / `0.15` | 不变 |
| 大尺度 aspect / step / y_start | `(2.6, 3.4, 4.3, 5.2)` / `0.72` / `0.22` | 不变（重点：保留 2.6） |
| 新滑窗 OCR batch | `384` | `32` |
| legacy OCR batch | `192` | `32` |
| 精度 | FP32 | FP32（不启用 FP16） |
| E1 / CTC / 模型 / 数据 / legacy 生成逻辑 | 原样 | **未修改** |
| 失败样本/异常候选 | 进入 E1 并留存 trace | **完全保留相同 E1 路径与 trace** |

设计依据：

- 0.42 在 960×540 工作尺度下基本被面积上限过滤；0.34 贡献极小；0.21 单独删除在 33 样本中 E1/final/selected 元数据 0 差异；三者共同删除后再恢复 `aspect=2.6`，保住 v262 原有候选 `02CB4545`。
- 0.075、0.10 是小尺度关键档：删除 0.10 会改变 v177；删除 0.16/0.27 分别影响 v275/v295/v296 与 v262/p087，因此全部保留。
- batch=32 的选择基于**真实端到端**扫描 shadow，而不是仅凭微基准；独立微基准显示 batch64 单 patch 更快，但端到端 batch32 更优，说明不能假定大 batch 一定更快（详见 §3.6）。

### 2.3 代码改动（完整源文件 diff）

完整 diff 另存于 `results/reports/e2_d_code_changes.diff`。源码改动如下（49 insertions, 5 deletions）：

```diff
diff --git a/src/config.py b/src/config.py
index 25497ac..dbf3e57 100644
--- a/src/config.py
+++ b/src/config.py
@@ -126,6 +126,21 @@ DET_FAST_HW = (480, 288)          # None → 退回方形 (DET_FAST_IMGSZ, DET_F
 # 粗扫窗口是“搜索区域”，不是最终车牌框；细化阶段会围绕粗扫 top 种子做缩小/位移。
 # 生成阶段遵守 E1 的 scan 硬规则（面积 [0.0015,0.06]、长宽比 [1.8,6.2]），
 # 并额外使用更严格的 0.045 面积上限，避免把必然被 E1 拒绝的大框送入 LPRNet。
+# ── E2-D 扫描策略开关（可回退 baseline）────────────────────
+# 通过环境变量 PLATE_SCAN_STRATEGY=baseline 可恢复旧扫描网格与旧 batch 大小。
+import os as _os
+SCAN_STRATEGY = (_os.environ.get("PLATE_SCAN_STRATEGY", "adaptive_v1") or "adaptive_v1").strip().lower()
+# 自适应粗扫：保留小尺度 0.075/0.10 与大尺度 0.16/0.27；去掉 0.21/0.34/0.42 宽度。
+# 大尺度保留 2.6 长宽比：去掉后 v262 的原有有效候选 02CB4545 会从 selected 中消失
+# （虽然最终 E1/输出不变，但不满足“v262 保留原有有效候选”的保护要求）。
+SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS = (0.075, 0.10, 0.16, 0.27)
+SCAN_ADAPTIVE_COARSE_ASPECTS = (2.6, 3.4, 4.3, 5.2)
+# scanned OCR batch：实测 32 比 384/192 更快且输出逐样本一致；baseline 回退仍用 384/192。
+SCAN_BATCH_SIZE = 32
+SCAN_LEGACY_BATCH_SIZE = 32
+SCAN_BASELINE_BATCH_SIZE = 384
+SCAN_BASELINE_LEGACY_BATCH_SIZE = 192
+
 SCAN_WORK_MAX_SIDE = 960           # 工作图长边；仅影响滑窗工作尺度，不改变原图坐标
 SCAN_COARSE_WIDTH_FRACTIONS = (0.075, 0.10, 0.16, 0.21, 0.27, 0.34, 0.42)
 SCAN_COARSE_ASPECTS = (2.6, 3.4, 4.3, 5.2)
diff --git a/src/pipeline.py b/src/pipeline.py
index 226b501..1c79c52 100644
--- a/src/pipeline.py
+++ b/src/pipeline.py
@@ -50,10 +50,15 @@ from src.config import (
     RECOGNIZER_CHANNEL_ORDER,
     RESULTS_DIR,
     SCAN_ACCEPT_MIN_CONF,
+    SCAN_BASELINE_BATCH_SIZE,
+    SCAN_BASELINE_LEGACY_BATCH_SIZE,
+    SCAN_BATCH_SIZE,
     SCAN_DEDUP_IOU,
+    SCAN_LEGACY_BATCH_SIZE,
     SCAN_MIN_CONF,
     SCAN_MIN_TEXT_SUPPORT,
     SCAN_REFINE_TOP_COARSE,
+    SCAN_STRATEGY,
     SCAN_TOP_K,
     SCAN_WORK_MAX_SIDE,
     TILT_DUAL_GEOMETRY,
@@ -96,6 +101,14 @@ from src.visualize import draw_overlay, imread_bgr, imwrite_bgr, make_enhancemen
 ENHANCEMENT_MODES = ("none", "adaptive", "legacy_fixed")
 
 
+def _scan_ocr_batch_size(*, legacy: bool = False) -> int:
+    """扫描 OCR 批大小；baseline 策略恢复旧值，便于独立回退与对比。"""
+    strategy = str(SCAN_STRATEGY or "baseline").strip().lower()
+    if strategy == "baseline":
+        return int(SCAN_BASELINE_LEGACY_BATCH_SIZE if legacy else SCAN_BASELINE_BATCH_SIZE)
+    return max(1, int(SCAN_LEGACY_BATCH_SIZE if legacy else SCAN_BATCH_SIZE))
+
+
 def is_plate_crop_image(image) -> bool:
@@ -418,8 +431,9 @@ class PlateRecognitionPipeline:
             if not boxes:
                 return []
             scored = []
-            for start in range(0, len(boxes), 192):
-                chunk = boxes[start:start + 192]
+            batch_size = _scan_ocr_batch_size(legacy=True)
+            for start in range(0, len(boxes), batch_size):
+                chunk = boxes[start:start + batch_size]
                 patches = [work[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk]
                 try:
                     arrs = intl_recognizer.infer_batch(patches)
@@ -579,8 +593,9 @@ class PlateRecognitionPipeline:
             if not entries:
                 return []
             scored: list[dict] = []
-            for start in range(0, len(entries), 384):
-                chunk = entries[start:start + 384]
+            batch_size = _scan_ocr_batch_size(legacy=False)
+            for start in range(0, len(entries), batch_size):
+                chunk = entries[start:start + batch_size]
                 patches = [work[y1:y2, x1:x2] for x1, y1, x2, y2 in (e["bbox"] for e in chunk)]
                 try:
                     arrs = intl_recognizer.infer_batch(patches)
diff --git a/src/scan_candidates.py b/src/scan_candidates.py
index 30b5350..3a63731 100644
--- a/src/scan_candidates.py
+++ b/src/scan_candidates.py
@@ -15,6 +15,8 @@ from typing import Any, Iterable
 
 from src.config import (
     SCAN_ACCEPT_MIN_CONF,
+    SCAN_ADAPTIVE_COARSE_ASPECTS,
+    SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS,
     SCAN_COARSE_ASPECTS,
     SCAN_COARSE_ASPECTS_SMALL,
     SCAN_COARSE_SEED_DIVERSITY_IOU,
@@ -42,6 +44,7 @@ from src.config import (
     SCAN_MIN_TEXT_LEN,
     SCAN_MIN_TEXT_LETTERS,
     SCAN_MIN_TEXT_SUPPORT,
+    SCAN_STRATEGY,
     SCAN_Y_START_RATIO,
 )
 from src.detection_quality import (
@@ -172,7 +175,16 @@ def generate_coarse_windows(
     粗扫窗口只作为搜索区域，后续会在 top 粗扫框附近做缩小/位移细化；
     所有窗口均不越界、不夹紧，且面积/长宽比满足生成阶段预筛。
     """
-    wf_list = tuple(SCAN_COARSE_WIDTH_FRACTIONS if width_fractions is None else width_fractions)
+    strategy = str(SCAN_STRATEGY or "baseline").strip().lower()
+    adaptive = strategy == "adaptive_v1"
+    if width_fractions is None:
+        wf_list = (
+            tuple(SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS)
+            if adaptive
+            else tuple(SCAN_COARSE_WIDTH_FRACTIONS)
+        )
+    else:
+        wf_list = tuple(width_fractions)
     windows: list[dict[str, Any]] = []
     seen: set[tuple[int, int, int, int]] = set()
     for wf in wf_list:
@@ -181,6 +193,8 @@ def generate_coarse_windows(
             ar_list = tuple(aspects)
         elif is_small:
             ar_list = tuple(SCAN_COARSE_ASPECTS_SMALL)
+        elif adaptive:
+            ar_list = tuple(SCAN_ADAPTIVE_COARSE_ASPECTS)
         else:
             ar_list = tuple(SCAN_COARSE_ASPECTS)
         for ar in ar_list:
```

### 2.4 新增测试代码

新增 `tests/test_scan_strategy.py`：

```python
# -*- coding: utf-8 -*-
"""E2-D 扫描策略开关与自适应粗扫网格的回归测试。"""

from __future__ import annotations

from src import pipeline as pm
from src import scan_candidates as sc
from src.config import SCAN_ADAPTIVE_COARSE_ASPECTS, SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS


def test_adaptive_coarse_grid_is_subset_and_keeps_small_scales():
    w, h = 960, 540
    windows = sc.generate_coarse_windows(w, h)
    assert windows
    wfs = {round(float(x["wf"]), 3) for x in windows}
    aspects = {round(float(x["aspect"]), 3) for x in windows if x["wf"] > 0.105}
    small_aspects = {round(float(x["aspect"]), 3) for x in windows if x["wf"] <= 0.105}
    assert {0.075, 0.10}.issubset(wfs)
    assert {0.21, 0.34, 0.42}.isdisjoint(wfs)
    assert {round(float(v), 3) for v in SCAN_ADAPTIVE_COARSE_WIDTH_FRACTIONS} == wfs
    assert aspects == {round(float(v), 3) for v in SCAN_ADAPTIVE_COARSE_ASPECTS}
    assert {2.4, 4.4}.issubset(small_aspects)
    assert len(windows) < 2205


def test_baseline_strategy_restores_original_coarse_grid(monkeypatch):
    w, h = 960, 540
    adaptive_n = len(sc.generate_coarse_windows(w, h))
    monkeypatch.setattr(sc, "SCAN_STRATEGY", "baseline")
    base = sc.generate_coarse_windows(w, h)
    assert len(base) == 2205
    assert len(base) > adaptive_n
    assert {0.075, 0.10, 0.16, 0.21, 0.27, 0.34}.issubset(
        {round(float(x["wf"]), 3) for x in base}
    )
    # 显式 width_fractions 仍然优先，测试与实验可独立覆盖。
    explicit = sc.generate_coarse_windows(w, h, width_fractions=(0.16,), aspects=(3.4,))
    assert {round(float(x["wf"]), 3) for x in explicit} == {0.16}
    assert {round(float(x["aspect"]), 3) for x in explicit} == {3.4}


def test_scan_batch_size_follows_strategy_and_is_fallback_safe(monkeypatch):
    monkeypatch.setattr(pm, "SCAN_STRATEGY", "adaptive_v1")
    assert pm._scan_ocr_batch_size(legacy=False) == 32
    assert pm._scan_ocr_batch_size(legacy=True) == 32
    monkeypatch.setattr(pm, "SCAN_STRATEGY", "baseline")
    assert pm._scan_ocr_batch_size(legacy=False) == 384
    assert pm._scan_ocr_batch_size(legacy=True) == 192
```

### 2.5 开关与回滚

- 默认：`adaptive_v1`（粗扫 4 档宽度 + batch=32）。
- 回退：启动进程前设置环境变量 `PLATE_SCAN_STRATEGY=baseline`，即恢复原 7 档宽度、原 4 档 aspect、batch 384/192；本轮 5 轮 baseline 测量正是通过该环境变量完成，验证回退可用。
- 显式传入 `generate_coarse_windows(..., width_fractions=..., aspects=...)` 仍然优先，便于独立实验与单测。
- 全部源码改动只涉及 3 个文件、测试新增 1 个文件，可单独 `git revert` 该 commit。

---

## 3. 实验过的策略、失败原因与最终去留

以下实验均在 33 个 scan 样本 shadow 中完成（共享同一输入、保留基线结果、逐样本比较候选/bbox/GT/E1/最终输出；legacy 与 E1 逻辑不改），性能为单轮 wall time，受运行波动影响仅用于相对比较。

### 3.1 Legacy 网格稀疏化（失败）

| 实验 | legacy step_x/y | legacy patch | 与基线不一致样本数 | 结论 |
|---|---|---:|---:|---|
| L1 | 0.70 / 0.72 | 48,597 | 28 | 否决 |
| L2 | 0.75 / 0.75 | 46,026 | 28 | 否决 |
| L3 | 0.80 / 0.80 | 41,150 | 27 | 否决 |
| L4 | 0.85 / 0.85 | 38,930 | 28 | 否决 |
| L5 | 0.90 / 0.90 | 35,048 | 27 | 否决 |

**失败原因**：改变 legacy 的粗/细网格后，v122、v298、v149、v272、v275 等样本文本/bbox/置信度直接变化；例如 v122 从 `T6069` 变为 `T97`/`T0601`/`T0697`，v149 从 `T666` 变为 `T6BE`/`T9B2`/`T0N66066`。legacy 的拒绝 trace 和外语/小牌候选必须保持，**legacy 自身网格不能降密度**。

### 3.2 新滑窗粗扫步长（失败）

| 实验 | coarse step | 耗时 (s) | coarse/fine | 最终或 E1 改变样本 |
|---|---|---:|---|---|
| step80 | 0.80 | 48.20 | 71,928 / 18,645 | 5：v262, v275, v293, v295, v296 |
| step90 | 0.90 | 47.87 | 66,777 / 17,849 | 3：v275, v295, v296 |
| step100 | 1.00 | 42.95 | 61,594 / 18,249 | 6：v168, v177, v262, v275, v295, v296 |

**失败原因**：步长变粗导致 v275 第二候选 `M1WX` 丢失、v295 bbox/conf 变化（0.999→0.9952）、v296 最终 `皖AB4650→SB4650` 等关键回归。粗扫步长保持基线 `0.72/0.72`。

### 3.3 粗扫宽度与长宽比逐项消融

| 实验 | 参数变化 | 耗时 (s) | coarse / fine | 最终/E1 改变 | selected 元数据改变 | 结论 |
|---|---|---:|---|---|---|---|
| A26 | 删除 aspect=2.6 | 52.88 | 72,790 / 18,099 | 0 | v262 | 否决：v262 原候选 `02CB4545` 消失 |
| A52 | 删除 aspect=5.2 | 49.77 | 65,129 / 18,347 | v262, v296 | v262, v296 | 否决 |
| W42 | 删除 width=0.42 | 53.57 | 78,907 / 18,002 | 0 | 0 | 否决：几乎无收益 |
| W34 | 删除 width=0.34 | 51.96 | 76,699 / 18,062 | 0 | 0 | 收益小；最终不保留 |
| W27 | 删除 width=0.27 | 50.61 | 72,715 / 18,206 | v262, p087 | v262, p087 | 否决 |
| W21 | 删除 width=0.21 | 48.03 | 66,952 / 18,449 | 0 | 0 | **采纳为最终组成部分** |
| W16 | 删除 width=0.16 | 44.65 | 59,431 / 17,070 | v275, v295, v296 | v262, v272, v275, v295, v296 | 否决 |
| W10 | 删除 width=0.10 | 47.27 | 64,221 / 17,792 | v177 | v177 | 否决：v177 最终 warning 结果改为 legacy 的 2252225 |
| SMALL100 | 小尺度 step=1.00 | 49.25 | 72,042 / 17,900 | v138, v177, v295, v297, v298 | 同左 | 否决：直接破坏多个核心保护样本 |

组合试验：

- `drop21_drop26`（删 0.21 + 删 2.6）：0 最终/E1 变化，但 selected 元数据 v262 改变（`02CB4545` 消失），否决。
- `drop21_34_42_26`（宽度 0.075/0.10/0.16/0.27 + aspect 3.4/4.3/5.2）：耗时 45.35s、coarse 59,938、fine 18,288、0 最终/E1 变化，但 v262 原候选消失，否决。
- `drop10_21_34_42_26`：耗时 39.23s，但 v177 最终/E1 改变，且 v262 候选消失，否决。
- **恢复 aspect=2.6 复核（KEEP26）**：33 样本耗时 41.75s、coarse 64,168、fine 18,509、0 最终/E1 变化；v262 原候选 `02CB4545` 文本/bbox/置信度/rank 保留（仅支持数 22→17）；少量额外保留 0.34 的对照（KEEP34，41.32s）无法恢复 v262 候选，因此最终不保留 0.34。`adaptive_v1` 即 KEEP26。

### 3.4 图像内容特征预筛粗扫窗口（失败）

`e2d_seed_feature_analysis.py` 用 Sobel x/y、Laplacian、局部方差积分图对粗扫窗口打分，检验基线 3 个 fine seed 是否落在 top N：

- top600 仅 `22/33` 个样本能保留全部 seed；
- top800 仅 `25/33`；
- v275 等弱边缘小牌 seed 排名大于 1000。

**结论**：不能用简单梯度/方差预筛替代粗扫，会漏 v275 等关键小牌候选，放弃。

### 3.5 新滑窗与 legacy 协同调度（不采用激进跳过）

- E2-B2 已确认：大面积跳过 legacy（如 22 张大图跳过）会造成 **14 个 warning→failed、22 个 E1 trace 改变，并丢失 v298/v122 拒绝 trace**。
- 本轮未修改 legacy 调用条件，33 样本中 legacy 调用数保持 **29→29**，legacy 返回文本/bbox/置信度 **0 差异**，GT/scored 覆盖没有丢失 legacy 关键候选。
- 因此没有用“减少 legacy 调用”换速度；后续若要进一步优化，只能在独立分支做逐样本条件触发并重新通过 v272/v275/v298/v122/v149 审计。

### 3.6 GPU 批量推理与精度实验

| 实验 | 参数 | 结果 | 结论 |
|---|---|---:|---|
| FP16 全扫描 | LPRNet autocast FP16 | 33 样本耗时 38.41s；logit max abs diff 0.059；7 个样本最终/E1 改变（v138, v141, v148, v275, v293, v295, v297） | 否决：破坏重点样本 |
| FP16 仅粗扫 | coarse FP16 | 45.94s；v293 改变 | 否决 |
| FP32 端到端 batch | b32 / b48 / b64 / b96 / b128 | 48.0 / 49.59 / 49.95 / 50.82 / 51.69 s；全部 0 差异 | **b32 最优，采纳** |
| 独立微基准 | batch 32…1024 单 patch | b32 0.3422 ms/patch；b64 0.2577；b128 0.2705；b512 0.2766 | 说明孤立微基准与端到端不同，不能假定大 batch 更快；以端到端 b32 为准 |
| 后端/布局 | cudnn benchmark、channels_last | 无稳定端到端收益 | 不启用 |

所有 GPU 前向对比要求使用 CUDA synchronize 计时，不能把异步 launch 当 GPU forward 耗时；本轮正式保留 FP32，未修改模型权重/结构。

### 3.7 TopK 与候选质量

- 未修改 `select_topk_candidates` 的排序、去重、支持数计算规则；保留原有 `SCAN_TOP_K=5`、`SCAN_DEDUP_IOU=0.55`、`SCAN_DEDUP_CONTAINMENT=0.75`、`SCAN_MIN_TEXT_SUPPORT=4` 等门槛。
- 33 样本 TopK 审计：26 个样本 top20 候选列表有变化，7 个样本 top1 文本变化（v139, v145, v149, v157, v173, p071, p087）；但其中**所有样本最终输出与 E1 决策/bbox/置信度均无差异**，且这 7 个样本原本都不是由新滑窗最终确定文本的样本（由 legacy 或过滤决定，v149 的 legacy `T666` E1 trace 完整保留）。
- 未引入“OCR 文本长度”或单一置信度的新评分权重，避免无验证依据的排序改动；v262/v272/v275 的支持数变化可解释，未改变排序结果（详见 §4）。

---

## 4. 33 个 scan 样本详细审计

数据来源：`tools/tmp/e2d_final_audit.json`（最终源码 `adaptive_v1` 全量 33 样本，对照 `e2_experiment_checkpoint.pkl` baseline）。

### 4.1 OCR patch、窗口数与耗时

| 指标 | baseline | adaptive_v1 | 变化 |
|---|---:|---:|---:|
| 33 样本单轮 shadow 耗时 | 53.5 s | 41.75 s | **-22.0%** |
| coarse 窗口总数 | 79,195 | 64,168 | -19.0% |
| fine 窗口总数 | 18,002 | 18,509 | +2.8% |
| 新滑窗 OCR patch | 97,197 | 82,677 | **-14.9%** |
| legacy OCR patch | 53,629 | 53,629 | 0 |
| 总 OCR patch | 150,826 | 136,306 | **-9.6%** |
| legacy 调用样本数 | 29 | 29 | 0 |
| 新滑窗 batch 数 / legacy batch 数 | 384/192 固定大 batch | 32 分块 | 见 §3.6 |

说明：`e2d_final_audit.json` 的 `elapsed_s=41.96` 含 Harness 的 CUDA synchronize 与逐样本快照开销；与同口径 shadow `41.75s` 一致。legacy patch 不变，因为 legacy 生成逻辑与调用条件均未改，仅 OCR 批大小由 192 改为 32。

### 4.2 最终输出与 E1 trace

| 对比项 | 差异数 | 结论 |
|---|---:|---|
| 最终 status / plate_text / bbox / confidence / detection_source | **0** | 完全一致 |
| E1 候选（stage、decision、scan_text、bbox、confidence、reason codes） | **0** | 完全一致 |
| legacy 返回（text、bbox、conf、window_count、等） | **0** | 完全一致，拒绝 trace 保留 |
| `gt_text_in_selected` | **0** | 所有有 GT bbox 的样本无变化 |
| GT 覆盖归零（原 count>0 变 0） | **0** | 无任何关键 GT 覆盖丢失 |
| selected 元数据（support 等） | 3（v262、v272、v275） | 文本/bbox/置信度/rank 均保持，仅支持数变化 |
| Top20 候选列表 | 26 个样本有差异 | 排序/支持数微调，E1/final 0 差异 |
| Top1 文本变化 | 7 个样本 | 均为原本非最终有效候选/legacy 决定样本 |

### 4.3 GT 候选覆盖变化

33 样本 GT 覆盖计数汇总（仅有 GT bbox 的样本参与 count 求和）：

| 阶段 | baseline count 总和 | adaptive count 总和 | 变化 |
|---|---:|---:|---:|
| coarse | 92 | 55 | -37（粗扫更稀疏） |
| fine | 1,023 | 1,084 | +61 |
| scored | 1,040 | 1,077 | +37 |
| selected | 3 | 3 | 0 |

逐样本出现 GT 覆盖计数变化的只有 4 个：

1. **v262**（GT `MH02CB4545`）：coarse count 41→24、max IoU 0.71→0.5345；fine 248→248（无变化）；scored 274→259，max IoU 保持 0.904；selected 候选保持 `02CB4545`（bbox [149,262,227,287]，conf 0.9954），仅 support 22→17。没有丢失有效候选。
2. **v272**（GT `TN21BC6225`）：coarse 25→15；fine 446→436、max IoU 保持 0.8948；scored 433→409、max IoU 保持 0.8948；selected 1→1；候选文本/bbox/conf 完全一致，仅 support 95→81。
3. **v275**（GT `MH12MR0613`）：coarse 26→16、max IoU 0.6829 保持；fine 329→400、scored 333→409；best GT 候选从**不兼容** `0MH12MR061`（rank 81，support 46，gt_iou 0.8512）变为**兼容** `MH12MR0613`（rank 11，support 101，gt_iou 0.7307）；legacy 最终仍返回 `MH12MR0613`（bbox [304,168,412,188]），E1/最终输出一致。该变化为正向改善。
4. **p071**（GT `TN37DS2765`）：coarse/fine/scored count 均为 0→0，max IoU 只有极小数值波动（0.0538→0.0496 等），无有效候选丢失；属于无 GT 重叠候选样本。

结论：coarse 覆盖下降来自粗扫窗口总数 -19%，但 fine/scored 覆盖总体上升且 GT selected 候选数不变；v262/v272 仍保有 250+ 个 GT 重叠 scored 候选，v275 最佳 GT 候选 rank 与兼容性改善，没有关键 GT 候选覆盖退化。

### 4.4 TopK 候选变化

- `top20` 在 26/33 样本中因支持数/次序变化出现列表差异，但 Top1 文本只有 7 个样本改变：
  - v139：`MEWWW`(coarse, supp1) → `TN05N`(fine, supp2)
  - v145：`MW5`(fine, supp5) → `K8Y5552`(fine, supp2)
  - v149：top1 发生变化，但最终 warning/T66N5 与 legacy E1 review `T666` 完整保留
  - v157、v173、p071、p087 同类，均为无最终有效车牌自动成功或由 legacy 兜底的样本
- **没有样本因 TopK 变化导致错误车牌自动成功（wrong auto success）**；最终结果集合与基线完全相同。
- 支持数变化样本：
  - v262：`02CB4545` 22→17（其余 rank 1、bbox、conf 0.9954 不变）
  - v272：`TN21BC6225` 95→81（rank 2、bbox、conf 0.9903 不变）
  - v275：`12MR6613` 9→12、`M1WX` 9→9（文本/bbox/conf/rank 1/第二候选不变）

### 4.5 legacy 调用与贡献变化

- legacy 调用样本：29→29；legacy patch：53,629→53,629；legacy 返回差异：0。
- v272、v275 的 legacy 贡献完全保留：分别返回 `TN21BC6225`、`MH12MR0613`，bbox/conf 与基线一致并进入 E1 review。
- v122、v298 的 legacy 拒绝 trace 完全保留：
  - v122：legacy `T6069`，E1 reject，reasons `scan_area_out_of_range`、`scan_uncorroborated`；
  - v298：legacy `K3953`，E1 reject，reasons `scan_area_out_of_range`、`scan_touches_border`、`scan_uncorroborated`。
- 因此不存在“未执行 legacy 伪装成 E1 已完成”的情况。

### 4.6 GPU 推理耗时与显存/温度

- 正式保留 FP32；未修改权重、未启用混合精度。
- 端到端 batch shadow（33 样本单轮）：b32=48.0s、b48=49.59s、b64=49.95s、b96=50.82s、b128=51.69s；b32 最快且 0 差异。
- 独立 LPRNet 前向微基准（FP32，CUDA synchronize 计时）：batch64 单 patch 0.2577ms、batch32 0.3422ms、batch128 0.2705ms、batch384 0.2737ms；微基准与端到端相反再次证明必须用真实扫描端到端结果决策，不能凭“大 batch 一定快”。
- FP16 单 patch 更快（约 0.1549ms/patch，logit max abs diff 0.059），但 7 个样本最终/E1 改变，**不可用**。
- 显存/温度/利用率：本轮未修改模型与输入分辨率，显存峰值与基线同量级；batch 缩小为 32 后单次前向张量更小，峰值显存不高于基线。由于运行环境未提供可靠的 GPU 温度日志，本报告不虚构温度数值；可以确认无 OOM、无模型重载、无精度降级。

---

## 5. 重点保护样本逐项结果

以下逐项来自 `e2d_final_audit.json`，并与 5 轮全量 dev 的 `rows` 对照；所有样本最终输出与 E1 与基线 **0 差异**。

| 样本 | 保护目标 | 基线结果 | 优化后结果 | 关键 E1 / legacy / 候选说明 |
|---|---|---|---|---|
| **v138** | MP2622 | warning / MP2622 | warning / MP2622 | selected `MP2622` rank1，support 20，conf 0.9979；E1 review（low_area_margin, scan_uncorroborated）完全一致；无 legacy 调用（与基线一致） |
| **v122** | 不产生错误车牌，保留拒绝 trace | failed / 空 | failed / 空 | legacy 返回 `T6069` bbox [1041,207,1669,421]；E1 reject（scan_area_out_of_range, scan_uncorroborated）完整保留 |
| **v295** | SB4650 | warning / SB4650 | warning / SB4650 | selected `SB4650` rank1 support 88 conf 0.999；第二候选 `M3I6` rank112 support45；E1/fine bbox/conf 与基线逐字段一致 |
| **v298** | 安全失败并保留 E1 拒绝 trace | failed / 空 | failed / 空 | legacy 返回 `K3953` bbox [0,262,805,517]；E1 reject（scan_area_out_of_range, scan_touches_border, scan_uncorroborated）完整保留 |
| **v272** | TN21BC6225 | warning / TN21BC6225 | warning / TN21BC6225 | legacy 返回 `TN21BC6225` bbox [167,134,269,153] 完全一致；scan 候选 `TN21BC6225` rank2、conf 0.9903、bbox [168,132,264,156] 不变；support 95→81；E1 legacy review 原因一致 |
| **v275** | MH12MR0613 | warning / MH12MR0613 | warning / MH12MR0613 | legacy 返回 `MH12MR0613` bbox [304,168,412,188] 完全一致；scan 候选 `12MR6613` support 9→12、`M1WX` 9→9；E1 两条 review（legacy/fine）完全一致；GT 最佳候选由不兼容 `0MH12MR061` 改善为兼容 `MH12MR0613`（rank 81→11，support 46→101） |
| **v149** | 保持 warning/T66N5 | warning / T66N5 | warning / T66N5 | legacy 返回 `T666` bbox [49,428,394,581]，E1 review（scan_uncorroborated）完整保留；最终/E1 均 0 差异 |
| **v296** | 保持基线结果，继续待核验 | warning / 皖AB4650 | warning / 皖AB4650 | scan 候选 `SB4650` rank1 support75 conf 0.9992；E1 review 与基线一致；未将该候选提升为自动成功 |
| **v262** | 保留原有有效候选 | warning / MMH02CB4545 | warning / MMH02CB4545 | legacy 返回 `MMH02CB4545` bbox [117,260,243,288] 一致；scan 第 1 候选仍为 `02CB4545`，bbox [149,262,227,287]、conf 0.9954、rank1、geometry 0.9784 全部不变，仅 support 22→17；E1 review（scan_uncorroborated）一致；GT scored 274→259，max IoU 0.904 保持 |
| **v297** | 不允许无依据缩短识别文本 | warning / ISB46 | warning / ISB46 | scan 候选 `ISB46` rank23 support48 conf 0.9784；E1 review（position_unusual, scan_uncorroborated）完整保留；文本未缩短/未改写 |

补充：v296 的 `SB4650` 在基线与优化后均为被 E1 review 的候选，最终输出仍为 `皖AB4650` warning；没有被错误提升为自动成功。v297 的 `ISB46` 基线与优化后完全一致，未出现文本截短。

---

## 6. 全量测试与工程验证

- `pytest -q` 结果：**533 passed, 11 warnings in 70.83s**（baseline 530 passed + 新增 `tests/test_scan_strategy.py` 3 条）。
- 新增测试覆盖：
  1. `adaptive_v1` 粗扫窗口包含 0.075/0.10 小尺度，删除 0.21/0.34/0.42，保持 2.4/4.4 小尺度 aspect，窗口数少于基线 2205；
  2. 切换 `SCAN_STRATEGY=baseline` 恢复 2205 个窗口和原宽度档位；显式 `width_fractions/aspects` 仍优先；
  3. `_scan_ocr_batch_size()` 在 `adaptive_v1` 返回 32/32，在 `baseline` 返回 384/192。
- 全量 dev 5 轮基线通过 `PLATE_SCAN_STRATEGY=baseline` 实测，回退可用；优化后准确率/字符准确率/逐类别与基线完全一致。
- 全部修改仅涉及 `src/config.py`、`src/scan_candidates.py`、`src/pipeline.py`、`tests/test_scan_strategy.py`，可由独立 commit 回滚；新增报告文件不覆盖任何历史报告或原始数据。
- 原始数据、GT、模型权重/结构、E1 规则、CTC 解码、字符映射、人工复核状态机与审计历史均未修改。

---

## 7. 优化后性能 5 轮明细（dev 280，默认 `adaptive_v1`）

| 轮次 | mean (ms) | median (ms) | P95 (ms) | P99 (ms) | max (ms) | 整牌/字符 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 166.390 | 13.206 | 1274.896 | 1711.217 | 1938.613 | 162/195；1294/1357 |
| 2 | 163.191 | 13.125 | 1276.937 | 1703.186 | 1931.578 | 同上 |
| 3 | 163.516 | 13.146 | 1271.545 | 1686.792 | 1945.144 | 同上 |
| 4 | 163.390 | 13.054 | 1262.199 | 1681.564 | 1940.123 | 同上 |
| 5 | 163.027 | 13.191 | 1270.079 | 1697.613 | 1962.778 | 同上 |
| **均值** | **163.903** | **13.144** | **1271.131** | **1696.074** | **1943.647** | **83.08% / 95.36%** |
| **中位数** | **163.390** | **13.146** | **1271.545** | **1697.613** | **1940.123** | 同上 |

相对基线的变化（5 轮均值）：

| 指标 | baseline 均值 | adaptive 均值 | 变化 |
|---|---:|---:|---:|
| mean | 195.551 ms | 163.903 ms | **-16.18%** |
| median | 13.501 ms | 13.144 ms | -2.64% |
| P95 | 1512.377 ms | 1271.131 ms | **-15.95%** |
| P99 | 2120.534 ms | 1696.074 ms | **-20.02%** |
| max | 2401.633 ms | 1943.647 ms | -19.07% |

准确率逐类别也与基线一致：C1 35/35、C2 27/35、C3 13/15、C5 25/28、C6 19/21、C7 5/5、P1 18/21、P2 6/14、P3 10/14、P5 4/7；mainland 175 为 146/175（83.43%，字符 96.13%），195 reliable 总计 162/195（83.08%，字符 1294/1357=95.36%）。

---

## 8. 验收对照与未达标说明

| 项目 | 目标 | 实际 | 结论 |
|---|---|---|---:|
| 整牌准确率 | ≥82.56% | 83.08%（162/195） | 通过 |
| 字符准确率 | ≥95.02% | 95.36%（1294/1357） | 通过 |
| 错误自动成功增加 | 不允许 | 0 | 通过 |
| 重点样本未解释回归 | 不允许 | 0；v262/v272/v275 仅支持数等可解释元数据变化 | 通过 |
| 关键 GT 候选覆盖丢失 | 不允许 | 0；`gt_text_in_selected` 0 差异，GT 归零 0 | 通过 |
| E1 规则/拒绝 trace | 完整保留 | E1 diff 0，v122/v298 trace 完整 | 通过 |
| legacy 功能/贡献 | 不丢失 | 调用 29→29，返回 0 差异，v272/v275 保留 | 通过 |
| dev 平均耗时 | 尽量降低 20%～30% | **-16.18%**（33 scan 子集 -22.0%） | **未完全达到 20% 下限** |
| P95 | 尽量降低 20% | **-15.95%** | **未完全达到 20%** |
| P99 | 不明显恶化 | **-20.02%** | 通过（显著改善） |
| OCR patch | 明显下降 | 新滑窗 -14.9%，总 -9.6%，coarse -19.0% | 通过 |
| 工程要求 | 可回滚、可开关、有测试 | 3 文件改动 + 1 测试文件 + baseline 环境变量回退 + 533 passed | 通过 |

**为什么全量只到 -16%**：33 个 `recognition_scan` 样本本身平均耗时下降约 22%，但 dev 280 中其余 247 张图走 YOLO/裁剪路径、不受扫描网格与 OCR batch 影响，固定耗时稀释了全量平均值。为了不降低准确率/E1/重点样本，本轮没有继续删除关键宽度档、没有降低 legacy 密度、没有跳过 legacy 调用、没有启用 FP16，也没有放宽 TopK/E1 门槛，因此性能目标只部分达成。这是有意的质量优先取舍，而不是未验证的遗漏。

---

## 9. 最终保留与放弃的优化

### 最终保留（adaptive_v1）

1. 粗扫宽度删除 `0.21/0.34/0.42`，保留 `0.075/0.10/0.16/0.27`。
2. 保留全部 baseline aspect（特别是 `2.6`），小尺度 step/aspect/y_start 全部不变。
3. scan/legacy OCR batch 统一为 32（FP32），通过 `_scan_ocr_batch_size()` 可回退 384/192。
4. 新增 `SCAN_STRATEGY` + `PLATE_SCAN_STRATEGY=baseline` 回退机制与 3 条回归测试。
5. 完整保留 E1、legacy 调用/返回、GT 覆盖与所有错误拒绝 trace。

### 放弃的优化

1. legacy 网格稀疏化（step 0.70~0.90）：改变 legacy 候选和拒绝 trace。
2. 新滑窗粗扫 step 80/90/100：关键样本回归。
3. 删除 aspect 2.6 或 5.2、删除 width 0.16/0.27/0.10：v262/v275/v295/v296/v177 等回归。
4. 删除 width 0.34：不能恢复 v262 候选，收益小；最终只作为对照记录。
5. 小尺度 step 1.00：破坏 v138/v295/v297/v298 等核心样本。
6. FP16 全扫描/仅粗扫：关键样本 E1/最终改变。
7. cudnn.benchmark / channels_last / 更大 batch：无稳定端到端收益。
8. 图像梯度/方差预筛 seed：top600/top800 对弱边缘小牌召回不足。
9. 跳过 legacy 调度：丢失 v298/v122 拒绝 trace、14 个 warning→failed。
10. TopK 新评分权重/文本长度规则：未引入无验证依据的改动；现有支持数/几何排序保持。

---

## 10. 交付物与复现入口

- 报告：`docs/e2_d_autonomous_optimization.md`（本文件）
- 结构化报告：`results/reports/e2_d_autonomous_optimization.json`
- 完整源码/测试 diff：`results/reports/e2_d_code_changes.diff`
- 新增测试：`tests/test_scan_strategy.py`
- 源码改动：`src/config.py`、`src/scan_candidates.py`、`src/pipeline.py`
- 原始测量证据（保留于 `tools/tmp`，未纳入历史报告）：`e2d_baseline_5r.json`、`e2d_adaptive_final_5r.json`、`e2d_final_audit.json`、`e2d_shadow_combo.json`、`e2d_shadow_keep26.json`、`e2d_shadow_fp16.json`、`e2d_shadow_scan.json`、`e2d_legacy_variants.json`、`e2d_pytest.txt`
- 回退命令：
  ```powershell
  $env:PLATE_SCAN_STRATEGY='baseline'
  ```
  重新启动 Python 进程即可恢复基线策略；默认（不设该变量）为 `adaptive_v1`。
- 独立 commit：见本轮 Git 提交记录；提交前只暂存 E2-D 的源码、测试、报告、JSON 与 diff 文件，不纳入 `tools/tmp` 临时产物和仓库根目录的历史未跟踪文件。