#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成「性能优化与瓶颈分析」章（第 10 章）专用图。

数据来源（全部为真实产物，不手填数字）：
- docs/reports/baseline_v1/experiment_results.json   旧版 exp11（16:43 口径）dev 280 各阶段均值
- results/experiments/_archive/baseline_v1_16h43/exp11/{gpu,cpu}_per_sample.csv
                                                     旧版同样本（v001/p001/p031）3 次重复逐图
- results/reports/experiment_results.json            新版 exp11（同协议 dev 280）
- results/reports/benchmark_summary.json             单图微基准（baseline/final，warmup 20 + 100 次/样本）
- results/benchmark/<tag>_<gpu|cpu>_meta.json        同上（逐样本统计）

用法：
  .venv/Scripts/python.exe scripts/make_perf_figures.py
  .venv/Scripts/python.exe scripts/make_perf_figures.py --only baseline,exp11,bench
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
REPORTS = ROOT / "results" / "reports"
BASELINE_JSON = REPORTS / "baseline_v1" / "experiment_results.json"
NEW_JSON = REPORTS / "experiment_results.json"
BENCH_SUMMARY = REPORTS / "benchmark_summary.json"
ARCHIVE_EXP11 = ROOT / "results" / "experiments" / "_archive" / "baseline_v1_16h43" / "exp11"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#fbfcfe"
plt.rcParams["axes.edgecolor"] = "#c9d3df"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "#e3e9f0"
plt.rcParams["grid.linewidth"] = 0.7
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["savefig.facecolor"] = "white"

C = {
    "gpu": "#1f6f8b", "cpu": "#d9822b", "old": "#9aa5b1", "new": "#2a9d8f",
    "accent": "#c0392b", "ink": "#1f2a37", "muted": "#6b7785", "blue": "#2b6cb0",
    "gold": "#c9932a", "purple": "#6b46c1", "green": "#2f855a",
}
SAMPLES = ["v001", "p001", "p031"]
SAMPLE_LABEL = {"v001": "v001 车辆图（C1）", "p001": "p001 裁剪图（P1 蓝牌）", "p031": "p031 裁剪图（P2 绿牌 8 位）"}

# 旧 exp11 字段 → 统一 stage 名
OLD_MAP = {
    "wall": ["wall_ms", "wall"], "total": ["total_ms", "total_inference_ms", "total_inference"],
    "detection": ["detection_ms", "detection_time_ms", "detection"],
    "perspective": ["perspective_ms", "perspective_time_ms", "perspective"],
    "enhancement": ["enhancement_ms", "enhancement_time_ms", "enhancement"],
    "recognition": ["recognition_ms", "recognition_time_ms", "recognition"],
    "quality": ["quality_ms", "quality_time_ms", "quality_total"],
    "quality_original": ["quality_original_ms", "quality_original"],
}
STAGE_LABEL = {
    "wall": "端到端 wall（含原图质量/保存前全流程）",
    "total": "核心推理 total（检测+透视+增强+识别）",
    "detection": "YOLO 检测",
    "perspective": "透视矫正",
    "enhancement": "增强（质量分析+增强）",
    "recognition": "LPRNet 识别",
    "quality": "质量分析合计（原图+矫正车牌）",
    "quality_original": "原图质量分析（另计）",
}


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _stage(d: dict, name: str):
    """从统计字典中取统一 stage 的均值；兼容旧/新字段命名。"""
    if not isinstance(d, dict):
        return None
    for key in OLD_MAP.get(name, [name]):
        v = d.get(key)
        if isinstance(v, dict):
            for k in ("mean", "mean_ms"):
                if isinstance(v.get(k), (int, float)):
                    return float(v[k])
        elif isinstance(v, (int, float)):
            return float(v)
    return None


def _exp11_devices(path: Path):
    """返回 {device: {sample_group: {stage: mean}}}，兼容 all_280/cars_210/crops_70 命名。"""
    d = _load(path)
    if not d:
        return {}
    e11 = (d.get("experiments") or {}).get("exp11") or {}
    devs = e11.get("devices") or {}
    out = {}
    for dev in ("gpu", "cpu"):
        dd = devs.get(dev) or {}
        grp = {}
        for key, val in dd.items():
            if not isinstance(val, dict):
                continue
            if key in ("all_280", "all280"):
                g = "all_280"
            elif key in ("cars_210", "cars210"):
                g = "cars_210"
            elif key in ("crops_70", "crops70"):
                g = "crops_70"
            else:
                continue
            grp[g] = {st: _stage(val, st) for st in OLD_MAP if _stage(val, st) is not None}
        out[dev] = grp
    return out


def _old_same_samples():
    """旧版 exp11 同样本 v001/p001/p031 的 3 次重复均值（来自归档逐图 CSV）。"""
    out = {}
    for dev in ("gpu", "cpu"):
        p = ARCHIVE_EXP11 / f"{dev}_per_sample.csv"
        if not p.is_file():
            continue
        rows = list(csv.DictReader(open(p, "r", encoding="utf-8-sig", newline="")))
        by = {}
        for r in rows:
            by.setdefault(r.get("id"), []).append(r)
        dv = {}
        for sid in SAMPLES:
            recs = by.get(sid) or []
            if not recs:
                continue
            st = {}
            for name, cols in OLD_MAP.items():
                for col in cols:
                    vals = []
                    for r in recs:
                        try:
                            v = float(r.get(col))
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(v):
                            vals.append(v)
                    if vals:
                        st[name] = round(sum(vals) / len(vals), 3)
                        break
            dv[sid] = st
        out[dev] = dv
    return out


def _bar_labels(ax, bars, fmt="{:.2f}", pad=0.02, fs=7.8, color="#1f2a37"):
    xmax = ax.get_xlim()[1]
    for b in bars:
        w = b.get_width()
        if w is None:
            continue
        ax.text(w + xmax * pad, b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", ha="left", fontsize=fs, color=color)


def _save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / name
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"[perf-fig] 已生成 {out.relative_to(ROOT)}")


# ══════════════════════════════════════════════════════════════════════
# 图 10-1  优化前基线：旧版 exp11（16:43 口径）
# ══════════════════════════════════════════════════════════════════════
def fig_baseline():
    base = _exp11_devices(BASELINE_JSON)
    same = _old_same_samples()
    if not base and not same:
        print("[perf-fig] 跳过 perf_baseline_stages：缺少 baseline_v1 数据")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    ax = axes[0]
    stages = ["wall", "total", "detection", "perspective", "enhancement", "recognition", "quality"]
    y = list(range(len(stages)))[::-1]
    h = 0.36
    for i, (dev, col) in enumerate((("gpu", C["gpu"]), ("cpu", C["cpu"]))):
        vals = [((base.get(dev) or {}).get("all_280") or {}).get(s) for s in stages]
        yy = [v - h / 2 if i == 0 else v + h / 2 for v in y]
        bars = ax.barh(yy, [v if v else 0 for v in vals], height=h, color=col,
                       label=f"{'GPU（RTX 5060 Laptop）' if dev == 'gpu' else 'CPU（Ryzen 9 7845HX，默认线程）'}",
                       edgecolor="white", linewidth=0.6, zorder=3)
        for b, v in zip(bars, vals):
            if v:
                ax.text(v * 1.06, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", ha="left",
                        fontsize=7.8, color=C["ink"])
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([STAGE_LABEL[s] for s in stages], fontsize=8.6)
    ax.set_xlabel("平均耗时（ms，对数刻度）", fontsize=9)
    ax.set_title("(a) 旧版 exp11：dev 280 各阶段平均耗时（GPU vs CPU）", fontsize=10.5, loc="left", color=C["ink"])
    ax.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.92)
    ax.set_xlim(0.8, 900)

    ax = axes[1]
    sids = [s for s in SAMPLES if s in (same.get("gpu") or {})]
    if sids:
        xs = list(range(len(sids)))
        w = 0.34
        for i, (dev, col) in enumerate((("gpu", C["gpu"]), ("cpu", C["cpu"]))):
            wall = [(same.get(dev, {}).get(s, {}) or {}).get("wall") for s in sids]
            tot = [(same.get(dev, {}).get(s, {}) or {}).get("total") for s in sids]
            off = -w / 2 if i == 0 else w / 2
            b1 = ax.bar([x + off for x in xs], [v or 0 for v in wall], width=w * 0.92, color=col,
                        label=f"{dev.upper()} wall（端到端）", zorder=3, edgecolor="white", linewidth=0.5)
            b2 = ax.bar([x + off for x in xs], [v or 0 for v in tot], width=w * 0.92, color=col,
                        alpha=0.45, hatch="//", label=f"{dev.upper()} total（核心推理）", zorder=3,
                        edgecolor="white", linewidth=0.5)
            for b, v in list(zip(b1, wall)) + list(zip(b2, tot)):
                if v:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{v:.1f}",
                            ha="center", va="bottom", fontsize=7.0, color=C["ink"])
        ax.set_xticks(xs)
        ax.set_xticklabels([SAMPLE_LABEL[s] for s in sids], fontsize=8.4)
        ax.set_ylabel("耗时（ms）", fontsize=9)
        ax.set_title("(b) 旧版同样本：v001 / p001 / p031（3 次重复均值）", fontsize=10.5, loc="left", color=C["ink"])
        ax.legend(fontsize=7.2, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
        ax.set_ylim(0, max([110] + [((same.get(dev, {}).get(s, {}) or {}).get("wall") or 0) for dev in ("gpu", "cpu") for s in sids]) * 1.3)
    fig.suptitle("图 10-1  优化前基线（旧版 exp11，16:43 口径；数据来源：docs/reports/baseline_v1/）",
                 fontsize=13, fontweight="bold", color=C["ink"], y=1.02)
    fig.text(0.5, -0.03,
             "说明：旧版 exp11 为 dev 280 逐图 3 次重复取均值；同样本 v001/p001/p031 来自旧版逐图 CSV（归档）。"
             "该图仅作「优化前」参照，不与新版数字混合。",
             ha="center", fontsize=8, color=C["muted"])
    fig.tight_layout()
    _save(fig, "perf_baseline_stages.png")


# ══════════════════════════════════════════════════════════════════════
# 图 10-2  优化前后同协议对比：旧版 16:43 vs 新代码（dev 280，exp11）
# ══════════════════════════════════════════════════════════════════════
def fig_exp11_before_after():
    old = _exp11_devices(BASELINE_JSON)
    new = _exp11_devices(NEW_JSON)
    stages = ["detection", "perspective", "quality", "enhancement", "recognition", "total", "wall"]
    if not old or not new or not (new.get("gpu") or {}).get("all_280"):
        print("[perf-fig] 跳过 perf_before_after_exp11：缺少新版 exp11 数据")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharey=True)
    y = list(range(len(stages)))[::-1]
    h = 0.36
    for ax, dev in zip(axes, ("gpu", "cpu")):
        o = (old.get(dev) or {}).get("all_280") or {}
        n = (new.get(dev) or {}).get("all_280") or {}
        ov = [o.get(s) for s in stages]
        nv = [n.get(s) for s in stages]
        b1 = ax.barh([v + h / 2 for v in y], [v or 0 for v in ov], height=h, color=C["old"],
                     label="旧版（16:43 基线）", zorder=3, edgecolor="white", linewidth=0.6)
        b2 = ax.barh([v - h / 2 for v in y], [v or 0 for v in nv], height=h, color=C["new"],
                     label="优化后（新代码）", zorder=3, edgecolor="white", linewidth=0.6)
        for b, v in zip(b1, ov):
            if v:
                ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", ha="left",
                        fontsize=7.0, color="#6b7785")
        for b, v in zip(b2, nv):
            if v:
                ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", ha="left",
                        fontsize=7.6, color=C["ink"], fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([STAGE_LABEL[s] for s in stages], fontsize=8.6)
        ax.set_xlabel("平均耗时（ms，线性刻度，n=280）", fontsize=9)
        ax.set_title(f"({'ab'[0 if dev == 'gpu' else 1]}) {dev.upper()}：dev 280 各阶段均值（旧 → 新）",
                     fontsize=10.5, loc="left", color=C["ink"])
        ax.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.92)
        mx = max([v for v in (ov + nv) if v] or [1])
        ax.set_xlim(0, mx * 1.28)
        # 在 bar 右端追加「×倍速」标注
        for i, (a, b) in enumerate(zip(ov, nv)):
            if a and b and b > 0 and (a / b >= 1.15):
                ax.text(max(a, b) * 1.13 + mx * 0.02, y[i], f"×{a / b:.2f}", va="center", ha="left",
                        fontsize=7.2, color=C["accent"], fontweight="bold")
    fig.suptitle("图 10-2  优化前后同协议对比（dev 280 全量；旧版 16:43 基线 vs 新代码重跑）",
                 fontsize=13, fontweight="bold", color=C["ink"], y=1.02)
    fig.text(0.5, -0.035,
             "数据来源：旧 = docs/reports/baseline_v1/experiment_results.json → exp11；新 = results/reports/experiment_results.json → exp11。"
             "两侧均为 warmup 后每图 3 次重复取均值再汇总（同协议、同样本）；× 倍速 = 旧均值 / 新均值（仅标注 ≥1.15× 的项）。",
             ha="center", fontsize=8, color=C["muted"])
    fig.tight_layout()
    _save(fig, "perf_before_after_exp11.png")


# ══════════════════════════════════════════════════════════════════════
# 图 10-3  单图微基准与 10 ms 目标对照（benchmark）
# ══════════════════════════════════════════════════════════════════════
def _bench_runs(summary):
    runs = summary.get("runs") or []
    out = {}
    for r in runs:
        out[(r.get("tag"), r.get("device"), r.get("sample_id"))] = r
    return out


# 图/报告用短名 → benchmark_summary.runs[].stages 实际键名
_BENCH_KEY = {
    "wall": "wall", "total": "total_inference", "detection": "detection",
    "perspective": "perspective", "enhancement": "enhancement", "recognition": "recognition",
    "quality": "quality_total", "quality_original": "quality_original", "other": "other",
}


def _bench_stage(run, stage):
    d = ((run or {}).get("stages") or {}).get(_BENCH_KEY.get(stage, stage)) or {}
    return d.get("mean_ms")


def fig_benchmark():
    s = _load(BENCH_SUMMARY)
    if not s:
        print("[perf-fig] 跳过 perf_benchmark_10ms：缺少 results/reports/benchmark_summary.json")
        return
    runs = _bench_runs(s)
    old_same = _old_same_samples()
    tags = sorted({k[0] for k in runs})
    devs = sorted({k[1] for k in runs})
    final_tag = "final" if "final" in tags else tags[-1]
    base_tag = "baseline" if "baseline" in tags else None
    sids = [x for x in SAMPLES if any(k[2] == x for k in runs if k[0] == final_tag)]
    if not sids:
        print("[perf-fig] 跳过 perf_benchmark_10ms：无样本数据")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.4), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})

    # (a) 优化后（final）GPU：wall / total / detection / perspective / quality 与 10 ms 线
    ax = axes[0]
    stg = [("wall", "端到端 wall", C["new"]), ("total", "核心推理 total", C["blue"]),
           ("detection", "YOLO 检测", C["gold"]), ("perspective", "透视矫正", C["purple"]),
           ("recognition", "LPRNet 识别", C["green"]), ("quality", "质量分析合计", "#8a94a6")]
    n = len(stg)
    w = 0.8 / n
    x = list(range(len(sids)))
    for i, (st, lab, col) in enumerate(stg):
        vals = []
        for sid in sids:
            vals.append(_bench_stage(runs.get((final_tag, "gpu", sid)), st))
        bars = ax.bar([v - 0.4 + w * (i + 0.5) for v in x], [v if v is not None else 0 for v in vals],
                      width=w * 0.92, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            if v is not None and v > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=6.6, rotation=90, color=C["ink"])
    ax.axhline(10.0, color=C["accent"], ls="--", lw=1.3, zorder=2)
    ax.text(len(sids) - 0.52, 10.4, "10 ms 目标线", color=C["accent"], fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([SAMPLE_LABEL[s].replace("（", "\n（") for s in sids], fontsize=7.8)
    ax.set_ylabel("单次调用平均耗时（ms）", fontsize=9)
    ax.set_title("(a) 优化后 GPU：分阶段均值 vs 10 ms 目标", fontsize=10.3, loc="left", color=C["ink"])
    ax.legend(fontsize=6.8, loc="upper left", ncol=2, frameon=True, framealpha=0.92)
    ymax = max([v for (t, d, sid) in runs if t == final_tag and d == "gpu"
                for st in ("wall", "total", "detection", "perspective", "recognition", "quality")
                for v in [_bench_stage(runs.get((t, d, sid)), st)] if v is not None] or [10])
    ax.set_ylim(0, ymax * 1.42)

    # (b) 优化前后（baseline→final 若存在；否则旧版 exp11 同样本 → final）
    ax = axes[1]
    src_note = "benchmark baseline → final"
    if base_tag:
        before_key = lambda sid: _bench_vals(runs.get((base_tag, "gpu", sid)))
        src_note = "benchmark baseline 19:49"
    else:
        before_key = lambda sid: _old_same_vals(old_same.get("gpu", {}).get(sid))
        src_note = "旧版 exp11 同样本"
    cats = [("wall", "端到端 wall"), ("total", "核心推理 total"), ("detection", "YOLO 检测")]
    w = 0.125
    for i, (st, lab) in enumerate(cats):
        bv = [before_key(sid).get(st) for sid in sids]
        fv = [_bench_stage(runs.get((final_tag, "gpu", sid)), st) for sid in sids]
        b1 = ax.bar([v - 0.40 + w * (i + 0.5) for v in x], [v or 0 for v in bv], width=w * 0.9,
                    color=C["old"], alpha=0.9, hatch=["", "//", ".."][i],
                    label=f"{lab}：优化前", zorder=3, edgecolor="white", linewidth=0.4)
        b2 = ax.bar([v + 0.02 + w * (i + 0.5) for v in x], [v or 0 for v in fv], width=w * 0.9,
                    color=[C["new"], C["blue"], C["gold"]][i], label=f"{lab}：优化后", zorder=3,
                    edgecolor="white", linewidth=0.4)
        for b, v in list(zip(b1, bv)) + list(zip(b2, fv)):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=5.8, rotation=90, color=C["ink"])
    ax.axhline(10.0, color=C["accent"], ls="--", lw=1.3, zorder=2)
    ax.text(len(sids) - 0.52, 10.4, "10 ms", color=C["accent"], fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("（", "\n（") for s in [SAMPLE_LABEL[s] for s in sids]], fontsize=7.8)
    ax.set_title(f"(b) GPU：优化前（{src_note}）→ 优化后 wall / total / 检测", fontsize=9.6, loc="left", color=C["ink"])
    ax.legend(fontsize=6.4, loc="upper left", ncol=1, frameon=True, framealpha=0.92)
    ymax2 = max([v for sid in sids for v in list(before_key(sid).values()) + list(_bench_vals(runs.get((final_tag, "gpu", sid))).values()) if v] or [10])
    ax.set_ylim(0, ymax2 * 1.45)

    # (c) CPU 端到端：wall / total / 检测（与 10 ms 线对照）
    ax = axes[2]
    if "cpu" in devs:
        for i, (st, lab, col) in enumerate((("wall", "端到端 wall", C["cpu"]), ("total", "核心推理 total", "#e0a458"),
                                            ("detection", "YOLO 检测", "#b5651d"))):
            vals = [_bench_stage(runs.get((final_tag, "cpu", sid)), st) for sid in sids]
            bars = ax.bar([v - 0.27 + 0.27 * i for v in x], [v or 0 for v in vals], width=0.25, color=col,
                          label=lab, zorder=3, edgecolor="white", linewidth=0.4)
            for b, v in zip(bars, vals):
                if v:
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.7, f"{v:.1f}",
                            ha="center", va="bottom", fontsize=6.3, rotation=90, color=C["ink"])
        ax.axhline(10.0, color=C["accent"], ls="--", lw=1.3, zorder=2)
        ax.text(len(sids) - 0.52, 10.8, "10 ms", color=C["accent"], fontsize=8, ha="right", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("（", "\n（") for s in [SAMPLE_LABEL[s] for s in sids]], fontsize=7.8)
        ax.set_title("(c) 优化后 CPU：端到端 vs 10 ms", fontsize=10.3, loc="left", color=C["ink"])
        ax.legend(fontsize=6.8, loc="upper left", frameon=True, framealpha=0.92)
        ymax3 = max([v for sid in sids for st in ("wall", "total", "detection")
                     for v in [_bench_stage(runs.get((final_tag, "cpu", sid)), st)] if v is not None] or [10])
        ax.set_ylim(0, ymax3 * 1.42)
    else:
        ax.axis("off")

    gpu_note = ""
    try:
        g = next(r for r in (s.get("runs") or []) if r.get("tag") == final_tag and r.get("device") == "gpu")
        gpu_note = "；".join(g.get("config", {}).get("active_optimizations", []) or []) if isinstance(g.get("config"), dict) else ""
    except Exception:
        pass
    fig.suptitle("图 10-3  单图微基准与 10 ms 目标对照（warmup 20 + 正式 100 次/样本；预解码 ndarray，不含读图/写盘）",
                 fontsize=12.5, fontweight="bold", color=C["ink"], y=1.02)
    fig.text(0.5, -0.035,
             f"数据来源：results/reports/benchmark_summary.json（final={final_tag}）；(b) 优化前 = {src_note}"
             "（benchmark baseline 为 19:49 状态：已含角点排序与 ROI 透视，但检测走 predict、质量分析为旧实现）。"
             "裁剪图无检测/透视阶段（直通）；「10 ms 目标」按墙钟 wall 与核心推理 total 分别对照。",
             ha="center", fontsize=8, color=C["muted"])
    fig.tight_layout()
    _save(fig, "perf_benchmark_10ms.png")


def _bench_vals(run):
    out = {}
    for st in ("wall", "total", "detection", "perspective", "enhancement", "recognition",
               "quality", "quality_original", "other"):
        v = _bench_stage(run, st)
        if v is not None:
            out[st] = v
    return out


def _old_same_vals(st):
    """旧 exp11 同样本阶段名 → 图用短名。"""
    out = {}
    m = {"wall": "wall", "total": "total_inference", "detection": "detection",
         "perspective": "perspective", "quality": "quality_total",
         "enhancement": "enhancement", "recognition": "recognition"}
    for short, name in m.items():
        if st and st.get(name) is not None:
            out[short] = st[name]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="baseline,exp11,bench 逗号分隔；缺省全部")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    tasks = {"baseline": fig_baseline, "exp11": fig_exp11_before_after, "bench": fig_benchmark}
    for name, fn in tasks.items():
        if only and name not in only:
            continue
        fn()
    print("[perf-fig] 完成")


if __name__ == "__main__":
    sys.exit(main())
