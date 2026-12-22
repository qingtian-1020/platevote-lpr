#!/usr/bin/env python
"""生成实验图表 docs/figures/exp_*.png（全部数值来自 results/reports/experiment_results.json
与 results/experiments/** 原始记录，不手写数字）。

图清单：
  exp01_recognition.png          各场景整牌 + 字符准确率（含 n、分子/分母）
  exp02_detection.png            C1/C2/C3/C5/C6/AMVD 检测 P/R/F1 与阈值敏感性
  exp03_enhancement_ab.png       增强 A/B：三模式准确率、配对 Δ、按类别 a_only/b_only
  exp04_timing.png               CPU vs GPU：各阶段耗时、逐图耗时分布、加速比
  exp05_status.png               各场景状态分布（success/warning/failed）与复核率
  exp06_channel_order.png        BGR vs RGB 消融：整牌/字符、车辆/裁剪、逐类
  exp07_stability.png            exp12 稳定性：耗时漂移、内存时间线、重复一致性
  exp08_enhancement_quality.png  各场景增强前后质量（before/after/Δ）与触发率

用法：.venv/Scripts/python.exe scripts/experiments/make_figures.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = ROOT / "results" / "experiments"
REPORT_DIR = ROOT / "results" / "reports"
GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"

RES_PATH = REPORT_DIR / "experiment_results.json"
# 可选参数：--keep-going（单图失败继续）与 --out-dir <dir>（默认 docs/figures；可写 results/reports/figures）
_ARGV = sys.argv[1:]
OUT = "--keep-going" if "--keep-going" in _ARGV else None
FIG_DIR = (ROOT / "docs" / "figures")
if "--out-dir" in _ARGV:
    FIG_DIR = Path(_ARGV[_ARGV.index("--out-dir") + 1]).resolve()

# ── 中文字体 ───────────────────────────────────────────────────
for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf",
           r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\Deng.ttf"):
    if os.path.exists(fp):
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "axes.titlesize": 12.5,
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "figure.facecolor": "white",
})

# 配色（色盲友好）
C_SCENE = "#3B7EA1"
C_CROP = "#2A9D8F"
C_AB = "#E9A23B"
C_FULL = "#7B5EA7"
C_BGR = "#C0504D"
C_RGB = "#4F81BD"
C_GPU = "#2E86AB"
C_CPU = "#E07A5F"
C_OK, C_WARN, C_FAIL, C_ERR = "#4C9F70", "#E8B04B", "#C0504D", "#7A4E2D"


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def g(obj, *keys, default=None):
    """安全取嵌套字段。"""
    cur = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def gany(obj, keys, default=None):
    for k in keys:
        v = g(obj, k, default=None) if isinstance(obj, dict) else None
        if v is not None:
            return v
    return default


def pct(x) -> float:
    return 0.0 if x is None else float(x) * 100.0


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [fig] {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.0f} KB)")


# ── 加载数据 ──────────────────────────────────────────────────
if not RES_PATH.exists():
    raise SystemExit(f"缺少 {RES_PATH}；请先运行 scripts/experiments/analysis.py")
RES = jload(RES_PATH)
EXPS = RES["experiments"]
ABL = RES["ablation_bgr_rgb"]
BLIND = RES.get("blind_30") or {}
FAIL = RES.get("failures") or {}

GT = list(csv.DictReader(GT_CSV.open(encoding="utf-8-sig")))
for r in GT:
    r["_id"] = r["id"]
GT_BY_ID = {r["id"]: r for r in GT}

MASTER_ROWS = jload(EXP_DIR / "master" / "per_sample.json")
PASS1_ROWS = jload(EXP_DIR / "exp12" / "pass1_per_sample.json")
PASS2_ROWS = jload(EXP_DIR / "exp12" / "pass2_per_sample.json")
FINAL = {}
for r in MASTER_ROWS:
    if r.get("eval_split") != "blind":
        FINAL[r["id"]] = r
for r in PASS1_ROWS:
    if r.get("eval_split") == "blind":
        FINAL[r["id"]] = r


# ── 场景标签（与 analysis 的分组一致）────────────────────────────
def scene_label(row) -> str:
    c, s = row["cat_code"], row["sub_name"]
    if c == "C1":
        return "C1 正常光照车辆"
    if c == "C2":
        return "C2 Rotate 旋转" if "Rotate" in s else "C2 Tilt 倾斜"
    if c == "C3":
        if "DB" in s:
            return "C3 夜间 CCPD-DB"
        if "Night" in s:
            return "C3 夜间 adverse"
        return "C3 澳门夜间雨街"
    if c == "C4":
        if "雨天" in s:
            return "C4 雨天 DAWN"
        if "Foggy" in s:
            return "C4 雾天 adverse"
        return "C4 雾天 DAWN"
    if c == "C5":
        return "C5 Blur 模糊" if "Blur" in s else "C5 FN 远距小牌"
    if c == "C6":
        return "C6 反光/遮挡 Challenge"
    if c == "C7":
        if "外国" in s:
            return "C7 外国 AMVD"
        if "澳门" in s:
            return "C7 澳门车辆"
        return "C7 香港街景"
    return {"P1": "P1 蓝牌裁剪", "P2": "P2 绿牌 8 位", "P3": "P3 港澳裁剪",
            "P4": "P4 外国裁剪", "P5": "P5 模糊/远距/旋转裁剪"}.get(c, c)


SCENE_ORDER = ["C1 正常光照车辆", "C2 Rotate 旋转", "C2 Tilt 倾斜", "C3 夜间 CCPD-DB", "C3 夜间 adverse",
               "C3 澳门夜间雨街", "C4 雨天 DAWN", "C4 雾天 DAWN", "C4 雾天 adverse", "C5 Blur 模糊",
               "C5 FN 远距小牌", "C6 反光/遮挡 Challenge", "C7 外国 AMVD", "C7 澳门车辆", "C7 香港街景",
               "P1 蓝牌裁剪", "P2 绿牌 8 位", "P3 港澳裁剪", "P4 外国裁剪", "P5 模糊/远距/旋转裁剪"]

# ══════════════════════════════════════════════════════════════
# 图 1：各场景整牌 + 字符准确率
# ══════════════════════════════════════════════════════════════
def fig_recognition():
    e = EXPS
    items = [
        ("C1 正常光照车辆 (exp01)", g(e, "exp01", "groups", "C1", "recognition"), C_SCENE),
        ("P1 蓝牌裁剪 (exp01)", g(e, "exp01", "groups", "P1", "recognition"), C_CROP),
        ("C3 夜间 CCPD-DB (exp02)", g(e, "exp02", "groups", "CCPD_DB", "recognition"), C_SCENE),
        ("C2 Rotate 旋转 (exp04)", g(e, "exp04", "groups", "Rotate", "recognition"), C_SCENE),
        ("C2 Tilt 倾斜 (exp04)", g(e, "exp04", "groups", "Tilt", "recognition"), C_SCENE),
        ("C5 Blur 模糊 (exp05)", g(e, "exp05", "groups", "Blur", "recognition"), C_SCENE),
        ("C5 FN 远距小牌 (exp05)", g(e, "exp05", "groups", "FN", "recognition"), C_SCENE),
        ("C6 反光/遮挡 Challenge (exp06)", g(e, "exp06", "groups", "Challenge", "recognition"), C_SCENE),
        ("P2 绿牌 8 位 (exp07)", g(e, "exp07", "groups", "P2_green", "recognition"), C_CROP),
        ("增强 none（dev 175，exp10）", g(e, "exp10", "modes", "none", "recognition_mainland"), C_AB),
        ("增强 adaptive（dev 175，exp10）", g(e, "exp10", "modes", "adaptive", "recognition_mainland"), C_AB),
        ("增强 legacy_fixed（dev 175，exp10）", g(e, "exp10", "modes", "legacy_fixed", "recognition_mainland"), C_AB),
        ("全量 250（exp12 pass1）", g(e, "exp12", "pass1", "recognition_mainland_250"), C_FULL),
        ("盲测 18（blind_30，仅最终一次）", g(BLIND, "recognition_mainland_18"), C_FULL),
    ]
    labels, whole, char = [], [], []
    for name, rec, color in items:
        if not rec:
            print(f"  [warn] 图1 缺数据：{name}")
            continue
        w, c = rec.get("whole", {}), rec.get("char", {})
        labels.append((f"{name}\n(n={w.get('n')})", color))
        whole.append((w.get("correct", 0), w.get("n", 0), pct(w.get("acc"))))
        char.append((c.get("correct", 0), c.get("total", 0), pct(c.get("acc_micro"))))
    y = list(range(len(labels)))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.6), sharey=True)
    for ax, data, title, xlabel in (
            (axes[0], whole, "整牌准确率（完全一致）", "整牌准确率（%）"),
            (axes[1], char, "字符准确率（micro：1 − Σ编辑距离 / ΣGT 字符数）", "字符准确率（%）")):
        vals = [d[2] for d in data]
        cols = [c for _, c in labels]
        ax.barh(y, vals, color=cols, height=0.68, alpha=0.92)
        for yi, (cor, tot, v) in zip(y, data):
            ax.text(min(v + 1.2, 99.0) if v < 96 else v - 1.2, yi, f"{cor}/{tot} = {v:.1f}%",
                    va="center", ha="left" if v < 96 else "right",
                    fontsize=8.3, color="#222222")
        ax.set_yticks(y)
        ax.set_yticklabels([lb for lb, _ in labels], fontsize=8.8)
        ax.set_xlim(0, 112)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.axvline(0, color="#888888", lw=0.6)
    # 图例
    from matplotlib.patches import Patch
    handles = [Patch(color=C_SCENE, label="车辆场景（C1–C6）"), Patch(color=C_CROP, label="车牌裁剪（P1/P2）"),
               Patch(color=C_AB, label="增强 A/B（exp10）"), Patch(color=C_FULL, label="全量/盲测")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.2,
               bbox_to_anchor=(0.5, -0.035))
    fig.suptitle("图 1  各场景整牌与字符准确率（仅 label_scope=mainland_truth；failed 计错、不剔除；分子/分母标注于柱）",
                 fontsize=12.5, y=0.995)
    fig.tight_layout()
    save(fig, "exp01_recognition.png")


# ══════════════════════════════════════════════════════════════
# 图 2：检测 P/R/F1 与阈值敏感性
# ══════════════════════════════════════════════════════════════
def fig_detection():
    e = EXPS
    items = [
        ("C1 车辆 (exp01)", g(e, "exp01", "detection", "C1")),
        ("C2 Rotate (exp04)", g(e, "exp04", "detection", "Rotate")),
        ("C2 Tilt (exp04)", g(e, "exp04", "detection", "Tilt")),
        ("C3 夜间 CCPD-DB (exp02)", g(e, "exp02", "detection", "CCPD_DB")),
        ("C5 Blur (exp05)", g(e, "exp05", "detection", "Blur")),
        ("C5 FN (exp05)", g(e, "exp05", "detection", "FN")),
        ("C6 反光/遮挡 (exp06)", g(e, "exp06", "detection", "Challenge")),
        ("C7 外国 AMVD (exp09)", g(e, "exp09", "detection", "AMVD")),
    ]
    items = [(n, d) for n, d in items if d]
    labels = [f"{n}\n(n={d.get('n')})" for n, d in items]
    x = list(range(len(items)))
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    metrics = (("精确率 Precision", "precision", "#3B7EA1"),
               ("召回率 Recall", "recall", "#E9A23B"),
               ("F1", "f1", "#2A9D8F"))
    all_vals = [[pct(g(d, "primary", "top1", key)) for _, d in items] for _, key, _ in metrics]
    for i, (name, key, col) in enumerate(metrics):
        vals = all_vals[i]
        bars = ax.bar([xi + (i - 1) * w for xi in x], vals, width=w, color=col, label=name, alpha=0.92)
        for j, (b, v) in enumerate(zip(bars, vals)):
            triple = [all_vals[k][j] for k in range(len(metrics))]
            if all(abs(t - 100.0) < 0.05 for t in triple):
                # 三项同为 100 时合并为一个居中标签，避免三个 "100" 挤在一起
                if i == 0:
                    ax.text(x[j], 100 + 1.4, "100 / 100 / 100", ha="center", va="bottom", fontsize=7.0, color="#333333")
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("百分比（%）")
    ax.set_title("主口径：top1，conf≥0.25，IoU≥0.5（另：all 口径见报告表）")
    ax.legend(loc="lower right", ncol=3, fontsize=8.3)
    # 右图：召回率敏感性
    ax = axes[1]
    x2 = list(range(len(items)))
    series = [("top1 @conf 0.10", lambda d: g(d, "matrix", "top1", "0.10", "0.5", "recall"), "#9CC3D5"),
              ("top1 @conf 0.25", lambda d: g(d, "matrix", "top1", "0.25", "0.5", "recall"), "#3B7EA1"),
              ("top1 @conf 0.50", lambda d: g(d, "matrix", "top1", "0.50", "0.5", "recall"), "#1F4E63"),
              ("all @conf 0.25", lambda d: g(d, "matrix", "all", "0.25", "0.5", "recall"), "#E9A23B"),
              ("top1 @IoU 0.3", lambda d: g(d, "matrix", "top1", "0.25", "0.3", "recall"), "#2A9D8F")]
    w2 = 0.16
    for i, (name, fn, col) in enumerate(series):
        vals = [pct(fn(d)) for _, d in items]
        ax.bar([xi + (i - 2) * w2 for xi in x2], vals, width=w2, color=col, label=name, alpha=0.93)
    ax.set_xticks(x2)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("召回率（%）")
    ax.set_title("召回率对 conf / IoU 阈值的敏感性（IoU 0.7 见报告矩阵）")
    ax.legend(loc="lower right", ncol=2, fontsize=7.8)
    fig.suptitle("图 2  检测指标：GT=bbox（has_bbox=1 且 bbox_space=image，单 GT/图，IoU 贪心匹配，failed 计 FN）；"
                 "C4 无 image 坐标 GT 框、P1–P5 为裁剪图，均不报检测", fontsize=11.2, y=1.01)
    fig.tight_layout()
    save(fig, "exp02_detection.png")


# ══════════════════════════════════════════════════════════════
# 图 3：增强 A/B 配对 Δ
# ══════════════════════════════════════════════════════════════
def fig_enhancement_ab():
    e10 = EXPS.get("exp10", {})
    paired = e10.get("paired_mainland_175", {})
    modes = e10.get("modes", {})
    fig = plt.figure(figsize=(14.2, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.25], hspace=0.42, wspace=0.24)

    # (a) 三模式准确率
    ax = fig.add_subplot(gs[0, 0])
    names = [("none\n不增强", "none", "#9AA5B1"), ("adaptive\n质量感知自适应", "adaptive", C_AB),
             ("legacy_fixed\n原仓库固定增强", "legacy_fixed", "#7B5EA7")]
    x = list(range(3))
    w = 0.34
    whole = [pct(g(modes, m, "recognition_mainland", "whole", "acc")) for _, m, _ in names]
    char = [pct(g(modes, m, "recognition_mainland", "char", "acc_micro")) for _, m, _ in names]
    cols = [c for _, _, c in names]
    b1 = ax.bar([i - w / 2 for i in x], whole, width=w, color=cols, alpha=0.95, label="整牌准确率")
    b2 = ax.bar([i + w / 2 for i in x], char, width=w, color=cols, alpha=0.55, hatch="//", edgecolor="white", label="字符 micro 准确率")
    for i, (_, m, _) in enumerate(names):
        wm = g(modes, m, "recognition_mainland", "whole", default={})
        ch = g(modes, m, "recognition_mainland", "char", default={})
        ax.text(i - w / 2, whole[i] + 1.0, f"{wm.get('correct')}/{wm.get('n')}\n{whole[i]:.1f}%", ha="center", fontsize=8.0)
        ax.text(i + w / 2, char[i] + 1.0, f"{ch.get('correct')}/{ch.get('total')}\n{char[i]:.1f}%", ha="center", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _, _ in names], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("百分比（%）")
    ax.set_title("(a) 三模式在 dev 大陆可靠 175 行上的整牌/字符准确率")
    ax.legend(loc="lower right", fontsize=8)

    # (b) 配对列联（堆叠）
    ax = fig.add_subplot(gs[0, 1])
    pairs = [("none_vs_adaptive", "none → adaptive"), ("none_vs_legacy_fixed", "none → legacy"),
             ("adaptive_vs_legacy_fixed", "adaptive → legacy")]
    ys = list(range(len(pairs)))[::-1]
    for yi, (k, lab) in zip(ys, pairs):
        p = paired.get(k, {})
        both = gany(p, ["both_correct", "both"], 0)
        aonly = gany(p, ["a_only_correct", "a_only"], 0)
        bonly = gany(p, ["b_only_correct", "b_only"], 0)
        neither = gany(p, ["neither_correct", "neither"], 0)
        left = 0
        for val, col, name in ((both, "#A8C7A1", "两者都对"), (aonly, "#C0504D", "仅前者对"),
                               (bonly, "#2A9D8F", "仅后者对"), (neither, "#D9D9D9", "两者都错")):
            ax.barh(yi, val, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.6, label=name if yi == ys[0] else None)
            if val >= 8:
                ax.text(left + val / 2, yi, str(val), va="center", ha="center", fontsize=8.6, color="white" if col != "#D9D9D9" else "#333333")
            left += val
        pv = p.get("mcnemar_exact_p")
        ax.text(left + 2.5, yi, f"p={pv:.3f}" if pv is not None else "p=—", va="center", fontsize=8.4)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in pairs], fontsize=9.2)
    ax.set_xlim(0, 205)
    ax.set_xlabel("图数（共 175）")
    ax.set_title("(b) 逐图配对列联（a_only + b_only = 不一致图数；McNemar 精确双侧 p）")
    ax.legend(loc="lower right", ncol=2, fontsize=7.6)

    # (c) 按类别 a_only / b_only
    ax = fig.add_subplot(gs[1, :])
    cats = ["C1", "C2", "C3", "C5", "C6", "P1", "P2", "P5"]
    cats = [c for c in cats if g(paired, "none_vs_adaptive", "by_cat", c)]
    xs = list(range(len(cats)))
    for i, (k, lab, col) in enumerate((("none_vs_adaptive", "none→adaptive", "#3B7EA1"),
                                       ("none_vs_legacy_fixed", "none→legacy_fixed", "#E9A23B"),
                                       ("adaptive_vs_legacy_fixed", "adaptive→legacy_fixed", "#7B5EA7"))):
        aonly = [gany(g(paired, k, "by_cat", c), ["a_only", "a_only_correct"], 0) for c in cats]
        bonly = [gany(g(paired, k, "by_cat", c), ["b_only", "b_only_correct"], 0) for c in cats]
        # 以「仅前者对 − 仅后者对」的有符号净值为主，另标注绝对数
        ax.bar([xi + (i - 1) * 0.27 for xi in xs], [a - b for a, b in zip(aonly, bonly)], width=0.25,
               color=col, label=f"{lab}（a_only − b_only）", alpha=0.9)
        for xi, a, b in zip(xs, aonly, bonly):
            if a or b:
                ax.text(xi + (i - 1) * 0.27, (a - b) + (0.12 if a - b >= 0 else -0.32), f"{a}/{b}", ha="center", fontsize=7.0, color="#333333")
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c}\n(n={g(paired, 'none_vs_adaptive', 'by_cat', c, 'n')})" for c in cats], fontsize=8.8)
    ax.set_ylabel("净胜图数（仅前者对 − 仅后者对）")
    ax.set_title("(c) 配对差异按场景拆解：柱高 = a_only − b_only；柱上小字 = a_only/b_only 图数（每格 n=该场景 dev 大陆可靠行数；负数=后者更好）")
    ax.legend(loc="upper right", fontsize=8.2, ncol=3)
    fig.suptitle("图 3  增强 A/B（dev 大陆可靠 175 配对；none=不增强，adaptive=质量感知自适应，legacy_fixed=原仓库固定增强）",
                 fontsize=12.5, y=0.985)
    save(fig, "exp03_enhancement_ab.png")


# ══════════════════════════════════════════════════════════════
# 图 4：CPU vs GPU 耗时与加速比
# ══════════════════════════════════════════════════════════════
def fig_timing():
    e11 = EXPS.get("exp11", {})
    dev = e11.get("devices", {})
    sp = e11.get("speedup", {})
    gpu, cpu = dev.get("gpu", {}), dev.get("cpu", {})
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})

    # (a) 各阶段均值（GPU vs CPU，对数轴）
    ax = axes[0]
    stages = [("wall_ms", "端到端 wall"), ("total_ms", "total（推理链路）"), ("detection_ms", "检测"),
              ("perspective_ms", "透视矫正"), ("enhancement_ms", "增强"), ("recognition_ms", "识别"),
              ("quality_ms", "质量分析")]
    ys = list(range(len(stages)))[::-1]
    for yi, (k, lab) in zip(ys, stages):
        gv, cv = g(gpu, "all_280", k, "mean"), g(cpu, "all_280", k, "mean")
        ax.barh(yi + 0.19, max(gv or 0, 0.01), height=0.36, color=C_GPU, label="GPU" if yi == ys[0] else None)
        ax.barh(yi - 0.19, max(cv or 0, 0.01), height=0.36, color=C_CPU, label="CPU" if yi == ys[0] else None)
        if gv:
            ax.text(gv * 1.08, yi + 0.19, f"{gv:.1f}", va="center", fontsize=7.8)
        if cv:
            ax.text(cv * 1.08, yi - 0.19, f"{cv:.1f}", va="center", fontsize=7.8)
    ax.set_xscale("log")
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in stages], fontsize=9.2)
    ax.set_xlabel("平均耗时（ms，对数轴）")
    ax.set_xlim(0.8, 5000)
    ax.set_title("(a) dev 280 各阶段平均耗时（GPU vs CPU）")
    ax.legend(loc="lower right", fontsize=8.5)

    # (b) 逐图 wall 分布（每图 3 次重复取均值；箱线图）
    ax = axes[1]
    def per_image(tag):
        rows = jload(EXP_DIR / "exp11" / f"{tag}_per_sample.json")
        by = defaultdict(list)
        meta = {}
        for r in rows:
            by[r["id"]].append(r.get("wall_ms"))
            meta[r["id"]] = r
        cars, crops = [], []
        for i, vals in by.items():
            v = [x for x in vals if x is not None]
            if not v:
                continue
            (crops if meta[i].get("is_crop") else cars).append(sum(v) / len(v))
        return cars, crops, rows, meta

    gcars, gcrops, g_rows, g_meta = per_image("gpu")
    ccars, ccrops, _, _ = per_image("cpu")
    data = [gcars, ccars, gcrops, ccrops]
    pos = [1, 2, 4, 5]
    bp = ax.boxplot(data, positions=pos, widths=0.62, patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 3, "alpha": 0.45},
                    medianprops={"color": "#222222", "lw": 1.4},
                    whiskerprops={"color": "#555555"}, capprops={"color": "#555555"})
    for patch, col in zip(bp["boxes"], [C_GPU, C_CPU, C_GPU, C_CPU]):
        patch.set_facecolor(col)
        patch.set_alpha(0.82)
    for p_, d in zip(pos, data):
        ax.text(p_, max(d) * 1.03 if d else 1, f"中位 {sorted(d)[len(d) // 2]:.0f}ms", ha="center", fontsize=7.6)
    ax.set_xticks(pos)
    ax.set_xticklabels(["车辆 210\nGPU", "车辆 210\nCPU", "裁剪 70\nGPU", "裁剪 70\nCPU"], fontsize=8.8)
    ax.set_yscale("log")
    ax.set_ylabel("逐图端到端耗时（ms，对数轴）")
    ax.set_title("(b) 逐图 wall 分布（每图 3 次重复取均值；对数轴）")
    ax.set_ylim(5, 3000)

    # (c) 加速比
    ax = axes[2]
    cats = [("all", "全量 280"), ("cars", "车辆 210"), ("crops", "裁剪 70")]
    keys = [("wall_ms", "wall"), ("total_ms", "total"), ("detection_ms", "检测"), ("recognition_ms", "识别")]
    xs = list(range(len(cats)))
    w = 0.2
    cols = ["#2E86AB", "#1F4E63", "#E9A23B", "#2A9D8F"]
    for i, (k, lab) in enumerate(keys):
        vals = [g(sp, c, k, "speedup_mean") or 0 for c, _ in cats]
        bars = ax.bar([xi + (i - 1.5) * w for xi in xs], vals, width=w, color=cols[i], label=lab, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}×", ha="center", fontsize=7.4)
    ax.axhline(1.0, color="#888888", lw=0.8, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab in cats], fontsize=9)
    ax.set_ylabel("加速比 CPU均值 / GPU均值（倍）")
    ax.set_title("(c) 加速比（dev 280；mean 口径）")
    ax.legend(loc="upper right", fontsize=8.0, ncol=2)
    env = e11.get("environment", {})
    fig.suptitle(f"图 4  CPU vs GPU 耗时（GPU：{env.get('gpu_name')}；CPU：{env.get('cpu_model')}，"
                 f"PyTorch 默认 {env.get('torch_num_threads')} 线程；warmup 后每图 3 次重复，取每图均值再汇总）",
                 fontsize=11.6, y=1.01)
    fig.tight_layout()
    save(fig, "exp04_timing.png")


# ══════════════════════════════════════════════════════════════
# 图 5：状态分布与复核率
# ══════════════════════════════════════════════════════════════
def fig_status():
    groups = defaultdict(list)
    for r in FINAL.values():
        groups[scene_label(GT_BY_ID[r["id"]])].append(r)
    labels = [s for s in SCENE_ORDER if s in groups] + ["全量 400（含盲测）", "盲测 30"]
    groups["全量 400（含盲测）"] = list(FINAL.values())
    groups["盲测 30"] = [r for r in FINAL.values() if r.get("eval_split") == "blind"]
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 8.4), sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0]})
    ys = list(range(len(labels)))[::-1]
    ax = axes[0]
    for yi, lab in zip(ys, labels):
        recs = groups[lab]
        n = len(recs)
        st = Counter(r.get("status", "?") for r in recs)
        left = 0
        for key, col, name in (("success", C_OK, "success"), ("warning", C_WARN, "warning"),
                               ("failed", C_FAIL, "failed"), ("error", C_ERR, "error")):
            v = st.get(key, 0)
            if not v:
                continue
            ax.barh(yi, v, left=left, color=col, height=0.68, edgecolor="white", lw=0.5,
                    label=name if yi == ys[0] else None)
            if v >= 5:
                ax.text(left + v / 2, yi, str(v), va="center", ha="center", fontsize=7.4, color="white")
            left += v
        extra = ""
        if lab == "盲测 30":
            # 明确标注三段数字，避免小段（success=11）无标签被误读
            extra = f"（s={st.get('success', 0)}/w={st.get('warning', 0)}/f={st.get('failed', 0)}）"
        ax.text(left + 2, yi, f"n={n}{extra}", va="center", fontsize=7.8, color="#333333")
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlim(0, 500)
    ax.set_xlabel("图数")
    ax.set_title("(a) 状态分布（success / warning / failed / error）")
    ax.legend(loc="lower right", ncol=4, fontsize=8.0)

    ax = axes[1]
    review = [sum(1 for r in groups[lab] if r.get("needs_review")) / len(groups[lab]) * 100 for lab in labels]
    colors = ["#7B5EA7" if lab in ("全量 400（含盲测）", "盲测 30") else "#3B7EA1" for lab in labels]
    ax.barh(ys, review, color=colors, height=0.68, alpha=0.9)
    for yi, v, lab in zip(ys, review, labels):
        ax.text(v + 1.0, yi, f"{v:.1f}%", va="center", fontsize=7.8)
    ax.set_xlim(0, 112)
    ax.set_xlabel("needs_review 比例（%）")
    ax.set_title("(b) 复核率（needs_review；含置信度/校验/质量规则）")
    fig.suptitle("图 5  各场景状态与复核率（数据源：非 blind 取 master 主运行、blind 取 exp12 pass1；"
                 "与 FINAL 记录集一致；failed 计入错误统计、不剔除）", fontsize=11.6, y=0.995)
    fig.tight_layout()
    save(fig, "exp05_status.png")


# ══════════════════════════════════════════════════════════════
# 图 6：BGR vs RGB 消融
# ══════════════════════════════════════════════════════════════
def fig_channel_order():
    if not ABL or not ABL.get("available"):
        print("  [warn] 图6 跳过：ablation 不可用")
        return
    pc = ABL["per_channel"]
    pr = ABL["paired_bgr_vs_rgb"]
    con = ABL["conclusion"]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]})

    ax = axes[0]
    sets = [("全部 175", pc["bgr"]["whole"], pc["rgb"]["whole"], pc["bgr"]["char"], pc["rgb"]["char"]),
            ("车辆 133", g(pc["bgr"], "recognition_cars_133", "whole"), g(pc["rgb"], "recognition_cars_133", "whole"),
             g(pc["bgr"], "recognition_cars_133", "char"), g(pc["rgb"], "recognition_cars_133", "char")),
            ("裁剪 42", g(pc["bgr"], "recognition_crops_42", "whole"), g(pc["rgb"], "recognition_crops_42", "whole"),
             g(pc["bgr"], "recognition_crops_42", "char"), g(pc["rgb"], "recognition_crops_42", "char"))]
    xs = list(range(len(sets)))
    w = 0.2
    for i, (lab, key, col) in enumerate((("BGR 整牌", "bw", C_BGR), ("RGB 整牌", "rw", C_RGB),
                                         ("BGR 字符", "bc", "#E8A0A0"), ("RGB 字符", "rc", "#9CC3D5"))):
        vals = []
        for _lab, bw, rw, bc, rc in sets:
            acc = {"bw": bw.get("acc"), "rw": rw.get("acc"), "bc": bc.get("acc_micro"), "rc": rc.get("acc_micro")}[key]
            vals.append(pct(acc))
        bars = ax.bar([xi + (i - 1.5) * w for xi in xs], vals, width=w, color=col, label=lab, alpha=0.93)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.4, f"{v:.1f}", ha="center", fontsize=7.4)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in sets], fontsize=9.2)
    ax.set_ylim(0, 108)
    ax.set_ylabel("百分比（%）")
    ax.set_title("(a) 整牌 / 字符准确率：BGR vs RGB（同图同配置，仅 channel_order 不同）")
    ax.legend(loc="lower right", ncol=2, fontsize=8.0)

    ax = axes[1]
    cats = [c for c in ("C1", "C2", "C3", "C5", "C6", "P1", "P2", "P5") if g(pc["bgr"], "by_cat", c)]
    xs = list(range(len(cats)))
    w = 0.34
    bgr = [pct(g(pc["bgr"], "by_cat", c, "whole", "acc")) for c in cats]
    rgb = [pct(g(pc["rgb"], "by_cat", c, "whole", "acc")) for c in cats]
    b1 = ax.bar([xi - w / 2 for xi in xs], bgr, width=w, color=C_BGR, label="BGR", alpha=0.93)
    b2 = ax.bar([xi + w / 2 for xi in xs], rgb, width=w, color=C_RGB, label="RGB", alpha=0.93)
    for xi, c, vb, vr in zip(xs, cats, bgr, rgb):
        nb = g(pc["bgr"], "by_cat", c, "whole", "n")
        ax.text(xi - w / 2, vb + 1.4, f"{vb:.0f}", ha="center", fontsize=7.4)
        ax.text(xi + w / 2, vr + 1.4, f"{vr:.0f}", ha="center", fontsize=7.4)
        ax.text(xi, -7.5, f"n={nb}", ha="center", fontsize=7.4, color="#555555")
    ax.set_xticks(xs)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(0, 112)
    ax.set_ylabel("整牌准确率（%）")
    ax.set_title("(b) 逐场景整牌准确率（dev 大陆可靠；C3 仅 CCPD-DB）")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle(f"图 6  BGR vs RGB 通道消融：BGR 整牌 {con.get('bgr_whole_correct')}/175（字符 {con.get('bgr_char_correct')}/{con.get('bgr_char_total')} = {pct(con.get('bgr_char_acc_micro')):.1f}%）"
                 f"，RGB 整牌 {con.get('rgb_whole_correct')}/175（字符 {con.get('rgb_char_correct')}/{con.get('rgb_char_total')} = {pct(con.get('rgb_char_acc_micro')):.1f}%）"
                 f"；仅 BGR 对 {len(con.get('bgr_only_correct_ids', []))} 图、仅 RGB 对 {len(con.get('rgb_only_correct_ids', []))} 图；McNemar p={pr.get('mcnemar_exact_p')}",
                 fontsize=10.8, y=1.02)
    fig.tight_layout()
    save(fig, "exp06_channel_order.png")


# ══════════════════════════════════════════════════════════════
# 图 7：稳定性（耗时漂移 + 内存 + 重复一致性）
# ══════════════════════════════════════════════════════════════
def fig_stability():
    e12 = EXPS.get("exp12", {})
    if not e12.get("available"):
        print("  [warn] 图7 跳过：exp12 不可用")
        return
    p1 = e12["pass1"]
    p2 = e12.get("pass2", {})
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.2))

    # (a) 每 100 张 wall 均值漂移 pass1 vs pass2
    ax = axes[0]
    s1 = g(p1, "drift", "wall_ms", "segments_100", default=[])
    s2 = g(p2, "drift_wall", "segments_100", default=[])
    xs = list(range(len(s1)))
    w = 0.36
    ax.bar([x - w / 2 for x in xs], [seg["mean"] for seg in s1], width=w, color=C_GPU, label="pass1", alpha=0.9)
    if s2:
        ax.bar([x + w / 2 for x in xs], [seg["mean"] for seg in s2], width=w, color=C_CPU, label="pass2", alpha=0.9)
    _ymax = max([seg["mean"] for seg in s1] + ([seg["mean"] for seg in s2] if s2 else [0.0]) + [1e-6])
    _off = _ymax * 0.045
    for x, seg in zip(xs, s1):
        ax.text(x - w / 2, seg["mean"] + _off, f"{seg['mean']:.0f}", ha="center", va="bottom", fontsize=7.4)
    if s2:
        for x, seg in zip(xs, s2):
            ax.text(x + w / 2, seg["mean"] + _off, f"{seg['mean']:.0f}", ha="center", va="bottom", fontsize=7.4)
    ax.set_ylim(0, _ymax * 1.16)
    ax.set_xticks(xs)
    ax.set_xticklabels([seg["range"] for seg in s1], fontsize=8.6)
    ax.set_xlabel("执行顺序分段（第 i 张）")
    ax.set_ylabel("wall 均值（ms）")
    ax.set_title("(a) 耗时漂移：每 100 张 wall 均值（pass1 vs pass2）")
    ax.legend(loc="lower right", fontsize=8)

    # (b) 内存时间线
    ax = axes[1]
    tl = []
    tl_path = EXP_DIR / "exp12" / "memory_timeline.csv"
    if tl_path.exists():
        # 注意：run_stability 以 utf-8-sig 落盘（BOM），必须用 utf-8-sig 读取否则首列名为 "\ufeffpass"
        tl = list(csv.DictReader(tl_path.open(encoding="utf-8-sig")))
    for p_, col, alpha in ((1, C_GPU, 0.95), (2, C_CPU, 0.95)):
        sub = [t for t in tl if t.get("pass") == str(p_)]
        if not sub:
            continue
        xs = [int(t["seq_index"]) for t in sub]
        ax.plot(xs, [float(t["ws_mb"]) for t in sub], color=col, lw=1.1, alpha=alpha, label=f"pass{p_} 工作集 WS")
        ax.plot(xs, [float(t["peak_ws_mb"]) for t in sub], color=col, lw=0.9, ls=":", alpha=0.8)
    if tl:
        ax.plot([int(t["seq_index"]) for t in tl if t.get("pass") == "1"],
                [float(t["commit_mb"]) for t in tl if t.get("pass") == "1"], color="#7B5EA7", lw=1.0, alpha=0.75, label="pass1 commit(PagefileUsage)")
    ax.set_xlabel("执行顺序（第 i 张，400 张/遍）")
    ax.set_ylabel("内存（MB）")
    ax.set_title("(b) 进程内存时间线（psapi；每图推理前采样）")
    ax.legend(loc="upper right", fontsize=7.4)

    # (c) 重复一致性 + 漂移指标
    ax = axes[2]
    c12 = e12.get("consistency_pass1_pass2", {})
    cm = e12.get("consistency_master_vs_pass1", {})
    cons = [("pass1 vs pass2\n逐图预测一致", c12.get("pred_identical"), c12.get("n")),
            ("pass1 vs pass2\n状态一致", c12.get("status_identical"), c12.get("n")),
            ("master vs pass1\n逐图预测一致", cm.get("pred_identical"), cm.get("n"))]
    xs = list(range(len(cons)))
    vals = [(c / n * 100 if n else 0) for _, c, n in cons]
    bars = ax.bar(xs, vals, width=0.55, color=["#2A9D8F", "#3B7EA1", "#7B5EA7"], alpha=0.92)
    for b, v, (_, c, n) in zip(bars, vals, cons):
        ax.text(b.get_x() + b.get_width() / 2, min(v + 0.8, 101.5), f"{c}/{n}\n{v:.1f}%", ha="center", fontsize=8.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for lab, _, _ in cons], fontsize=8.2)
    ax.set_ylim(90, 104)
    ax.set_ylabel("一致率（%）")
    ax.set_title("(c) 重复一致性（确定性校验）")
    fig.suptitle("图 7  批量稳定性：全量 400 连续两遍（ground_truth.csv 顺序；blind 30 位于第 306–395 张）；"
                 "pass1 计指标，pass2 做重复一致性", fontsize=11.4, y=1.01)
    fig.tight_layout()
    save(fig, "exp07_stability.png")


# ══════════════════════════════════════════════════════════════
# 图 8：各场景增强前后质量
# ══════════════════════════════════════════════════════════════
def fig_enhancement_quality():
    e = EXPS
    items = [
        ("C1 车辆 (exp01)", g(e, "exp01", "groups", "C1", "enhancement")),
        ("P1 蓝牌裁剪 (exp01)", g(e, "exp01", "groups", "P1", "enhancement")),
        ("C3 夜间 CCPD-DB (exp02)", g(e, "exp02", "groups", "CCPD_DB", "enhancement")),
        ("C3 夜间 adverse (exp02)", g(e, "exp02", "groups", "adverse_Night", "enhancement")),
        ("C4 雨天 DAWN (exp03)", g(e, "exp03", "groups", "DAWN_rain", "enhancement")),
        ("C4 雾天 DAWN (exp03)", g(e, "exp03", "groups", "DAWN_fog", "enhancement")),
        ("C4 雾天 adverse (exp03)", g(e, "exp03", "groups", "adverse_Foggy", "enhancement")),
        ("C2 Rotate (exp04)", g(e, "exp04", "groups", "Rotate", "enhancement")),
        ("C2 Tilt (exp04)", g(e, "exp04", "groups", "Tilt", "enhancement")),
        ("C5 Blur (exp05)", g(e, "exp05", "groups", "Blur", "enhancement")),
        ("C5 FN (exp05)", g(e, "exp05", "groups", "FN", "enhancement")),
        ("C6 反光/遮挡 (exp06)", g(e, "exp06", "groups", "Challenge", "enhancement")),
        ("P2 绿牌 (exp07)", g(e, "exp07", "groups", "P2_green", "enhancement")),
        ("P3+C7 港澳 (exp08)", g(e, "exp08", "groups", "combined", "enhancement")),
        ("P4 外国裁剪 (exp09)", g(e, "exp09", "groups", "P4", "enhancement")),
        ("C7 外国 AMVD (exp09)", g(e, "exp09", "groups", "C7_AMVD", "enhancement")),
        ("增强 adaptive 全 dev (exp10)", g(e, "exp10", "modes", "adaptive", "enhancement")),
        ("增强 legacy_fixed 全 dev (exp10)", g(e, "exp10", "modes", "legacy_fixed", "enhancement")),
    ]
    items = [(n, en) for n, en in items if en and en.get("quality_score")]
    labels = [f"{n}\n(n={en.get('n')})" for n, en in items]
    xs = list(range(len(items)))
    w = 0.36
    fig, axes = plt.subplots(2, 1, figsize=(14.6, 9.6), sharex=True, gridspec_kw={"height_ratios": [1.35, 1.0]})
    ax = axes[0]
    before = [en["quality_score"]["before_mean"] for _, en in items]
    after = [en["quality_score"]["after_mean"] for _, en in items]
    ax.bar([x - w / 2 for x in xs], before, width=w, color="#9AA5B1", label="增强前（矫正图质量分）", alpha=0.95)
    ax.bar([x + w / 2 for x in xs], after, width=w, color="#2A9D8F", label="增强后（增强图质量分）", alpha=0.95)
    for x, b, a in zip(xs, before, after):
        ax.text(x - w / 2, b + 0.04, f"{b:.2f}", ha="center", fontsize=7.0)
        ax.text(x + w / 2, a + 0.04, f"{a:.2f}", ha="center", fontsize=7.0)
        d = a - b
        ax.text(x, max(a, b) + 0.16, f"Δ{d:+.2f}", ha="center", fontsize=7.2,
                color="#1B6B5A" if d > 0 else ("#A33B36" if d < 0 else "#555555"))
    ax.set_ylabel("质量分（analyze_quality，0–1）")
    ax.set_ylim(0, 1.12)
    ax.set_title("(a) 增强前后质量分（before=矫正图，after=增强图；仅统计实际触发增强的行；Δ=after−before）")
    ax.legend(loc="lower right", fontsize=8.4)

    ax = axes[1]
    applied = [en.get("applied_rate") or 0 for _, en in items]
    bars = ax.bar(xs, [pct(v) for v in applied], width=0.62,
                  color=["#E9A23B" if pct(v) > 0 else "#D9D9D9" for v in applied], alpha=0.92)
    for x, v, en in zip(xs, applied, [en for _, en in items]):
        ax.text(x, pct(v) + 1.5, f"{pct(v):.0f}%", ha="center", fontsize=7.2)
        if pct(v) == 0:
            ax.text(x, 4, "未触发", ha="center", fontsize=7.0, color="#777777")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.4, rotation=28, ha="right")
    ax.set_ylim(0, 115)
    ax.set_ylabel("增强触发率（%）")
    ax.set_title("(b) 增强触发率（applied / n；C4/C7 等无真值场景同样统计）")
    fig.suptitle("图 8  各场景增强触发与增强前后质量（数据源：exp01–exp10 各组 enhancement 汇总；增强触发含 fallback 标记）",
                 fontsize=11.8, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    save(fig, "exp08_enhancement_quality.png")


def fig_before_after():
    """图 9：优化前后对比（baseline_v1 → final；数据来自 results/reports/before_after_optimization.json）。
    若 before_after_optimization.json 不存在，记录提示并跳过。"""
    ba_path = REPORT_DIR / "before_after_optimization.json"
    if not ba_path.exists():
        print("  [skip] fig_before_after: 缺少 results/reports/before_after_optimization.json")
        return
    ba = jload(ba_path)

    def _core(key):
        # 从 exp12 的 pass1（全量 400 → 大陆 250）取核心可评指标
        e = g(ba, "perf", "exp12", key) or {}
        w = e.get("p1_whole") or {}
        return {"whole": w.get("correct"), "n": w.get("n"), "char": None}

    # 核心指标：优先从 exp_groups 的「exp12 大陆 250」取整牌/字符
    grp = {g_["group"]: g_ for g_ in ba.get("exp_groups") or []}
    g250 = grp.get("exp12 大陆 250", {})
    bs, fs = g250.get("baseline", {}), g250.get("final", {})

    def _wc(d):
        w, n = d.get("whole"), d.get("n_mainland")
        cc, c = d.get("char_correct"), d.get("chars")
        return (pct(w / n) if (w is not None and n) else None,
                pct(cc / c) if (cc is not None and c) else None,
                f"{w}/{n}" if w is not None else "—",
                f"{cc}/{c}" if cc is not None else "—")

    b_whole, b_char, b_ws, b_cs = _wc(bs)
    f_whole, f_char, f_ws, f_cs = _wc(fs)

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.9), gridspec_kw={"width_ratios": [1.0, 1.45, 1.15]})

    # (a) 核心指标（大陆 250；横向分组条，避免标签重叠）
    ax = axes[0]
    metrics = [("整牌准确率\n（250 行）", b_whole, f_whole, b_ws, f_ws),
               ("字符准确率\n（micro）", b_char, f_char, b_cs, f_cs)]
    ys = list(range(len(metrics)))[::-1]
    h = 0.32
    ax.barh([y + h / 2 for y in ys], [m[1] or 0 for m in metrics], height=h, color="#9AA5B1", label="baseline_v1（16:43）")
    ax.barh([y - h / 2 for y in ys], [m[2] or 0 for m in metrics], height=h, color="#2A9D8F", label="优化后重跑（final）")
    for y, m in zip(ys, metrics):
        if m[1] is not None:
            ax.text((m[1] or 0) + 1.0, y + h / 2, f"{m[1]:.1f}%（{m[3]}）", va="center", fontsize=7.8, color="#555555")
        if m[2] is not None:
            ax.text((m[2] or 0) + 1.0, y - h / 2, f"{m[2]:.1f}%（{m[4]}）", va="center", fontsize=7.8, color="#1B6B5A")
    ax.set_yticks(ys)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=8.6)
    ax.set_xlim(0, 135)
    ax.set_xlabel("准确率（%）")
    ax.set_title("(a) 核心可评指标：优化前后（failed 计错，不剔除）")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    ax.grid(axis="x", alpha=0.3)

    # (b) 逐场景组整牌准确率差（Δpp = final − baseline；仅 n_mainland>0）
    ax = axes[1]
    rows = []
    for g_ in ba.get("exp_groups") or []:
        b, f = g_.get("baseline", {}), g_.get("final", {})
        if not b.get("n_mainland"):
            continue
        bw_ = 100.0 * (b.get("whole", 0) / b["n_mainland"])
        fw_ = 100.0 * (f.get("whole", 0) / f["n_mainland"]) if f.get("n_mainland") else bw_
        rows.append((g_["group"], bw_, fw_, fw_ - bw_, b["n_mainland"]))
    rows.sort(key=lambda r: r[3])
    if rows:
        ys = list(range(len(rows)))[::-1]
        deltas = [r[3] for r in rows]
        cols = ["#2A9D8F" if d > 0 else ("#C0504D" if d < 0 else "#B8B8B8") for d in deltas]
        ax.barh(ys, deltas, color=cols, height=0.66, alpha=0.92)
        ax.axvline(0, color="#444444", lw=0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels([f"{r[0]}（n={r[4]}）" for r in rows], fontsize=7.2)
        for y, r in zip(ys, rows):
            off = 0.8 if r[3] >= 0 else -0.8
            ax.text(r[3] + off, y, f"{r[1]:.1f}%→{r[2]:.1f}%（{r[3]:+.1f}pp）", va="center",
                    ha="left" if r[3] >= 0 else "right", fontsize=6.9,
                    color="#1B6B5A" if r[3] > 0 else ("#A33B36" if r[3] < 0 else "#555555"))
        lim = max(abs(min(deltas)), abs(max(deltas)), 1.0)
        ax.set_xlim(-lim * 1.9 - 2, lim * 2.9 + 2)
    ax.set_xlabel("整牌准确率变化 Δpp（final − baseline；正=提升）")
    ax.set_title("(b) 逐场景组前后对比（仅 mainland_truth 可评组）")

    # (c) 失败/门控计数对比（全量 400）
    ax = axes[2]
    fb = (ba.get("failures") or {}).get("baseline") or {}
    ff = (ba.get("failures") or {}).get("final") or {}
    keys = [("failed", "failed"), ("mainland_misrecognized", "整牌错"), ("reference_mismatch", "参考不匹配"),
            ("fake_pass_mainland", "假通过"), ("c7_mainland_like_pred", "C7 大陆样输出"), ("non_mainland_success", "非大陆 success")]
    labs = [k[1] for k in keys]
    bv = [fb.get(k[0], 0) for k in keys]
    fv = [ff.get(k[0], 0) for k in keys]
    xs = list(range(len(keys)))
    ax.bar([x - 0.19 for x in xs], bv, width=0.36, color="#9AA5B1", label="baseline_v1")
    ax.bar([x + 0.19 for x in xs], fv, width=0.36, color="#2A9D8F", label="final")
    for x, b_, f_ in zip(xs, bv, fv):
        ax.text(x - 0.19, b_ + 0.8, str(b_), ha="center", fontsize=7.4, color="#555555")
        ax.text(x + 0.19, f_ + 0.8, str(f_), ha="center", fontsize=7.4, color="#1B6B5A")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs, fontsize=7.8, rotation=22, ha="right")
    ax.set_ylabel("行数（全量 400）")
    ax.set_ylim(0, max(max(bv + fv) * 1.22, 10))
    ax.set_title("(c) 失败/门控计数：优化前后（非大陆 success 目标为 0）")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.suptitle("图 9  优化前后对比（baseline_v1 16:43 → final 重跑；数据源：results/reports/before_after_optimization.json）",
                 fontsize=12.0, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "exp09_before_after.png")


def fig_benchmark():
    """图 10：单图性能基准（10 ms 级目标）与优化前后耗时对比。
    数据源：before_after_optimization.json 的 perf.benchmark（benchmark_summary.json 摘要）+ perf.exp11。"""
    ba_path = REPORT_DIR / "before_after_optimization.json"
    if not ba_path.exists():
        print("  [skip] fig_benchmark: 缺少 results/reports/before_after_optimization.json")
        return
    ba = jload(ba_path)
    pb = g(ba, "perf", "benchmark") or {}
    runs = pb.get("runs") or {}
    tags = pb.get("tags") or []
    old = pb.get("old_exp11_same_samples") or {}
    if "baseline" not in runs or not any(t != "baseline" for t in tags):
        print("  [skip] fig_benchmark: benchmark 只有 baseline tag，final 尚未生成")
        return
    final_tag = "final" if "final" in runs else [t for t in tags if t != "baseline"][0]
    samples = ["v001", "p001", "p031"]
    stage_defs = [("detection", "检测", "#3B7EA1"), ("perspective", "透视矫正", "#2A9D8F"),
                  ("enhancement", "增强", "#E9A23B"), ("recognition", "识别", "#7B5EA7"),
                  ("quality_total", "质量分析", "#9AA5B1")]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 6.0), gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]})

    # (a) 分阶段堆叠：v001 GPU/CPU，baseline vs final
    ax = axes[0]
    combos = [("GPU baseline", "baseline", "gpu", "v001"), ("GPU final", final_tag, "gpu", "v001"),
              ("CPU baseline", "baseline", "cpu", "v001"), ("CPU final", final_tag, "cpu", "v001")]
    xs = list(range(len(combos)))
    bottom = [0.0] * len(combos)
    for st, lab, col in stage_defs:
        vals = []
        for _, tag, dev, sid in combos:
            v = ((runs.get(tag, {}).get(dev, {}).get(sid) or {}).get(st)) or 0.0
            vals.append(v)
        ax.bar(xs, vals, bottom=bottom, width=0.62, color=col, label=lab, alpha=0.94)
        for x, v, b_ in zip(xs, vals, bottom):
            if v >= 2.0:
                ax.text(x, b_ + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=6.8,
                        color="white" if col not in ("#E9A23B", "#9AA5B1") else "#333333")
        bottom = [b_ + v for b_, v in zip(bottom, vals)]
    for x, b_, c in zip(xs, bottom, combos):
        ax.text(x, b_ + 0.8, f"Σ {b_:.1f} ms", ha="center", fontsize=7.6, color="#333333")
    ax.set_xticks(xs)
    ax.set_xticklabels([c[0] for c in combos], fontsize=8.4)
    ax.set_ylabel("分阶段均值（ms）")
    ax.set_title("(a) v001 车辆图：分阶段耗时（baseline vs final；GPU/CPU）")
    ax.legend(loc="upper right", fontsize=7.8, ncol=1)
    ax.set_ylim(0, max(bottom) * 1.22 if bottom else 1)

    # (b) 端到端 wall / total：同图样本对比（旧 exp11 16:43、benchmark baseline、final）
    ax = axes[1]
    cats = []
    for dev in ("gpu", "cpu"):
        for sid in samples:
            cats.append((dev, sid))
    x = list(range(len(cats)))
    bw = 0.26
    series = [("旧 exp11 同图（16:43）", "old", "#9AA5B1"),
              ("benchmark baseline（19:49）", "baseline", "#E9A23B"),
              ("benchmark final", final_tag, "#2A9D8F")]
    for i, (lab, tag, col) in enumerate(series):
        vals = []
        for dev, sid in cats:
            if tag == "old":
                v = (((old.get(dev) or {}).get(sid) or {}).get("wall"))
            else:
                v = (((runs.get(tag) or {}).get(dev) or {}).get(sid) or {}).get("wall")
            vals.append(v if v is not None else 0.0)
        ax.bar([xx + (i - 1) * bw for xx in x], vals, width=bw, color=col, label=lab, alpha=0.94)
        for xx, v in zip(x, vals):
            if v:
                ax.text(xx + (i - 1) * bw, v + 1.2, f"{v:.1f}", ha="center", fontsize=6.0, rotation=90, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sid}\n{dev.upper()}" for dev, sid in cats], fontsize=7.8)
    ax.set_ylabel("端到端 wall 均值（ms）")
    ax.set_title("(b) wall 耗时：同图样本（对照旧 exp11 与 benchmark baseline）")
    ax.legend(loc="upper right", fontsize=7.4)
    ax.set_ylim(0, max([(old.get(d, {}).get(s, {}) or {}).get("wall", 0) for d, s in cats] + [1]) * 1.35)

    # (c) exp11 dev 280 均值：baseline vs final（GPU/CPU × wall/total）
    ax = axes[2]
    e11 = g(ba, "perf", "exp11") or {}
    labels, bvals, fvals = [], [], []
    for dev in ("gpu", "cpu"):
        for key, nm in (("wall_mean", "wall"), ("total_mean", "total")):
            labels.append(f"{dev.upper()} {nm}")
            bvals.append((((e11.get("baseline") or {}).get(dev) or {}).get(key)) or 0.0)
            fvals.append((((e11.get("final") or {}).get(dev) or {}).get(key)) or 0.0)
    x = list(range(len(labels)))
    ax.bar([xx - 0.19 for xx in x], bvals, width=0.36, color="#9AA5B1", label="baseline_v1")
    ax.bar([xx + 0.19 for xx in x], fvals, width=0.36, color="#2A9D8F", label="final")
    for xx, b_, f_ in zip(x, bvals, fvals):
        ax.text(xx - 0.19, b_ + 2, f"{b_:.0f}", ha="center", fontsize=6.9, color="#555555")
        ax.text(xx + 0.19, f_ + 2, f"{f_:.0f}", ha="center", fontsize=6.9, color="#1B6B5A")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("dev 280 均值（ms）")
    ax.set_title("(c) exp11 dev 280 均值（含 3 次重复）：baseline vs final")
    ax.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("图 10  单图性能基准（10 ms 级目标）与优化前后耗时对比（数据源：benchmark_summary.json / before_after_optimization.json）",
                 fontsize=12.0, y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "exp10_benchmark.png")


def main() -> int:
    print(f"make_figures: 读取 {RES_PATH.relative_to(ROOT)}（generated_at={RES.get('generated_at')}）")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (fig_recognition, fig_detection, fig_enhancement_ab, fig_timing, fig_status,
               fig_channel_order, fig_stability, fig_enhancement_quality,
               fig_before_after, fig_benchmark):
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"  [ERROR] {fn.__name__}: {exc}")
            if OUT != "--keep-going":
                raise
    print("make_figures done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
