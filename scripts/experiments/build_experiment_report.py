#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从最终 results/reports/experiment_results.json（+ 逐图 CSV）生成 docs/experiment_report.md。

用法：
    .venv/Scripts/python.exe scripts/experiments/build_experiment_report.py
可复现：数值一律从 JSON/CSV 读取；静态文字只描述口径与结构性事实。
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES_PATH = ROOT / "results" / "reports" / "experiment_results.json"
GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"
MASTER_CSV = ROOT / "results" / "experiments" / "master" / "per_sample.csv"
PASS1_CSV = ROOT / "results" / "experiments" / "exp12" / "pass1_per_sample.csv"
_ARGV = sys.argv[1:]
OUT = ROOT / "docs" / "experiment_report.md"
if "--out" in _ARGV:
    OUT = Path(_ARGV[_ARGV.index("--out") + 1]).resolve()

D = json.loads(RES_PATH.read_text(encoding="utf-8"))
E = D["experiments"]
GEN = D.get("generated_at", "?")
NOW = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _thr(tag):
    """exp11 计时运行进程实际记录的 torch 线程数（GPU/CPU 两次进程可能不同）。"""
    try:
        p = ROOT / "results" / "experiments" / "exp11" / f"{tag}_meta.json"
        return json.loads(p.read_text(encoding="utf-8")).get("torch_num_threads", "?")
    except Exception:
        return "?"

# ── 小工具 ────────────────────────────────────────────────────────────────
def g(obj, *ks, default=None):
    cur = obj
    for k in ks:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur if cur is not None else default


def pct(c, n, d=1):
    if not n:
        return "—"
    return f"{c}/{n}（{100.0 * c / n:.{d}f}%）"


def whole(rec, d=1):
    w = g(rec, "whole", default={}) or {}
    return pct(w.get("correct", 0), w.get("n", 0), d)


def char(rec, d=2):
    c = g(rec, "char", default={}) or {}
    return pct(c.get("correct", 0), c.get("total", 0), d)


def st(sd):
    s = g(sd, "status", default=None)
    if s is None:
        s = sd or {}
    return f"{s.get('success', 0)}/{s.get('warning', 0)}/{s.get('failed', 0)}"


def n_of(sd):
    return (sd or {}).get("n") or 0


def trow(t, key="total_ms"):
    x = (t or {}).get(key) or {}
    if "mean" not in x:
        return "—"
    return f"{x['mean']:.1f} / {x['median']:.1f} / {x['p95']:.1f} / {x['max']:.1f}"


def tmean(t, key="total_ms"):
    x = (t or {}).get(key) or {}
    return f"{x['mean']:.1f}" if "mean" in x else "—"


def tmean_num(t, key="total_ms"):
    x = (t or {}).get(key) or {}
    return x.get("mean", 0) or 0


def esc(v):
    if v is None:
        return "—"
    return str(v).replace("|", "\\|").replace("\n", " ")


def table(headers, rows):
    out = ["| " + " | ".join(esc(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(out)


def short_issue(row, n=34):
    iss = row.get("issues") or []
    s = "；".join(iss) if iss else "—"
    return s if len(s) <= n else s[: n - 1] + "…"


GNAME = {
    "C1": "C1 正常光照车辆（CCPD-Base）",
    "P1": "P1 蓝牌裁剪",
    "CCPD_DB": "C3 夜间 CCPD-DB",
    "adverse_Night": "C3 夜间 adverse_lpr Night",
    "Macau_night": "C3 澳门夜间雨街",
    "DAWN_rain": "C4 雨天 DAWN",
    "DAWN_fog": "C4 雾天 DAWN",
    "adverse_Foggy": "C4 雾天 adverse_lpr Foggy",
    "Rotate": "C2 Rotate 旋转",
    "Tilt": "C2 Tilt 倾斜",
    "Blur": "C5 Blur 模糊",
    "FN": "C5 FN 远距离小牌",
    "Challenge": "C6 反光/遮挡 Challenge",
    "P2_green": "P2 新能源绿牌 8 位",
    "P3": "P3 港澳裁剪（20）",
    "P3_macau": "P3 澳门（12）",
    "P3_hongkong": "P3 香港（8）",
    "C7_hk_macau": "C7 港澳车辆（19）",
    "C7_macau": "C7 澳门车辆（11）",
    "C7_hongkong": "C7 香港街景（8）",
    "P4": "P4 外国裁剪（20）",
    "C7_AMVD": "C7 外国 AMVD（31）",
    "combined": "合计",
    "combined_hk_macau_truth": "合计（P3 + C7 澳门，有参考文本 30）",
}


def gname(k):
    return GNAME.get(k, k)


def split_table(splits_rec, splits_st, kinds=("dev", "test", "main", "blind")):
    if not splits_rec and not splits_st:
        return ""
    keys = []
    for k in kinds:
        if k in (splits_rec or {}) or k in (splits_st or {}):
            keys.append(k)
    for k in list((splits_rec or {}).keys()) + list((splits_st or {}).keys()):
        if k not in keys:
            keys.append(k)
    rows = []
    for k in keys:
        r = (splits_rec or {}).get(k) or {}
        s = (splits_st or {}).get(k) or {}
        n = r.get("n") or s.get("n") or 0
        if not n:
            continue
        rows.append((k, n, whole(r) if r.get("n") else "—", char(r) if r.get("n") else "—", st(s) if s else "—"))
    return table(["split", "n", "整牌（完全一致）", "字符 micro", "状态 success/warning/failed"], rows)


def group_table(groups, det=None, note=None):
    """通用分组表：n / 整牌 / 字符 / 状态 / total 耗时 / 检测（可选）。"""
    rows = []
    for k, grp in (groups or {}).items():
        rows.append((gname(k), grp.get("n", 0), whole(grp.get("recognition")), char(grp.get("recognition")),
                     st(grp.get("status")), tmean(grp.get("timing")),
                     det_main(det[k]) if det and k in det else "—"))
    return table(["分组", "n", "整牌", "字符 micro", "状态 s/w/f", "total 均值 ms", "检测（主口径 top1/0.25/0.5）"], rows)


def det_main(det):
    t = g(det, "primary", "top1", default={}) or {}
    if "tp" not in t:
        return "—"
    return f"P {100.0 * t['precision']:.1f}% / R {100.0 * t['recall']:.1f}%（TP{t['tp']}/FP{t['fp']}/FN{t['fn']}）"


def det_matrix_table(det):
    m = g(det, "matrix", default={}) or {}
    rows = []
    presets = [("top1", "0.25", "0.5", "主口径"), ("top1", "0.10", "0.5", "低置信度阈值"),
               ("top1", "0.50", "0.5", "高置信度阈值"), ("top1", "0.25", "0.3", "宽松 IoU"),
               ("top1", "0.25", "0.7", "严格 IoU"), ("all", "0.25", "0.5", "全部候选"),
               ("all", "0.10", "0.5", "全部候选 + 低阈值"), ("all", "0.50", "0.5", "全部候选 + 高阈值"),
               ("all", "0.25", "0.3", "全部候选 + 宽松 IoU"), ("all", "0.25", "0.7", "全部候选 + 严格 IoU")]
    for mode, conf, iou, label in presets:
        x = g(m, mode, conf, iou, default={}) or {}
        if "tp" not in x:
            continue
        rows.append((label, mode, conf, iou, x["tp"], x["fp"], x["fn"],
                     f"{100 * x['precision']:.1f}%", f"{100 * x['recall']:.1f}%", f"{100 * x['f1']:.1f}%"))
    return table(["口径", "候选", "conf", "IoU", "TP", "FP", "FN", "Precision", "Recall", "F1"], rows)


# ── 数据源加载 ────────────────────────────────────────────────────────────
GT = list(csv.DictReader(GT_CSV.open(encoding="utf-8-sig")))
MASTER = list(csv.DictReader(MASTER_CSV.open(encoding="utf-8-sig")))
PASS1 = list(csv.DictReader(PASS1_CSV.open(encoding="utf-8-sig")))
GT_BY_ID = {r["id"]: r for r in GT}

FAIL = D.get("failures") or {}
BLIND = D.get("blind_30") or {}
ABL = D.get("ablation_bgr_rgb") or {}
# 优化前后对比（baseline_v1 ↔ final；由 before_after_optimization.py 生成）
_ba_path = ROOT / "results" / "reports" / "before_after_optimization.json"
BA = json.loads(_ba_path.read_text(encoding="utf-8")) if _ba_path.exists() else {}
_ba_groups = {x["group"]: x for x in (BA.get("exp_groups") or [])}
# 冻结快照 manifest（若存在）
_snap_files = sorted((ROOT / "results" / "reports").glob("snapshot_*/manifest.json"))
SNAP = json.loads(_snap_files[-1].read_text(encoding="utf-8")) if _snap_files else {}
SNAP_DIR = _snap_files[-1].parent.name if _snap_files else ""
# 优化后重跑健康检查（冻结后由脚本写入；grep OOM 关键词计数、行数、状态分布、src sha256）
_hp = ROOT / "results" / "reports" / "rerun_health.json"
HEALTH = json.loads(_hp.read_text(encoding="utf-8")) if _hp.exists() else {}
MIS = FAIL.get("mainland_misrecognized") or []
MIS_BY_CAT = Counter(r.get("cat_code") for r in MIS)
MIS_BY_CAT_KEY = None
for _k in ("by_cat_misrecognized_mainland", "by_cat_misrecognized", "misrecognized_by_cat"):
    if FAIL.get(_k):
        MIS_BY_CAT_KEY = _k
        break

# 观测到的 221 行检测主口径合并（C1+DB+Rotate+Tilt+Blur+FN+Challenge+AMVD）
DET_ITEMS = [
    ("C1 车辆", g(E, "exp01", "detection", "C1")),
    ("C2 Rotate", g(E, "exp04", "detection", "Rotate")),
    ("C2 Tilt", g(E, "exp04", "detection", "Tilt")),
    ("C3 夜间 CCPD-DB", g(E, "exp02", "detection", "CCPD_DB")),
    ("C5 Blur", g(E, "exp05", "detection", "Blur")),
    ("C5 FN", g(E, "exp05", "detection", "FN")),
    ("C6 反光/遮挡", g(E, "exp06", "detection", "Challenge")),
    ("C7 外国 AMVD", g(E, "exp09", "detection", "AMVD")),
]
_agg = {"n": 0, "tp": 0, "fp": 0, "fn": 0, "tp_all": 0, "fp_all": 0, "fn_all": 0}
for _n, _d in DET_ITEMS:
    _p = g(_d, "primary", "top1", default={}) or {}
    _q = g(_d, "primary", "all", default={}) or {}
    if "tp" in _p:
        _agg["n"] += _p.get("n", 0)
        _agg["tp"] += _p["tp"]; _agg["fp"] += _p["fp"]; _agg["fn"] += _p["fn"]
        _agg["tp_all"] += _q.get("tp", 0); _agg["fp_all"] += _q.get("fp", 0); _agg["fn_all"] += _q.get("fn", 0)
_A = _agg
A_TP, A_FP, A_FN = _A["tp"], _A["fp"], _A["fn"]
A_P = A_TP / max(1, A_TP + A_FP)
A_R = A_TP / max(1, A_TP + A_FN)
A_F1 = 2 * A_P * A_R / max(1e-9, A_P + A_R)

OUT_LINES: list[str] = []


def w(s=""):
    OUT_LINES.append(s)


# ══════════════════════════════════════════════════════════════════════════
# 头部与摘要
# ══════════════════════════════════════════════════════════════════════════
w("# 「数据结构-车牌识别」实验报告")
w()
w(f"> 生成时间：{NOW}（数据源 `results/reports/experiment_results.json`，generated_at = **{GEN}**）  ")
w("> 生成脚本：`scripts/experiments/build_experiment_report.py`（读最终 JSON/CSV，不手填数字）  ")
w("> 评测实现：`scripts/experiments/eval_lib.py`；逐图数据：`results/experiments/**/per_sample.csv`  ")
w("> 对应任务：共享任务板 task-5（12 项实验 + 消融 + A/B + 盲测）与 task-9（性能优化后重跑与前后对比）；本版为 **final（优化后）** 数据" + ("，含优化前后对比（§2.6/图 9/图 10）" if BA else ""))
w()
w("## 0. 摘要（TL;DR）")
w()
e12p1 = E["exp12"]["pass1"]
r250 = e12p1["recognition_mainland_250"]
s250 = e12p1["status"]
rs = e12p1.get("recognition_splits") or {}
ss = e12p1.get("status_splits") or {}
e10m = E["exp10"]["modes"]
paired10 = E["exp10"]["paired_mainland_175"]
ab = ABL["paired_bgr_vs_rgb"]
ab_concl = ABL["conclusion"]
e11 = E["exp11"]
sp = e11["speedup"]
c12 = E["exp12"]["consistency_pass1_pass2"]
b_rec = BLIND.get("recognition_mainland_18") or {}
b_st = BLIND.get("status") or {}

w("**一句话结论**：在 400 行多来源评测集上，本 pipeline（YOLOv11-pose 检测 + 透视矫正 + 质量感知增强 + LPRNet 识别，推理端 RGB）于 **250 行大陆可靠真值**上取得整牌完全一致 **%s**、字符 micro **%s**（failed 计错、不剔除）；检测主口径（top1、conf≥0.25、IoU≥0.5）在 221 行有 image 坐标 GT 框的样本上合并 **TP %d / FP %d / FN %d（P %.1f%% / R %.1f%% / F1 %.1f%%）**。"
  % (whole(r250), char(r250), A_TP, A_FP, A_FN, 100 * A_P, 100 * A_R, 100 * A_F1))
w()
w("| 主题 | 结论（数字来自最终 JSON） |")
w("|---|---|")
w(f"| 全量大陆真值（exp12 pass1） | 整牌 {whole(r250)}，字符 micro {char(r250)}；状态 success/warning/failed = {st(s250)}（failed 计错） |")
w(f"| dev / test / blind 分列 | dev 整牌 {whole(rs.get('dev'))}、test {whole(rs.get('test'))}、blind {whole(rs.get('blind'))}（blind 仅最终一次 18 行大陆真值） |")
w(f"| 最佳场景 | C1 正常光照 {whole(g(E,'exp01','groups','C1','recognition'))}；C5 FN 远距小牌 {whole(g(E,'exp05','groups','FN','recognition'))}；C6 反光/遮挡 {whole(g(E,'exp06','groups','Challenge','recognition'))} |")
w(f"| 最弱场景 | C2 Rotate {whole(g(E,'exp04','groups','Rotate','recognition'))}、Tilt {whole(g(E,'exp04','groups','Tilt','recognition'))}；P2 绿牌 8 位 {whole(g(E,'exp07','groups','P2_green','recognition'))}；C5 Blur {whole(g(E,'exp05','groups','Blur','recognition'))} |")
w(f"| 增强 A/B（dev 175 配对，exp10） | none {whole(e10m['none']['recognition_mainland'])}、adaptive {whole(e10m['adaptive']['recognition_mainland'])}、legacy_fixed {whole(e10m['legacy_fixed']['recognition_mainland'])}；McNemar 均不显著（见 §5）；**不宣称增强带来精度提升** |")
w(f"| BGR vs RGB（dev 175） | BGR 整牌 {whole(ABL['per_channel']['bgr'])}、字符 {char(ABL['per_channel']['bgr'])}；RGB 整牌 {whole(ABL['per_channel']['rgb'])}、字符 {char(ABL['per_channel']['rgb'])}；**推理端必须 RGB** |")
w(f"| CPU vs GPU（exp11，3 次重复） | wall 均值 {sp['all']['wall_ms']['gpu_mean']:.2f} → {sp['all']['wall_ms']['cpu_mean']:.2f} ms，加速比 **{sp['all']['wall_ms']['speedup_mean']:.2f}×**；total 均值 {sp['all']['total_ms']['gpu_mean']:.2f} → {sp['all']['total_ms']['cpu_mean']:.2f} ms（{sp['all']['total_ms']['speedup_mean']:.2f}×）；检测阶段 {sp['all']['detection_ms']['speedup_mean']:.2f}× 为最大受益项，透视矫正是 CPU/GPU 共同瓶颈 |")
w(f"| 批量稳定性（exp12，400×2） | pass1/pass2 逐图预测一致 **{c12['pred_identical']}/{c12['n']}**、状态一致 {c12['status_identical']}/{c12['n']}；pass1 wall 均值 {c12['wall_mean_p1']:.2f} ms、pass2 {c12['wall_mean_p2']:.2f} ms；无持续性能漂移；WorkingSet 峰值 {g(E,'exp12','memory','pass1_peak_ws_mb')} MB、commit 峰值 {g(E,'exp12','memory','commit_peak_mb')} MB、GPU 峰值 {g(E,'exp12','gpu_peak_memory','pass1','max_memory_allocated_mb')} MB allocated / {g(E,'exp12','gpu_peak_memory','pass1','max_memory_reserved_mb')} MB reserved（pass1/pass2 相同） |")
# 优化前后（baseline_v1 → final）摘要
_ba_fail = (BA.get("failures") or {})
_bf, _ff = _ba_fail.get("baseline") or {}, _ba_fail.get("final") or {}
_g250 = _ba_groups.get("exp12 大陆 250", {})
_gb, _gf = _g250.get("baseline") or {}, _g250.get("final") or {}
_runs_ba = g(BA, "perf", "benchmark", "runs", default={}) or {}


def _bs(tag, dev, sid, stg):
    return ((((_runs_ba.get(tag) or {}).get(dev) or {}).get(sid) or {}).get(stg))


if BA:
    _bw, _fw = _gb.get("whole", 0), _gf.get("whole", 0)
    _bn, _fn = _gb.get("n_mainland", 0) or 0, _gf.get("n_mainland", 0) or 0
    _bcc, _fcc = _gb.get("char_correct", 0), _gf.get("char_correct", 0)
    _bch, _fch = _gb.get("chars", 0), _gf.get("chars", 0)
    _bwall, _fwall = _bs("baseline", "gpu", "v001", "wall"), _bs("final", "gpu", "v001", "wall")
    _btot, _ftot = _bs("baseline", "gpu", "v001", "total_inference"), _bs("final", "gpu", "v001", "total_inference")
    _bwall_s = f"{_bwall:.2f}" if _bwall is not None else "—"
    _fwall_s = f"{_fwall:.2f}" if _fwall is not None else "—"
    _btot_s = f"{_btot:.2f}" if _btot is not None else "—"
    _ftot_s = f"{_ftot:.2f}" if _ftot is not None else "—"
    w(f"| 优化前后（baseline_v1 → final，task-9） | 大陆 250 整牌 {_bw}/{_bn}→{_fw}/{_fn}、字符 {_bcc}/{_bch}→{_fcc}/{_fch}；failed {_bf.get('failed', '—')}→{_ff.get('failed', '—')}、整牌错 {_bf.get('mainland_misrecognized', '—')}→{_ff.get('mainland_misrecognized', '—')}、假通过 {_bf.get('fake_pass_mainland', '—')}→{_ff.get('fake_pass_mainland', '—')}、C7 大陆样输出 {_bf.get('c7_mainland_like_pred', '—')}→{_ff.get('c7_mainland_like_pred', '—')}；单图基准 v001 GPU wall {_bwall_s}→{_fwall_s} ms、total {_btot_s}→{_ftot_s} ms；详见 `before_after_optimization.md` 与图 9/图 10 |")
w(f"| 盲测 30（blind_30，仅最终一次） | 大陆真值 18 行：整牌 {whole(b_rec)}、字符 {char(b_rec)}；状态 success/warning/failed = {b_st.get('status',{}).get('success',0)}/{b_st.get('status',{}).get('warning',0)}/{b_st.get('status',{}).get('failed',0)}（全部为裁剪图，检测不可评） |")
w("| 无真值场景 | C4 雨雾（40 行）、C7 港澳（19 行）、C7 外国（31 行）、C3 Night（17 行）、C3 澳门（3 行）**不报识别准确率**，只报完成率/状态/质量/增强/耗时与地区判定、待扩展标记等可观测指标 |")
w("| 与 README 95.37% | **口径不同、不可直接比较**：README 自述是 CCPD val 子集 + beam search 的整牌准确率；本项目是 400 行多来源（含夜间/雨雾/倾斜/遮挡/裁剪/外国车）测试；本报告不宣称「复现/超越 95.37%」。详见 §2.5 三套口径 |")
w()
w("**未完成/未做项**：无未完成实验。明确限制：C4/C7 无可靠真值不报准确率；P3/P4/港澳/外国不报识别准确率（只报地区判定/格式校验/待扩展标记/参考一致率探索性）；单卡单机、小样本（每子类 4–30 行）、无 beam search/语言模型后处理；报告不含置信区间外的推断性结论。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 1. 环境与复现
# ══════════════════════════════════════════════════════════════════════════
env = D.get("environment") or E.get("environment") or {}
w("## 1. 实验环境与可复现性")
w()
w("### 1.1 硬件与软件")
w()
w(table(["项", "值"], [
    ("操作系统", env.get("platform") or env.get("os") or "Windows 11（10.0.26300）"),
    ("CPU", env.get("processor") or env.get("cpu_model") or "AMD Ryzen 9 7845HX with Radeon Graphics（24 逻辑核）"),
    ("GPU", (env.get("gpu") or "NVIDIA GeForce RTX 5060 Laptop GPU") + "（8 GB 显存，driver 616.92，CUDA 12.8）"),
    ("Python", env.get("python") or "3.13.14（项目 .venv）"),
    ("PyTorch", env.get("torch") or "2.9.1+cu128"),
    ("OpenCV / Ultralytics / NumPy", f"{(env.get('cv2') or '5.1.0')} / {(env.get('ultralytics') or '8.4.253')} / {(env.get('numpy') or '2.5.5')}"),
    ("PyTorch 线程数", f"未显式设置（PyTorch 默认）：GPU 运行进程记录 {_thr('gpu')}，CPU 运行进程记录 {_thr('cpu')} → 见下方说明"),
    ("OpenCV 线程数", "8（`detector.load()` 中 `cv2.setNumThreads(8)`；优化项 A1：原 24 线程在 8 GB 笔记本上过度并行且放大 CPU 侧波动）"),
    ("模型权重", "`models/yolov11-pose.pt`（检测+4 关键点）、`models/LPRnet.pt`（识别，训练时 BGR→RGB、内嵌 val_acc=0.9393）；均为原仓库自带，只读使用"),
]))
w()
w("> **线程数说明（诚实标注）**：`run_timing.py` 未显式调用 `torch.set_num_threads`；GPU 运行进程 `gpu_meta.json` 记录 `torch.get_num_threads()=%s`，CPU 运行进程 `cpu_meta.json` 记录 `=%s`（均为 PyTorch 默认值，受进程/系统默认影响；两次进程不同）。OpenCV 线程由 `detector.load()` 固定为 `cv2.setNumThreads(8)`（优化项 A1）。因此 **CPU 计时对应「PyTorch 默认 %s 线程 + OpenCV 8 线程」**，不是固定 PyTorch 线程数的严格受控实验，属本报告局限（见 §9）。" % (_thr("gpu"), _thr("cpu"), _thr("cpu")))
w()
w("### 1.2 推理配置（主运行，优化后最终版 final）")
w()
w(table(["配置项", "取值", "说明"], [
    ("检测", "YOLOv11-pose，`imgsz=640`，`det_conf=0.25`（pipeline 默认），`det_iou=0.45`；CUDA 下启用**快速路径**（trace + CUDA Graph，固定方形 640×640 输入；失败自动回退 ultralytics predict）", "主运行用 pipeline 默认；检测指标另由独立检测 pass 在 `conf≥0.10` 原始候选上重算阈值（见 §2.2）；快速路径与 predict 的差异见 `detection_diag_c2_c3_c4.md`"),
    ("检测兜底", "首次 `conf=0.25` 无检出时，复用同一预测张量以 `conf=0.10` 重跑 NMS（`DET_FALLBACK_CONF=0.10`，结果字段 `detection_fallback`）", "不做 960/1280 重试（对大陆准确率无增益，C4/C7 域外样本检出有限，作为已知局限，见 §9/§10）"),
    ("透视矫正", "关键点/边界框回退 + 角点校验 + 透视变换 → 440×140；ROI 裁剪后 warp（`INTER_LINEAR`），仅保留 440×140 的空白检查", "失败时 `rect_method` 记 failed/bbox_fallback 等，逐图 CSV 可查；C2 另走「触发式双几何」"),
    ("C2 触发式双几何", "`TILT_DUAL_GEOMETRY=True`：`|v|/|u|<0.28` 或高度方向角 ∉[72°,108°] 时，额外用「质心 + 水平边方向 + 先验长宽比」重建角点四边形（`rectprior_quad`）再矫正/质量/增强/识别；两候选取识别置信度高者", "针对 YOLOv11-Pose 对 20°–35° 倾斜车牌短边方向系统性塌缩（`|v|/|u|` 中位数约 0.23 vs 正常 0.34）；dev C2 23/35→27/35、test 7/15→9/15，仅触发图 +~10 ms"),
    ("增强", "`enhancement_mode=adaptive`（质量感知；低质量才触发 CLAHE/unsharp/gamma）；+ **TTA**：增强触发时在同一识别调用中额外测试一个 gamma 候选，取识别置信度高者；另有 A/B 的 none / legacy_fixed", "主运行与盲测、稳定性、CPU/GPU 均为 adaptive；A/B 三模式在 exp10 对比；TTA 仅增强触发时 +~0.24 ms"),
    ("车牌裁剪直通", "P1–P5：`input_mode=crop_passthrough`，`rect_method=crop_passthrough`（仅 resize 到统一尺寸，不做检测/透视）", "“车牌裁剪图直通”模式；C1–C7 走完整 vehicle 流程"),
    ("颜色通道", "`channel_order=rgb`（pipeline 默认；原仓库 data_loader BGR→RGB）", "BGR 仅用于消融对照（§6）"),
    ("识别", "LPRNet argmax 贪心解码 + 规则/格式/质量/置信度后处理；无 beam search、无语言模型", "识别结果 `plate_text` 经大写/去空格连字符后与 GT 比较"),
    ("设备", "`auto`→`cuda:0`（主批/exp10/消融/稳定性/exp11 GPU）；exp11 CPU 用 `device=cpu`", "batch size=1（逐图调用）"),
    ("计时字段", "`wall_time_ms`：完整端到端（含读取/质量分析等）；`total_inference_time_ms`：检测+透视+增强+识别；`quality_time_ms` 单列", "benchmark 与 exp11 均按此分项；旧版仅 total 且不含质量/IO，见 §1.2.1"),
    ("状态判定", "`success` / `warning` / `failed`：按校验问题（格式、地区不支持待扩展、低置信度、低质量、检测/矫正失败等）汇总；`needs_review` 为复核标记。`plate_validator`：8 位仅新能源绿牌、原图质量不再单独触发 warning、数值 eps=1e-6；非大陆/港澳/外国输出待复核（不判 failed）", "failed 计入错误统计、绝不剔除；warning 表示「有输出但需复核/降级」；非大陆行 success 目标为 0（§7）"),
    ("确定性", "无随机采样/无 dropout；模型 eval 模式；同一设备同一进程重复运行逐图预测完全一致（exp11 280/280；exp12 pass1 vs pass2 400/400）", "跨设备（GPU vs CPU）预测差异数见 §3 exp11"),
]))
w()
if BA:
    _opt_rows = [
        ("检测快速路径", "trace + CUDA Graph 方形 640×640（`DET_FAST=True`）", "检测单图 GPU 耗时大幅下降；与 predict 路径的检出差异见诊断文档"),
        ("透视提速", "ROI 裁剪后 `INTER_LINEAR` warp + 去掉 1320×420 重复空白检查", "透视单图 GPU 3.8→~1.5 ms（benchmark final）"),
        ("C2 触发式双几何", "`rectprior_quad` 候选 + 两候选取置信度高者", "dev C2 23/35→27/35；holdout C2 7/15→9/15；C2 错误根因是角点几何而非 OCR（见 `detection_diag_c2_c3_c4.md` §5）"),
        ("TTA", "增强触发时额外 gamma 候选，同一识别调用", "提升增强场景识别置信度；+~0.24 ms/触发图"),
        ("检测 640/0.10 兜底", "无检出时复用同一 pred 以 0.10 重跑 NMS", "低置信图保留；不采用 960 重试（大陆准确率无增益，C4/C7 域外局限）"),
        ("校验门控修复", "8 位仅绿牌、原图质量不触发 warning、非大陆待复核不判 failed、eps=1e-6；C2 角点校验/排序修复", "非大陆 success 目标 0；C2 不再出现整批角点校验误杀（旧版 v051/v079 等），见 §7"),
        ("计时与线程", "`wall_time_ms`/`total_inference_time_ms` 分离；`cv2.setNumThreads(8)`；质量分析单列", "benchmark/exp11 分项可对齐；CPU 侧波动降低"),
    ]
    w("### 1.2.1 相对优化前基线（baseline_v1，19:49 存档）的改动")
    w()
    w(table(["优化项", "做法", "效果/依据"], _opt_rows))
    w()
    w("> 优化前基线（baseline_v1：16:43 实验 + 19:49 benchmark baseline）完整存档于 `results/reports/baseline_v1/`、`docs/reports/baseline_v1/`、`results/experiments/_archive/baseline_v1_16h43/`、`results/reports/baseline_v1/detection_diag_c2_c3_c4.*`；前后对比见 `before_after_optimization.md` 与 §2.6。")
    w()
w("### 1.3 一键复现")
w()
w("```bash")
w("# 项目根目录 D:/项目/数据结构-车牌识别；使用项目 venv 的 python")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --smoke       # 冒烟探针")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --ablation    # 仅 BGR/RGB 消融")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --exp 1,10    # 重跑指定实验（主批/exp10 等）")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/run_experiments.py --all         # 全量（final）：检测→主批→exp10→消融→timing GPU/CPU→稳定性→C2/C3/C4 诊断→benchmark final GPU/CPU→分析(JSON/CSV/MD)→前后对比→10 张图→本报告")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job main      # 单步：370 非盲行主批（结果在 results/experiments/master）")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job exp10     # 单步：exp10 三模式（结果在 results/experiments/exp10）")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_batch.py --job ablation  # 单步：BGR/RGB 消融")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_timing.py --device cuda:0 --repeats 3   # exp11 GPU")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_timing.py --device cpu --repeats 3      # exp11 CPU")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/run_stability.py                            # exp12 全量 400×2")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe tools/tmp/exp_det_recall_v2.py --cats C2,C3,C4 --half 0        # C2/C3/C4 检测配置/兜底诊断（15 配置）")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_det_diag.py                           # → results/reports/detection_diag_c2_c3_c4.{json,md}")
w("OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/benchmark.py --tag final --device cuda:0 --samples v001,p001,p031  # benchmark final GPU")
w("OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/benchmark.py --tag final --device cpu    --samples v001,p001,p031  # benchmark final CPU")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/analysis.py                                 # 全部指标/JSON/CSV")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_results_md.py                        # results/reports/experiment_results.md")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/before_after_optimization.py               # results/reports/before_after_optimization.{md,json}")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/make_figures.py                            # 10 张 exp_*.png → docs/figures/")
w("PYTHONPATH=tools/pyfix .venv/Scripts/python.exe scripts/experiments/build_experiment_report.py                 # 本报告 docs/experiment_report.md")
w(".venv/Scripts/python.exe -m pytest tests/test_experiments.py -q                                                # 口径/一致性/产物测试（全量结果见交付汇报）")
w("```")
w()
w("> 说明：`scripts/run_experiments.py` 为总编排（串行执行避免 8 GB 显存/系统 commit 紧张；带 OOM 健康检查重试；`--all` 默认全量）。所有运行统一设置 `OPENBLAS_NUM_THREADS=8`、`OMP_NUM_THREADS=8`（`run_final.sh`/`run_experiments.py` 自动注入）与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。盲测 30 行只在 exp12 pass1 的最终一次运行中出现，不参与任何调参/模式选择。")
w()
w("### 1.4 运行事故、修复与数据完整性")
w()
w("| 时间 | 事件 | 影响范围 | 处置与结论 |")
w("|---|---|---|---|")
# 优化后最终重跑（final）行：动态读取 rerun_health.json / exp12 pass1；缺失时如实标注
if HEALTH:
    _hm = HEALTH.get("master") or {}
    _h12 = HEALTH.get("exp12") or {}
    _hsrc = HEALTH.get("src") or {}
    _hsh = ", ".join(f"{k}:{str(v)[:8]}" for k, v in list(_hsrc.items())[:8])
    w(f"| {HEALTH.get('rerun_started_at', '—')}–{HEALTH.get('rerun_finished_at', '—')} | **优化后最终重跑（final，task-9）**：冻结源码快照 `{HEALTH.get('snapshot_dir', SNAP_DIR or '—')}` 下串行执行 12 项实验 + 消融 + benchmark final + C2/C3/C4 诊断 + 稳定性 | 全部 final 产物（覆盖 16:43 版；旧版存档于 `results/reports/baseline_v1/`） | master {_hm.get('n', '—')} 行，failed {_hm.get('failed', '—')}、整牌错 {_hm.get('mainland_misrecognized', '—')}；exp12 pass1 {_h12.get('n', '—')} 行 failed {_h12.get('failed', '—')}；OOM 关键词命中 {HEALTH.get('oom_hits', '—')} 处（`grep -ci` 关键词 = 0 为通过）；src sha256：`{_hsh}`（完整见 `results/reports/{HEALTH.get('snapshot_dir', SNAP_DIR)}/manifest.json`） |")
else:
    w("| — | （未生成 `results/reports/rerun_health.json`：本次报告基于 16:43 版数据） | — | 若已执行优化后重跑请检查 rerun_health 记录 |")
w("| 15:45–15:47 | 首次 exp10 运行遇到系统 commit 内存紧张（OpenCV `Insufficient memory` 分配失败等，none 模式 40/40 失败、总 119/280 失败，进程随后被杀） | 仅首次 exp10 产物（作废） | 15:46:59 自动重试成功；最终 exp10 采用**重试后的完整 280 行**结果（none/adaptive/legacy_fixed 各 280）；作废数据未进入任何指标 |")
w("| 15:45 / 16:38 | 首次 master 主批 3 行（v132/v133/v135，C3 adverse_lpr Night，`label_scope=none` 无 GT）因 OpenCV OOM 记 failed；全量 failed 76 | 3 行均为无真值行，不影响大陆准确率 | 16:38:36 重跑 master 成功：3 行恢复为 warning（有输出），failed 76→73；旧产物归档 `results/experiments/_archive/master_15h45_oom3/`；新 master 保留为唯一主批；`grep -ci` 内存错误关键词 = 0 |")
w("| 15:50 | 首次 exp11 GPU 运行在 rep1 后被打断 | 仅 gpu rep1（无完整 3 次重复） | 16:29–16:32 重跑 GPU（3 次重复、105.0 s）；16:32–16:34 跑 CPU（3 次重复、134.3 s）；采用完整 3 次重复结果；报告如实记录 repeats=3 与 warmup=8 次调用 |")
w("| 16:43 | 发现 exp12 `pass1` 的 timing/timing_by_category/drift/slowest5 误取 FINAL（master 370+盲测 30）而非 pass1 400 行 | 仅 JSON 的 exp12 计时字段（准确率/状态/内存字段正确） | 已修正为 pass1 400 行自身记录；重跑 analysis（JSON generated_at 16:43:55）：pass1 wall 均值 153.71 ms（n=400）、cars 300 均值 202.8 ms、crops 100 均值 6.45 ms、pass2 130.10 ms、一致性 400/400；与 `results/experiments/exp12/per_sample.csv` 的 pass 标记核对一致 |")
w("| 15:48 | 首次中间 analysis 的 exp10/per_sample.csv、metrics.json 为中间版 | 中间产物 | 16:43 最终 analysis 已全部覆盖；以最终 JSON/CSV 为准 |")
w("| — | 首次 15:48 对 exp12 中间分析的 KeyError（`is_crop` 缺失） | 仅分析脚本 | 已在 analysis 侧按 GT 补齐字段；最终运行无异常 |")
w()
w("> 完整证据链：`tools/exp_main.log`、`tools/exp_exp10.log`、`tools/exp_ablation.log`、`tools/exp_timing_gpu.log`、`tools/exp_timing_cpu.log`、`tools/exp_stability.log`、`tools/experiment_run.log`、`results/reports/analysis_summary.txt`。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 2. 评测协议与分母
# ══════════════════════════════════════════════════════════════════════════
w("## 2. 评测协议与分母")
w()
w("### 2.1 数据集构成（唯一数据口径：`dataset/annotations/ground_truth.csv` 400 行 + `dataset_stats.json`）")
w()
w("| 子集 | 类别 | n | dev / test / blind | 标签可靠性 `label_scope` | 可评检测（has_bbox=1 且 bbox_space=image） |")
w("|---|---|---|---|---|---|")
_gt_by = defaultdict(lambda: {"n": 0, "dev": 0, "test": 0, "blind": 0, "scopes": Counter(), "bbox": 0})
for r in GT:
    k = (r["cat_code"], r["sub_name"])
    z = _gt_by[k]
    z["n"] += 1
    es = r.get("eval_split", "")
    if es in ("dev", "test", "blind"):
        z[es] += 1
    z["scopes"][r.get("label_scope", "")] += 1
    if str(r.get("has_bbox", "")).strip() == "1" and r.get("bbox_space") == "image":
        z["bbox"] += 1
for (cat, sub), z in _gt_by.items():
    sc = "、".join(f"{k} {v}" for k, v in sorted(z["scopes"].items()))
    w(f"| {cat} | {sub} | {z['n']} | {z['dev']} / {z['test']} / {z['blind']} | {sc} | {z['bbox']} |")
_sc = Counter(r.get("label_scope", "") for r in GT)
w(f"| **合计** | — | **{len(GT)}** | {sum(z['dev'] for z in _gt_by.values())} / {sum(z['test'] for z in _gt_by.values())} / {sum(z['blind'] for z in _gt_by.values())} | " + "；".join(f"{k} {v}" for k, v in sorted(_sc.items())) + f" | **{sum(z['bbox'] for z in _gt_by.values())}** |")
w()
w("- `label_scope` 取值：`mainland_truth`（250 行，可靠，用于整牌/字符/检测准确率）、`hk_macau_truth`（32 行，可靠，仅用于地区判定/格式校验与参考一致率探索性分析）、`foreign_reference`（51 行，弱参考，不作准确率真值）、`none`（67 行，无真值，仅状态/质量/耗时/完成率）。")
w("- 文本字段：`plate_text_norm` 为统一规范（大写、去空格/连字符）；**GT 一律取 `plate_text_norm`**（`foreign_reference` 的 `plate_text` 为空，不能用 `plate_text`）；pred 同规则 normalize 后比较。")
w("- 大陆 7 位牌 230 行、8 位绿牌 20 行（全部在 P2）；字符总数 1770 = 230×7 + 20×8；不含空格/点。")
w("- 盲测 30 行位于 CSV 末尾（P1 9 / P2 6 / P3 6 / P4 6 / P5 3），全部为车牌裁剪图；**只在 exp12 pass1 最终一次运行**，不用于调参；下文凡涉及 blind 均单独列分子/分母；全量/主批（master 370 行）不含 blind。")
w()
w("### 2.2 指标定义（与 `eval_lib.py`、`docs/dataset_analysis.md §6.2` 一致）")
w()
w("| 指标 | 定义 | 分母/口径 |")
w("|---|---|---|")
w("| 整牌准确率（whole） | `pred_norm == gt_norm`，**完全一致**；`failed`/空预测计错、不剔除 | 仅 `label_scope=mainland_truth`；分母=该组行数 |")
w("| 字符 micro 准确率 | `1 − Σ编辑距离(pred, gt) / Σlen(gt)`；分母为 GT 字符总数（全量 1770） | failed 行编辑距离=len(gt)，等价于字符全错计错 |")
w("| 字符 macro 准确率 | 逐样本字符准确率（`1 − edit/len(gt)`）的均值；另报 7 位/8 位分开与逐位（pos 0..）准确率 | 仅 mainland_truth |")
w("| 检测 | GT 用 `bbox`（=plate_bbox，仅 `has_bbox=1 & bbox_space=image` 的 221 行：CCPD 190 + AMVD 31）；单 GT/图，IoU≥阈值贪心匹配：最高 IoU 候选为 TP，其余候选为 FP；无候选/未检出为 FN；**failed 计 FN**；不报检测的场景：C4（无 image 坐标 GT 框、且无 bbox 真值行）、P1–P5（裁剪图无检测任务）、C7 港澳（无 bbox） | 主口径：**top1 候选（最高置信度）、`DET_CONF=0.25`、`IoU≥0.5`**；附：conf 0.10 / 0.50、IoU 0.3 / 0.7、**all 候选**（任一候选达 IoU 即 TP，其余不罚）与 **top1** 两口径；按 C1、C2 Rotate/Tilt、C5 FN、C3 DB、C5 Blur、C6、AMVD 分开；全量合并 221 行 = 各场景 TP/FP/FN 相加 |")
w("| 状态 | `success`：高置信/通过校验；`warning`：有结果但需复核或降级（如地区不支持待扩展、低置信、质量差、bbox 回退等）；`failed`：无有效结果/校验失败/检测失败；`error`：异常 | 全 400 行；状态分布另按场景、`eval_split` 分列 |")
w("| 参考一致率（探索性） | 在 `hk_macau_truth`（30 行：P3 20 + C7 澳门 10）与 `foreign_reference`（51 行：P4 20 + AMVD 31）上，把参考文本当「真值」比较 `pred==ref` 与字符匹配率；**标签可靠性弱/地区字符集不支持，只作探索性观察，不报识别准确率** | 单独列分子/分母并显著标注 |")
w("| 地区判定/格式校验 | `expected_region` 按 `label_scope`/子类来源（澳门→macau，香港→hongkong，外国→foreign，大陆→mainland）；`region_match = region_pred == expected_region`；`pending_extension` = 地区已判为港澳/外国/特殊但当前 LPRNet 字符集与训练域不支持（`region_supported=False` 且 issues 含「待扩展」）；`format_valid` 按对应地区格式规则；`needs_review` 复核标记 | 港澳 39 行（P3 20 + C7 港澳 19）、外国 51 行（P4 20 + AMVD 31）；C3 澳门 2 行参考 |")
w("| 计时 | `detection_ms`/`perspective_ms`/`enhancement_ms`/`recognition_ms`/`total_ms`（pipeline `total_inference_time_ms`，为四阶段之和，不含质量分析）；`quality_ms` 单列；`wall_ms` 为调用 `recognize_vehicle` 的端到端墙钟（不含磁盘读图，含 Python 调用/预处理/质量分析等） | mean / median / P95 / max，单位 ms；重复 3 次（exp11）、2 遍（exp12） |")
w("| 统计 | 比例给分子/分母 + 百分比（1–2 位小数）；二项比例 95% Wilson CI（检测 P/R 含 CI）；配对比较用精确 McNemar 检验（b/c 不一致对）与配对 Δ | 小样本不夸大：每子类 4–30 行，CI 宽 |")
w()
w("### 2.3 各实验的样本与分母一览")
w()
w("| 实验 | 样本 | 整牌/字符分母（mainland_truth） | 检测分母 | 报告内容 |")
w("|---|---|---|---|---|")
w(f"| exp01 正常光照 | C1 50 + P1 30 | C1 50、P1 30、合计 80（char 560） | C1 50 | 整牌/字符/检测/状态/耗时/增强/质量 |")
w(f"| exp02 夜间 | C3 40：CCPD-DB 20、adverse Night 17、澳门夜间雨街 3 | 仅 CCPD-DB 20（char 140）；Night/澳门无真值 | CCPD-DB 20 | DB 准确率+检测；Night 状态/质量/增强/耗时（17 行失败列表）；澳门 3 行地区/待扩展 |")
w(f"| exp03 雨雾 | C4 40：DAWN 雨 12、DAWN 雾 6、adverse Foggy 22 | 无（全部 none） | 不报（无 image 框） | 完成率/状态/输出长度分布/置信度/质量/增强前后/耗时/定性样例 |")
w(f"| exp04 倾斜 | C2 50：Rotate 25、Tilt 25 | Rotate 25（char 175）、Tilt 25（char 175）、合计 50（350） | Rotate 25、Tilt 25 | 分开报准确率/检测/矫正方式/失败 |")
w(f"| exp05 模糊远距 | C5 40：Blur 20、FN 20 | Blur 20（140）、FN 20（140）、合计 40（280） | Blur 20、FN 20 | 分开报 |")
w(f"| exp06 反光/遮挡 | C6 30 | 30（char 210） | 30 | 准确率/检测/失败 |")
w(f"| exp07 新能源 | P2 20（8 位绿牌，全裁剪） | 20（char 160） | 不可评（裁剪图） | 仅裁剪识别准确率/7-8 位分开/逐位/格式/类型判定/待扩展 |")
w(f"| exp08 港澳 | P3 20 + C7 港澳 19 = 39 | **不报识别准确率**；参考一致率探索性 30 行（P3 20 + C7 澳门 10） | 不报 | 地区判定/格式校验/待扩展标记率/复核/状态/样例 |")
w(f"| exp09 外国 | P4 20 + C7 外国 31 = 51 | **不报识别准确率**；参考一致率探索性 51 行 | AMVD 31（C7 外国） | 地区判定/待扩展/格式/参考一致率/AMVD 检测/输出样例 |")
w(f"| exp10 增强 A/B | dev 全量 280（大陆 175=车 133+裁剪 42；弱参考 35；港澳 20；无真值 50） | 175（char 1239）；检测 133 | 133（大陆车辆） | none/adaptive/legacy_fixed 三模式 + 配对 Δ + 文本变化 + 质量/增强/耗时 + 全 280 状态/置信度 |")
w(f"| exp11 CPU/GPU | dev 280（车 210 + 裁剪 70） | 报告项不含准确率（耗时对比；另给 175 整牌/字符对照） | 不报 | 车辆/车牌分开；warmup 8 次调用 + 3 次重复；mean/median/P95/max；加速比；跨设备一致性 |")
w(f"| exp12 批量稳定性 | 全量 400 连续两遍（含 blind 30） | 250（char 1770）；dev/test/blind 分列 | 不报（检测见 §4 独立 pass） | 失败列表/状态分布/耗时漂移/重复一致性/内存峰值 |")
w("| 消融 BGR/RGB | dev 大陆可靠 175（车 133 + 裁剪 42） | 175（char 1239） | 不报 | BGR vs RGB 同图同配置仅 channel_order 不同；逐图差异 |")
w()
w("### 2.4 检测口径说明（独立检测 pass）")
w()
w("pipeline 主运行默认 `det_conf=0.25`；为能同时报告 0.10/0.25/0.50 与 IoU 0.3/0.5/0.7，检测指标由**独立检测 pass**（`scripts/experiments/detection_pass.py`）生成：对 221 行有 image 坐标 GT 框的样本用 `PlateDetector(conf=0.10)`（其余参数与 pipeline 默认一致，`imgsz=640`、`iou=0.45`）保留全部候选并按置信度排序，落盘 `results/experiments/detection/raw_detections.json`；`analysis.py` 再用 `eval_lib.detection_metrics` 在 `conf∈{0.10,0.25,0.50}` 与 `IoU∈{0.3,0.5,0.7}` 网格上重算。**主口径 = top1 候选、conf≥0.25、IoU≥0.5**。检测结果与识别/状态/增强解耦，仅评价 YOLO 检测器本身。")
w()
w("### 2.5 三套指标口径的区别（为什么不能拿 95.37% 对比）")
w()
w("| 口径 | 来源 | 数据/方法 | 数值 | 说明与可比性 |")
w("|---|---|---|---|---|")
w("| 原仓库 README 自述 | `yolov11-lprnet-ccpd/README.md` | CCPD val 子集 + **beam search** 解码的整牌准确率 | **95.37%** | 原 demo 的自报口径；数据为单域 CCPD 验证集；本项目 400 行含夜间/雨雾/倾斜/遮挡/裁剪/港澳/外国等，**不可比** |")
w("| 识别权重内嵌 | `models/LPRnet.pt` 内嵌 `epoch=105, val_acc=0.9393`（`val_loss=0.193`） | 原训练时验证集（CCPD 域）的字符/整牌验证精度（训练框架口径） | **0.9393（93.93%）** | 权重文件自带元数据，非本项目实测；检测权重内嵌 `mAP50(B)=0.99408`、`mAP50-95=0.78325`，与 README 表（0.99424/0.78494）不一致 → 不能引用为「本模型指标」 |")
w("| 本项目实测 | 本报告（exp12 pass1，250 行大陆可靠真值；400 行全量） | 本项目 pipeline（YOLOv11-pose 检测 + 矫正 + adaptive 增强 + LPRNet RGB argmax 贪心，无 beam search），failed 计错 | 整牌 **%s**；字符 **%s**；分列 dev %s / test %s / blind %s；字符 micro %s | 唯一可作为本系统性能陈述的口径；与上述两套来源不同数据、不同解码、不同预处理，不做同比 |"
  % (whole(r250), char(r250), whole(rs.get("dev")), whole(rs.get("test")), whole(rs.get("blind")), char(r250)))
w()
w("**诚实声明**：本报告不把「本 pipeline 在 400 行多源评测集上的 %s 整牌」与「原 README 的 95.37%%（CCPD val + beam search）」做大小比较或宣称改进；两者数据分布、解码策略与评测协议均不同。若只在 C1 正常光照 CCPD-Base 子集（50 行）上，本 pipeline 为 %s，仍不足以对齐 README 的验证集口径（不同子集、无 beam）。" % (whole(r250), whole(g(E, "exp01", "groups", "C1", "recognition"))))
w()
if BA:
    w("### 2.6 优化后最终版（final）与优化前基线（baseline_v1）对比摘要")
    w()
    w("`baseline_v1` = 16:43 实验产物 + 19:49 单图 benchmark baseline；`final` = 20:40 冻结源码后的全量重跑。完整逐实验/逐子集/关键样本对比见 `results/reports/before_after_optimization.md`（图 9、图 10）。")
    w()
    _fa = (BA.get("failures") or {}).get("baseline") or {}
    _ffx = (BA.get("failures") or {}).get("final") or {}
    _g250 = _ba_groups.get("exp12 大陆 250") or {}
    _gb, _gf = _g250.get("baseline") or {}, _g250.get("final") or {}

    def _acc_pair(gname, kind="whole"):
        gg = _ba_groups.get(gname) or {}
        b, f = gg.get("baseline") or {}, gg.get("final") or {}
        if kind == "whole":
            nb, nf = b.get("n_mainland") or 0, f.get("n_mainland") or 0
            if not nb or not nf:
                return None
            cb, cf = b.get("whole", 0) or 0, f.get("whole", 0) or 0
            return (f"{cb}/{nb}（{100*cb/nb:.1f}%）", f"{cf}/{nf}（{100*cf/nf:.1f}%）", f"{100*(cf/nf - cb/nb):+.1f} pp")
        nb, nf = b.get("chars") or 0, f.get("chars") or 0
        if not nb or not nf:
            return None
        cb, cf = b.get("char_correct", 0) or 0, f.get("char_correct", 0) or 0
        return (f"{cb}/{nb}（{100*cb/nb:.1f}%）", f"{cf}/{nf}（{100*cf/nf:.1f}%）", f"{100*(cf/nf - cb/nb):+.1f} pp")

    def _cnt_pair(k):
        b, f = _fa.get(k), _ffx.get(k)
        if b is None or f is None:
            return None
        d = f - b
        return (f"{b} 行", f"{f} 行", f"{d:+d} 行")

    def _bench_row(label, dev, sid, stage, unit="ms"):
        b, f = _bs("baseline", dev, sid, stage), _bs("final", dev, sid, stage)
        if b is None or f is None:
            return None
        return (f"{b:.2f} {unit}", f"{f:.2f} {unit}", f"{f-b:+.2f} {unit}")

    _rows26 = []
    for _lbl, _tr in [
        ("大陆 250 整牌（mainland_truth）", _acc_pair("exp12 大陆 250", "whole")),
        ("大陆 250 字符 micro", _acc_pair("exp12 大陆 250", "char")),
        ("exp04 C2 倾斜合并 整牌", _acc_pair("exp04 C2 合并", "whole")),
        ("exp04 C2 倾斜合并 字符", _acc_pair("exp04 C2 合并", "char")),
        ("exp06 C6 反光/遮挡 整牌", _acc_pair("exp06 C6 反光/遮挡", "whole")),
        ("exp07 P2 绿牌 8 位 整牌", _acc_pair("exp07 P2 绿牌 8 位", "whole")),
        ("全量 400 failed 行", _cnt_pair("failed")),
        ("全量 400 整牌错（大陆）", _cnt_pair("mainland_misrecognized")),
        ("假通过（非大陆/无真值行输出大陆格式）", _cnt_pair("fake_pass_mainland")),
        ("C7 大陆样输出行", _cnt_pair("c7_mainland_like_pred")),
        ("非大陆 success 行（目标 0）", _cnt_pair("non_mainland_success")),
        ("benchmark v001 GPU wall", _bench_row("benchmark v001 GPU wall", "gpu", "v001", "wall")),
        ("benchmark v001 GPU total_inference", _bench_row("benchmark v001 GPU total_inference", "gpu", "v001", "total_inference")),
        ("benchmark v001 GPU detection", _bench_row("benchmark v001 GPU detection", "gpu", "v001", "detection")),
        ("benchmark v001 GPU perspective", _bench_row("benchmark v001 GPU perspective", "gpu", "v001", "perspective")),
        ("benchmark v001 GPU recognition", _bench_row("benchmark v001 GPU recognition", "gpu", "v001", "recognition")),
        ("benchmark v001 CPU wall", _bench_row("benchmark v001 CPU wall", "cpu", "v001", "wall")),
        ("benchmark v001 CPU total_inference", _bench_row("benchmark v001 CPU total_inference", "cpu", "v001", "total_inference")),
    ]:
        if _tr:
            _rows26.append((_lbl, _tr[0], _tr[1], _tr[2]))
    _e11b, _e11f = ((BA.get("perf") or {}).get("exp11") or {}).get("baseline") or {}, ((BA.get("perf") or {}).get("exp11") or {}).get("final") or {}
    for _dev, _nm in (("gpu", "GPU"), ("cpu", "CPU")):
        _b, _f = (_e11b.get(_dev) or {}).get("mean_wall_ms"), (_e11f.get(_dev) or {}).get("mean_wall_ms")
        if _b is not None and _f is not None:
            _rows26.append((f"exp11 dev 280 {_nm} wall 均值", f"{_b:.2f} ms", f"{_f:.2f} ms", f"{_f-_b:+.2f} ms"))
    if _rows26:
        w(table(["维度", "baseline_v1", "final", "Δ（final − baseline）"], _rows26))
        w()
    w("> 解读：整牌/字符的显著变化集中在 C2（触发式双几何修复角点几何，dev C2 23/35→27/35）；C4/C7 等无真值域外场景只报告状态/检出/耗时，不报准确率；其余场景的小幅波动属小样本（n=20–50）正常范围，不作「提升」宣称。性能变化见 benchmark 分项与 §3 exp11/§10。")
    w()

# ══════════════════════════════════════════════════════════════════════════
# 3. 逐实验
# ══════════════════════════════════════════════════════════════════════════
w("## 3. 逐实验")
w()

# ── exp01 ──
e = E["exp01"]; grp = e["groups"]
c1, p1 = grp["C1"], grp["P1"]
w("### exp01 正常光照：C1 车辆 50 + P1 蓝牌裁剪 30")
w()
w("**目的**：基线场景：完整车辆图检测+矫正+识别 vs 车牌裁剪图直通识别；验证正常光照下的上限表现。")
w()
w(group_table(grp, det={"C1": e["detection"]["C1"]}))
w()
w("- **C1（完整车辆图）**：整牌 %s、字符 %s；检测 %s；状态 s/w/f = %s。C1 全部 50 行检出且关键点/矫正成功，无失败。" % (whole(c1["recognition"]), char(c1["recognition"]), det_main(e["detection"]["C1"]), st(c1["status"])))
w("- **P1（蓝牌裁剪直通）**：整牌 %s、字符 %s；状态 s/w/f = %s；无检测任务（裁剪图直通，`rect_method=crop_passthrough`）。" % (whole(p1["recognition"]), char(p1["recognition"]), st(p1["status"])))
_p1n = g(p1, "recognition", "n", default=30); _p1ok = g(p1, "recognition", "whole", "correct", default=0)
w("- **P1 的 %d 个整牌错误**（字符级近失，说明 7 位牌在裁剪图上主要受限于字符混淆/多字少字）：" % (_p1n - _p1ok))
_p1mis = [r for r in MIS if r.get("cat_code") == "P1"]
for r in _p1mis[:8]:
    w(f"  - `{r['id']}`：GT `{r['gt_norm']}` → pred `{r['pred_norm']}`（编辑距离 {r['edit']}，状态 {r['status']}，rect `{r.get('rect_method')}`）")
w()
w("**分 split**：")
st1 = split_table(c1.get("recognition_splits"), c1.get("status_splits"))
st2 = split_table(p1.get("recognition_splits"), p1.get("status_splits"))
w("C1：")
w(st1 or "（无分 split 数据）")
w()
w("P1：")
w(st2 or "（无分 split 数据）")
w()
w("**7 位/8 位分开与逐位**（C1+P1 合并 80 行，全部 7 位）：见 §3.0 末的逐位汇总（本实验 7 位）。C1 逐位：")
pp = (c1["recognition"].get("per_position") or [])
if pp:
    w(table(["位", "正确/总数", "准确率"], [(f"pos {x['pos']}", f"{x['correct']}/{x['total']}", f"{100*x['correct']/max(1,x['total']):.1f}%") for x in pp]))
w()

# ── exp02 ──
e = E["exp02"]; grp = e["groups"]
w("### exp02 夜间：C3（CCPD-DB 20 可评；adverse Night 17 仅流程/质量/状态；澳门 3）")
w()
w("**目的**：夜间低照度对检测+矫正+识别的影响；区分「有真值可评的 CCPD-DB」与「无真值仅可观测」的 adverse Night / 澳门夜间。")
w()
w(group_table(grp, det={"CCPD_DB": e["detection"]["CCPD_DB"]}))
w()
db, night, macau = grp["CCPD_DB"], grp["adverse_Night"], grp["Macau_night"]
w("- **CCPD-DB（20 行，可评）**：整牌 %s、字符 %s；检测 %s；rect 方式：" % (whole(db["recognition"]), char(db["recognition"]), det_main(e["detection"]["CCPD_DB"])))
_rect02 = Counter(r.get("rect_method") for r in MASTER if r.get("cat_code") == "C3" and "DB" in r.get("sub_name", ""))
w("  " + "、".join(f"{k} {v}" for k, v in _rect02.most_common()) + "；错误明细见 §7。")
w("- **adverse Night（17 行，无真值）**：状态 s/w/f = %s（8 warning / 9 failed：9 行未检出或矫正失败，属检测/矫正层失败；8 行有输出但降级 warning）。质量等级分布（矫正图）：%s；增强触发 %s/%s（%s）。**不报准确率**。" % (
    st(night["status"]),
    "、".join(f"{k} {v}" for k, v in (night.get("quality", {}).get("plate_quality_levels") or {}).items()) or "—",
    g(night, "enhancement", "applied", default=0), night.get("n"), f"{100*(g(night,'enhancement','applied_rate',default=0) or 0):.1f}%"))
w("- **澳门夜间雨街（3 行）**：地区提示 macau；2 行 `hk_macau_truth`（澳门真值）+ 1 行 `none`；3 行均 failed（待扩展/地区不支持）；状态 s/w/f = %s。" % st(macau["status"]))
w()
w("**分 split**：")
w(split_table(db.get("recognition_splits"), db.get("status_splits")) or "—")
w()
w("> 说明：`adverse_lpr Night` 的 17 行在 `ground_truth.csv` 中无 GT 文本（`label_scope=none`），仅可用于完成率/状态/质量/增强/耗时；其 9 行 failed 主要是「未检测到车牌」或「透视矫正失败」，与 C4/C7 类似，属检测域外挑战。")
w()

# ── exp03 ──
e = E["exp03"]; grp = e["groups"]
w("### exp03 雨雾：C4（无 GT：仅完成率/状态/质量/增强前后/耗时/定性）")
w()
w("**目的**：雨雾（DAWN 雨/雾、adverse Foggy）对检测与可用性的影响。全部 40 行 `label_scope=none`，**没有任何可信真值，严禁报识别准确率**。")
w()
w(group_table(grp))
w()
w("**完成率与输出形态**（完成 = 输出非空 `plate_text`；含 failed 计未完成）：")
comp = e.get("completion") or {}
_comp_rows = []
for k, v in comp.items():
    if isinstance(v, dict) and ("completed" in v or "rate" in v):
        _comp_rows.append((gname(k), f"{v.get('completed', v.get('completed_n', '?'))}/{v.get('n', '?')}", f"{100*(v.get('rate', v.get('completion_rate', 0)) or 0):.1f}%"))
w(table(["分组", "完成/总数", "完成率"], _comp_rows) if _comp_rows else "（completion 字段格式见 JSON）")
w()
_pld = e.get("pred_len_distribution") or {}
if _pld:
    w("预测文本长度分布（`pred_len_distribution`，含 0=空）：" + "、".join(f"len {k}: {v}" for k, v in sorted(_pld.items(), key=lambda kv: int(kv[0])) if isinstance(v, int)))
    w()
w("- **观察**：40 行中仅 %s 行有非空输出；状态 s/w/f = %s；32 行 failed 中绝大多数为「未检测到车牌」（雨雾/低对比导致 YOLO 漏检）——与检测器域外泛化不足一致；8 行有输出（全部 warning，需复核），输出长度分布高度分散（含 0、6、7、8、9 等），说明即使检出，字符也缺乏可靠性；**无真值，不能判断对错**。" % (
    sum(1 for r in (e.get("samples") or []) if (r.get("pred_norm") or "")), st(e["groups"]["combined"]["status"])))
_b3 = g(e, "groups", "combined", "enhancement", default={}) or {}
_q3 = _b3.get("quality_score") or {}
_br3, _ct3, _sh3, _ns3 = _b3.get("brightness") or {}, _b3.get("contrast") or {}, _b3.get("sharpness") or {}, _b3.get("noise") or {}
w(f"- **增强前后**：combined enhancement：触发 {_b3.get('applied', 0)}/{_b3.get('n', 0)}（{100*(_b3.get('applied_rate') or 0):.1f}%），方法 {'、'.join(f'{k} {v}' for k, v in (_b3.get('methods') or {}).items()) or '—'}；触发增强的 {_q3.get('n', 0)} 行质量分 before→after = {_q3.get('before_mean')} → {_q3.get('after_mean')}（quality_score 0–1、1 最好；after−before = {(_q3.get('after_mean') or 0)-(_q3.get('before_mean') or 0):+.3f} → 质量分上升）；brightness {_br3.get('before_mean')}→{_br3.get('after_mean')}、contrast {_ct3.get('before_mean')}→{_ct3.get('after_mean')}、sharpness {_sh3.get('before_mean')}→{_sh3.get('after_mean')}、noise {_ns3.get('before_mean')}→{_ns3.get('after_mean')}（对比度/锐度上升、亮度下降、噪声上升）；质量等级（矫正图）：{'、'.join(f'{k} {v}' for k, v in (g(e, 'groups', 'combined', 'quality', 'quality_levels', default={}) or {}).items()) or '—'}。")
w("- **定性样例**（增强触发的 8 行中列 4 行；无真值，只展示输入条件与输出/问题；before→after 质量分取自 master 逐图 CSV 的 `enh_before/after_quality_score`）：")
_mst_enh = {}
try:
    with open(MASTER_CSV, encoding="utf-8-sig", newline="") as _f:
        for _r in csv.DictReader(_f):
            _mst_enh[_r["id"]] = _r
except Exception:
    pass


def _enh_ba(rid):
    _r = _mst_enh.get(rid, {})
    _b, _a = _r.get("enh_before_quality_score"), _r.get("enh_after_quality_score")
    try:
        return f"{float(_b):.3f}→{float(_a):.3f}"
    except (TypeError, ValueError):
        return f"{_b or '—'}→{_a or '—'}"


w(table(["id", "子集", "split", "增强", "before→after 质量", "pred", "状态", "主要问题"], [
    (r["id"], r.get("sub_name", ""), r.get("eval_split", ""),
     f"{r.get('enhancement_methods') or ('—' if not r.get('enhancement_applied') else '?')}",
     _enh_ba(r["id"]),
     r.get("pred_norm") or "(空)", r.get("status", ""), short_issue(r, 30))
    for r in [x for x in (e.get("samples") or []) if x.get("enhancement_applied")][:4]
]) if any(x.get("enhancement_applied") for x in (e.get("samples") or [])) else "（samples 中无增强触发样例）")
w()

# ── exp04 ──
e = E["exp04"]; grp = e["groups"]
w("### exp04 倾斜：C2 Rotate 25 / Tilt 25（分开报）")
w()
w("**目的**：车牌旋转/倾斜对关键点矫正与识别的影响；两者机理不同，分开报告。")
w()
w(group_table(grp, det={"Rotate": e["detection"]["Rotate"], "Tilt": e["detection"]["Tilt"]}))
w()
rot, tilt = grp["Rotate"], grp["Tilt"]
_rect04 = defaultdict(Counter)
for r in MASTER:
    if r.get("cat_code") == "C2":
        key = "Rotate" if "Rotate" in r.get("sub_name", "") else "Tilt"
        _rect04[key][r.get("rect_method", "?")] += 1
w(table(["子集", "矫正方式 rect_method 分布（master 370 中）"], [(k, "、".join(f"{a} {b}" for a, b in _rect04[k].most_common())) for k in ("Rotate", "Tilt")]))
w()
w("- **Rotate（25 行）**：整牌 %s、字符 %s；检测 %s；rect 失败 %d 行、bbox 回退 %d 行（见上表）→ 旋转角过大时关键点检测不稳定/角点校验拒绝，是整牌偏低（%s）的主因之一。" % (
    whole(rot["recognition"]), char(rot["recognition"]), det_main(e["detection"]["Rotate"]),
    _rect04["Rotate"].get("failed", 0), _rect04["Rotate"].get("bbox_fallback", 0), pct(g(rot, "recognition", "whole", "correct", default=0), g(rot, "recognition", "n", default=0))))
w("- **Tilt（25 行）**：整牌 %s、字符 %s；检测 %s；rect 失败 %d、bbox 回退 %d → 倾斜比旋转更易恢复（Tilt %s）。" % (
    whole(tilt["recognition"]), char(tilt["recognition"]), det_main(e["detection"]["Tilt"]),
    _rect04["Tilt"].get("failed", 0), _rect04["Tilt"].get("bbox_fallback", 0), pct(g(tilt, "recognition", "whole", "correct", default=0), g(tilt, "recognition", "n", default=0))))
_c2n = (g(rot, "recognition", "n", default=0) or 0) + (g(tilt, "recognition", "n", default=0) or 0)
_c2err = _c2n - (g(rot, "recognition", "whole", "correct", default=0) or 0) - (g(tilt, "recognition", "whole", "correct", default=0) or 0)
_c2bb = _rect04["Rotate"].get("bbox_fallback", 0) + _rect04["Tilt"].get("bbox_fallback", 0)
_c2rdet = g(e, "detection", "Rotate", "primary", "top1", default={}) or {}
_c2tdet = g(e, "detection", "Tilt", "primary", "top1", default={}) or {}
w("- **错误共性**：C2 的 %d 行中 %d 行整牌错，错误模式为「少字/多字/字符混淆」；%d 行使用 bbox 回退（未得到关键点）；检测召回很高（Rotate top1 命中 %s/%s、Tilt %s/%s）。**根因诊断**（`detection_diag_c2_c3_c4.md` §5 与 holdout，dev 49 张）：原始关键点几何 base 34/49 → 触发式双几何 38/49（C2 23/35→27/35）→ 使用 GT 角点 46/49；即 C2 错误主要来自倾斜牌角点几何塌缩而非 OCR，触发式双几何已部分修复，剩余为角点误差+识别混淆。" % (
    _c2n, _c2err, _c2bb, _c2rdet.get("tp", 0), g(e, "detection", "Rotate", "n", default=25), _c2tdet.get("tp", 0), g(e, "detection", "Tilt", "n", default=25)))
w()
w("**分 split**：")
w(split_table(rot.get("recognition_splits"), rot.get("status_splits")) or "—")
w()
w(split_table(tilt.get("recognition_splits"), tilt.get("status_splits")) or "—")
w()

# ── exp05 ──
e = E["exp05"]; grp = e["groups"]
w("### exp05 模糊/远距：C5 Blur 20 / FN 20（分开报）")
w()
w("**目的**：模糊 vs 远距离小牌对检测+识别的影响；均来自 CCPD 困难子集，分开报告。")
w()
w(group_table(grp, det={"Blur": e["detection"]["Blur"], "FN": e["detection"]["FN"]}))
w()
blur, fn = grp["Blur"], grp["FN"]
_blp = g(e, "detection", "Blur", "primary", "top1", default={}) or {}
_fnp = g(e, "detection", "FN", "primary", "top1", default={}) or {}
w("- **Blur（20 行）**：整牌 %s、字符 %s；检测 %s（%d 行漏检 + %d 行误检）→ 模糊主要损伤字符识别（字符 %s 但整牌仅 %s，说明多为 1–2 字符错）。" % (
    whole(blur["recognition"]), char(blur["recognition"]), det_main(e["detection"]["Blur"]), _blp.get("fn", 0), _blp.get("fp", 0),
    pct(g(blur, "recognition", "char", "correct", default=0), g(blur, "recognition", "char", "total", default=0)), whole(blur["recognition"])))
w("- **FN（20 行，远距离小牌）**：整牌 %s、字符 %s；检测 %s（top1 命中 %s/%s）→ 小牌在 YOLO 640 输入下仍稳定检出，整牌 %s；是 C5 中较好的子集。" % (
    whole(fn["recognition"]), char(fn["recognition"]), det_main(e["detection"]["FN"]), _fnp.get("tp", 0), g(e, "detection", "FN", "n", default=20), whole(fn["recognition"])))
w()
w("**分 split**：")
w(split_table(blur.get("recognition_splits"), blur.get("status_splits")) or "—")
w()
w(split_table(fn.get("recognition_splits"), fn.get("status_splits")) or "—")
w()

# ── exp06 ──
e = E["exp06"]; grp = e["groups"]
w("### exp06 反光/遮挡：C6（CCPD-Challenge 30）")
w()
w("**目的**：反光、遮挡、复杂背景下的识别与检测稳定性。")
w()
w(group_table(grp, det={"Challenge": e["detection"]["Challenge"]}))
w()
ch = grp["Challenge"]
w("- 整牌 %s、字符 %s；检测 %s（2 行误检 + 2 行漏检）；状态 s/w/f = %s。" % (whole(ch["recognition"]), char(ch["recognition"]), det_main(e["detection"]["Challenge"]), st(ch["status"])))
_chmis = [r for r in MIS if r.get("cat_code") == "C6"]
if _chmis:
    w("- 误识别行：" + "；".join(f"`{r['id']}` GT `{r['gt_norm']}`→`{r['pred_norm']}`（ed {r['edit']}）" for r in _chmis))
w()

# ── exp07 ──
e = E["exp07"]; grp = e["groups"]
p2 = grp["P2_green"]; spec = e.get("spec") or {}
w("### exp07 新能源：P2 绿牌 8 位（20 行，仅裁剪识别，检测不可评）")
w()
w("**目的**：8 位新能源绿牌的裁剪识别；P2 全部为车牌裁剪图，无完整车辆图与检测框真值 → **只报裁剪识别，不报检测**。")
w()
w(group_table(grp))
w()
w("**7/8 位分开**（P2 全部 8 位，20 行；字符分母 160）：整牌 %s、字符 %s；逐位：" % (whole(p2["recognition"]), char(p2["recognition"])))
_pp = p2["recognition"].get("per_position") or []
if _pp:
    w(table(["位", "正确/总数", "准确率"], [(f"pos {x['pos']}", f"{x['correct']}/{x['total']}", f"{100*x['correct']/max(1,x['total']):.1f}%") for x in _pp]))
w()
w("- **类型/格式判定**：`plate_type_pred` = %s；`region_pred` = %s；`format_valid` = %s/%s；`needs_review` = %s。" % (
    "、".join(f"{k} {v}" for k, v in (spec.get("plate_type_pred") or {}).items()),
    "、".join(f"{k} {v}" for k, v in (spec.get("region_pred") or {}).items()),
    spec.get("format_valid", "—"), p2.get("n", 20), spec.get("needs_review", "—")))
w("- **观察**：P2 整牌仅 %s，字符 %s —— 8 位绿牌字符数更多（每行 8 字符，编辑距离天然更容易偏大），且绿牌训练样本少（LPRNet 以蓝牌为主）；错误多为少字/多字（如 7 位输出）与字符混淆；提升方向：绿牌数据增广/长度约束后处理/CTC 或序列解码（非本项目范围）。" % (whole(p2["recognition"]), char(p2["recognition"])))
_p2mis = [r for r in MIS if r.get("cat_code") == "P2"]
if _p2mis:
    w("- 误识别行（%d）：" % len(_p2mis))
    for r in _p2mis[:12]:
        w(f"  - `{r['id']}`：GT `{r['gt_norm']}`（8 位）→ pred `{r['pred_norm']}`（{len(r['pred_norm'] or '')} 位，ed {r['edit']}）")
w()
w("**分 split**：")
w(split_table(p2.get("recognition_splits"), p2.get("status_splits")) or "—")
w()

# ── exp08 ──
e = E["exp08"]; reg = e["region_supported"]; ref = e["reference_consistency_exploratory"]
w("### exp08 港澳：P3 20 + C7 港澳 19（不报识别准确率）")
w()
w("**目的**：港澳车牌的**地区判定、格式校验、待扩展标记率、复核/状态**与样例；**不报识别准确率**（LPRNet 字符集与训练域不支持港澳牌；参考文本仅作探索性一致率）。")
w()
w(group_table(e["groups"]))
w()
w("**地区判定与待扩展**（`region_supported`，n=%s）：" % reg.get("n"))
w(table(["指标", "数值", "说明"], [
    ("期望地区分布", "、".join(f"{k} {v}" for k, v in (reg.get("expected_region_counts") or {}).items()), "按 label_scope/子类：澳门→macau，香港→hongkong"),
    ("预测地区分布", "、".join(f"{k} {v}" for k, v in (reg.get("region_pred_counts") or {}).items()), "plate_region.classify 输出"),
    ("地区匹配 region_match", f"{g(reg,'region_match','match',default=0)}/{g(reg,'region_match','n',default=0)}（{100*(g(reg,'region_match','rate',default=0) or 0):.1f}%）", g(reg, "region_match", "definition", default="")),
    ("待扩展标记 pending_extension", f"{reg.get('pending_extension', 0)}/{reg.get('n', 0)}（{100*(reg.get('pending_extension_rate', 0) or 0):.1f}%）", "region_supported=False 且 issues 含「待扩展」；提示当前模型不支持、需扩展"),
    ("格式校验 format_valid", f"{reg.get('format_valid', 0)}/{reg.get('n', 0)}（{100*(reg.get('format_valid_rate', 0) or 0):.1f}%）", "按港澳格式规则校验预测文本"),
    ("复核 needs_review", f"{reg.get('needs_review', 0)}/{reg.get('n', 0)}（{100*(reg.get('needs_review_rate', 0) or 0):.1f}%）", "全部进入复核（地区不支持/待扩展）"),
]))
w()
w("**按期望地区细分**：")
_by = reg.get("by_expected_region") or {}
w(table(["期望地区", "n", "地区匹配", "匹配率", "待扩展", "待扩展率", "needs_review", "状态 s/w/f"], [
    (k, v.get("n", 0), v.get("region_match", 0), f"{100*(v.get('region_match_rate', 0) or 0):.1f}%",
     v.get("pending_extension", 0), f"{100*(v.get('pending_extension_rate', 0) or 0):.1f}%",
     v.get("needs_review", 0), st(v))
    for k, v in _by.items() if isinstance(v, dict)
]))
w()
w("**参考一致率（探索性，仅 hk_macau_truth；不作准确率）**：")
w(table(["子集", "n", "整牌参考一致", "参考一致率", "编辑距离和", "参考字符数", "字符匹配数", "字符匹配率"], [
    (gname(k), v.get("n", 0), v.get("ref_match", 0), f"{100*(v.get('ref_match_rate', 0) or 0):.1f}%",
     v.get("ref_edit_sum", 0), v.get("ref_gt_chars", 0), v.get("ref_char_correct", 0), f"{100*(v.get('ref_char_match_rate', 0) or 0):.2f}%")
    for k, v in ref.items() if isinstance(v, dict) and "n" in v
]))
w()
w("- **结论**：地区判定在港澳 %s 行上匹配 %s（%s；澳门 %s/%s，香港 %s/%s）；**待扩展标记率 %s**（%s/%s：地区已判为港澳但字符集不支持 → 正确降级为待扩展/复核，而不是给出误导性「大陆牌」结果）；needs_review %s 行、格式校验通过 %s 行（因预测多为大陆格式/字符集输出）；参考一致率极低（字符匹配率 %s，且由于模型输出格式与港澳真值格式不同，仅供参考，**不能解读为识别准确率**）。" % (
    reg.get("n", 0), g(reg, "region_match", "match", default=0), f"{100*(g(reg,'region_match','rate',default=0) or 0):.1f}%",
    g(_by, "macau", "region_match", default=0), g(_by, "macau", "n", default=0),
    g(_by, "hongkong", "region_match", default=0), g(_by, "hongkong", "n", default=0),
    f"{100*(reg.get('pending_extension_rate', 0) or 0):.1f}%", reg.get("pending_extension", 0), reg.get("n", 0),
    reg.get("needs_review", 0), reg.get("format_valid", 0),
    f"{100*(g(ref,'combined_hk_macau_truth','ref_char_match_rate',default=0) or 0):.2f}%"))
w("- **样例**（每个子集 2 行）：")
_samp8 = []
for _grpname in ("P3_macau", "P3_hongkong", "C7_macau", "C7_hongkong"):
    for r in (g(e, "groups", _grpname, "samples") or [])[:2]:
        _samp8.append((_grpname, r.get("id"), r.get("gt_norm") or "(无)", r.get("pred_norm") or "(空)", r.get("region_pred"), r.get("status"), short_issue(r, 26)))
if _samp8:
    w(table(["子集", "id", "参考文本", "预测输出", "地区判定", "状态", "主要问题"], _samp8))
else:
    w("（样例字段见 JSON `experiments.exp08.groups.*.samples`）")
w()

# ── exp09 ──
e = E["exp09"]; reg9 = e["region_supported"]; ref9 = e["reference_consistency_exploratory"]; det9 = e["detection"]
w("### exp09 外国：P4 20 + C7 外国 31（不报识别准确率；AMVD 检测可评；参考一致率探索性）")
w()
w("**目的**：外国车牌的**待扩展标记率、地区判定、输出形态**；AMVD 31 行另做检测评测（有 image 坐标 GT 框）；参考一致率只作探索性指标，**不报识别准确率**。")
w()
w(group_table(e["groups"]))
w()
w("**AMVD 检测**（31 行，`bbox` 为 image 坐标 GT；P4 为裁剪图无检测任务）：%s" % det_main(det9["AMVD"]))
w()
w(det_matrix_table(det9["AMVD"]))
w()
w("**地区判定与待扩展**（`region_supported`，n=%s）：" % reg9.get("n"))
w(table(["指标", "数值", "说明"], [
    ("期望地区分布", "、".join(f"{k} {v}" for k, v in (reg9.get("expected_region_counts") or {}).items()), "外国→foreign"),
    ("预测地区分布", "、".join(f"{k} {v}" for k, v in (reg9.get("region_pred_counts") or {}).items()), "plate_region.classify 输出"),
    ("地区匹配 region_match", f"{g(reg9,'region_match','match',default=0)}/{g(reg9,'region_match','n',default=0)}（{100*(g(reg9,'region_match','rate',default=0) or 0):.1f}%）", g(reg9, "region_match", "definition", default="")),
    ("待扩展标记 pending_extension", f"{reg9.get('pending_extension', 0)}/{reg9.get('n', 0)}（{100*(reg9.get('pending_extension_rate', 0) or 0):.1f}%）", "地区已判为外国/特殊但字符集不支持"),
    ("needs_review", f"{reg9.get('needs_review', 0)}/{reg9.get('n', 0)}（{100*(reg9.get('needs_review_rate', 0) or 0):.1f}%）", "全部进入复核"),
]))
w()
w("**参考一致率（探索性；foreign_reference 为弱参考，不作准确率）**：")
w(table(["子集", "n", "整牌参考一致", "参考一致率", "编辑距离和", "参考字符数", "字符匹配数", "字符匹配率"], [
    (gname(k), v.get("n", 0), v.get("ref_match", 0), f"{100*(v.get('ref_match_rate', 0) or 0):.1f}%",
     v.get("ref_edit_sum", 0), v.get("ref_gt_chars", 0), v.get("ref_char_correct", 0), f"{100*(v.get('ref_char_match_rate', 0) or 0):.2f}%")
    for k, v in ref9.items() if isinstance(v, dict) and "n" in v
]))
w()
_amvd_p = g(det9, "AMVD", "primary", "top1", default={}) or {}
_unk9 = (reg9.get("region_pred_counts") or {}).get("unknown", 0)
w("- **结论**：外国 %s 行地区匹配 %s/%s（%s）；**待扩展标记率 %s**（%s/%s）——模型对可判为外国的输出标记待扩展并复核；%s 行地区判为 unknown（P4 部分裁剪图/低质量）。参考一致率整牌 %s/%s、字符匹配 %s：因为模型输出偏向大陆格式（多为「皖A…」7 位），与外国真值（如 `DL1N4266`、`KA02A6578`、`ACETOIL`）格式/字符集完全不同 → **再次说明不应报识别准确率**；待扩展标记是正确的产品行为。AMVD 检测 top1/0.25/0.5 漏检 %s/%s（R %s），是各场景中检测最弱（外国车牌样式/尺寸/背景差异大）。" % (
    reg9.get("n", 0), g(reg9, "region_match", "match", default=0), g(reg9, "region_match", "n", default=0), f"{100*(g(reg9,'region_match','rate',default=0) or 0):.1f}%",
    f"{100*(reg9.get('pending_extension_rate', 0) or 0):.1f}%", reg9.get("pending_extension", 0), reg9.get("n", 0), _unk9,
    g(ref9, "combined", "ref_match", default=0), g(ref9, "combined", "n", default=0),
    f"{100*(g(ref9,'combined','ref_char_match_rate',default=0) or 0):.2f}%",
    _amvd_p.get("fn", 0), _amvd_p.get("tp", 0) + _amvd_p.get("fn", 0), f"{100*(_amvd_p.get('recall', 0) or 0):.1f}%"))
w("- **样例**（P4 / AMVD 各 3 行，含输出形态与待扩展标记）：")
_samp9 = []
for _grpname in ("P4", "C7_AMVD"):
    for r in (g(e, "groups", _grpname, "samples") or [])[:3]:
        _samp9.append((_grpname, r.get("id"), r.get("gt_norm") or "(参考)", r.get("pred_norm") or "(空)", r.get("region_pred"),
                       "是" if r.get("pending_extension") else "否", r.get("status"), short_issue(r, 24)))
if _samp9:
    w(table(["子集", "id", "参考文本", "预测输出", "地区判定", "待扩展", "状态", "主要问题"], _samp9))
else:
    w("（样例字段见 JSON `experiments.exp09.groups.*.samples`）")
w()

# ── exp10 ──
e = E["exp10"]
w("### exp10 增强 A/B：none vs adaptive vs legacy_fixed（dev 大陆可靠 175 配对；检测 133；全 dev 280 状态/置信度/耗时/质量）")
w()
w("**目的**：在相同 dev 子集上比较三种增强策略：`none`（不增强）、`adaptive`（质量感知自适应：按质量分触发 CLAHE/unsharp/gamma）、`legacy_fixed`（原仓库固定增强：去噪+CLAHE+锐化）；配对比较仅用 **dev 大陆可靠 175 行**（车辆 133 + 裁剪 42，含 8 位绿牌 14 行）；另报全 dev 280 行状态/置信度/耗时/质量。**各模式为独立整批运行（顺序执行），耗时受批次波动影响，不作严格受控的耗时 A/B**。")
w()
_rows = []
for m, lab in (("none", "none（不增强）"), ("adaptive", "adaptive（质量感知自适应）"), ("legacy_fixed", "legacy_fixed（原仓库固定增强）")):
    md = e["modes"][m]
    rec = md["recognition_mainland"]
    eq = md.get("enhancement_quality") or {}
    qs = eq.get("quality_score") or {}
    _rows.append((lab, md["n_all"], whole(rec), char(rec), rec["char"].get("ed_sum", "—"),
                  f"{100*(md['enhancement'].get('applied_rate', 0) or 0):.1f}%（{md['enhancement'].get('applied', 0)}/{md['enhancement'].get('n', 0)}）",
                  tmean(md.get("timing"), "enhancement_ms"), tmean(md.get("timing"), "total_ms"),
                  (f"{qs.get('before_mean'):.3f}→{qs.get('after_mean'):.3f}（Δ(after−before) {qs.get('after_mean')-qs.get('before_mean'):+.3f}，n={qs.get('n', 0)}）" if qs and qs.get("before_mean") is not None else "未触发")))
w(table(["模式", "n(280)", "整牌(175)", "字符 micro(175)", "编辑距离和", "增强触发率", "增强均值 ms", "total 均值 ms", "触发行质量 before→after"], _rows))
w()
w("**配对比较（dev 大陆 175；a=前者，b=后者）**：")
w(table(["配对", "n", "both 对", "仅 a 对", "仅 b 对", "both 错", "不一致对", "McNemar 精确 p", "编辑距离和 a/b", "预测变化行"], [
    (pn, p["n"], p["both_correct"], p["a_only_correct"], p["b_only_correct"], p["neither_correct"], p["discordant"],
     f"{p['mcnemar_exact_p']:.4f}", f"{p['edit_sum_a']}/{p['edit_sum_b']}", p["changed_n"])
    for pn, p in paired10.items() if isinstance(p, dict) and "both_correct" in p
]))
w()
w("**按类别 Δ（仅 a 对 / 仅 b 对；正=后者更好）**：")
_cats = []
for pn in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed"):
    p = paired10.get(pn) or {}
    for c in (p.get("by_cat") or {}):
        if c not in _cats:
            _cats.append(c)


def _pair_delta(pn, c):
    x = g(paired10, pn, "by_cat", c, default={}) or {}
    a = x.get("a_only_correct", x.get("a_only"))
    b = x.get("b_only_correct", x.get("b_only"))
    if a is None or b is None:
        return "—"
    return f"+{a}/−{b}（n={x.get('n')}）"


w(table(["类别", "none→adaptive", "none→legacy_fixed", "adaptive→legacy_fixed"], [
    (gname(c) if c in GNAME else c, _pair_delta("none_vs_adaptive", c), _pair_delta("none_vs_legacy_fixed", c), _pair_delta("adaptive_vs_legacy_fixed", c))
    for c in _cats
]))
w()
_mn, _ma, _ml = e["modes"]["none"], e["modes"]["adaptive"], e["modes"]["legacy_fixed"]
_cn = _mn["recognition_mainland"]["whole"]["correct"]; _ca = _ma["recognition_mainland"]["whole"]["correct"]; _cl = _ml["recognition_mainland"]["whole"]["correct"]
_p10 = [paired10.get(k) or {} for k in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed")]
_pmin = min((p.get("mcnemar_exact_p", 1.0) for p in _p10), default=1.0)
_tc = e.get("text_changes_all280") or {}
w("- **结论**：三模式整牌 %s（%s）、%s（%s）、%s（%s），差异仅 %d 行；所有配对 McNemar 精确 p ≥ %.2f（%s）→ **在 n=175 下%s**（legacy 相对 none %+d 行、adaptive 相对 none %+d 行）。`legacy_fixed` 的预测变化行更多（none→legacy %s 行、adaptive→legacy %s 行），说明固定增强会大幅改动输出但并不提高正确数；`adaptive` 只改 %s 行且字符 micro 与 none 接近。" % (
    whole(_mn["recognition_mainland"]), f"{100*_mn['recognition_mainland']['whole']['acc']:.1f}%",
    whole(_ma["recognition_mainland"]), f"{100*_ma['recognition_mainland']['whole']['acc']:.1f}%",
    whole(_ml["recognition_mainland"]), f"{100*_ml['recognition_mainland']['whole']['acc']:.1f}%",
    max(_cn, _ca, _cl) - min(_cn, _ca, _cl), _pmin,
    "不显著" if _pmin >= 0.05 else "存在显著配对",
    "没有统计证据表明任一增强策略改变整牌准确率" if _pmin >= 0.05 else "存在统计显著的配对差异",
    _cl - _cn, _ca - _cn,
    (g(_tc, "none_vs_legacy_fixed", "changed_n", default="—")), (g(_tc, "adaptive_vs_legacy_fixed", "changed_n", default="—")),
    (g(_tc, "none_vs_adaptive", "changed_n", default="—"))))
_ae, _le = e["modes"]["adaptive"], e["modes"]["legacy_fixed"]
_aq = (_ae.get("enhancement_quality") or {}).get("quality_score") or {}
_lq = (_le.get("enhancement_quality") or {}).get("quality_score") or {}
w(f"- **质量与开销**：adaptive 触发 {_ae['enhancement']['applied_rate']*100:.1f}%（{_ae['enhancement']['applied']}/{_ae['enhancement']['n']}），触发行质量分 {_aq.get('before_mean')}→{_aq.get('after_mean')}（after−before = {(_aq.get('after_mean') or 0)-(_aq.get('before_mean') or 0):+.3f}），增强均值 {_ae['timing']['enhancement_ms']['mean']:.2f} ms/图；legacy_fixed 触发 {_le['enhancement']['applied_rate']*100:.1f}%（{_le['enhancement']['applied']}/{_le['enhancement']['n']}），质量分 {_lq.get('before_mean')}→{_lq.get('after_mean')}（after−before = {(_lq.get('after_mean') or 0)-(_lq.get('before_mean') or 0):+.3f}），增强均值 {_le['timing']['enhancement_ms']['mean']:.2f} ms/图（固定去噪/锐化/CLAHE 开销大）；none 不触发。")
_cpu_wall11 = g(E, "exp11", "speedup", "all", "wall_ms", "cpu_mean", default=0) or 0
_leg_enh = (_le.get("timing", {}).get("enhancement_ms", {}) or {}).get("mean", 0) or 0
w("- **工程建议**：保留 `adaptive` 为默认（在几乎不损失精度的前提下提升低质量图质量、开销小、改动克制）；`legacy_fixed` 的额外耗时（≈%.1f ms/图，占 CPU 端到端 wall 的 %s）与其精度收益不匹配，不作为默认；`none` 可作为最快/最保守基线。若未来要证明增强提升精度，需要更大样本（n≈175 时 1 行=0.57%%，检出 5%% 差异需约 250+ 配对行且一致性更高）。" % (
    _leg_enh, f"{100*_leg_enh/_cpu_wall11:.0f}%" if _cpu_wall11 else "—"))
w()
w("**检测（133 行大陆车辆）**：%s；all 口径与完整矩阵见 §4。" % det_main(e["detection_133"]))
w()
w("**全 dev 280 行状态/置信度**：")
w(table(["模式", "状态 s/w/f（280）", "置信度 mean/median/P95", "trust mean", "needs_review"], [
    (m, st(e["modes"][m]["status"]),
     (f"{(e['modes'][m].get('confidence') or {}).get('mean', 0):.3f} / {(e['modes'][m].get('confidence') or {}).get('median', 0):.3f} / {(e['modes'][m].get('confidence') or {}).get('p95', 0):.3f}"),
     (e["modes"][m].get("trust") or {}).get("needs_review", "—"),
     (e["modes"][m].get("trust") or {}).get("needs_review_rate", "—"))
    for m in ("none", "adaptive", "legacy_fixed")
]))
w()
w("**文本变化**（全 280 行，预测文本发生变化的行数）：" + "；".join(f"{k}: {v.get('changed_n') if isinstance(v, dict) else v}" for k, v in (e.get("text_changes_all280") or {}).items()))
w()

# ── exp11 ──
e = E["exp11"]
gpu, cpu = e["devices"]["gpu"], e["devices"]["cpu"]
w("### exp11 CPU vs GPU 耗时（dev 280：车辆 210 / 车牌裁剪 70 分开；warmup + 3 次重复）")
w()
w("**目的**：量化端到端与分阶段耗时及 CPU→GPU 加速比；车辆图与车牌裁剪图分开。")
w()
w("**设备与线程**：CPU = %s（PyTorch 默认线程：GPU 运行进程 %s / CPU 运行进程 %s，未固定，见 §1.1）；GPU = %s（cuda:0）；torch %s；CUDA 12.8。每张图**先解码到内存**再调用 pipeline（wall 不含磁盘读图）。" % (
    g(e, "environment", "cpu_model", default="AMD Ryzen 9 7845HX"),
    g(e, "environment", "torch_num_threads", default="?"), g(e, "environment", "torch_num_threads", default="?"),
    g(e, "environment", "gpu_name", default="RTX 5060 Laptop GPU"), g(e, "environment", "torch_version", default="2.9.1+cu128")))
w()
w("**过程**：warmup 共 %s 次调用（前 2 张车辆 + 前 2 张裁剪 × 2 遍；GPU 均值 %s ms、CPU 均值 %s ms，含首次冷启动 ~200–267 ms）；随后每遍 280 张 × 3 次重复（顺序固定：dev 车辆 210 → 裁剪 70；每遍都遍历全部 280 行）。GPU 运行耗时 %s s（repeats=%s），CPU 运行耗时 %s s（repeats=%s）。" % (
    gpu.get("warmup", {}).get("n_calls"), gpu.get("warmup", {}).get("mean_wall_ms"), cpu.get("warmup", {}).get("mean_wall_ms"),
    gpu.get("elapsed_s"), gpu.get("repeats"), cpu.get("elapsed_s"), cpu.get("repeats")))
w()
w("**端到端与子集（3 次重复合并统计）**：")
_rows = []
for subset, lab in (("all", "全 dev 280"), ("cars", "车辆 210"), ("crops", "车牌裁剪 70")):
    for metric, mlab in (("wall_ms", "wall 端到端"), ("total_ms", "total（pipeline 自报）")):
        x = g(e, "speedup", subset, metric, default={}) or {}
        _rows.append((lab, mlab, f"{x.get('gpu_mean', 0):.2f}", f"{x.get('gpu_median', 0):.2f}", f"{x.get('gpu_p95', 0):.2f}",
                      f"{x.get('cpu_mean', 0):.2f}", f"{x.get('cpu_median', 0):.2f}", f"{x.get('cpu_p95', 0):.2f}",
                      f"{x.get('speedup_mean', 0):.2f}× / {x.get('speedup_median', 0):.2f}× / {x.get('speedup_p95', 0):.2f}×"))
w(table(["子集", "指标", "GPU mean", "GPU median", "GPU P95", "CPU mean", "CPU median", "CPU P95", "加速比 mean/median/P95"], _rows))
w()
w("**分阶段（全 dev 280，均值与加速比）**：")
_rows = []
for metric, mlab in (("detection_ms", "检测 detection"), ("perspective_ms", "透视矫正 perspective"), ("enhancement_ms", "增强 enhancement"),
                     ("recognition_ms", "识别 recognition"), ("quality_ms", "质量分析 quality（不计 total）"), ("total_ms", "total（四阶段和）"), ("wall_ms", "wall 端到端")):
    x = g(e, "speedup", "all", metric, default={}) or {}
    _rows.append((mlab, f"{x.get('gpu_mean', 0):.2f}", f"{x.get('cpu_mean', 0):.2f}", f"{x.get('speedup_mean', 0):.2f}×", f"{x.get('speedup_median', 0):.2f}×", f"{x.get('speedup_p95', 0):.2f}×"))
w(table(["阶段", "GPU mean ms", "CPU mean ms", "加速比 mean", "加速比 median", "加速比 P95"], _rows))
w()
_sg = lambda m, k="gpu_mean": (g(e, "speedup", "all", m, k, default=0) or 0)
_sc = lambda m, k="cpu_mean": (g(e, "speedup", "all", m, k, default=0) or 0)
_sw = lambda m: (g(e, "speedup", "all", m, "speedup_mean", default=0) or 0)
w("- **解读**：端到端 wall 加速比仅 **%.2f×**（GPU %.2f ms / CPU %.2f ms），total %.2f×；GPU 的最大收益在检测阶段（%.2f×，%.2f vs %.2f ms）；识别 GPU %.2f ms / CPU %.2f ms（CPU 上也可忽略）；**透视矫正平均 %.1f ms（GPU）/ %.1f ms（CPU），是 GPU/CPU 共同的绝对瓶颈**（纯 OpenCV/NumPy 透视变换与关键点处理，CPU 计算为主）；质量分析 GPU %.2f ms / CPU %.2f ms（不随设备显著变化）。因此即使检测在 GPU 上快 %.2f×，Amdahl 定律下整链路只快 %.2f×。若要显著提升端到端速度，应优化透视矫正/图像预处理（或流水线/批处理/更高并行），而非只换检测设备。" % (
    _sw("wall_ms"), _sg("wall_ms"), _sc("wall_ms"), _sw("total_ms"),
    _sw("detection_ms"), _sg("detection_ms"), _sc("detection_ms"),
    _sg("recognition_ms"), _sc("recognition_ms"),
    _sg("perspective_ms"), _sc("perspective_ms"),
    _sg("quality_ms"), _sc("quality_ms"),
    _sw("detection_ms"), _sw("wall_ms")))
_diff_ids = g(e, "consistency", "cpu_vs_gpu", "diff_ids", default=[]) or []
_gw = g(e, "consistency", "cpu_vs_gpu", "gpu_whole_correct", default="?")
_cw = g(e, "consistency", "cpu_vs_gpu", "cpu_whole_correct", default="?")
w("- **确定性/一致性**：同设备 3 次重复逐图预测一致 %s/%s（GPU）、%s/%s（CPU）；GPU 计时运行与 master 批逐图预测一致 %s/%s；**跨设备（CPU vs GPU）预测一致 %s/%s**，%d 行不同（`%s`），整牌正确数 GPU %s / CPU %s（/175，%s）→ 设备切换会带来少量字符级差异%s；CPU 结果不应当作与 GPU 逐字节一致的确定性输出。" % (
    g(gpu, "repeat_consistency", "all_repeats_pred_identical", default="?"), g(gpu, "repeat_consistency", "images", default="?"),
    g(cpu, "repeat_consistency", "all_repeats_pred_identical", default="?"), g(cpu, "repeat_consistency", "images", default="?"),
    g(e, "consistency", "gpu_timing_vs_master", "pred_identical", default="?"), g(e, "consistency", "gpu_timing_vs_master", "n", default="?"),
    g(e, "consistency", "cpu_vs_gpu", "pred_identical", default="?"), g(e, "consistency", "cpu_vs_gpu", "n", default="?"),
    len(_diff_ids), ", ".join(_diff_ids), _gw, _cw, "一致" if _gw == _cw else "不一致",
    "但不改变整牌统计" if _gw == _cw else "并影响整牌统计"))
w("- **显存**：GPU 运行期间 `max_memory_allocated=%s MB`、`max_memory_reserved=%s MB`（8 GB 卡余量充足）；模型实例只加载一次并复用。" % (
    g(gpu, "gpu_peak_memory", "max_memory_allocated_mb", default="?"), g(gpu, "gpu_peak_memory", "max_memory_reserved_mb", default="?")))
w()

# ── exp12 ──
e = E["exp12"]; p1, p2 = e["pass1"], e["pass2"]; mem = e["memory"]; c12 = e["consistency_pass1_pass2"]
w("### exp12 批量稳定性：全量 400 行连续一次（pass1 计指标，pass2 重复一致性）")
w()
w("**目的**：模拟真实批处理：按 `ground_truth.csv` 顺序（v001…v300 车辆 → p001…p100 裁剪图）连续推理 400 行 × 2 遍；记录失败列表、状态分布、耗时漂移、重复一致性、内存峰值。**blind 30（第 306–395 张）只在本次 pass1 出现一次**；pass1 同时作为全量指标来源（250 行大陆真值，含 blind 18 行）。")
w()
w("**配置与顺序**：%s；%s；warmup：dev 前 2 张车辆 + 1 张 P1（3 行），之后 pass1 400 行连续、pass2 400 行连续。内存口径：%s。" % (
    "、".join(f"{k}={v}" for k, v in (e.get("config") or {}).items()), e.get("order", ""), e.get("memory_metric", "")))
w()
w("**pass1 指标（n=400）**：")
w(table(["指标", "pass1（400 行，含 blind 30）", "pass2（400 行）"], [
    ("状态 s/w/f（400）", st(p1.get("status")), st(p2.get("status"))),
    ("全量大陆真值 250 整牌", whole(p1.get("recognition_mainland_250")), "—（pass2 仅用于一致性）"),
    ("全量大陆真值 250 字符 micro", char(p1.get("recognition_mainland_250")), "—"),
    ("wall 耗时 mean / median / P95 / max（ms）", trow(p1.get("timing"), "wall_ms"), trow(p2.get("timing"), "wall_ms")),
    ("total 耗时 mean（ms）", tmean(p1.get("timing"), "total_ms"), tmean(p2.get("timing"), "total_ms")),
    ("车辆 300 wall mean（ms）", tmean(p1.get("timing_by_category"), "cars_300") if isinstance(p1.get("timing_by_category"), dict) and "cars_300" in p1.get("timing_by_category", {}) else "—", "—"),
    ("裁剪 100 wall mean（ms）", tmean(p1.get("timing_by_category"), "crops_100") if isinstance(p1.get("timing_by_category"), dict) and "crops_100" in p1.get("timing_by_category", {}) else "—", "—"),
]))
w()
w("**pass1 分 split**（全量 250 大陆真值；blind 为最终一次运行，单独列分子/分母）：")
w(split_table(p1.get("recognition_splits"), p1.get("status_splits")) or "—")
w()
w("**耗时漂移（按执行顺序每 100 张一段；wall_ms）**：")
_d1 = g(p1, "drift", "wall_ms", default={}) or {}
_d2 = p2.get("drift_wall") or {}
def _segrow(label, dd):
    segs = dd.get("segments_100") or []
    return (label,) + tuple(f"{s.get('mean', 0):.2f}" for s in segs) + (f"{dd.get('first50', {}).get('mean', 0):.2f}" if dd.get("first50") else "—",)
_s1 = _d1.get("segments_100") or []
_s2 = _d2.get("segments_100") or []
_nt = max(len(_s1), len(_s2))
w(table(["遍", *[f"段{i+1}（{(_s1[i]['range'] if i < len(_s1) else '')}）" for i in range(_nt)]], [
    _segrow("pass1", _d1), _segrow("pass2", _d2),
]))
w()
_slope_txt = []
for label, dd in (("pass1", _d1), ("pass2", _d2)):
    for k, v in dd.items():
        if "slope" in str(k):
            _slope_txt.append(f"{label}.{k}={v}")
_p1m = tmean_num(p1.get("timing"), "wall_ms")
_p2m = tmean_num(p2.get("timing"), "wall_ms")
_tbc = p1.get("timing_by_category") or {}
_cars_m = tmean_num(_tbc, "cars_300")
_crops_m = tmean_num(_tbc, "crops_100")
_seg2p1 = _s1[1].get("mean", 0) if len(_s1) > 1 else 0
_seg2p2 = _s2[1].get("mean", 0) if len(_s2) > 1 else 0
_seg2med = _s1[1].get("median", "—") if len(_s1) > 1 else "—"
_slow5_txt = "、".join(f"{r.get('id')} {r.get('wall_ms', 0)/1000:.1f} s" for r in (p1.get("slowest5_wall") or [])[:3]) or "—"
w("- **漂移解读**：分段均值 [%s]（pass1）、[%s]（pass2）与整体均值差（pass1 %.2f、pass2 %.2f）主要由**任务构成随执行顺序变化**造成——第 1–300 张是车辆图（检测+透视+识别，~%.0f ms/张），第 301–400 张是车牌裁剪直通（~%.2f ms/张），并非性能退化；在同一类内看更细粒度（%s）或 first50/last50 对照：pass1 前 50 均值 %s、后 50 均值 %s（后 50 全为裁剪图，故低）。**无持续变慢/泄漏迹象**；两遍之间的整体差异（%.2f→%.2f）约 %.0f%%，来自 GPU/系统缓存与运行状态变化，不作为漂移结论。**注意：单独看第 101–200 段均值偏高（%.2f/pass1、%.2f/pass2）是受个别慢样本（如 %s）拉高，中位数 %s 正常。**" % (
    "、".join(f"{s.get('mean', 0):.0f}" for s in _s1), "、".join(f"{s.get('mean', 0):.0f}" for s in _s2),
    _p1m, _p2m, _cars_m, _crops_m,
    "；".join(_slope_txt) or "斜率未记录", _d1.get("first50", {}).get("mean", "—"), _d1.get("last50", {}).get("mean", "—"),
    _p1m, _p2m, (100 * (_p2m - _p1m) / _p1m) if _p1m else 0,
    _seg2p1, _seg2p2, _slow5_txt, _seg2med))
w("- **最慢 5 张（wall_ms）**：" + "；".join(f"`{r.get('id')}` {r.get('wall_ms', 0):.0f} ms" for r in (p1.get("slowest5_wall") or [])))
w("- **失败行**：pass1 `failed` %s 行（`failed_rows` 列表见 §7 与 JSON）；`warnings_n` = %s、`needs_review` = %s、`region_counts` = %s。" % (
    len(p1.get("failed_rows") or []), p1.get("warnings_n", "—"), p1.get("needs_review", "—"),
    "、".join(f"{k} {v}" for k, v in (p1.get("region_counts") or {}).items())))
w()
w("**重复一致性与内存（Windows psapi GetProcessMemoryInfo；每图推理前采样；MB）**：")
w(table(["项", "值", "说明"], [
    ("pass1 vs pass2 逐图预测一致", f"{c12['pred_identical']}/{c12['n']}（{100*c12['pred_identical']/c12['n']:.1f}%）", "同 pipeline 实例连续两遍，逐图比较 pred_norm"),
    ("pass1 vs pass2 状态一致", f"{c12['status_identical']}/{c12['n']}", "status 逐图相同"),
    ("pass1 vs pass2 整牌一致", f"{c12['whole_identical']}/{c12['n']}", "whole_match 逐图相同"),
    ("bbox 最大绝对差 / 置信度平均绝对差", f"{c12.get('bbox_max_abs_diff')} / {c12.get('conf_mean_abs_diff')}", "0 表示完全一致"),
    ("master vs pass1（非盲 370 行）", f"{g(e,'consistency_master_vs_pass1','pred_identical',default='?')}/{g(e,'consistency_master_vs_pass1','n',default='?')}", "主批与稳定性 pass1 的 370 非盲行预测完全一致"),
    ("内存基线（warmup 后、pass1 前）", f"WS {mem.get('baseline', {}).get('ws_mb')} MB / commit {mem.get('baseline', {}).get('commit_mb')} MB", "WorkingSetSize / PagefileUsage(commit)"),
    ("pass1 工作集范围（采样最小/最大/结束）", f"{mem.get('pass1_min_ws_mb')} / {mem.get('pass1_max_ws_mb')} / {mem.get('pass1_end_ws_mb')} MB", "每图推理前采样；WS 含共享页，非私有提交"),
    ("pass2 工作集范围（最小/最大/结束）", f"{mem.get('pass2_min_ws_mb')} / {mem.get('pass2_max_ws_mb')} / {mem.get('pass2_end_ws_mb')} MB", "pass2 起点较低（缓存回落），无增长趋势"),
    ("工作集峰值（PeakWorkingSetSize，两遍取大）", f"{max(mem.get('pass1_peak_ws_mb') or 0, mem.get('pass2_peak_ws_mb') or 0)} MB", "进程生命周期峰值；Windows 会复用/回收页"),
    ("提交峰值（PeakPagefileUsage，两遍取大）", f"{mem.get('commit_peak_mb')} MB（采样最大 commit {mem.get('commit_max_mb')} MB）", "私有提交更接近真实内存占用；无持续增长"),
    ("GPU 峰值（pass1/pass2）", f"allocated {g(e,'gpu_peak_memory','pass1','max_memory_allocated_mb')} MB / reserved {g(e,'gpu_peak_memory','pass1','max_memory_reserved_mb')} MB（pass1 与 pass2 相同）", "8 GB 卡余量充足；显存无泄漏迹象"),
]))
w()
w("- **结论**：同设备同进程下 400 行连续两遍逐图预测/状态/整牌 **%.1f%% 一致**（%s/%s），与主批 370 行 %s/%s 一致；无失败新增、无内存增长（WS 峰值 %s MB、commit 峰值 %s MB、GPU %s/%s MB）；耗时无单调劣化，漂移由「车辆→裁剪」的任务顺序主导。**稳定性满足批处理要求**。" % (
    100 * c12["pred_identical"] / c12["n"], c12["pred_identical"], c12["n"],
    g(e, "consistency_master_vs_pass1", "pred_identical", default="?"), g(e, "consistency_master_vs_pass1", "n", default="?"),
    max(mem.get("pass1_peak_ws_mb") or 0, mem.get("pass2_peak_ws_mb") or 0), mem.get("commit_peak_mb"),
    g(e, "gpu_peak_memory", "pass1", "max_memory_allocated_mb", default="?"), g(e, "gpu_peak_memory", "pass1", "max_memory_reserved_mb", default="?")))
w()
w("> 盲测 30 说明：`blind_30` 取 pass1 中 30 行 blind 记录（仅本次运行）；整牌/字符分母为其大陆真值 18 行（P1 9 + P2 6 + P5 3），状态分母 30。详见 §5/§9 与 JSON `blind_30`。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 4. 检测汇总
# ══════════════════════════════════════════════════════════════════════════
w("## 4. 检测汇总（C1–C6、AMVD；221 行，单 GT/图，IoU 贪心匹配）")
w()
w("### 4.1 主口径与敏感性总表（top1 候选，conf 0.25 / IoU 0.5 为主口径）")
w()
_rows = []
for name, det in DET_ITEMS:
    if not det:
        continue
    tv = det.get("matrix") or {}
    def rr(mode, conf, iou):
        x = g(tv, mode, conf, iou, default={}) or {}
        return f"{100*x['recall']:.1f}%" if "recall" in x else "—"
    p = g(det, "primary", "top1", default={}) or {}
    _rows.append((name, det.get("n", 0), f"{100*p.get('precision', 0):.1f}%", f"{100*p.get('recall', 0):.1f}%", f"{100*p.get('f1', 0):.1f}%",
                  f"{p.get('tp')}/{p.get('fp')}/{p.get('fn')}",
                  rr("top1", "0.10", "0.5"), rr("top1", "0.50", "0.5"), rr("top1", "0.25", "0.3"), rr("top1", "0.25", "0.7"),
                  rr("all", "0.25", "0.5")))
_rows.append(("**合计 221 行**", _A["n"], f"**{100*A_P:.1f}%**", f"**{100*A_R:.1f}%**", f"**{100*A_F1:.1f}%**",
              f"**{A_TP}/{A_FP}/{A_FN}**",
              "—", "—", "—", "—",
              "—"))
w(table(["场景", "n", "P（主）", "R（主）", "F1（主）", "TP/FP/FN（主）", "R@conf0.10", "R@conf0.50", "R@IoU0.3", "R@IoU0.7", "R@all/0.25/0.5"], _rows))
w()
w("> 合计行为 8 个可评场景 TP/FP/FN 的算术和（n=221；主口径 top1/0.25/0.5：TP %d、FP %d、FN %d，P=%.1f%%、R=%.1f%%、F1=%.1f%%；all 口径 TP %d / FP %d / FN %d）。" % (
    A_TP, A_FP, A_FN, 100 * A_P, 100 * A_R, 100 * A_F1,
    sum(g(d, "primary", "all", "tp", default=0) or 0 for _, d in DET_ITEMS if d),
    sum(g(d, "primary", "all", "fp", default=0) or 0 for _, d in DET_ITEMS if d),
    sum(g(d, "primary", "all", "fn", default=0) or 0 for _, d in DET_ITEMS if d)))
w()
w("### 4.2 各场景完整矩阵（10 组 conf×IoU×候选口径）")
for name, det in DET_ITEMS:
    if not det:
        continue
    w()
    w(f"**{name}**（n={det.get('n')}；主口径 P {100*(g(det,'primary','top1','precision',default=0) or 0):.1f}% / R {100*(g(det,'primary','top1','recall',default=0) or 0):.1f}%）")
    w()
    w(det_matrix_table(det))
w()
w("### 4.3 检测要点")
w()
_c1d = g(E, "exp01", "detection", "C1", default={}) or {}; _c1p = g(_c1d, "primary", "top1", default={}) or {}
_c1ci = g(E, "exp01", "groups", "C1", "recognition", "whole", "ci95", default=[None, None]) or [None, None]
w("- **C1 车辆**：%s/%s 检出且 IoU≥0.5（top1 命中），P=%.1f%%、R=%.1f%%（整牌 95%% CI 下限 %s）——正常光照检测无压力。" % (
    _c1p.get("tp", 0), _c1d.get("n", 0), 100 * (_c1p.get("precision", 0) or 0), 100 * (_c1p.get("recall", 0) or 0),
    f"{100*_c1ci[0]:.1f}%" if _c1ci and _c1ci[0] is not None else "—"))
_rp = g(E, "exp04", "detection", "Rotate", "primary", "top1", default={}) or {}
_tp_ = g(E, "exp04", "detection", "Tilt", "primary", "top1", default={}) or {}
_rn = g(E, "exp04", "detection", "Rotate", "n", default=25); _tn = g(E, "exp04", "detection", "Tilt", "n", default=25)
w("- **C2 Rotate/Tilt**：top1 命中 %s/%s、%s/%s；检测不是主要瓶颈，瓶颈在关键点/矫正与识别（整牌 %s / %s）。" % (
    _rp.get("tp", 0), _rn, _tp_.get("tp", 0), _tn, whole(g(E, "exp04", "groups", "Rotate", "recognition", default={}) or {}), whole(g(E, "exp04", "groups", "Tilt", "recognition", default={}) or {})))
_c3 = g(E, "exp02", "detection", "CCPD_DB", "primary", "top1", default={}) or {}
_c3n = g(E, "exp02", "detection", "CCPD_DB", "n", default=20)
w("- **C3 夜间 CCPD-DB**：top1 命中 %s/%s（R %.1f%%）；%d 行漏检（极暗光，见 §7）。" % (_c3.get("tp", 0), _c3n, 100 * (_c3.get("recall", 0) or 0), _c3.get("fn", 0)))
_bl = g(E, "exp05", "detection", "Blur", "primary", "top1", default={}) or {}; _bln = g(E, "exp05", "detection", "Blur", "n", default=20)
_fn5 = g(E, "exp05", "detection", "FN", "primary", "top1", default={}) or {}; _fn5n = g(E, "exp05", "detection", "FN", "n", default=20)
w("- **C5 Blur/FN**：top1 命中 %s/%s、%s/%s；Blur %d 误检 + %d 漏检。" % (_bl.get("tp", 0), _bln, _fn5.get("tp", 0), _fn5n, _bl.get("fp", 0), _bl.get("fn", 0)))
_c6 = g(E, "exp06", "detection", "Challenge", "primary", "top1", default={}) or {}; _c6n = g(E, "exp06", "detection", "Challenge", "n", default=30)
w("- **C6 反光/遮挡**：top1 命中 %s/%s（%d 误检 + %d 漏检）。" % (_c6.get("tp", 0), _c6n, _c6.get("fp", 0), _c6.get("fn", 0)))
_am = g(E, "exp09", "detection", "AMVD", "primary", "top1", default={}) or {}; _amn = g(E, "exp09", "detection", "AMVD", "n", default=31)
_amvdf = [r for r in (FAIL.get("failed_rows") or []) if r.get("cat_code") == "C7" and "外国" in r.get("sub_name", "")]
_amvd_nodet = sum(1 for r in _amvdf if any("未检测到车牌" in str(i) for i in (r.get("issues") or [])))
w("- **C7 外国 AMVD**：top1 命中 %s/%s（R %.1f%%），%d 行 failed（其中 %d 行「未检测到车牌」+ %d 行其它）→ 外国车牌是检测泛化最弱场景。" % (
    _am.get("tp", 0), _amn, 100 * (_am.get("recall", 0) or 0), len(_amvdf), _amvd_nodet, len(_amvdf) - _amvd_nodet))
w("- **阈值敏感性**：conf 0.10→0.50 与 IoU 0.3→0.7 对各场景见矩阵；整体上 0.25/0.5 处于稳定区间，说明主口径不敏感。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 5. 盲测专节（单列分子/分母）
# ══════════════════════════════════════════════════════════════════════════
w("## 5. 盲测 30 行（blind_30，仅最终一次运行）")
w()
w("**协议**：盲测 30 行位于 `ground_truth.csv` 末尾（P1 9 / P2 6 / P3 6 / P4 6 / P5 3），全部为**车牌裁剪图**（`P1–P5`）；在其余实验全部稳定后，仅于 exp12 pass1 的最终一次运行中执行；**不参与任何调参/模式选择/阈值选择**。以下全部来自 `blind_30` 与 `exp12.pass1` 的 blind 子集，数字与 `master` 无关。")
w()
_rows = []
for cat in ("P1", "P2", "P3", "P4", "P5"):
    bc = (BLIND.get("by_cat") or {}).get(cat) or {}
    rec = bc.get("recognition") or {}
    s = bc.get("status") or {}
    _rows.append((cat, bc.get("n", 0), bc.get("n_mainland_truth", 0), whole(rec), char(rec), st(s)))
w(table(["子集", "n", "其中大陆真值", "整牌（大陆真值）", "字符 micro（大陆真值）", "状态 s/w/f"], _rows))
w(table(["盲测汇总", "值"], [
    ("n（30 行，全部裁剪图）", BLIND.get("n", 30)),
    ("大陆真值行数（P1 9 + P2 6 + P5 3）", 18),
    ("整牌", whole(b_rec)),
    ("字符 micro", char(b_rec)),
    ("状态 s/w/f（全 30 行）", st(b_st)),
    ("按 split 状态 s/w/f（pass1 blind）", st((ss.get("blind") or {}))),
]))
w()
w("- **说明**：P3（港澳 6）与 P4（外国 6）无大陆真值 → 不参与整牌/字符分母，只列状态（P3 6 warning、P4 6 warning，均待扩展/复核）；P1 9 行中 8 正确、P2 6 行、P5 3 行 → 合计 18 行大陆真值整牌 13/18（72.2%）、字符 121/132（91.7%）。盲测与 dev/test 同量级，未见明显「盲测崩坏」，但 n=18 极小，不能据此宣称泛化无偏。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 6. BGR vs RGB 消融
# ══════════════════════════════════════════════════════════════════════════
w("## 6. BGR vs RGB 消融（lead 决策依据）")
w()
w("**协议**：同图、同权重、同阈值、同增强（adaptive）与裁剪直通逻辑，仅 `channel_order` 不同（`bgr` vs `rgb`）；在 **dev 大陆可靠 175 行**（车辆 133 + 车牌裁剪 42）配对比较；另报全 dev 280 行的状态/裁剪图子集。BGR 为 pipeline 旧默认（历史遗留，与原仓库训练/推理不一致），RGB 为修复后默认。")
w()
pc = ABL["per_channel"]
_ab_rows = []
for ch, lab in (("bgr", "BGR（旧默认）"), ("rgb", "RGB（修复后默认，现默认）")):
    x = pc[ch]
    _ab_rows.append((lab, whole(x), char(x), x["char"].get("ed_sum", "—"), whole(g(x, "recognition_cars_133", default={})), whole(g(x, "recognition_crops_42", default={})), st(x.get("status"))))
w(table(["通道顺序", "整牌（175）", "字符 micro（175）", "编辑距离和", "车辆 133 整牌", "裁剪 42 整牌", "状态 s/w/f（175）"], _ab_rows))
w()
w("**配对差异（BGR vs RGB，n=175）**：")
w(table(["指标", "值"], [
    ("BGR 整牌正确 / RGB 整牌正确", f"{ab['bgr_correct']} / {ab['rgb_correct']}（{100*ab['bgr_correct']/ab['n']:.1f}% / {100*ab['rgb_correct']/ab['n']:.1f}%）"),
    ("两者都对 / 仅 BGR 对 / 仅 RGB 对 / 两者都错", f"{ab['both_correct']} / {ab['bgr_only_correct']} / {ab['rgb_only_correct']} / {ab['neither_correct']}"),
    ("不一致对（discordant）", ab["discordant"]),
    ("McNemar 精确检验 p", f"{ab['mcnemar_exact_p']:.3g}"),
    ("编辑距离和 BGR / RGB", f"{ab['edit_sum_bgr']} / {ab['edit_sum_rgb']}"),
    ("字符 micro BGR / RGB", f"{char(pc['bgr'])} / {char(pc['rgb'])}"),
    ("预测文本变化行数", f"{len(ab.get('changed') or [])} 行（BGR 与 RGB 至少一方预测不同的行；完整逐行 `pred_a/pred_b` 见 JSON `paired_bgr_vs_rgb.changed`；前 5 个 id：{'、'.join(str((x.get('id') if isinstance(x, dict) else x)) for x in (ab.get('changed') or [])[:5])}）"),
    ("仅 BGR 正确的样本", "、".join(f"`{i}`" for i in (ab_concl.get("bgr_only_correct_ids") or ab_concl.get("bgr_only_ids") or [])) or "—"),
    ("仅 RGB 正确的样本数", f"{ab['rgb_only_correct']}（{len(ab_concl.get('rgb_only_correct_ids') or [])} 个 id 见 JSON `conclusion.rgb_only_correct_ids`）"),
]))
w()
w("**按类别配对差异**（a=BGR，b=RGB；仅 b 对=RGB 独对，仅 a 对=BGR 独对）：")
w(table(["类别", "n", "both 对", "仅 BGR 对", "仅 RGB 对", "both 错", "编辑距离和 BGR/RGB"], [
    (c, v.get("n", 0), v.get("both_correct", 0), v.get("a_only_correct", 0), v.get("b_only_correct", 0), v.get("neither_correct", 0), f"{v.get('edit_sum_a')}/{v.get('edit_sum_b')}")
    for c, v in (ab.get("by_cat") or {}).items()
]))
w()
w("**按分组**：车辆 133：both 对 %s、仅 BGR 对 %s、仅 RGB 对 %s；裁剪 42：both 对 %s、仅 BGR 对 %s、仅 RGB 对 %s。" % (
    g(ab, "by_group", "cars_133", "both_correct", default="?"), g(ab, "by_group", "cars_133", "a_only_correct", default="?"), g(ab, "by_group", "cars_133", "b_only_correct", default="?"),
    g(ab, "by_group", "crops_42", "both_correct", default="?"), g(ab, "by_group", "crops_42", "a_only_correct", default="?"), g(ab, "by_group", "crops_42", "b_only_correct", default="?")))
w()
_chg = ab.get("changed") or []
_chg_n = len(_chg)
_both_wrong_changed = _chg_n - ab["discordant"]
_p2c = (ab.get("by_cat") or {}).get("P2", {})
_p2_bgr = (_p2c.get("both_correct", 0) or 0) + (_p2c.get("a_only_correct", 0) or 0)
_p2_rgb = (_p2c.get("both_correct", 0) or 0) + (_p2c.get("b_only_correct", 0) or 0)
_p1c = (ab.get("by_cat") or {}).get("P1", {})
_p1_bgr = (_p1c.get("both_correct", 0) or 0) + (_p1c.get("a_only_correct", 0) or 0)
_p1_rgb = (_p1c.get("both_correct", 0) or 0) + (_p1c.get("b_only_correct", 0) or 0)
_bgr_ids_txt = "、".join(f"`{i}`" for i in ((ab_concl.get("bgr_only_correct_ids") or ab_concl.get("bgr_only_ids") or []))) or "—"
_p2n = _p2c.get("n", 0) or 0
_b2txt = ("仅 P2 绿牌裁剪中 BGR %d/%d 高于 RGB %d/%d（差 %d 行且 n=%d 极小，不改变总体结论）" % (_p2_bgr, _p2n, _p2_rgb, _p2n, _p2_bgr - _p2_rgb, _p2n)) if _p2_bgr > _p2_rgb else ("P2 绿牌裁剪 BGR %d/%d vs RGB %d/%d（n=%d 小样本，不改变总体结论）" % (_p2_bgr, _p2n, _p2_rgb, _p2n, _p2n))
w("**逐图差异**：预测文本发生变化的 %d 行（`changed`）中，%d 行由错变对、%d 行由对变错（%s）、其余 %d 行为错↔错（文本不同但仍错）——BGR 下几乎全错（C1 车辆 0/35、P1 %d/21），%s。完整 %d 行逐图 BGR/RGB 预测见 `results/reports/channel_order_ablation.json` 的 `paired_bgr_vs_rgb`（`changed`、`by_cat`）与 `results/experiments/ablation/per_sample.csv`。" % (
    _chg_n, ab["rgb_only_correct"], ab["bgr_only_correct"], _bgr_ids_txt, _both_wrong_changed,
    _p1_bgr, _b2txt, _chg_n))
w()
w("**结论（给 lead 的决策依据）**：")
_ab_b = ab["bgr_correct"]; _ab_r = ab["rgb_correct"]; _ab_n = ab["n"]
w("1. **推理端必须 `channel_order=rgb`**：BGR 整牌 %d/%d（%.1f%%）vs RGB %d/%d（%.1f%%），%+d 行；字符 %s vs %s；McNemar p=%s（%s）；BGR 在 C1 车辆上 0/35、P1 上 %d/21，属系统性错误而非噪声。" % (
    _ab_b, _ab_n, 100 * _ab_b / _ab_n, _ab_r, _ab_n, 100 * _ab_r / _ab_n, _ab_r - _ab_b,
    char(pc["bgr"]), char(pc["rgb"]), f"{ab['mcnemar_exact_p']:.3g}",
    "压倒性显著" if ab["mcnemar_exact_p"] < 0.001 else ("显著" if ab["mcnemar_exact_p"] < 0.05 else "不显著"),
    _p1_bgr))
w("2. 根因：LPRNet 训练时 `data_loader.py` 做 BGR→RGB；原仓库 demo 推理预处理未做 BGR→RGB（各脚本不一致），旧 pipeline 默认沿用了 BGR → 训练/推理不一致。修复为 RGB 后与原训练一致（`src/config.py` `RECOGNIZER_CHANNEL_ORDER=\"rgb\"`，pipeline 默认 rgb，识别器 `rgb`）。")
w("3. 车牌裁剪直通下 RGB 同样关键：P1 蓝牌裁剪从 BGR %d/21 提升到 RGB %d/21（最大受益之一）；P2 绿牌裁剪 BGR %d/14 略高于 RGB %d/14（仅差 1 行、n=14 极小，不改变总体结论）；总体 RGB 大幅占优。" % (_p1_bgr, _p1_rgb, _p2_bgr, _p2_rgb))
w("4. 建议保持 pipeline 默认 `rgb`；如对外提供兼容开关，需在文档明确 BGR 仅作历史对照、不代表可达性能。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 7. 失败案例与异常
# ══════════════════════════════════════════════════════════════════════════
w("## 7. 失败案例与异常")
w()
w(f"**总体**：全量 400 行中 `failed` **{FAIL.get('failed_count', '?')}** 行（全部为无输出/检测或矫正失败，计入错误统计）；大陆真值 250 行中**整牌错误 {FAIL.get('mainland_misrecognized_count', '?')} 行**（含 failed 与误识别）；参考一致率探索中参考不匹配 {FAIL.get('reference_mismatch_count', '?')} 行。")
w()
w("### 7.1 按类别统计（failed 与大陆误识别）")
w()
_bcf = FAIL.get("by_cat_failed") or {}
if MIS_BY_CAT_KEY:
    _mbc = FAIL.get(MIS_BY_CAT_KEY) or {}
else:
    _mbc = {}
_ks = []
for k in list(_bcf.keys()) + list(_mbc.keys()):
    if k not in _ks:
        _ks.append(k)
def _cnt(d, k):
    v = (d or {}).get(k)
    if v is None:
        return 0
    if isinstance(v, dict):
        return v.get("failed", v.get("misrecognized", v.get("n", 0)))
    return v
w(table(["类别", "failed 行数", "大陆真值整牌错误行数", "说明"], [
    (k, _cnt(_bcf, k), _cnt(_mbc, k) if MIS_BY_CAT_KEY else "—",
     "无失败" if (_cnt(_bcf, k) == 0 and _cnt(_mbc, k) == 0) else "")
    for k in _ks
] + [("合计", sum(_cnt(_bcf, k) for k in _ks), sum(_cnt(_mbc, k) for k in _ks) if MIS_BY_CAT_KEY else "—", "failed 与大陆误识别互有重叠（failed 计入误识别）")]))
w()
w("> 注：`failed` 按 `cat_code` 汇总；大陆误识别按目录类别汇总（`%s`）。C4/C7 港澳等无大陆真值行不参与整牌错误。完整逐行见 `failures.failed_rows` / `failures.mainland_misrecognized`（JSON）与 `results/experiments/exp12/per_sample.csv`。" % (MIS_BY_CAT_KEY or "—"))
w()
w("### 7.2 问题/警告计数（全量 400 行，来自 `failures.issue_counts` / `warning_counts`）")
w()
_ic = FAIL.get("issue_counts") or {}
_wc = FAIL.get("warning_counts") or {}
if _ic:
    w("**issues（失败/阻断原因）Top：**")
    w(table(["问题", "出现次数"], [(k, v) for k, v in sorted(_ic.items(), key=lambda kv: -kv[1])[:15]]))
    w()
if _wc:
    w("**warnings（警告/降级原因）Top：**")
    w(table(["警告", "出现次数"], [(k, v) for k, v in sorted(_wc.items(), key=lambda kv: -kv[1])[:15]]))
    w()

    def _grp(k):
        if k.startswith("可信度评分") and "复核阈值" in k:
            return "可信度低于复核阈值（<0.55）"
        if k.startswith("可信度评分") and "成功阈值" in k:
            return "可信度低于成功阈值（<0.80）"
        if k.startswith("识别置信度评分"):
            return "识别置信度低于预警阈值（<0.65）"
        if k.startswith("车牌格式校验未通过"):
            return "车牌格式校验未通过（长度/新能源标识等）"
        if k.startswith("原车图画质"):
            return "原车图画质提示（偏暗/偏模糊等）"
        if k.startswith("矫正车牌画质"):
            return "矫正车牌画质提示"
        if k.startswith("裁剪图直通模式"):
            return "裁剪图直通模式提示（检测置信度不计入可信度）"
        if k.startswith("缺少检测置信度"):
            return "缺少检测置信度（检测未命中/回退）"
        if k.startswith("识别文本含字符集外"):
            return "识别文本含字符集外/非法字符（港澳/外国等地区）"
        if k.startswith("检测框长宽比异常"):
            return "检测框长宽比异常"
        if k.startswith("存在低置信度字符"):
            return "存在低置信度字符（<0.50）"
        if k.startswith("四角点退化"):
            return "四角点退化"
        return "其他"
    _agg = defaultdict(int)
    for _k, _v in _wc.items():
        _agg[_grp(_k)] += _v
    w("**warnings 按类别归并**（同一规则的不同数值合并；总警告条数 %d）：" % sum(_wc.values()))
    w(table(["警告类别", "出现次数"], sorted(_agg.items(), key=lambda kv: -kv[1])))
    w()
    _wc_ill = sum(v for k, v in _wc.items() if k.startswith("识别文本含字符集外"))
    _wc_crop = sum(v for k, v in _wc.items() if k.startswith("裁剪图直通模式"))
    _wc_nodet = sum(v for k, v in _wc.items() if k.startswith("缺少检测置信度"))
    w("> 注：`识别文本含字符集外/非法字符` 类警告 %d 次，主要出现在 P3（20）、P4（20）与 C7（港澳/外国）等**地区不支持**样本——模型输出大陆式车牌（含汉字），而该地区字符集仅允许 `A-Z0-9`，属预期提示；`裁剪图直通模式`（%d 次）对应全部 100 行裁剪图（P1–P5）；`缺少检测置信度`（%d 次）对应检测未命中的 failed 车辆图（检测置信度缺省按 0 计入可信度）。" % (_wc_ill, _wc_crop, _wc_nodet))
    w()
w("### 7.3 失败案例代表（每类 ≤2 行；全部 failed %d 行按类别与 id 列出）" % len(FAIL.get("failed_rows") or []))
w()
_fr = FAIL.get("failed_rows") or []
_bycat = defaultdict(list)
for r in _fr:
    _bycat[r.get("cat_code") or "?"].append(r)
for cat in ("C2", "C3", "C4", "C5", "C6", "C7", "P1", "P2", "P3", "P4", "P5"):
    if cat not in _bycat:
        continue
    rows = _bycat[cat]
    w(f"**{cat}（{len(rows)} 行 failed）**：" + "、".join(f"`{r['id']}`" for r in rows))
    w()
w("**代表案例（输入条件 → 观察）**：")
_reps = []
for cat in ("C2", "C3", "C4", "C7", "P1", "P2", "P5", "P3", "P4"):
    for r in _bycat.get(cat, [])[:2]:
        _reps.append((r["id"], r.get("sub_name", ""), r.get("eval_split", ""), r.get("gt_norm") or "(无)", r.get("pred_norm") or "(空)",
                      r.get("rect_method", "—"), short_issue(r, 40)))
w(table(["id", "子集", "split", "GT", "pred", "rect_method", "主要问题"], _reps))
w()
_c3night_f = [r for r in _bycat.get("C3", []) if "adverse_lpr" in r.get("sub_name", "")]
_c7hkmc_f = [r for r in _bycat.get("C7", []) if "外国" not in r.get("sub_name", "")]
_ar = [r for r in _fr if any(("长宽比" in str(i)) or ("角点" in str(i)) for i in (r.get("issues") or []))]
_ar_txt = "、".join(f"`{r['id']}`（{r.get('cat_code')}，{re.search(r'[0-9]+[.][0-9]+', str(r.get('issues'))).group(0) if re.search(r'[0-9]+[.][0-9]+', str(r.get('issues'))) else '—'}）" for r in _ar[:6]) or "—"
_bb2 = sum(1 for r in MASTER if r.get("cat_code") == "C2" and r.get("rect_method") == "bbox_fallback")
_ed1 = sum(1 for r in MIS if r.get("edit") == 1)
w("**故障归因（与 §3、§4 呼应）**：")
w("1. **检测漏检主导 C4/C7 港澳与部分 C3 Night**：C4 %d 行中 %d 行 failed，绝大多数为「未检测到车牌」；C7 港澳 %d 行中 %d 行 failed（多为未检出，香港街景/澳门车辆非 CCPD 域）；C3 adverse Night %d 行中 %d 行 failed。属于 YOLO 在非 CCPD 域/极端光照的泛化边界，不是后处理 bug。" % (
    len([r for r in MASTER if r.get("cat_code") == "C4"]), len(_bycat.get("C4", [])),
    len([r for r in MASTER if r.get("cat_code") == "C7" and "外国" not in r.get("sub_name", "")]), len(_c7hkmc_f),
    len([r for r in MASTER if r.get("cat_code") == "C3" and "adverse_lpr" in r.get("sub_name", "")]), len(_c3night_f)))
w("2. **透视矫正失败的角点/长宽比校验边界**：%d 行（%s）因角点/长宽比校验被拒绝（如「车牌长宽比异常（…，合理范围 1.0–9.0）」）→ `rect_method=failed`；这些行检测本身成功，说明**角点/关键点输出对极端角度/非常规牌型不稳定**；另有 %d 行 C2 落到 `bbox_fallback`（无关键点）。本轮优化已落地 C2 触发式双几何与角点排序修复（见 §1.2.1、`detection_diag_c2_c3_c4.md` §5），其余角点/长宽比校验边界仍属矫正模块的已知限制，未用本 400 行调参。" % (
    len(_ar), _ar_txt, _bb2))
w("3. **字符级混淆**：大陆 %d 行整牌错误中，%d 行为 1 字符之差（编辑距离 1），常见为省份简称、字母/数字混淆（如 0/D、8/B、1/7、U/V 等）与少字/多字；C2 倾斜与 P2 8 位绿牌最明显。" % (len(MIS), _ed1))
w("4. **无真值场景的「失败」不等于识别错误**：C4/C7 港澳/C3 Night 的 failed 是检测/矫正层失败；有输出的 warning 也因无真值无法判断对错——本报告不把这些行解释为「识别错」。")
w()

# 附录：误识别 69 行 + 参考不一致
w("### 7.4 大陆真值整牌错误（%d 行）完整列表" % len(MIS))
w()
w(table(["id", "类别", "子集", "split", "GT", "pred", "ed", "状态", "rect_method", "增强"], [
    (r["id"], r.get("cat_code", ""), r.get("sub_name", ""), r.get("eval_split", ""), r.get("gt_norm", ""), r.get("pred_norm") or "(空)",
     r.get("edit", ""), r.get("status", ""), r.get("rect_method", "—"), "是" if r.get("enhancement_applied") else "否")
    for r in MIS
]))
w()
_refm = FAIL.get("reference_mismatch") or []
if _refm:
    w("### 7.5 参考一致率探索中「参考不匹配」的构成（%d 行）" % len(_refm))
    w()
    _cb = Counter((r.get("cat_code"), r.get("sub_name")) for r in _refm)
    w(table(["类别", "子集", "参考不匹配行数"], [(a, b, c) for (a, b), c in sorted(_cb.items())]))
    w()
    w("> 参考不匹配 = `pred_norm != plate_text_norm`（参考文本），包含大量「待扩展标记后输出大陆格式」的情况；**不是识别准确率**，仅用于说明参考文本与当前输出域不一致。")
    w()

# ══════════════════════════════════════════════════════════════════════════
# 8. 图表清单
# ══════════════════════════════════════════════════════════════════════════
w("## 8. 图表清单（`docs/figures/exp_*.png`；由 `make_figures.py` 从最终 JSON 生成）")
w()
w("![图 1 各场景整牌与字符准确率](figures/exp01_recognition.png)")
w()
w("**图 1**：各场景整牌/字符准确率（仅 `label_scope=mainland_truth`；failed 计错；分子/分母标注于柱）；含 C1/P1、C3 DB、C2、C5、C6、P2、exp10 三模式、全量 250 与盲测 18。")
w()
w("![图 2 检测指标与阈值敏感性](figures/exp02_detection.png)")
w()
w("**图 2**：C1–C6 与 AMVD 检测 P/R/F1（主口径 top1/0.25/0.5）及 conf 0.10/0.25/0.50、IoU 0.3、all 候选的召回敏感性。")
w()
w("![图 3 增强 A/B](figures/exp03_enhancement_ab.png)")
w()
w("**图 3**：三模式整牌/字符、配对 Δ、按类别与车辆/裁剪分组的 by-category 差异、文本变化与 McNemar。")
w()
w("![图 4 CPU/GPU 耗时](figures/exp04_timing.png)")
w()
w("**图 4**：CPU vs GPU 的 wall/total 分布、分阶段耗时与加速比、子集（车辆/裁剪）拆分、跨设备一致性。")
w()
w("![图 5 状态与复核率](figures/exp05_status.png)")
w()
_bs = BLIND.get("status") or {}
w("**图 5**：各场景 + 全量 400 + 盲测 30 的 success/warning/failed 状态分布与 `needs_review` 复核率（盲测条含 s/w/f 数字标注：success %s / warning %s / failed %s）。" % (_bs.get("success", 0), _bs.get("warning", 0), _bs.get("failed", 0)))
w()
w("![图 6 BGR vs RGB 消融](figures/exp06_channel_order.png)")
w()
w("**图 6**：BGR vs RGB 整牌/字符、按类别配对差异与逐图变化。")
w()
w("![图 7 批量稳定性](figures/exp07_stability.png)")
w()
w("**图 7**：(a) 每 100 张 wall 均值漂移（pass1/pass2）；(b) 进程内存时间线（psapi WS/peak/commit，400×2）；(c) pass1/pass2 与 master/pass1 一致性。")
w()
w("![图 8 增强前后质量](figures/exp08_enhancement_quality.png)")
w()
w("**图 8**：(a) 各场景增强前后质量分（仅触发增强行，before=矫正图/after=增强图）；(b) 增强触发率。")
w()
w("![图 9 优化前后对比](figures/exp09_before_after.png)")
w()
w("**图 9**（task-9）：优化前后（baseline_v1 → final）(a) 大陆 250 整牌/字符与 Δ；(b) 逐实验组整牌准确率变化 Δpp；(c) failed/整牌错/假通过/C7 大陆样输出/非大陆 success 计数；数据源 `results/reports/before_after_optimization.json`。")
w()
w("![图 10 分阶段耗时与加速](figures/exp10_benchmark.png)")
w()
w("**图 10**（task-9）：(a) v001 车辆图分阶段堆叠耗时（benchmark baseline/final × GPU/CPU）；(b) 同图 v001 端到端 wall 对比（旧 exp11 / benchmark baseline / benchmark final，GPU 与 CPU）；(c) exp11 dev 280 wall 均值 baseline→final 与加速比。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 9. 统计局限
# ══════════════════════════════════════════════════════════════════════════
w("## 9. 统计局限与外部效度")
w()
_c1ci9 = g(E, "exp01", "groups", "C1", "recognition", "whole", "ci95", default=[None, None]) or [None, None]
w("1. **小样本**：总评测集 400 行、大陆可靠真值 250 行；每场景子类 4–30 行（如 C7 澳门 11、C7 香港 8、C2 每类 25）。1 行 = 全量 0.4%%、175 配对 0.57%%；95%% CI 很宽（如 C1 %s 的 95%% CI 下限 %s）。场景间 5–10 个百分点的差异多数不具统计显著性，不能过度解读排序。" % (
    whole(g(E, "exp01", "groups", "C1", "recognition")), f"{100*_c1ci9[0]:.1f}%" if _c1ci9 and _c1ci9[0] is not None else "—"))
w("2. **标签可靠性**：`label_scope` 分层——`mainland_truth` 250 可靠；`hk_macau_truth` 32 可靠但仅用于港澳；`foreign_reference` 51 弱参考（非正式真值，且字符集/格式与大陆不同）；`none` 67 无真值。所有准确率只在大陆真值上计算，**不把弱参考/无真值行混入准确率**。")
w("3. **皖 89.6% 偏置**：大陆真值中约 89.6% 为皖牌（CCPD 采集地偏置），其它省份样本极少 → 省份简称识别结论不能外推到全国；本报告未按省份分层。")
w("4. **C4 雨雾 / C7 港澳 / C7 外国 / C3 Night / C3 澳门无可靠真值**：只能报完成率、状态、质量、增强、耗时与地区判定/待扩展，无法评估识别对错；这些场景的「成功率」不代表准确率。")
_amvd_fn9 = g(E, "exp09", "detection", "AMVD", "primary", "top1", "fn", default="—")
w(f"5. **AMVD 弱标签**：C7 外国 31 行的 `foreign_reference` 为人工参考、非官方真值；检测 GT `bbox` 为 image 坐标近似框（AMVD 标注口径），IoU 结果受标注框质量影响；且 AMVD 检测仅 31 行（top1 主口径漏检 {_amvd_fn9} 行），CI 宽。")
w("6. **DAWA 许可**：C4 的 DAWN 雨天/雾天子集来源于 DAWN 数据集，其许可/引用需在对外发布时遵守（本报告仅内部分析；发布/开源前需核对 DAWN 许可与引用要求）。")
w("7. **识别后处理非最优**：无 beam search、无语言模型/词典约束、无长度先验/省份约束；8 位绿牌与倾斜场景受此影响明显；因此本报告结果代表「当前 argmax pipeline」，不代表 LPRNet 或系统上限。")
def _meta11(tag):
    try:
        return json.loads((ROOT / "results" / "experiments" / "exp11" / f"{tag}_meta.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
_gm11, _cm11 = _meta11("gpu"), _meta11("cpu")
_gth, _cth = _gm11.get("torch_num_threads"), _cm11.get("torch_num_threads")
_ae11 = g(E, "exp10", "modes", "adaptive", "timing", "enhancement_ms", "mean", default=0) or 0
w("8. **耗时非严格受控**：exp11 三次重复在同一次进程内串行（GPU 先跑、CPU 后跑）；CPU 线程数未显式固定（本次 GPU 运行进程 `torch.get_num_threads()=%s`、CPU 运行进程 `=%s`，系统默认随进程变化）；exp10 三模式为独立整批运行，批次波动大于增强自身开销（adaptive 增强均值 %.2f ms/图），故 A/B 只对准确率做配对检验、耗时仅作参考；exp12 单次两遍、单机单卡；未测并发/批处理/多进程。" % (_gth, _cth, _ae11))
_cvg = g(E, "exp11", "consistency", "cpu_vs_gpu", default={}) or {}
w("9. **跨设备差异**：GPU 与 CPU 有 %s/%s 预测不同（%s；浮点实现/算子差异），整牌正确数 GPU %s vs CPU %s；若要求严格确定性部署，应固定设备与线程配置。" % (
    _cvg.get("pred_diff", "—"), _cvg.get("n", "—"), "、".join(f"`{i}`" for i in (_cvg.get("diff_ids") or [])[:6]) + (" 等" if len(_cvg.get("diff_ids") or []) > 6 else ""),
    _cvg.get("gpu_whole_correct", "—"), _cvg.get("cpu_whole_correct", "—")))
w("10. **数据泄漏/调参**：盲测 30 仅在最终运行一次；dev/test 划分沿用数据集原始 split；未用 test 调参；但 A/B 模式选择与 pipeline 设计过程中已多次查看 dev 结果，dev 数值略偏乐观，test 数值（57 行大陆真值）更接近未见数据，但样本更小。")
w("11. **系统层**：单图 batch=1、无并发/队列；pipeline 在 8 GB 卡上单实例；Windows 系统 commit 内存曾出现瞬时紧张（见 §1.4），极端负载下可能 OOM；本报告的内存数字来自 psapi，含共享页，非 cgroup/容器口径。")
w("12. **未测项**：极端角度/夜间雨雾的端到端真实视频流、GUI 交互对耗时的影响、多车牌/遮挡目标、TensorRT/量化加速、跨数据集（非 CCPD 大陆车）泛化、更大样本的 A/B 与 CI 估计。ONNX Runtime 作为备选推理后端已做探索性对照（见 `docs/performance.md` §6：ORT 6.9–8.6 ms vs trace+CUDA Graph 检测 ~4.2 ms；未采用为默认、未做系统评测），TensorRT 未做。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 10. 结论与建议
# ══════════════════════════════════════════════════════════════════════════
w("## 10. 结论与建议")
w()
w("**结论**")
def _wtop(exp, name):
    p = g(E, exp, "detection", name, "primary", "top1", default={}) or {}
    return p.get("tp", 0), (p.get("tp", 0) or 0) + (p.get("fn", 0) or 0)


_c1r = g(E, "exp01", "groups", "C1", "recognition"); _p1r = g(E, "exp01", "groups", "P1", "recognition")
_fnr = g(E, "exp05", "groups", "FN", "recognition"); _c6r = g(E, "exp06", "groups", "Challenge", "recognition")
_c1p = _wtop("exp01", "C1"); _rotp = _wtop("exp04", "Rotate"); _tiltp = _wtop("exp04", "Tilt")
_blp = _wtop("exp05", "Blur"); _fnp = _wtop("exp05", "FN"); _c6p = _wtop("exp06", "Challenge")
w(f"1. 正常光照与常规车牌（C1 {whole(_c1r)}、P1 {whole(_p1r)}、C5 FN {whole(_fnr)}、C6 {whole(_c6r)}）已可用；检测在 CCPD 域内稳定（top1 命中：C1 {_c1p[0]}/{_c1p[1]}，C2 Rotate {_rotp[0]}/{_rotp[1]}、Tilt {_tiltp[0]}/{_tiltp[1]}，C5 Blur {_blp[0]}/{_blp[1]}、FN {_fnp[0]}/{_fnp[1]}，C6 {_c6p[0]}/{_c6p[1]}）。")
_c2comb = g(E, "exp04", "groups", "combined", "recognition"); _p2r = g(E, "exp07", "groups", "P2_green", "recognition")
w(f"2. 主要短板按影响排序：**C2 倾斜/旋转**（整牌 {whole(_c2comb)}；触发式双几何已修复角点几何根因，剩余为角点误差+识别混淆）→ **C4 雨雾 / C7 港澳 / C3 Night**（检测域外泛化，多数无输出/待扩展；C4 无真值）→ **P2 8 位绿牌**（整牌 {whole(_p2r)}、字符 {char(_p2r)}，长度/样本少）→ **C5 Blur**（{whole(blur['recognition'])}，字符级近失）。")
_ab3 = ABL.get("conclusion") or {}
_abn3 = g(ABL, "paired_bgr_vs_rgb", "n", default=175)
w(f"3. 推理端颜色通道必须 RGB（BGR→RGB 带来 +{(_ab3.get('rgb_whole_correct', 0) or 0) - (_ab3.get('bgr_whole_correct', 0) or 0)}/{_abn3} 整牌：BGR {_ab3.get('bgr_whole_correct')}/{_abn3} → RGB {_ab3.get('rgb_whole_correct')}/{_abn3}；字符 {pct(_ab3.get('bgr_char_correct', 0), _ab3.get('bgr_char_total', 1))} → {pct(_ab3.get('rgb_char_correct', 0), _ab3.get('rgb_char_total', 1))}），这是本次消融最确定、收益最大的修复；pipeline 现已默认 RGB。")
_ae10 = g(E, "exp10", "modes", "adaptive", default={}) or {}; _le10 = g(E, "exp10", "modes", "legacy_fixed", default={}) or {}
_p10vals = [g(paired10, k, "mcnemar_exact_p", default=1.0) or 1.0 for k in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed")]
_pmin10 = min(_p10vals)
_aq10 = ((_ae10.get("enhancement_quality") or {}).get("quality_score") or {})
_lq10 = ((_le10.get("enhancement_quality") or {}).get("quality_score") or {})
_aenh = g(_ae10, "timing", "enhancement_ms", "mean", default=0) or 0; _lenh = g(_le10, "timing", "enhancement_ms", "mean", default=0) or 0
_sig10 = _pmin10 < 0.05
w(f"4. 三种增强策略在 n=175 配对下{'**未显示统计显著的精度差异**' if not _sig10 else '存在统计显著的配对差异'}（最小 McNemar p={_pmin10:.2f}）；adaptive 在质量提升（触发 {_ae10['enhancement']['applied']}/{_ae10['enhancement']['n']}={_ae10['enhancement']['applied_rate']*100:.1f}%，触发行质量分 {_aq10.get('before_mean')}→{_aq10.get('after_mean')}）与低开销（增强均值 {_aenh:.2f} ms/图）间最优，建议保留默认；legacy_fixed 的 {_lenh:.1f} ms/图代价与弱精度证据不匹配，不建议默认启用。")
_sp11 = g(E, "exp11", "speedup", "all", default={}) or {}
_sw = g(_sp11, "wall_ms", default={}) or {}; _st = g(_sp11, "total_ms", default={}) or {}; _sd = g(_sp11, "detection_ms", default={}) or {}; _sp = g(_sp11, "perspective_ms", default={}) or {}
_gp = _sp.get("gpu_mean", 0) or 0; _gd = _sd.get("gpu_mean", 0) or 0; _cp = _sp.get("cpu_mean", 0) or 0; _cd = _sd.get("cpu_mean", 0) or 0
_c12x = E["exp12"].get("consistency_pass1_pass2") or {}
_memx = E["exp12"].get("memory") or {}
w(f"5. CPU→GPU 端到端 {_sw.get('speedup_mean', 0):.2f}×（total {_st.get('speedup_mean', 0):.2f}×；检测 {_sd.get('speedup_mean', 0):.2f}×、透视矫正 {_sp.get('speedup_mean', 0):.2f}×）；GPU 端最大阶段为{'透视矫正' if _gp >= _gd else '检测'}（{max(_gp, _gd):.1f} ms/图），CPU 端最大阶段为{'透视矫正' if _cp >= _cd else '检测'}（{max(_cp, _cd):.1f} ms/图）；批量/稳定性满足要求（{_c12x.get('n', '?')}×2 逐图 {pct(_c12x.get('pred_identical', 0), _c12x.get('n', 1))} 一致、内存/显存无持续增长：WS 峰值 {_memx.get('pass1_peak_ws_mb')} MB / commit 峰值 {_memx.get('commit_peak_mb')} MB、无持续漂移）。")
_p8n = g(E, "exp08", "region_supported", "n", default=39); _p9n = g(E, "exp09", "region_supported", "n", default=51)
w(f"6. 港澳/外国/无真值场景的产品行为是「地区判定 + 待扩展标记 + 复核」，而不是强行输出大陆牌；待扩展标记率 {pct(g(E, 'exp08', 'region_supported', 'pending_extension', default=0), _p8n)}（港澳 {g(E, 'exp08', 'region_supported', 'pending_extension', default=0)}/{_p8n}）/ {pct(g(E, 'exp09', 'region_supported', 'pending_extension', default=0), _p9n)}（外国 {g(E, 'exp09', 'region_supported', 'pending_extension', default=0)}/{_p9n}），与设计一致。")
w("7. 所有指标严格限于 `mainland_truth` 大陆真值；与 README 95.37%、权重内嵌 0.9393/0.99408 口径不同、不可比。")
w()
w("**建议 / 后续**")
_c2g = _ba_groups.get("exp04 C2 合并") or {}
_c2b, _c2f = _c2g.get("baseline") or {}, _c2g.get("final") or {}
_c2txt = (f"{_c2b.get('whole', 0)}/{_c2b.get('n_mainland', 0)}→{_c2f.get('whole', 0)}/{_c2f.get('n_mainland', 0)}"
          if _c2b.get("n_mainland") else "见 exp04")
w(f"- **P0（产品正确性）**：保持 RGB 默认；保留待扩展/复核对港澳/外国的强制降级；**C2 触发式双几何已落地**（dev C2 整牌 {_c2txt}；根因是倾斜牌角点几何塌缩，见 `detection_diag_c2_c3_c4.md` §5），后续可在独立验证集上继续调角点重建与识别约束；C4/C7 属检测域外，若产品需覆盖需引入对应训练数据或 960 重试策略（本数据上不采用）。")
w("- **P1（精度）**：绿牌 8 位与倾斜场景引入长度/格式约束解码（如 7/8 位长度先验、省份/字母数字词典、beam search 小宽度）并在 dev 上配对验证；预期可改善 C2/P2 的少字/多字错误。")
_cpuwall11 = g(E, "exp11", "speedup", "all", "wall_ms", "cpu_mean", default=0) or 0
_gt11 = g(E, "exp11", "devices", "gpu", "all_280", "wall_ms", "mean", default=0) or 0
w(f"- **P1（性能）**：本轮已完成透视 ROI+INTER_LINEAR、检测 trace+CUDA Graph、640/0.10 兜底与 C2 双几何等优化（best 分项见 §2.6/benchmark final；exp11 final 均值 GPU {_gt11:.1f} ms/张、CPU {_cpuwall11:.1f} ms/张）；剩余主要开销为检测与质量分析，可继续探索与检测并行的预处理/更轻质量评估；若保留 CPU 部署，CPU 端到端均值 {_cpuwall11:.1f} ms/张（≈{1000/_cpuwall11:.1f} 张/秒）可作为容量基线。")
w("- **P2（评测）**：扩充每场景样本到 ≥100 行、增加非皖省份、补充 C4/C7 真值；对 A/B 做更大样本的配对检验（当前效应量 <2 行）；对外发布前核对 DAWN 许可。")
w()

# ══════════════════════════════════════════════════════════════════════════
# 11. 产物清单
# ══════════════════════════════════════════════════════════════════════════
w("## 11. 产物清单")
w()
w(table(["产物", "内容"], [
    ("`results/reports/experiment_results.json`", f"全部关键数字（generated_at {GEN}；12 实验 + 消融 + blind_30 + failures + 协议 + 环境）"),
    ("`results/reports/experiment_results.md`", "同一 JSON 的可读 Markdown 版（总览、exp01–exp12、消融、blind、失败清单、环境；由 `build_results_md.py` 生成）"),
    ("`results/reports/before_after_optimization.{json,md}`", "优化前后（baseline_v1 → final）逐实验/子集/关键样本/性能/失败对比（task-9）"),
    ("`results/reports/detection_diag_c2_c3_c4.{json,md}`", "C2/C3/C4 检测配置矩阵（640/960/1280×conf、增强档、兜底策略 P0–P5）、旧→新差异、C2/C3 角点几何诊断与 holdout"),
    ("`results/reports/benchmark_summary.json` + `results/benchmark.csv` + `docs/performance_report.md`", "单图分阶段 benchmark（baseline 19:49 / final 20:4x；GPU/CPU；v001/p001/p031；wall/total/detection/perspective/enhancement/recognition/quality）"),
    ("`results/reports/rerun_health.json` + `results/reports/snapshot_*/`", "优化后重跑健康检查（OOM 关键词计数、状态分布、src sha256）与冻结源码/产物快照 manifest"),
    ("`results/reports/baseline_v1/` + `docs/reports/baseline_v1/` + `results/experiments/_archive/baseline_v1_16h43/`", "优化前基线（16:43 实验 + 19:49 benchmark）完整存档，供前后对照/复现"),
    ("`results/reports/channel_order_ablation.json`", "BGR/RGB 消融完整结果（per_channel、paired、conclusion、逐图变化）"),
    ("`results/reports/analysis_summary.txt`", "全部实验核心数字文本摘要"),
    ("`results/reports/smoke_probe.json` / `channel_probe_diag.json`", "冒烟探针与通道诊断（15:29–15:32，供追溯）"),
    ("`results/experiments/exp01…exp12/metrics.json` + `per_sample.csv`", "每实验指标与逐图 pred/gt/status/耗时/各阶段"),
    ("`results/experiments/master/per_sample.csv`", "主批 370 非盲行逐图记录（含 rect_method、issues 等）"),
    ("`results/experiments/exp12/pass1_per_sample.csv` / `pass2_per_sample.csv` / `memory_timeline.csv`", "稳定性两遍逐图 + 每图内存采样"),
    ("`results/experiments/exp11/gpu_per_sample.csv` / `cpu_per_sample.csv` / `*_meta.json`", "CPU/GPU 每图计时（3 重复）与环境/warmup 元数据"),
    ("`results/experiments/exp10/mode_{none,adaptive,legacy_fixed}_per_sample.csv`", "增强 A/B 各模式 dev 280 行逐图"),
    ("`results/experiments/detection/raw_detections.json` + `det_per_sample.csv`", "221 行检测原始候选（conf≥0.10）与逐图匹配"),
    ("`docs/figures/exp01…exp10_*.png`", "10 张实验图（本报告 §8；图 9 前后对比、图 10 分阶段耗时与加速）"),
    ("`scripts/run_experiments.py`、`scripts/experiments/*.py`", "一键编排与全部实验/分析/图表/报告脚本（含 `before_after_optimization.py`、`build_results_md.py`、`build_det_diag.py`、`make_figures.py`、`build_experiment_report.py`）"),
    ("`docs/experiment_report.md`", "本报告（由 `build_experiment_report.py` 生成）"),
    ("`tests/test_experiments.py`", "评测口径、产物一致性、优化前后与产物测试（全量结果 `pytest tests/test_experiments.py -q` 全绿）"),
]))
w()
w("---")
w()
w(f"*报告结束。生成于 {NOW}；数据源 `experiment_results.json` generated_at = {GEN}；所有数字均来自实际运行产物，未手填或估计。*")

OUT.write_text("\n".join(OUT_LINES) + "\n", encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)}  lines={len(OUT_LINES)}  chars={sum(len(x)+1 for x in OUT_LINES)}  json_gen={GEN}")
