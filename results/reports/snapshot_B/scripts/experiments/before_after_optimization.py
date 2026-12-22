#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""优化前后对比：baseline_v1（16:43 冻结版）vs 优化后重跑（task-9 final）。

用法（项目根目录）：
    .venv/Scripts/python.exe scripts/experiments/before_after_optimization.py
    # 可选：--final-json results/reports/experiment_results.json --out results/reports/before_after_optimization.md

产物：
    results/reports/before_after_optimization.md   人类可读对比（供 report-dev 第 9/10 章引用）
    results/reports/before_after_optimization.json 机器可读（全部数字）

口径：
  * 整牌/字符仅 `label_scope=mainland_truth`；failed 计错不剔除；字符 micro = 1 - Σedit/Σlen(gt)（取 per_sample.csv 的 whole_match/edit/char_correct/gt_len 字段）。
  * 逐子集表 = FINAL 400 行（master 370 + exp12 pass1 blind 30），按 (cat_code, sub_name) 分组。
  * C2–C7 检测/角点诊断来自检测诊断矩阵（baseline_v1/detection_diag_c2_c3_c4.json 与 results/reports/detection_diag_c2_c3_c4.json，若已重跑）。
  * 性能 = benchmark（v001/p001/p031 同图同协议，GPU/CPU 各 100 次迭代）+ exp11（dev 280，3 次重复）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import eval_lib as E  # noqa: E402

BASE_JSON = ROOT / "results/reports/baseline_v1/experiment_results.json"
FINAL_JSON = ROOT / "results/reports/experiment_results.json"
BASE_EXP = ROOT / "results/experiments/_archive/baseline_v1_16h43"
FINAL_EXP = ROOT / "results/experiments"
OUT_MD = ROOT / "results/reports/before_after_optimization.md"
OUT_JSON = ROOT / "results/reports/before_after_optimization.json"
BASE_DIAG = ROOT / "results/reports/baseline_v1/detection_diag_c2_c3_c4.json"
FINAL_DIAG = ROOT / "results/reports/detection_diag_c2_c3_c4.json"
BENCH = ROOT / "results/reports/benchmark_summary.json"

MAINLAND = "mainland_truth"
SUBSET_ORDER = [
    "C1", "C2 Rotate", "C2 Tilt", "C3 CCPD-DB", "C3 adverse Night", "C3 澳门夜间雨街",
    "C4 DAWN 雨天", "C4 DAWN 雾天", "C4 adverse Foggy", "C5 Blur", "C5 FN", "C6 Challenge",
    "C7 外国 AMVD", "C7 澳门车辆", "C7 香港街景", "P1 蓝牌裁剪", "P2 绿牌 8 位", "P3 港澳裁剪",
    "P4 外国裁剪", "P5 模糊/远距/旋转裁剪",
]


# ----------------------------------------------------------------------------
# IO helpers
# ----------------------------------------------------------------------------
def _f(x, default=0.0):
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_per_sample(exp_dir: Path) -> "OrderedDict[str, dict]":
    """读取一轮实验的 FINAL 400 行：master（370）优先，缺失行（blind 30）取 exp12 pass1。"""
    out: "OrderedDict[str, dict]" = OrderedDict()
    for r in read_csv(exp_dir / "master/per_sample.csv"):
        out[r["id"]] = r
    for r in read_csv(exp_dir / "exp12/pass1_per_sample.csv"):
        if r["id"] not in out:
            out[r["id"]] = r
    return out


def pct(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.1f}%"


def whole_txt(agg: dict) -> str:
    n = agg.get("n_mainland", 0)
    if not n:
        return "—"
    w = agg.get("whole", 0)
    return f"{w}/{n} ({pct(w / n)})"


def char_txt(agg: dict) -> str:
    total = agg.get("chars", 0)
    if not total:
        return "—"
    c = agg.get("char_correct", 0)
    return f"{c}/{total} ({pct(c / total)})"


def st_txt(st: dict) -> str:
    return "/".join(str(st.get(k, 0)) for k in ("success", "warning", "failed", "error"))


def delta_txt(a, b, kind="pp") -> str:
    if a is None or b is None:
        return "—"
    d = b - a
    return f"{d:+.1f}pp" if kind == "pp" else f"{d:+.1f}"


def agg_rows(rows: list[dict]) -> dict:
    """汇总一组记录：整牌/字符（mainland_truth）、状态（全部）、耗时均值、检出率。"""
    out = {"n": len(rows), "n_mainland": 0, "whole": 0, "chars": 0, "char_correct": 0,
           "status": {"success": 0, "warning": 0, "failed": 0, "error": 0},
           "walls": [], "totals": [], "detected": 0, "region_n": 0, "region_match": 0, "pending": 0}
    for r in rows:
        st = r.get("status") or "failed"
        out["status"][st] = out["status"].get(st, 0) + 1
        if _f(r.get("wall_ms"), -1) >= 0:
            out["walls"].append(_f(r.get("wall_ms")))
        if _f(r.get("total_ms"), -1) >= 0:
            out["totals"].append(_f(r.get("total_ms")))
        if _f(r.get("det_count"), 0) > 0:
            out["detected"] += 1
        if r.get("label_scope") == MAINLAND:
            out["n_mainland"] += 1
            out["whole"] += 1 if _f(r.get("whole_match"), 0) >= 1 else 0
            out["chars"] += int(_f(r.get("gt_len"), 0))
            out["char_correct"] += int(_f(r.get("char_correct"), 0))
        if r.get("expected_region"):
            out["region_n"] += 1
            out["region_match"] += 1 if r.get("region_match") == "1" else 0
            out["pending"] += 1 if r.get("pending_extension") == "1" else 0
    out["whole_acc"] = (out["whole"] / out["n_mainland"]) if out["n_mainland"] else None
    out["char_acc"] = (out["char_correct"] / out["chars"]) if out["chars"] else None
    out["wall_mean"] = (sum(out["walls"]) / len(out["walls"])) if out["walls"] else None
    out["total_mean"] = (sum(out["totals"]) / len(out["totals"])) if out["totals"] else None
    return out


# ----------------------------------------------------------------------------
# 子集划分（基于 GT 行）
# ----------------------------------------------------------------------------
def which_group(row: dict) -> str:
    cat = row["cat_code"]
    sub = row.get("sub_name") or ""
    if cat == "C2":
        return "C2 Rotate" if "Rotate" in sub else ("C2 Tilt" if "Tilt" in sub else "C2 其他")
    if cat == "C3":
        if "CCPD" in sub:
            return "C3 CCPD-DB"
        if "adverse" in sub or "夜间" in sub:
            return "C3 adverse Night" if "adverse" in sub else "C3 澳门夜间雨街"
        return "C3 其他"
    if cat == "C4":
        if "DAWN" in sub:
            return "C4 DAWN 雨天" if "雨" in sub else "C4 DAWN 雾天"
        return "C4 adverse Foggy"
    if cat == "C5":
        return "C5 Blur" if "Blur" in sub else "C5 FN"
    if cat == "C6":
        return "C6 Challenge"
    if cat == "C7":
        if "外国" in sub:
            return "C7 外国 AMVD"
        if "澳门" in sub or "澳門" in sub:
            return "C7 澳门车辆"
        return "C7 香港街景"
    if cat == "P1":
        return "P1 蓝牌裁剪"
    if cat == "P2":
        return "P2 绿牌 8 位"
    if cat == "P3":
        return "P3 港澳裁剪"
    if cat == "P4":
        return "P4 外国裁剪"
    if cat == "P5":
        return "P5 模糊/远距/旋转裁剪"
    return cat


def group_key(gt_row: dict) -> str:
    cat = gt_row["cat_code"]
    sub = gt_row.get("sub_name") or ""
    if cat == "C2":
        return "C2 Rotate" if "Rotate" in sub else ("C2 Tilt" if "Tilt" in sub else "C2")
    if cat == "C3":
        if "CCPD" in sub:
            return "C3 CCPD-DB"
        if "adverse" in sub:
            return "C3 adverse Night"
        return "C3 澳门夜间雨街" if "澳门" in sub else "C3"
    if cat == "C4":
        if "DAWN" in sub:
            return "C4 DAWN 雨天" if "雨" in sub else "C4 DAWN 雾天"
        return "C4 adverse Foggy"
    if cat == "C5":
        return "C5 Blur" if "Blur" in sub else "C5 FN"
    if cat == "C6":
        return "C6 Challenge"
    if cat == "C7":
        if "外国" in sub:
            return "C7 外国 AMVD"
        if "澳门" in sub or "澳門" in sub:
            return "C7 澳门车辆"
        return "C7 香港街景"
    if cat == "P1":
        return "P1 蓝牌裁剪"
    if cat == "P2":
        return "P2 绿牌 8 位"
    if cat == "P3":
        return "P3 港澳裁剪"
    if cat == "P4":
        return "P4 外国裁剪"
    if cat == "P5":
        return "P5 模糊/远距/旋转裁剪"
    return cat


# ----------------------------------------------------------------------------
# 失败 / 假通过分析
# ----------------------------------------------------------------------------
def classify(gt: list[dict], cur: dict, base: "OrderedDict[str, dict]"):
    """返回失败/假通过等集合（id 列表）。"""
    gm = {r["id"]: r for r in gt}
    ids = [r["id"] for r in gt if r["id"] in cur]
    out = {
        "failed": [i for i in ids if cur[i].get("status") == "failed"],
        "mainland_misrecognized": [i for i in ids if gm[i]["label_scope"] == MAINLAND and cur[i].get("whole_match") == "0"],
        "reference_mismatch": [i for i in ids if gm[i]["label_scope"] in ("foreign_reference", "hk_macau_truth")
                               and cur[i].get("ref_match") == "0"],
        "fake_pass_mainland": [i for i in ids if gm[i]["label_scope"] == MAINLAND and cur[i].get("status") == "success"
                               and cur[i].get("whole_match") == "0"],
        "non_mainland_success": [i for i in ids if gm[i]["label_scope"] != MAINLAND and cur[i].get("status") == "success"],
        "c7_mainland_like_pred": [i for i in ids if gm[i]["cat_code"] == "C7" and gm[i]["label_scope"] != MAINLAND
                                  and cur[i].get("pred_norm") and _looks_mainland(cur[i].get("pred_norm", ""))],
    }
    out["by_cat_failed"] = _count_by(ids, out["failed"], gm)
    out["by_cat_misrec"] = _count_by(ids, out["mainland_misrecognized"], gm)
    return out


def _looks_mainland(pred: str) -> bool:
    """粗判 pred 是否像大陆牌（省级简称 + 6–7 位字母数字）。"""
    prov = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
    if not pred or pred[0] not in prov:
        return False
    rest = pred[1:]
    return len(rest) in (6, 7) and rest.isalnum()


def _count_by(ids, subset, gm) -> dict:
    out = {}
    for i in subset:
        k = group_key(gm[i])
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


KEY_CASES = ["v060", "v099", "v075", "v299", "v260", "v127", "v133", "p005", "p034", "p036", "p045", "p092"]


def case_row(gm, base, cur, sid):
    b = base.get(sid, {})
    c = cur.get(sid, {})
    g = gm[sid]
    row = {
        "id": sid, "cat": f'{g["cat_code"]}/{group_key(g)}', "split": g["eval_split"],
        "label_scope": g["label_scope"], "gt_ref": c.get("gt_norm") or b.get("gt_norm") or "",
        "old_status": b.get("status", "—"), "new_status": c.get("status", "—"),
        "old_pred": b.get("pred_norm", ""), "new_pred": c.get("pred_norm", ""),
        "old_region": b.get("region_pred", ""), "new_region": c.get("region_pred", ""),
        "old_pending": b.get("pending_extension", ""), "new_pending": c.get("pending_extension", ""),
        "old_whole": b.get("whole_match", ""), "new_whole": c.get("whole_match", ""),
        "old_error": (b.get("error") or "")[:80], "new_error": (c.get("error") or "")[:80],
        "old_issues": (b.get("issues") or "")[:100], "new_issues": (c.get("issues") or "")[:100],
    }
    return row


# ----------------------------------------------------------------------------
# 检测/角点诊断
# ----------------------------------------------------------------------------
def diag_summary(path: Path) -> dict:
    if not path.exists():
        return {"available": False}
    d = json.loads(path.read_text(encoding="utf-8"))
    pub = {
        "available": True, "generated_at": d.get("generated_at"), "source": d.get("source"),
        "configs": d.get("configs"), "fallback_policies": d.get("fallback_policies"),
        "key_findings": d.get("key_findings"),
        "differences_vs_old": d.get("differences_vs_old"),
        "c2_corner_diag": d.get("c2_corner_diag_19h28") or d.get("c2_corner_geometry_diag"),
    }
    return pub


def diag_tables(d: dict) -> tuple[list[list], list[list]]:
    """返回 (configs 表行, fallback 表行)。"""
    cfg_rows, fb_rows = [], []
    if not d.get("available"):
        return cfg_rows, fb_rows
    want = [("640/0.25", "640/0.25"), ("640/0.15", "640/0.15"), ("640/0.10", "640/0.10"),
            ("960/0.25", "960/0.25"), ("960/0.15", "960/0.15"), ("1280/0.25", "1280/0.25"),
            ("1280/0.15", "1280/0.15")]
    for label, key in want:
        c = (d.get("configs") or {}).get(key)
        if not c:
            continue
        cells = [label]
        for cat in ("C2", "C3", "C4"):
            v = c.get(cat, {})
            if cat == "C4":
                cells.append(f"检出 {v.get('det_n')}/28")
            else:
                hit = v.get("top1_hit")
                cells.append(f"检出 {v.get('det_n')}/{v.get('n')}，命中 {hit}/{v.get('gt_bbox_n')}，角点误差 {v.get('cerr_mean')}")
        cfg_rows.append(cells)
    for name, c in (d.get("fallback_policies") or {}).items():
        cells = [name]
        for cat in ("C2", "C3", "C4"):
            v = c.get(cat, {})
            if v.get("gt_bbox_n"):
                cells.append(f"命中 {v.get('hit')}/{v.get('gt_bbox_n')}")
            else:
                cells.append(f"检出 {v.get('hit')}/28")
        cells.append(" / ".join(f"{cat} 触发 {c[cat].get('triggered_n')}" for cat in ("C2", "C3", "C4")))
        fb_rows.append(cells)
    return cfg_rows, fb_rows


# ----------------------------------------------------------------------------
# 性能
# ----------------------------------------------------------------------------
def bench_runs() -> dict:
    """{tag: {device: {sample_id: {stage: mean_ms}}}}"""
    out: dict = {}
    if not BENCH.exists():
        return out
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    for r in d.get("runs") or []:
        tag, dev, sid = r["tag"], r["device"], r["sample_id"]
        out.setdefault(tag, {}).setdefault(dev, {})[sid] = {
            st: (r["stages"].get(st) or {}).get("mean_ms") for st in ("wall", "total_inference", "detection", "perspective", "recognition", "quality_total", "other")
        }
    return out


def old_exp11_same() -> dict:
    """旧 exp11 同图样本：{dev: {sid: {stage: mean_ms}}}（benchmark_summary.old_exp11.same_samples 的 stages 字段）。"""
    if not BENCH.exists():
        return {}
    d = json.loads(BENCH.read_text(encoding="utf-8"))
    ss = (d.get("old_exp11") or {}).get("same_samples") or {}
    out = {}
    for dev, samples in ss.items():
        if not isinstance(samples, dict):
            continue
        out[dev] = {}
        for sid, sv in samples.items():
            stages = (sv or {}).get("stages") if isinstance(sv, dict) else None
            if stages is None and isinstance(sv, dict):
                stages = sv
            out[dev][sid] = {
                st: ((stages or {}).get(st) or {}).get("mean_ms")
                for st in ("wall", "total_inference", "detection", "perspective", "recognition", "quality_total")
            }
    return out


def exp11_block(js: dict) -> dict:
    e = (js.get("experiments") or {}).get("exp11") or {}
    out = {}
    for dev in ("gpu", "cpu"):
        dv = (e.get("devices") or {}).get(dev) or {}
        a = dv.get("all_280") or {}
        out[dev] = {
            "available": dv.get("available"),
            "mean_wall_ms": (a.get("wall_ms") or {}).get("mean"),
            "mean_total_ms": (a.get("total_ms") or {}).get("mean"),
            "mean_detection_ms": (a.get("detection_ms") or {}).get("mean"),
            "mean_recognition_ms": (a.get("recognition_ms") or {}).get("mean"),
        }
    sp = {k: v for k, v in (e.get("speedup") or {}).items()}
    out["speedup_all_wall"] = ((sp.get("all") or {}).get("wall_ms") or {}).get("speedup_mean")
    out["speedup_all_total"] = ((sp.get("all") or {}).get("total_ms") or {}).get("speedup_mean")
    out["speedup_detection"] = ((sp.get("all") or {}).get("detection_ms") or {}).get("speedup_mean")
    return out


# ----------------------------------------------------------------------------
# 优化措施逐项归因：warp 插值 A/B、C2 双几何、0.10 兜底、校验器重分类、TTA、透视
# ----------------------------------------------------------------------------
LEAD_LINEAR = ROOT / "results/reports/lead_eval_linear.json"
LEAD_CUBIC = ROOT / "results/reports/lead_eval_cubic_ab.json"
TTA_TXT = ROOT / "tools/tmp/tta_final_eval.txt"

ATTR_TAIL_CASES = [
    "v051", "v052", "v060", "v074", "v079", "v083", "v087", "v093", "v099", "v105", "v111", "v113",
    "v299", "v075", "v260", "v022", "v047", "v048", "p005", "p034", "p036", "p045",
]


def load_lead_eval(path: Path) -> dict:
    """读取 lead 的 dev 210 逐行评测（lead_eval_*.json，冻结代码 + eval_now.py 产出），按样本 id 建索引。"""
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict = {}
    for r in (d.get("rows") or []):
        sid = str(r.get("file", "")).split("_")[0]
        if sid:
            out[sid] = r
    return out


def parse_tta(path: Path) -> dict:
    """解析 tools/tmp/tta_final_eval.txt：TTA 候选规则在 mainland 129 张裁剪图上的整牌/字符/增益/损失与耗时。"""
    import re
    out: dict = {"available": False, "source": str(path.relative_to(ROOT))}
    if not Path(path).exists():
        return out
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    rules: dict = {}
    for mm in re.finditer(r"^(A|B|C) [^\n]*?whole=(\d+)/(\d+) char=(\d+)/(\d+) \+(\d+) -(\d+) gain=\[(.*?)\] loss=\[(.*?)\]", txt, re.M):
        rules[mm.group(1)] = {
            "whole": [int(mm.group(2)), int(mm.group(3))],
            "char": [int(mm.group(4)), int(mm.group(5))],
            "gain_n": int(mm.group(6)), "loss_n": int(mm.group(7)),
            "gain": [x.strip().strip("'\"") for x in mm.group(8).split(",") if x.strip()],
            "loss": [x.strip().strip("'\"") for x in mm.group(9).split(",") if x.strip()],
        }
    if not rules:
        return out
    out["available"] = True
    out["rules"] = rules
    m = re.search(r"n plates: (\d+)", txt)
    out["plates_n"] = int(m.group(1)) if m else None
    m = re.search(r"crop base: whole=(\d+)/(\d+) char=(\d+)/(\d+)", txt)
    if m:
        out["crop_base"] = {"whole": [int(m.group(1)), int(m.group(2))], "char": [int(m.group(3)), int(m.group(4))]}
    m = re.search(r"TTA A: whole=(\d+)/(\d+) char=(\d+)/(\d+)", txt)
    if m:
        out["plates_tta_a"] = {"whole": [int(m.group(1)), int(m.group(2))], "char": [int(m.group(3)), int(m.group(4))]}
    m = re.search(r"gains: \[\] losses: \[\((.*?)\)\]", txt)
    if m:
        out["plates_losses"] = [m.group(1)]

    def _tm(pat: str):
        mm = re.search(pat + r"\s+mean=([\d.]+) med=([\d.]+) p95=([\d.]+) ms", txt)
        return {"mean": float(mm.group(1)), "median": float(mm.group(2)), "p95": float(mm.group(3))} if mm else None

    out["alt_adopted_c"] = len(re.findall(r"^\s+C 采用 alt:", txt, re.M))
    out["timing_ms"] = {
        "base_recognize_crop": _tm(r"base recognize\(crop\)"),
        "A_crop_g": _tm(r"A: crop\+g"),
        "B_crop_d": _tm(r"B: crop\+d"),
        "C_crop_d_g": _tm(r"C: crop\+d\+g"),
    }
    return out


def build_attribution(base, cur, gt, bench) -> dict:
    from collections import Counter as _C
    ids = [r["id"] for r in gt]
    gm = {r["id"]: r for r in gt}
    lin = load_lead_eval(LEAD_LINEAR)
    cub = load_lead_eval(LEAD_CUBIC)
    lead_ids = [i for i in ids if i in lin and i in cub]
    out: dict = {
        "sources": {
            "lead_eval_linear": str(LEAD_LINEAR.relative_to(ROOT)),
            "lead_eval_cubic_ab": str(LEAD_CUBIC.relative_to(ROOT)),
            "tta_eval": str(TTA_TXT.relative_to(ROOT)),
            "note": "归因用 lead 的 dev 210 逐行评测（冻结代码，eval_now.py 产出）；其余（全 400 行状态/兜底）用 master+exp12 pass1 逐行记录。",
        },
        "warp_ab": {"available": bool(lead_ids)},
        "dual_geometry": {"available": False},
        "fallback_010": {"available": True},
        "validator": {},
        "perspective": {},
        "tta": parse_tta(TTA_TXT),
    }

    # ---- (1) warp 插值 A/B：linear vs cubic（同为冻结后代码，仅插值不同）
    if lead_ids:
        mt = [i for i in lead_ids if lin[i].get("scope") == MAINLAND]

        def _ok(rows, i):
            return rows[i].get("pred") == rows[i].get("gt")

        warp: dict = {
            "available": True,
            "n_mainland": len(mt),
            "linear_whole": sum(1 for i in mt if _ok(lin, i)),
            "cubic_whole": sum(1 for i in mt if _ok(cub, i)),
            "by_cat": [], "correct_diff": [], "status_diff": [],
        }
        for cat in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
            cis = [i for i in mt if lin[i].get("cat") == cat]
            warp["by_cat"].append({"cat": cat, "n": len(cis),
                                   "linear_whole": sum(1 for i in cis if _ok(lin, i)),
                                   "cubic_whole": sum(1 for i in cis if _ok(cub, i))})
        for i in mt:
            a, b = _ok(lin, i), _ok(cub, i)
            if a != b:
                warp["correct_diff"].append({"id": i, "cat": lin[i].get("cat"), "gt": lin[i].get("gt"),
                                             "linear_pred": lin[i].get("pred"), "cubic_pred": cub[i].get("pred"),
                                             "winner": "linear" if a else "cubic"})
        for i in lead_ids:
            if lin[i].get("status") != cub[i].get("status"):
                warp["status_diff"].append({"id": i, "cat": lin[i].get("cat"), "gt": lin[i].get("gt"),
                                            "pred": lin[i].get("pred"), "linear_status": lin[i].get("status"),
                                            "cubic_status": cub[i].get("status")})
        out["warp_ab"] = warp

        # ---- (2) C2 双几何（rectprior 候选）：触发/选中/增益
        tr = [i for i in lead_ids if (lin[i].get("dual") or {}).get("triggered")]
        ch = [i for i in tr if lin[i]["dual"].get("chosen") == "rectprior"]

        def _okl(i):
            return lin[i].get("pred") == lin[i].get("gt")

        from collections import Counter as _C
        out["dual_geometry"] = {
            "available": True,
            "triggered": len(tr),
            "chosen_rectprior": len(ch),
            "triggered_by_cat": dict(_C(lin[i].get("cat") for i in tr)),
            "chosen_rectprior_by_cat": dict(_C(lin[i].get("cat") for i in ch)),
            "trigger_reasons": dict(_C(str(lin[i]["dual"].get("trigger")) for i in tr)),
            "triggered_mainland": sum(1 for i in tr if i in mt),
            "triggered_mainland_whole": sum(1 for i in tr if i in mt and _okl(i)),
            "chosen_rectprior_mainland": sum(1 for i in ch if i in mt),
            "chosen_rectprior_mainland_whole": sum(1 for i in ch if i in mt and _okl(i)),
            "chosen_examples": [{"id": i, "cat": lin[i].get("cat"), "gt": lin[i].get("gt"), "pred": lin[i].get("pred"),
                                 "base_conf": lin[i]["dual"].get("base_confidence"),
                                 "alt_conf": lin[i]["dual"].get("alt_confidence"), "ok": _okl(i)} for i in ch],
        }

    # ---- (3) 0.10 兜底：全 400 行中 detection_fallback=True 的行
    fb_ids = [i for i in ids if cur[i].get("detection_fallback") in ("1", 1, True, "True", "true")]
    fb_rows = []
    for i in fb_ids:
        fb_rows.append({
            "id": i, "cat": gm[i].get("cat_code"), "sub": gm[i].get("sub_name"),
            "gt": gm[i].get("plate_text_norm"), "pred": cur[i].get("pred_norm"),
            "baseline_status": base[i].get("status"), "final_status": cur[i].get("status"),
            "det_conf": _f(cur[i].get("detection_confidence")),
        })
    out["fallback_010"] = {
        "available": True,
        "n": len(fb_ids),
        "rows": fb_rows,
        "lead_eval_fallback_n": sum(1 for i in lead_ids if lin[i].get("fallback")),
        "failed_to_warning_by_cat": dict(_C(gm[i].get("cat_code") for i in ids if base[i].get("status") == "failed" and cur[i].get("status") == "warning")),
        "failed_to_success_by_cat": dict(_C(gm[i].get("cat_code") for i in ids if base[i].get("status") == "failed" and cur[i].get("status") == "success")),
    }

    # ---- (4) 校验器重分类：baseline→final 状态转移矩阵
    trans_all = _C((base[i].get("status"), cur[i].get("status")) for i in ids)
    trans_mt = _C((base[i].get("status"), cur[i].get("status")) for i in ids if gm[i].get("label_scope") == MAINLAND)
    trans_nm = _C((base[i].get("status"), cur[i].get("status")) for i in ids if gm[i].get("label_scope") != MAINLAND)

    def _tr(c):
        return {f"{a}->{b}": n for (a, b), n in sorted(c.items())}

    nm_success = [{"id": i, "cat": gm[i].get("cat_code"), "sub": gm[i].get("sub_name"), "scope": gm[i].get("label_scope"),
                   "gt": gm[i].get("plate_text_norm"), "pred": cur[i].get("pred_norm"), "gt_caveat": gm[i].get("gt_caveat")}
                  for i in ids if gm[i].get("label_scope") != MAINLAND and cur[i].get("status") == "success"]
    c7_like_b = [i for i in ids if gm[i].get("cat_code") == "C7" and _looks_mainland(base[i].get("pred_norm") or "")]
    c7_like_f = [i for i in ids if gm[i].get("cat_code") == "C7" and _looks_mainland(cur[i].get("pred_norm") or "")]
    changed = []
    for i in ids:
        a, b = base[i].get("status"), cur[i].get("status")
        if a != b:
            changed.append({"id": i, "cat": gm[i].get("cat_code"), "scope": gm[i].get("label_scope"),
                            "gt": gm[i].get("plate_text_norm"), "pred": cur[i].get("pred_norm"),
                            "baseline_status": a, "final_status": b})
    c1_warn = [{"id": i, "pred": cur[i].get("pred_norm"), "gt": gm[i].get("plate_text_norm"),
                "trust": _f(cur[i].get("trust_score")), "warnings": str(cur[i].get("warnings") or "")[:120]}
               for i in ids if gm[i].get("cat_code") == "C1" and cur[i].get("status") != "success"]
    out["validator"] = {
        "status_baseline": dict(_C(base[i].get("status") for i in ids)),
        "status_final": dict(_C(cur[i].get("status") for i in ids)),
        "transitions_all": _tr(trans_all),
        "transitions_mainland": _tr(trans_mt),
        "transitions_non_mainland": _tr(trans_nm),
        "non_mainland_success_baseline": sum(1 for i in ids if gm[i].get("label_scope") != MAINLAND and base[i].get("status") == "success"),
        "non_mainland_success_final": len(nm_success),
        "non_mainland_success_rows": nm_success,
        "c7_mainland_like_baseline": len(c7_like_b),
        "c7_mainland_like_final": len(c7_like_f),
        "c7_mainland_like_final_status": dict(_C(cur[i].get("status") for i in c7_like_f)),
        "c7_mainland_like_final_ids": c7_like_f,
        "p1_success": {"baseline": sum(1 for i in ids if gm[i].get("cat_code") == "P1" and base[i].get("status") == "success"),
                       "final": sum(1 for i in ids if gm[i].get("cat_code") == "P1" and cur[i].get("status") == "success")},
        "p2_success": {"baseline": sum(1 for i in ids if gm[i].get("cat_code") == "P2" and base[i].get("status") == "success"),
                       "final": sum(1 for i in ids if gm[i].get("cat_code") == "P2" and cur[i].get("status") == "success")},
        "c1_borderline_final": c1_warn,
        "changed_by_cat": {f"{a}->{b}": dict(_C(gm[i].get("cat_code") for i in changed if i["baseline_status"] == a and i["final_status"] == b)) for (a, b) in sorted(trans_all) if a != b},
        "changed_rows": changed,
    }

    # ---- (5) 透视/角点：rect_method 分布（baseline vs final，全 400 行）+ 关键样本
    method: dict = {"baseline": {}, "final": {}, "key_cases": [], "c2_method": {}}
    for tag, rows in (("baseline", base), ("final", cur)):
        d = defaultdict(lambda: _C())
        for i in ids:
            d[rows[i].get("cat_code")][rows[i].get("rect_method") or "None"] += 1
        method[tag] = {k: dict(v) for k, v in d.items()}
    for tag, rows in (("baseline", base), ("final", cur)):
        method["c2_method"][tag] = dict(_C(rows[i].get("rect_method") or "None" for i in ids if gm[i].get("cat_code") == "C2"))
    for i in ATTR_TAIL_CASES:
        if i not in gm or i not in base or i not in cur:
            continue
        method["key_cases"].append({
            "id": i, "cat": gm[i].get("cat_code"), "gt": gm[i].get("plate_text_norm"),
            "baseline": {"pred": base[i].get("pred_norm"), "status": base[i].get("status"),
                         "rect_method": base[i].get("rect_method"), "rect_warnings": str(base[i].get("rect_warnings") or "")[:100]},
            "final": {"pred": cur[i].get("pred_norm"), "status": cur[i].get("status"),
                      "rect_method": cur[i].get("rect_method"), "rect_warnings": str(cur[i].get("rect_warnings") or "")[:100]},
        })
    if bench:
        tags = sorted(bench.keys())
        method["bench_perspective_ms"] = {t: {sid: (bench[t].get("gpu", {}).get(sid) or {}).get("perspective") for sid in ("v001", "p001", "p031")} for t in tags}
    out["perspective"] = method

    # ---- (6) 与 lead 独立评测（dev 210）逐行交叉核对
    cross: dict = {"available": False}
    if lead_ids:
        whole_mis, status_diff = [], []
        for i in lead_ids:
            li = lin[i]
            if gm[i].get("label_scope") == MAINLAND and ((li.get("pred") == li.get("gt")) != bool(cur[i].get("whole_match"))):
                whole_mis.append({"id": i, "lead_pred": li.get("pred"), "master_pred": cur[i].get("pred_norm"), "gt": gm[i].get("plate_text_norm")})
            if li.get("status") != cur[i].get("status"):
                status_diff.append({"id": i, "cat": gm[i].get("cat_code"), "lead_status": li.get("status"), "master_status": cur[i].get("status"),
                                    "lead_warnings": li.get("warnings"), "master_warnings": cur[i].get("warnings")})
        cross = {
            "available": True, "n_lead": len(lead_ids),
            "whole_mismatch": whole_mis, "status_diff": status_diff,
            "fallback_lead": sum(1 for i in lead_ids if lin[i].get("fallback")),
            "fallback_master": sum(1 for i in lead_ids if cur[i].get("detection_fallback") in ("1", 1, True, "True", "true")),
            "note": "lead_eval_linear.json 由 tools/tmp/eval_now.py 产出，调用 recognize_vehicle 时未传 region_hint；master 按评测协议传 GT/来源 hint（foreign_reference→foreign）。因此 C7 非大陆行地区判定不同：v260（AMVD 误标中国绿牌 鄂AD00008）在 lead 评测中按大陆判定为 success，在 master 中按 foreign 地区报'字符集外/非法字符：鄂'为 warning；其余 209 行状态、整牌、字符完全一致。",
        }
    out["cross_check"] = cross
    return out


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-json", default=str(BASE_JSON))
    ap.add_argument("--final-json", default=str(FINAL_JSON))
    ap.add_argument("--baseline-exp", default=str(BASE_EXP))
    ap.add_argument("--final-exp", default=str(FINAL_EXP))
    ap.add_argument("--baseline-diag", default=str(BASE_DIAG))
    ap.add_argument("--final-diag", default=str(FINAL_DIAG))
    ap.add_argument("--out", default=str(OUT_MD))
    ap.add_argument("--json-out", default=str(OUT_JSON))
    args = ap.parse_args()

    base_js = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
    final_js = json.loads(Path(args.final_json).read_text(encoding="utf-8"))
    gt = E.load_gt()
    gm = {r["id"]: r for r in gt}
    base = load_per_sample(Path(args.baseline_exp))
    cur = load_per_sample(Path(args.final_exp))
    missing_final = [r["id"] for r in gt if r["id"] not in cur]
    if missing_final:
        raise SystemExit(f"final 缺少 {len(missing_final)} 行（如 {missing_final[:5]}）；请先完成重跑（master + exp12 pass1）。")
    ids = [r["id"] for r in gt]
    base_ids = [i for i in ids if i in base]
    if len(base_ids) != 400:
        raise SystemExit(f"baseline 仅 {len(base_ids)} 行，需 400 行。")

    gen_base = base_js.get("generated_at")
    gen_final = (final_js.get("overall") or {}).get("generated_at") or final_js.get("generated_at")
    meta_note = final_js.get("generated_at") or gen_final

    res: dict = {
        "generated_at": E.now_str(),
        "baseline_generated_at": gen_base,
        "final_generated_at": final_js.get("generated_at") or gen_final,
        "baseline_json": str(Path(args.baseline_json).resolve().relative_to(ROOT)),
        "final_json": str(Path(args.final_json).resolve().relative_to(ROOT)),
        "protocol": {
            "per_sample": "FINAL 400 行 = master 370 + exp12 pass1 blind 30；整牌/字符仅 mainland_truth；failed 计错；字符 micro=1-Σedit/Σlen(gt)",
            "by_subset": "按 (cat_code, sub_name) 归组",
            "fake_pass_mainland": "label_scope=mainland_truth 且 status=success 且整牌错（应被复核/降级）",
            "non_mainland_success": "label_scope≠mainland_truth 且 status=success（校验门控后非大陆行不应为 success）",
            "c7_mainland_like_pred": "C7 非大陆行 pred_norm 形如大陆牌（省简称+6/7 位），即'把外国/港澳牌当大陆牌输出'的候选",
        },
        "failures": {},
        "key_cases": [],
        "by_subset": [],
        "exp_groups": [],
        "diag": {"baseline": diag_summary(Path(args.baseline_diag)), "final": diag_summary(Path(args.final_diag))},
        "perf": {},
    }

    # 4. 失败/假通过集合
    cls_b = classify(gt, base, base)
    cls_f = classify(gt, cur, base)
    fail = {
        "baseline": {k: (v if k in ("by_cat_failed", "by_cat_misrec") else len(v)) for k, v in cls_b.items()},
        "final": {k: (v if k in ("by_cat_failed", "by_cat_misrec") else len(v)) for k, v in cls_f.items()},
        "baseline_lists": {k: v for k, v in cls_b.items() if k not in ("by_cat_failed", "by_cat_misrec")},
        "final_lists": {k: v for k, v in cls_f.items() if k not in ("by_cat_failed", "by_cat_misrec")},
        "new_failed_ids": [i for i in cls_f["failed"] if i not in set(cls_b["failed"])],
        "resolved_failed_ids": [i for i in cls_b["failed"] if i not in set(cls_f["failed"])],
        "new_misrec_ids": [i for i in cls_f["mainland_misrecognized"] if i not in set(cls_b["mainland_misrecognized"])],
        "resolved_misrec_ids": [i for i in cls_b["mainland_misrecognized"] if i not in set(cls_f["mainland_misrecognized"])],
    }
    res["failures"] = fail

    # 关键样本
    for sid in KEY_CASES:
        if sid in gm and sid in cur and sid in base:
            res["key_cases"].append(case_row(gm, base, cur, sid))

    # 3. 逐子集（全部 400 行）
    by_sub: dict[str, dict] = {}
    for r in gt:
        k = group_key(r)
        by_sub.setdefault(k, {"ids": [], "blind": 0})
        by_sub[k]["ids"].append(r["id"])
        if r["eval_split"] == "blind":
            by_sub[k]["blind"] += 1
    order = {k: i for i, k in enumerate(SUBSET_ORDER + ["C2", "C3", "C4"])}
    subset_rows = []
    for k in sorted(by_sub, key=lambda x: (order.get(x, 99), x)):
        sub_ids = by_sub[k]["ids"]
        b = agg_rows([base[i] for i in sub_ids])
        f = agg_rows([cur[i] for i in sub_ids])
        subset_rows.append({
            "subset": k, "n": len(sub_ids), "n_mainland": b["n_mainland"], "n_blind": by_sub[k]["blind"],
            "baseline": b, "final": f,
            "delta_whole_pp": (None if b["whole_acc"] is None or f["whole_acc"] is None else 100 * (f["whole_acc"] - b["whole_acc"])),
            "delta_char_pp": (None if b["char_acc"] is None or f["char_acc"] is None else 100 * (f["char_acc"] - b["char_acc"])),
        })
    res["by_subset"] = subset_rows

    # 2. 核心实验分组（与 exp01–exp12 对应）
    def ids_where(pred):
        return [r["id"] for r in gt if pred(r)]

    groups = [
        ("exp01 C1 正常光照车辆", ids_where(lambda r: r["cat_code"] == "C1")),
        ("exp01 P1 蓝牌裁剪", ids_where(lambda r: r["cat_code"] == "P1")),
        ("exp01 C1+P1 合并", ids_where(lambda r: r["cat_code"] in ("C1", "P1"))),
        ("exp02 C3 CCPD-DB 夜间（可评）", ids_where(lambda r: group_key(r) == "C3 CCPD-DB")),
        ("exp02 C3 adverse Night（无真值）", ids_where(lambda r: group_key(r) == "C3 adverse Night")),
        ("exp02 C3 澳门夜间雨街", ids_where(lambda r: group_key(r) == "C3 澳门夜间雨街")),
        ("exp04 C2 Rotate 旋转", ids_where(lambda r: group_key(r) == "C2 Rotate")),
        ("exp04 C2 Tilt 倾斜", ids_where(lambda r: group_key(r) == "C2 Tilt")),
        ("exp04 C2 合并", ids_where(lambda r: r["cat_code"] == "C2")),
        ("exp05 C5 Blur 模糊", ids_where(lambda r: group_key(r) == "C5 Blur")),
        ("exp05 C5 FN 远距小牌", ids_where(lambda r: group_key(r) == "C5 FN")),
        ("exp05 C5 合并", ids_where(lambda r: r["cat_code"] == "C5")),
        ("exp06 C6 反光/遮挡", ids_where(lambda r: r["cat_code"] == "C6")),
        ("exp07 P2 绿牌 8 位", ids_where(lambda r: r["cat_code"] == "P2")),
        ("exp08 P3 港澳裁剪", ids_where(lambda r: r["cat_code"] == "P3")),
        ("exp08 C7 港澳", ids_where(lambda r: group_key(r) in ("C7 澳门车辆", "C7 香港街景"))),
        ("exp08 港澳合并", ids_where(lambda r: r["cat_code"] == "P3" or group_key(r) in ("C7 澳门车辆", "C7 香港街景"))),
        ("exp09 P4 外国裁剪", ids_where(lambda r: r["cat_code"] == "P4")),
        ("exp09 C7 外国 AMVD", ids_where(lambda r: group_key(r) == "C7 外国 AMVD")),
        ("exp09 外国合并", ids_where(lambda r: r["cat_code"] == "P4" or group_key(r) == "C7 外国 AMVD")),
        ("exp10/11 dev 280 全量（整牌口径=大陆 175）", ids_where(lambda r: r["eval_split"] == "dev")),
        ("exp12 全量 400（含盲测）", ids),
        ("exp12 大陆 250", ids_where(lambda r: r["label_scope"] == MAINLAND)),
        ("blind 30（P1 9/P2 6/P3 6/P4 6/P5 3）", ids_where(lambda r: r["eval_split"] == "blind")),
        ("blind 30 可评 18（mainland_truth）", ids_where(lambda r: r["eval_split"] == "blind" and r["label_scope"] == MAINLAND)),
    ]
    for label, gids in groups:
        b = agg_rows([base[i] for i in gids])
        f = agg_rows([cur[i] for i in gids])
        res["exp_groups"].append({
            "group": label, "n": len(gids),
            "baseline": b, "final": f,
            "delta_whole_pp": (None if b["whole_acc"] is None or f["whole_acc"] is None else 100 * (f["whole_acc"] - b["whole_acc"])),
            "delta_char_pp": (None if b["char_acc"] is None or f["char_acc"] is None else 100 * (f["char_acc"] - b["char_acc"])),
        })

    # exp10（3 模式）与 exp11 直接取 JSON
    def exp10_block(js):
        e = (js.get("experiments") or {}).get("exp10") or {}
        out = {}
        for m in ("none", "adaptive", "legacy_fixed"):
            mv = (e.get("modes") or {}).get(m) or {}
            rec = mv.get("recognition_mainland") or {}
            out[m] = {
                "n_mainland": mv.get("n_mainland"),
                "whole": rec.get("whole"),
                "char": rec.get("char"),
                "status": (mv.get("status") or {}).get("status"),
                "total_mean": ((mv.get("timing") or {}).get("total_ms") or {}).get("mean"),
                "wall_mean": ((mv.get("timing") or {}).get("wall_ms") or {}).get("mean"),
            }
        out["paired"] = {k: {kk: vv for kk, vv in v.items() if kk in ("both_correct", "a_only_correct", "b_only_correct", "neither_correct", "mcnemar_exact_p")}
                         for k, v in (e.get("paired_mainland_175") or {}).items()}
        return out
    res["perf"]["exp10"] = {"baseline": exp10_block(base_js), "final": exp10_block(final_js)}
    res["perf"]["exp11"] = {"baseline": exp11_block(base_js), "final": exp11_block(final_js)}

    # benchmark
    bench = bench_runs()
    old_same = old_exp11_same()
    res["perf"]["benchmark"] = {
        "available": bool(bench),
        "tags": sorted(bench.keys()),
        "sample_ids": ["v001", "p001", "p031"],
        "runs": bench,
        "old_exp11_same_samples": {
            dev: {sid: {st: ((sv.get("stages") or sv).get(st) or {}).get("mean_ms")
                        if isinstance((sv.get("stages") or sv).get(st), dict) else (sv.get("stages") or sv).get(st)
                        for st in ("wall", "total_inference", "detection", "perspective", "recognition", "quality_total")}
                  for sid, sv in samples.items()}
            for dev, samples in old_same.items()
        },
    }
    # exp12 稳定性摘要
    def exp12_block(js):
        e = (js.get("experiments") or {}).get("exp12") or {}
        p1 = e.get("pass1") or {}
        p2 = e.get("pass2") or {}
        return {
            "p1_mean_wall": ((p1.get("timing") or {}).get("wall_ms") or {}).get("mean"),
            "p2_mean_wall": ((p2.get("timing") or {}).get("wall_ms") or {}).get("mean"),
            "p1_whole": (p1.get("recognition_mainland_250") or {}).get("whole"),
            "p1_status": (p1.get("status") or {}).get("status"),
            "consistency": {k: v for k, v in (e.get("consistency_pass1_pass2") or {}).items()
                            if k in ("n", "pred_identical", "status_identical", "whole_identical", "bbox_max_abs_diff", "conf_mean_abs_diff")},
            "memory": {k: v for k, v in (e.get("memory") or {}).items() if k in ("available", "metric", "baseline", "peak")},
        }
    res["perf"]["exp12"] = {"baseline": exp12_block(base_js), "final": exp12_block(final_js)}

    # 优化措施逐项归因（warp A/B、双几何、0.10 兜底、校验器、透视、TTA）
    res["attribution"] = build_attribution(base, cur, gt, bench)

    # ------------------------------------------------------------------
    # 写 Markdown
    # ------------------------------------------------------------------
    L: list[str] = []
    A = L.append

    def md_table(headers, rows):
        A("| " + " | ".join(headers) + " |")
        A("| " + " | ".join("---" for _ in headers) + " |")
        for r in rows:
            A("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
        A("")

    A("# 优化前后对比（baseline_v1 → 优化后重跑）")
    A("")
    A(f"- **基线**：`{res['baseline_json']}`（generated_at {res['baseline_generated_at']}；C2 角点排序修复前、校验门控/性能优化前）。")
    A(f"- **优化后**：`{res['final_json']}`（generated_at {res['final_generated_at']}；C2 角点排序修复 + 校验门控 + 透视 ROI + cv2 线程 8 + half FP16 + 检测 fast path 等）。")
    A(f"- **本文件生成**：{res['generated_at']}；脚本 `scripts/experiments/before_after_optimization.py`。")
    A("- **口径**：整牌/字符仅 `label_scope=mainland_truth`；failed 计错不剔除；字符 micro = 1 − Σedit/Σlen(gt)；逐子集为 FINAL 400 行（master 370 + exp12 pass1 blind 30）。"
      "Δ 为「优化后 − 基线」，单位百分点（pp）或 ms。")
    A("")

    # ---- 1. 核心指标
    A("## 1. 核心指标前后对比（exp01–exp09 / exp10 / exp11 / exp12 / blind）")
    A("")
    A("数据来源：exp01–exp09、exp12、blind 由 per_sample 逐行重算（与 `experiment_results.json` 同口径）；exp10/exp11 取 JSON（见 §5）。")
    A("")
    rows = []
    for g in res["exp_groups"]:
        b, f = g["baseline"], g["final"]
        rows.append([g["group"], g["n"],
                     whole_txt(b), whole_txt(f),
                     (f"{g['delta_whole_pp']:+.1f}pp" if g["delta_whole_pp"] is not None else "—"),
                     char_txt(b), char_txt(f),
                     st_txt(b["status"]), st_txt(f["status"]),
                     (f"{b['total_mean']:.0f}" if b["total_mean"] is not None else "—"),
                     (f"{f['total_mean']:.0f}" if f["total_mean"] is not None else "—")])
    md_table(["实验/子集", "n", "旧整牌", "新整牌", "Δ整牌", "旧字符", "新字符", "旧状态 s/w/f/e", "新状态 s/w/f/e", "旧 total 均值 ms", "新 total 均值 ms"], rows)
    A("注：exp02 的 CCPD-DB 与 exp05 的 C5 为可评大陆行；C3 adverse/Macau、C4、C7 无整牌真值；`—` 表示无真值或未运行。"
      "`total ms` 为 pipeline 内部 stage 之和（不含 IO/质控）；与旧版同口径，但新版透视 ROI/线程/FP16/fast path 后显著下降（详见 §5）。")
    A("")

    # ---- 2. 逐子集
    A("## 2. 逐子集前后对比（按 cat_code + sub_name；含盲测）")
    A("")
    rows = []
    for s in res["by_subset"]:
        b, f = s["baseline"], s["final"]
        rows.append([s["subset"], s["n"], s["n_blind"],
                     whole_txt(b), whole_txt(f),
                     (f"{s['delta_whole_pp']:+.1f}pp" if s["delta_whole_pp"] is not None else "—"),
                     char_txt(b), char_txt(f),
                     st_txt(b["status"]), st_txt(f["status"]),
                     (f"{b['wall_mean']:.0f}" if b["wall_mean"] is not None else "—"),
                     (f"{f['wall_mean']:.0f}" if f["wall_mean"] is not None else "—")])
    md_table(["子集", "n", "盲测", "旧整牌", "新整牌", "Δ整牌", "旧字符", "新字符", "旧状态", "新状态", "旧 wall ms", "新 wall ms"], rows)
    A("")

    # ---- 3. 失败 / 假通过
    A("## 3. 失败、假通过与关键样本")
    A("")
    fb, ff = fail["baseline"], fail["final"]
    rows = []
    for label, key in (("failed 行数", "failed"), ("大陆误识行数（mainland_misrecognized）", "mainland_misrecognized"),
                       ("参考不一致行数（hk_macau_truth + foreign_reference，参考一致率口径）", "reference_mismatch"),
                       ("大陆假通过（success 且整牌错）", "fake_pass_mainland"),
                       ("非大陆 success 行数（门控后应为 0）", "non_mainland_success"),
                       ("C7 预测为大陆牌格式行数", "c7_mainland_like_pred")):
        rows.append([label, fb[key], ff[key]])
    md_table(["指标", "基线", "优化后"], rows)
    A("**按子类：failed 行数（旧 → 新）**")
    A("")
    allcats = sorted(set(fb["by_cat_failed"]) | set(ff["by_cat_failed"]))
    md_table(["子集", "旧 failed", "新 failed"], [[c, fb["by_cat_failed"].get(c, 0), ff["by_cat_failed"].get(c, 0)] for c in allcats])
    A("**按子类：大陆误识行数（旧 → 新）**")
    A("")
    allcats = sorted(set(fb["by_cat_misrec"]) | set(ff["by_cat_misrec"]))
    md_table(["子集", "旧误识", "新误识"], [[c, fb["by_cat_misrec"].get(c, 0), ff["by_cat_misrec"].get(c, 0)] for c in allcats])
    A("**假通过（大陆，success 且整牌错）**")
    A("")
    A(f"- 基线：`{fail['baseline_lists']['fake_pass_mainland']}`")
    A(f"- 优化后：`{fail['final_lists']['fake_pass_mainland']}`")
    A(f"- 非大陆 success 行：基线 `{fail['baseline_lists']['non_mainland_success']}` → 优化后 `{fail['final_lists']['non_mainland_success']}`")
    A(f"- C7 大陆牌格式预测：基线 `{fail['baseline_lists']['c7_mainland_like_pred']}` → 优化后 `{fail['final_lists']['c7_mainland_like_pred']}`")
    A(f"- 新失败（优化后 failed 而基线非 failed）：`{fail['new_failed_ids']}`")
    A(f"- 已修复失败（基线 failed 而优化后非 failed）：`{fail['resolved_failed_ids']}`")
    A(f"- 新增大陆误识：`{fail['new_misrec_ids']}`；修复误识（基线误识而优化后整牌对）：`{fail['resolved_misrec_ids']}`")
    A("")
    A("**关键样本（旧 → 新）**")
    A("")
    rows = []
    for c in res["key_cases"]:
        rows.append([c["id"], c["cat"], c["label_scope"], c["gt_ref"],
                     f'{c["old_status"]} / {c["old_pred"] or "∅"}', f'{c["new_status"]} / {c["new_pred"] or "∅"}',
                     f'{c["old_region"] or "∅"}{" (待扩展)" if c["old_pending"] == "1" else ""}',
                     f'{c["new_region"] or "∅"}{" (待扩展)" if c["new_pending"] == "1" else ""}',
                     (c["old_error"] or c["old_issues"] or "—"), (c["new_error"] or c["new_issues"] or "—")])
    md_table(["id", "类别", "label_scope", "真值/参考", "旧 status/pred", "新 status/pred", "旧地区", "新地区", "旧 error/issue", "新 error/issue"], rows)
    A("")
    A("**优化后 failed 清单（按子类）**")
    A("")
    fail_ids = fail["final_lists"]["failed"]
    bycat_ids: dict[str, list[str]] = defaultdict(list)
    for i in fail_ids:
        bycat_ids[group_key(gm[i])].append(i)
    for k in sorted(bycat_ids):
        A(f"- {k}（{len(bycat_ids[k])}）：`{bycat_ids[k]}`")
    A("")
    A("**优化后大陆误识清单（按子类）**")
    A("")
    mis_ids = fail["final_lists"]["mainland_misrecognized"]
    bycat_ids = defaultdict(list)
    for i in mis_ids:
        bycat_ids[group_key(gm[i])].append(i)
    for k in sorted(bycat_ids):
        A(f"- {k}（{len(bycat_ids[k])}）：`{bycat_ids[k]}`")
    A("")

    # ---- 4. 检测/角点诊断
    A("## 4. C2/C3/C4 检测与角点诊断（最终口径）")
    A("")
    db, df = res["diag"]["baseline"], res["diag"]["final"]
    A(f"- 基线诊断：`results/reports/baseline_v1/detection_diag_c2_c3_c4.json`（{db.get('generated_at', '未找到')}；优化前）。")
    A(f"- 优化后诊断：`results/reports/detection_diag_c2_c3_c4.json`（{df.get('generated_at', '未找到')}；{'已重跑' if df.get('available') and df.get('generated_at') != db.get('generated_at') else '未重跑/与基线相同'}）。")
    A("")
    A("**检测配置矩阵（命中 = top1 IoU≥0.5；C4 无 GT bbox，仅'检出/28'；角点误差 = keypoints 与 GT bbox 角点均值 px）**")
    A("")
    if db.get("available"):
        cfg_rows, _ = diag_tables(db)
        if cfg_rows:
            A("基线（优化前）：")
            A("")
            md_table(["配置 (imgsz/conf)", "C2（Rotate+Tilt）", "C3（Night+澳门）", "C4（雨雾，无 GT）"], cfg_rows)
    cfg_final, _ = diag_tables(df) if df.get("available") else ([], [])
    if cfg_final:
        A("优化后：")
        A("")
        md_table(["配置 (imgsz/conf)", "C2（Rotate+Tilt）", "C3（Night+澳门）", "C4（雨雾，无 GT）"], cfg_final)
    if db.get("available"):
        _, fb_rows = diag_tables(db)
        if fb_rows:
            A("**兜底策略（基线）**")
            A("")
            md_table(["策略", "C2", "C3", "C4", "二次触发"], fb_rows)
    _, ff_rows = diag_tables(df) if df.get("available") else ([], [])
    if ff_rows:
        A("**兜底策略（优化后）**")
        A("")
        md_table(["策略", "C2", "C3", "C4", "二次触发"], ff_rows)
    if df.get("key_findings"):
        A("**优化后诊断结论（`key_findings`，原文）**")
        A("")
        for k in df["key_findings"]:
            A(f"- {k}")
        A("")
    A("注：诊断脚本 `scripts/experiments/build_det_diag.py` 单独调用 detector（不含透视/识别/校验），仅用于定位检测/角点瓶颈；最终指标以 §1–§2 的完整 pipeline 结果为准。")
    A("")

    # ---- 4.5 优化措施逐项归因
    A("## 4.5 优化措施逐项归因（warp 插值 A/B、C2 双几何、0.10 兜底、校验器重分类、透视、TTA）")
    A("")
    at = res["attribution"]
    A("数据来源：`results/reports/lead_eval_linear.json` / `lead_eval_cubic_ab.json`（lead 的 dev 210 逐行评测，冻结代码 + `tools/tmp/eval_now.py`）、`tools/tmp/tta_final_eval.txt`（TTA 候选规则 A/B/C）与本脚本的 400 行逐行记录；全 400 行用 master+exp12 pass1，dev 210 与 master 的交叉核对见 §4.5.6 末。")
    A("")

    w = at["warp_ab"]
    if w.get("available"):
        A("### 4.5.1 warp 插值 A/B（linear 保留 vs cubic；均为冻结后代码，仅插值不同）")
        A("")
        A(f"- **整牌（mainland_truth dev {w['n_mainland']}）**：linear **{w['linear_whole']}/{w['n_mainland']}** vs cubic **{w['cubic_whole']}/{w['n_mainland']}**（差 {w['linear_whole']-w['cubic_whole']:+d} 行）。")
        A("")
        md_table(["类别", "n(可评)", "linear 整牌", "cubic 整牌", "Δ(linear−cubic)"],
                 [[c["cat"], c["n"], f"{c['linear_whole']}/{c['n']}" if c["n"] else "—", f"{c['cubic_whole']}/{c['n']}" if c["n"] else "—",
                   f"{c['linear_whole']-c['cubic_whole']:+d}" if c["n"] else "—"] for c in w["by_cat"]])
        if w["correct_diff"]:
            A("整牌对错不同的行：")
            A("")
            md_table(["id", "类", "GT", "linear pred", "cubic pred", "胜出"],
                     [[d["id"], d["cat"], d["gt"], d["linear_pred"], d["cubic_pred"], d["winner"]] for d in w["correct_diff"]])
        if w["status_diff"]:
            A("状态不同的行（预测文本相同，仅 warning/success 边界不同）：")
            A("")
            md_table(["id", "类", "GT", "pred", "linear 状态", "cubic 状态"],
                     [[d["id"], d["cat"], d["gt"], d["pred"], d["linear_status"], d["cubic_status"]] for d in w["status_diff"]])
        A("- **结论**：保留 **linear** 插值。整牌比 cubic 多 3 行（C2 +1、C3 +2），且 3 张 C1 borderline 图在 linear 下为 warning（cubic 变 success，属边界放松）；cubic 无整牌增益。")
        A("")

    dg = at["dual_geometry"]
    if dg.get("available"):
        A("### 4.5.2 C2 倾斜双几何（触发式 rectprior 候选）")
        A("")
        tr_txt = "、".join(f"{k} {v}" for k, v in sorted(dg["triggered_by_cat"].items(), key=lambda x: -x[1]))
        ch_txt = "、".join(f"{k} {v}" for k, v in sorted(dg["chosen_rectprior_by_cat"].items(), key=lambda x: -x[1]))
        A(f"- **触发 {dg['triggered']}/210**（{tr_txt}）；触发原因：{dg['trigger_reasons']}。**选中 rectprior {dg['chosen_rectprior']}** 行（{ch_txt}）。")
        A(f"- 触发行中可评大陆 {dg['triggered_mainland']} 行、整牌正确 {dg['triggered_mainland_whole']}；选中 rectprior 的可评大陆 {dg['chosen_rectprior_mainland']} 行中整牌正确 {dg['chosen_rectprior_mainland_whole']}。")
        A("")
        if dg["chosen_examples"]:
            md_table(["id", "类", "GT", "pred", "base 置信度", "rectprior 置信度", "整牌"],
                     [[e["id"], e["cat"], e["gt"], e["pred"],
                       f"{e['base_conf']:.3f}" if e["base_conf"] is not None else "—",
                       f"{e['alt_conf']:.3f}" if e["alt_conf"] is not None else "—", "✓" if e["ok"] else "✗"] for e in dg["chosen_examples"]])
        A("- 前置实验（`tools/tmp/exp_c2_dual3.log`，49 行子集 = C2 35 + C3 14）：`base` C2 23/35 → `base|rp` **C2 27/35（+4）**；冻结实现取「触发时跑 rectprior 候选，置信度更高才采用」；触发会额外增加透视/增强/识别耗时，故只在倾斜触发条件下启用。")
        A("- 归因说明：C2 的最终提升来自 **角点排序修复 + 双几何候选 + TTA/raw_bgr + 校验器** 共同作用；上表为双几何在冻结代码下的实际触发/采用统计。")
        A("")

    fb010 = at["fallback_010"]
    A("### 4.5.3 检测 0.10 兜底（640 常规阈值无检出时复用同一预测以 0.10 再解码）")
    A("")
    A(f"- 全 400 行中 `detection_fallback=True` 共 **{fb010['n']}** 行（lead dev 210 交叉核对 {fb010['lead_eval_fallback_n']} 行）。")
    A("")
    if fb010["rows"]:
        md_table(["id", "类", "子类", "GT", "pred", "基线状态", "优化后状态", "det conf"],
                 [[r["id"], r["cat"], r["sub"], r["gt"], r["pred"], r["baseline_status"], r["final_status"],
                   f"{r['det_conf']:.3f}" if r["det_conf"] else "—"] for r in fb010["rows"]])
    A(f"- 基线 failed → 优化后 warning 的类别分布（检测改进 + 兜底共同作用）：{fb010['failed_to_warning_by_cat']}；failed → success：{fb010['failed_to_success_by_cat']}。")
    A("- 配合 §4 诊断：640/0.25 下 C4 检出约 4/28、C3 18/28、C7 19/35；0.10 兜底把无检出但低 conf 的 C3/C4/C7 行从 failed 拉回 warning（不改变'无真值'口径，仅改善可用性与复核提示）。")
    A("")

    va = at["validator"]

    def _st(d):
        d = d or {}
        return f"s/w/f/e = {d.get('success', 0)}/{d.get('warning', 0)}/{d.get('failed', 0)}/{d.get('error', 0)}"

    A("### 4.5.4 校验器重分类（success / warning / failed 迁移）")
    A("")
    A(f"- 全 400 行：基线 {_st(va['status_baseline'])} → 优化后 {_st(va['status_final'])}。")
    trans_txt = "；".join(f"{k} {v} 行" for k, v in va["transitions_all"].items() if k.split("->")[0] != k.split("->")[1])
    A(f"- 状态迁移（全 400 行）：{trans_txt or '无'}。")
    A("- **迁移明细（按类）**：")
    for k, cats in va["changed_by_cat"].items():
        n = va["transitions_all"].get(k, 0)
        A(f"  - {k}（{n} 行）：" + "、".join(f"{c} {m}" for c, m in sorted(cats.items(), key=lambda x: -x[1])))
    A(f"- **C7 大陆样预测**（把港澳/外国牌输出成大陆牌形态）：基线 {va['c7_mainland_like_baseline']} 行 → 优化后 {va['c7_mainland_like_final']} 行，优化后状态分布 {va['c7_mainland_like_final_status']}（门控后不再 success）。")
    A(f"- **P1 蓝牌裁剪 success**：{va['p1_success']['baseline']} → {va['p1_success']['final']}；**P2 绿牌 8 位 success**：{va['p2_success']['baseline']} → {va['p2_success']['final']}（8 位仅绿色新能源牌接受、且需绿牌颜色证据；其余 8 位降为 warning）。")
    A(f"- **非大陆 success**：基线 {va['non_mainland_success_baseline']} → 优化后 {va['non_mainland_success_final']}。")
    for r in va["non_mainland_success_rows"]:
        A(f"  - 例外说明：{r['id']}（{r['cat']} / {r['sub']}，scope={r['scope']}）：pred={r['pred']}，GT 参考={r['gt']}，note={r['gt_caveat']}。该图为 AMVD 中误标的中国绿牌（实际 闽A·D00008），校验器按绿牌新能源接受；其余非大陆行均为 warning/failed（地区'待扩展'阻断 success，但不阻断识别展示）。")
    if va["c1_borderline_final"]:
        A("- **C1 borderline warning**（整牌正确但未达 success 门槛）：")
        for c in va["c1_borderline_final"]:
            A(f"  - {c['id']}：pred={c['pred']}（GT {c['gt']}），trust={c['trust']:.3f}，warn=「{c['warnings']}」")
    A("")

    pe = at["perspective"]

    def _fm(d):
        return "、".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda x: -x[1]))

    A("### 4.5.5 透视/角点（rect_method 分布 + 关键样本）")
    A("")
    cats_pe = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "P1", "P2", "P3", "P4", "P5"]
    md_table(["类别", "基线 rect_method", "优化后 rect_method"],
             [[c, _fm((pe["baseline"].get(c) or {})), _fm((pe["final"].get(c) or {}))] for c in cats_pe if (pe["baseline"].get(c) or pe["final"].get(c))])
    b_c2, f_c2 = pe["c2_method"]["baseline"], pe["c2_method"]["final"]
    A(f"- **C2 合计**：基线 {_fm(b_c2)} → 优化后 {_fm(f_c2)}。bbox_fallback {b_c2.get('bbox_fallback', 0)} → {f_c2.get('bbox_fallback', 0)}；failed {b_c2.get('failed', 0)} → {f_c2.get('failed', 0)}；keypoints {b_c2.get('keypoints', 0)} → {f_c2.get('keypoints', 0)}。")
    A("")
    if pe["key_cases"]:
        md_table(["id", "类", "GT", "基线 pred / 状态 / rect", "优化后 pred / 状态 / rect"],
                 [[k["id"], k["cat"], k["gt"],
                   f"{k['baseline']['pred']} / {k['baseline']['status']} / {k['baseline']['rect_method']}",
                   f"{k['final']['pred']} / {k['final']['status']} / {k['final']['rect_method']}"] for k in pe["key_cases"]])
    bp = pe.get("bench_perspective_ms") or {}
    if bp:
        A("- 透视阶段均值（benchmark，v001，GPU，ms）：" + "；".join(f"{t} = {bp[t].get('v001') if bp[t].get('v001') is not None else float('nan'):.2f}" for t in sorted(bp)) + "（p001/p031 为裁剪直通，透视≈0）。")
    A("- 相关源码改动（见 `src/perspective.py` / `src/pipeline.py` 与 lead 说明）：`sort_corners` 角点排序修复（修正顺时针起点与上/下边判定，解决旋转/倾斜图角点错位）、ROI 线性 warp（先按 bbox 抠 ROI 再透视，减少整图 warp 开销）、单次空白检测（避免重复判断/重复 warp）；v299/v051/v079 等基础线 rect failed 或 bbox_fallback 的样本在优化后恢复 keypoints。")
    A("")

    tta = at["tta"]
    if tta.get("available"):
        A("### 4.5.6 识别 TTA（raw_bgr 候选 + gamma 1.5，margin 0.02）")
        A("")
        A("- 实测来源 `tools/tmp/tta_final_eval.txt`：dev 车辆大陆可评且成功切出车牌图的 129 张（saved-jpeg 重解码，与批次原值可能 ±1 行）。规则：A=crop+gamma(rect)；B=crop+d(rect) 取最大置信；C=crop+d+g。")
        A("")
        rows = []
        for k in ("A", "B", "C"):
            r = tta["rules"].get(k)
            if not r:
                continue
            rows.append([k, f"{r['whole'][0]}/{r['whole'][1]}", f"{r['char'][0]}/{r['char'][1]}", f"+{r['gain_n']}", f"-{r['loss_n']}", "、".join(r["gain"]) or "—"])
        md_table(["规则", "整牌", "字符", "增益行", "损失行", "增益样本"], rows)
        gain_c = (tta["rules"].get("C") or {}).get("gain") or []
        gc = defaultdict(list)
        for g in gain_c:
            gid = g.split("_")[0]
            gc[(gm.get(gid) or {}).get("cat_code") or "?"].append(gid)
        A("- 规则 C 增益样本按类：" + "；".join(f"{k} {v}" for k, v in gc.items()) + "。")
        if tta.get("crop_base") and tta.get("plates_tta_a"):
            A(f"- 裁剪图（P1/P2/P5 共 {tta.get('plates_n')} 张；直通模式 raw_bgr==plate → 不启用 TTA）：base {tta['crop_base']['whole'][0]}/{tta['crop_base']['whole'][1]} vs TTA A {tta['plates_tta_a']['whole'][0]}/{tta['plates_tta_a']['whole'][1]}，损失 {tta.get('plates_losses')}（p046 为 8 位绿牌）；故直通路径不启用 TTA。")
        tm = tta.get("timing_ms") or {}
        if tm.get("base_recognize_crop") and tm.get("C_crop_d_g"):
            A(f"- 识别耗时代价（157 张 batch 项，均值）：base {tm['base_recognize_crop']['mean']:.2f} ms → 规则 C {tm['C_crop_d_g']['mean']:.2f} ms（+{tm['C_crop_d_g']['mean']-tm['base_recognize_crop']['mean']:.2f} ms）；规则 C 中 alt 被采用 {tta.get('alt_adopted_c', 0)} 行（含预测不变、仅置信度略高者）。")
        A("- 冻结接入：`src/pipeline.py` 调 `recognizer.recognize(cropped, raw_bgr=rectified)`；仅当增强生效（raw 与增强图内容不同）时增加 `gamma_correct(raw, 1.5)` 候选，置信度需 > base + 0.02 才采用；C2 双几何的 alt 候选同样传 `raw_bgr=alt_rect`。")
        cc = at.get("cross_check") or {}
        if cc.get("available"):
            sd = cc["status_diff"]
            A(f"- 与 lead 独立评测（dev 210，`lead_eval_linear.json`）交叉核对：整牌差异 {len(cc['whole_mismatch'])} 行；状态差异 {len(sd)} 行"
              + ("（" + "；".join(f"{d['id']} {d['cat']}：lead={d['lead_status']} / master={d['master_status']}" for d in sd) + "）" if sd else "")
              + f"；兜底触发 lead {cc['fallback_lead']} 行 vs master {cc['fallback_master']} 行（dev 210 口径；master 全 370 行另含 test 的 v175）。{cc['note']}")
        A("")

    # ---- 5. 性能
    A("## 5. 性能：exp11（dev 280）与 benchmark（v001/p001/p031 同图同协议）")
    A("")
    eb, ef = res["perf"]["exp11"]["baseline"], res["perf"]["exp11"]["final"]
    A("**exp11 全量 dev 280（warmup + 3 次重复，GPU=cuda:0 / CPU）**")
    A("")
    rows = []
    for name, src in (("基线", eb), ("优化后", ef)):
        g, c = src.get("gpu", {}), src.get("cpu", {})
        rows.append([name,
                     f"{g.get('mean_wall_ms', '—'):.2f}" if g.get("mean_wall_ms") else "—",
                     f"{c.get('mean_wall_ms', '—'):.2f}" if c.get("mean_wall_ms") else "—",
                     f"{src.get('speedup_all_wall', '—'):.2f}×" if src.get("speedup_all_wall") else "—",
                     f"{g.get('mean_total_ms', '—'):.2f}" if g.get("mean_total_ms") else "—",
                     f"{c.get('mean_total_ms', '—'):.2f}" if c.get("mean_total_ms") else "—",
                     f"{src.get('speedup_all_total', '—'):.2f}×" if src.get("speedup_all_total") else "—",
                     f"{src.get('speedup_detection', '—'):.2f}×" if src.get("speedup_detection") else "—"])
    md_table(["口径", "GPU wall 均值 ms", "CPU wall 均值 ms", "加速比(wall)", "GPU total 均值 ms", "CPU total 均值 ms", "加速比(total)", "检测加速比"], rows)
    A("")
    bench = res["perf"]["benchmark"]
    if bench.get("available"):
        A("**benchmark（同一张图、各自 warmup 后 100 次迭代；GPU=cuda:0，CPU 线程 8；`wall` 含预处理/读图之外的全部单次调用开销，`total_inference` 为 pipeline 内部 stage 之和）**")
        A("")
        old_s = bench.get("old_exp11_same_samples") or {}
        tags = bench["tags"]
        H = ["样本", "设备", "旧 exp11 wall（16:43，3 次）", "旧 exp11 total"] + [f"{t} wall" for t in tags] + [f"{t} total" for t in tags]
        rows = []
        for sid in bench["sample_ids"]:
            for dev in ("gpu", "cpu"):
                old = (old_s.get(dev) or {}).get(sid) or {}
                row = [sid, dev.upper(), (f"{old.get('wall'):.2f}" if old.get("wall") else "—"), (f"{old.get('total_inference'):.2f}" if old.get("total_inference") else "—")]
                for t in tags:
                    v = ((bench["runs"].get(t) or {}).get(dev) or {}).get(sid) or {}
                    row.append(f"{v.get('wall'):.2f}" if v.get("wall") is not None else "—")
                for t in tags:
                    v = ((bench["runs"].get(t) or {}).get(dev) or {}).get(sid) or {}
                    row.append(f"{v.get('total_inference'):.2f}" if v.get("total_inference") is not None else "—")
                rows.append(row)
        md_table(H, rows)
        A("**benchmark 分阶段（GPU，ms 均值）**")
        A("")
        H = ["tag", "样本", "wall", "total_inference", "detection", "perspective", "recognition", "quality_total", "other"]
        rows = []
        for t in tags:
            for sid in bench["sample_ids"]:
                v = ((bench["runs"].get(t) or {}).get("gpu") or {}).get(sid) or {}
                rows.append([t, sid] + [f"{v.get(k):.2f}" if v.get(k) is not None else "—" for k in ("wall", "total_inference", "detection", "perspective", "recognition", "quality_total", "other")])
        md_table(H, rows)
        A("**benchmark 分阶段（CPU，ms 均值）**")
        A("")
        rows = []
        for t in tags:
            for sid in bench["sample_ids"]:
                v = ((bench["runs"].get(t) or {}).get("cpu") or {}).get(sid) or {}
                rows.append([t, sid] + [f"{v.get(k):.2f}" if v.get(k) is not None else "—" for k in ("wall", "total_inference", "detection", "perspective", "recognition", "quality_total", "other")])
        md_table(H, rows)
        A("注：benchmark 的 `tag` 含义见 `results/reports/performance_report.md`（`baseline` = 19:49 优化前配置；`final` = 冻结后最终代码）。"
          "旧 exp11 与 benchmark 的差异来自协议（3 次 vs 100 次、warmup、线程/缓存状态、代码版本），同图对比以 benchmark 的 `baseline`→`final` 为准。")
        A("")
    else:
        A("（`results/reports/benchmark_summary.json` 不存在；跳过 benchmark 对比。）")
        A("")

    # exp10 概要（对照旧值，完整见 experiment_results.md）
    e10b, e10f = res["perf"]["exp10"]["baseline"], res["perf"]["exp10"]["final"]
    A("**exp10 增强 A/B（dev 大陆可靠 175；整牌 / 字符 / 状态 / total 均值）**")
    A("")
    rows = []
    for m in ("none", "adaptive", "legacy_fixed"):
        b, f = e10b.get(m, {}), e10f.get(m, {})
        rows.append([m, whole_txt({"n_mainland": b.get("n_mainland"), "whole": (b.get("whole") or {}).get("correct"), "chars": 0}),
                     whole_txt({"n_mainland": f.get("n_mainland"), "whole": (f.get("whole") or {}).get("correct"), "chars": 0}),
                     char_txt({"chars": (b.get("char") or {}).get("total", 0), "char_correct": (b.get("char") or {}).get("correct", 0)}),
                     char_txt({"chars": (f.get("char") or {}).get("total", 0), "char_correct": (f.get("char") or {}).get("correct", 0)}),
                     st_txt((b.get("status") or {})), st_txt((f.get("status") or {})),
                     (f"{b.get('total_mean'):.1f}" if b.get("total_mean") else "—"), (f"{f.get('total_mean'):.1f}" if f.get("total_mean") else "—")])
    md_table(["模式", "旧整牌", "新整牌", "旧字符", "新字符", "旧状态", "新状态", "旧 total 均值 ms", "新 total 均值 ms"], rows)
    A("配对 McNemar（新）：" + "；".join(f"{k}: a_only={v.get('a_only_correct')}, b_only={v.get('b_only_correct')}, p={v.get('mcnemar_exact_p')}" for k, v in (e10f.get("paired") or {}).items()))
    A("")

    # exp12 稳定性摘要
    e12b, e12f = res["perf"]["exp12"]["baseline"], res["perf"]["exp12"]["final"]
    A("**exp12 稳定性（全量 400 × 2 遍）**")
    A("")
    rows = []
    for name, src in (("基线", e12b), ("优化后", e12f)):
        rows.append([name,
                     (f"{src.get('p1_mean_wall'):.2f}" if src.get("p1_mean_wall") else "—"),
                     (f"{src.get('p2_mean_wall'):.2f}" if src.get("p2_mean_wall") else "—"),
                     st_txt(src.get("p1_status") or {}),
                     f"{src.get('consistency', {}).get('pred_identical')}/{src.get('consistency', {}).get('n')}",
                     str(src.get("consistency", {}).get("bbox_max_abs_diff")),
                     str(src.get("consistency", {}).get("conf_mean_abs_diff"))])
    md_table(["口径", "pass1 wall 均值 ms", "pass2 wall 均值 ms", "pass1 状态 s/w/f/e", "pass1=pass2 预测一致", "bbox 最大差", "置信度最大差"], rows)
    A("")

    # ---- 6. 结论
    A("## 6. 主要变化摘要（自动汇总）")
    A("")
    for g in res["exp_groups"]:
        if g["delta_whole_pp"] is not None and g["group"].startswith(("exp01", "exp04", "exp05", "exp06", "exp07", "exp08", "exp09")):
            b, f = g["baseline"], g["final"]
            A(f"- {g['group']}：整牌 {whole_txt(b)} → {whole_txt(f)}（{g['delta_whole_pp']:+.1f}pp）；字符 {char_txt(b)} → {char_txt(f)}（{g['delta_char_pp']:+.1f}pp）；"
              f"failed {b['status']['failed']} → {f['status']['failed']}，warning {b['status']['warning']} → {f['status']['warning']}，success {b['status']['success']} → {f['status']['success']}。")
    for g in res["exp_groups"]:
        if g["group"].startswith(("exp02 C3 CCPD-DB", "exp12 大陆 250", "blind 30 可评")):
            b, f = g["baseline"], g["final"]
            A(f"- {g['group']}：整牌 {whole_txt(b)} → {whole_txt(f)}（{g['delta_whole_pp']:+.1f}pp）；字符 {char_txt(b)} → {char_txt(f)}；failed {b['status']['failed']} → {f['status']['failed']}。")
    A(f"- 大陆假通过：{fb['fake_pass_mainland']} → {ff['fake_pass_mainland']}；failed：{fb['failed']} → {ff['failed']}；大陆误识：{fb['mainland_misrecognized']} → {ff['mainland_misrecognized']}；非大陆 success：{fb['non_mainland_success']} → {ff['non_mainland_success']}。")
    if bench.get("available"):
        A(f"- benchmark（GPU v001 wall 均值）：" + "；".join(
            f"{t}={(((bench['runs'].get(t) or {}).get('gpu') or {}).get('v001') or {}).get('wall', float('nan')):.2f} ms" for t in bench["tags"]) + "。")
    at = res["attribution"]
    w = at["warp_ab"]
    if w.get("available"):
        A(f"- warp 插值 A/B（dev 210，仅插值不同）：linear 整牌 {w['linear_whole']}/{w['n_mainland']} vs cubic {w['cubic_whole']}/{w['n_mainland']}；整牌差异 {len(w['correct_diff'])} 行、状态差异 {len(w['status_diff'])} 行（均 linear 更保守）；保留 linear。")
    dg = at["dual_geometry"]
    if dg.get("available"):
        A(f"- C2 双几何：触发 {dg['triggered']}/210 行（{dict(sorted(dg['triggered_by_cat'].items(), key=lambda x: -x[1]))}），选中 rectprior {dg['chosen_rectprior']} 行（可评大陆 {dg['chosen_rectprior_mainland']} 行中整牌 {dg['chosen_rectprior_mainland_whole']}）。")
    fb010 = at["fallback_010"]
    A(f"- 0.10 兜底：触发 {fb010['n']} 行（{fb010['failed_to_warning_by_cat']} 等由 failed 升 warning）。")
    va = at["validator"]
    A(f"- 校验器：状态迁移 " + "；".join(f"{k} {v}" for k, v in va["transitions_all"].items() if k.split("->")[0] != k.split("->")[1]) + f"；非大陆 success {va['non_mainland_success_baseline']} → {va['non_mainland_success_final']}（例外 v260 为 AMVD 误标中国绿牌）；C7 大陆样预测 {va['c7_mainland_like_baseline']} → {va['c7_mainland_like_final']}；P1 success {va['p1_success']['baseline']} → {va['p1_success']['final']}，P2 success {va['p2_success']['baseline']} → {va['p2_success']['final']}。")
    tta = at["tta"]
    if tta.get("available"):
        rc = tta["rules"].get("C") or {}
        A(f"- TTA（dev 129 张车辆裁剪图）：规则 C 整牌 {rc.get('whole', ['—', '—'])[0]}/{rc.get('whole', ['—', '—'])[1]}（增益 {rc.get('gain_n', 0)} 行、损失 {rc.get('loss_n', 0)} 行）；裁剪纸不启用 TTA；接入后 alt 被采用 {tta.get('alt_adopted_c', 0)} 行。")
    cc = at.get("cross_check") or {}
    if cc.get("available"):
        A(f"- 与 lead 独立评测（dev 210，`lead_eval_linear.json`）交叉核对：整牌差异 {len(cc['whole_mismatch'])} 行、状态差异 {len(cc['status_diff'])} 行"
          + ("（" + "；".join(f"{d['id']} {d['cat']} lead={d['lead_status']}/master={d['master_status']}" for d in cc["status_diff"]) + "）" if cc["status_diff"] else "")
          + "；差异原因见 §4.5.6。")
    A("")
    A("## 7. 口径限制与说明")
    A("")
    A("- C4 雨雾、C7 港澳/外国无整牌真值，只报检测/完成率/状态/参考一致率（探索性）；C7 AMVD 为弱标签（`foreign_reference`），参考一致率不等于准确率。")
    A("- 整牌/字符仅 `label_scope=mainland_truth`（250 行；dev 175 / test 57 / blind 18）；blind 30 只在最终一次运行使用，不参与调参；盲测结果单列。")
    A("- 逐子集 `C3 澳门夜间雨街` 中 1 行 `label_scope=none`（v139），故该子集 n=3、可评大陆=0；`C7 澳门车辆` 中 v285 为 none。")
    A("- 优化后指标为冻结代码的一次完整重跑（`results/experiments/master` 16:38 版前身 → 重跑后 0 OOM；见 `analysis_summary.txt` 与 `experiment_results.json`）；baseline_v1 为 16:43 版（旧代码 + 旧 master）。")
    A("")

    out_md = Path(args.out)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(L) + "\n", encoding="utf-8")
    write_json = Path(args.json_out)
    write_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(ROOT))
        except ValueError:
            return str(p)
    print(f"wrote {_rel(out_md)} lines={len(L)} chars={sum(len(x) for x in L)}")
    print(f"wrote {_rel(write_json)}")
    # 控制台摘要
    print("groups:", len(res["exp_groups"]), "subsets:", len(res["by_subset"]), "key_cases:", len(res["key_cases"]))
    print("failures:", {k: fail["final"][k] for k in ("failed", "mainland_misrecognized", "fake_pass_mainland", "non_mainland_success", "c7_mainland_like_pred")})


if __name__ == "__main__":
    main()
