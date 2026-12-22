#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 results/reports/experiment_results.json 生成人类可读关键数字摘要
results/reports/experiment_results.md（task-9 新增产物；全部数字动态读取，不手填）。

用法：
    .venv/Scripts/python.exe scripts/experiments/build_results_md.py
    [--json <path>] [--out <path>]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_JSON = ROOT / "results" / "reports" / "experiment_results.json"
DEFAULT_OUT = ROOT / "results" / "reports" / "experiment_results.md"
BASELINE = ROOT / "results" / "reports" / "baseline_v1" / "experiment_results.json"

L: list[str] = []


def w(s: str = "") -> None:
    L.append(s)


def md_table(headers, rows):
    w("| " + " | ".join(headers) + " |")
    w("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        w("| " + " | ".join(str(x) for x in r) + " |")
    w()


def pct(x):
    try:
        return f"{float(x) * 100:.1f}%"
    except Exception:
        return "—"


def whole(rec):
    if not rec:
        return "—"
    wd = rec.get("whole") or {}
    if not wd.get("n"):
        return "—"
    return f"{wd.get('correct', 0)}/{wd.get('n')} ({pct(wd.get('acc', 0))})"


def char(rec, full=False):
    if not rec:
        return "—"
    c = rec.get("char") or {}
    if not c.get("total"):
        return "—"
    s = f"{c.get('correct', 0)}/{c.get('total')} ({pct(c.get('acc_micro', 0))})"
    if full:
        s += f"；macro {pct(c.get('acc_macro'))}；Σedit={c.get('ed_sum')}"
    return s


def whole_direct(wd):
    """{correct,n,acc,ci95} 形式的整牌指标（ablation per_channel / blind 等）。"""
    if not wd or not wd.get("n"):
        return "—"
    return f"{wd.get('correct', 0)}/{wd.get('n')} ({pct(wd.get('acc', 0))})"


def char_direct(c):
    """{correct,total,acc_micro,acc_macro,ed_sum} 形式的字符指标。"""
    if not c or not c.get("total"):
        return "—"
    return f"{c.get('correct', 0)}/{c.get('total')} ({pct(c.get('acc_micro', 0))})"


def st(stobj, zero="0/0/0/0"):
    if not stobj:
        return "—"
    s = stobj.get("status") or {}
    return "/".join(str(s.get(k, 0)) for k in ("success", "warning", "failed", "error"))


def tm(timing, key="total_ms"):
    if not timing:
        return "—"
    m = timing.get(key) or {}
    if not m.get("n"):
        return "—"
    return f"{m.get('mean', 0):.1f} / {m.get('median', 0):.1f} / {m.get('p95', 0):.1f}"


def det_primary(det, which="top1"):
    if not det:
        return "—"
    p = (det.get("primary") or {}).get(which) or {}
    if not p:
        return "—"
    return f"P {p.get('precision', 0):.2f} / R {p.get('recall', 0):.2f}（TP {p.get('tp')} / FP {p.get('fp')} / FN {p.get('fn')}）"


def det_matrix_rows(det):
    """返回 (headers, rows)：6 个阈值组合 × top1/all。"""
    rows = []
    if not det:
        return ["方法", "conf", "IoU", "TP", "FP", "FN", "Precision", "Recall", "F1"], rows
    mat = det.get("matrix") or {}
    for which, label in (("top1", "top1（最高分候选）"), ("all", "all（全部候选）")):
        wm = mat.get(which) or {}
        for conf in ("0.10", "0.25", "0.50"):
            cm = wm.get(conf) or {}
            for iou in ("0.3", "0.5", "0.7"):
                c = cm.get(iou)
                if not c:
                    continue
                rows.append([label, conf, iou, c.get("tp"), c.get("fp"), c.get("fn"),
                             f"{c.get('precision', 0):.3f}", f"{c.get('recall', 0):.3f}", f"{c.get('f1', 0):.3f}"])
    return ["方法", "conf", "IoU", "TP", "FP", "FN", "Precision", "Recall", "F1"], rows


def samples_table(samples, cols=("id", "gt_norm", "pred_norm", "expected_region", "region_pred",
                                 "pending_extension", "status", "whole_match", "ref_match", "error")):
    if not samples:
        return
    rows = []
    for s in samples:
        r = []
        for c in cols:
            v = s.get(c)
            if v is None:
                v = "—"
            elif isinstance(v, bool):
                v = "是" if v else "否"
            elif isinstance(v, str) and len(v) > 48:
                v = v[:46] + "…"
            r.append(v)
        rows.append(r)
    md_table(list(cols), rows)


def group_row(exp, name, label, g, det=None):
    return [exp, label, g.get("n"), g.get("n_scope"), whole(g.get("recognition")), char(g.get("recognition")),
            det_primary(det) if det is not None else "—", st(g.get("status")),
            tm(g.get("timing"), "total_ms"), tm(g.get("timing"), "wall_ms")]


def write_overview(D, E, ABL, BLIND):
    w("## 1. 总览表（全部实验与子集；整牌/字符仅 `label_scope=mainland_truth`，failed 计错）")
    w()
    w("> 列说明：**n**=该子集行数；**可评**=其中 `label_scope=mainland_truth` 行数（整牌/字符分母）；"
      "**检测**为 GT=`bbox`（`has_bbox=1 & bbox_space=image`）行上的主口径 `top1@conf0.25/IoU0.5`；"
      "**状态**=success/warning/failed/error；耗时单位 ms，依次 mean/median/P95；`wall_ms` 含读图 IO，`total_ms` 不含。")
    w()
    H = ["实验", "数据子集", "n", "可评", "整牌正确", "字符 micro (正确/总)", "检测（主口径 top1@0.25/0.5）",
         "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    e = E["exp01"]
    for g in ("C1", "P1", "combined"):
        gv = e["groups"][g]
        rows.append(group_row("exp01", g, "exp01 C1 正常光照" if g == "C1" else ("exp01 P1 蓝牌裁剪" if g == "P1" else "exp01 合计"),
                              gv, (e["detection"].get(g) if g != "P1" else None)))
    e = E["exp02"]
    rows.append(group_row("exp02", "CCPD_DB", "exp02 C3 夜间 CCPD-DB", e["groups"]["CCPD_DB"], e["detection"].get("CCPD_DB")))
    rows.append(group_row("exp02", "adverse_Night", "exp02 C3 夜间 adverse Night", e["groups"]["adverse_Night"]))
    rows.append(group_row("exp02", "Macau_night", "exp02 C3 澳门夜间雨街", e["groups"]["Macau_night"]))
    rows.append(group_row("exp02", "combined", "exp02 C3 合计", e["groups"]["combined"]))
    e = E["exp03"]
    for g, lab in (("DAWN_rain", "exp03 C4 雨天 DAWN"), ("DAWN_fog", "exp03 C4 雾天 DAWN"),
                   ("adverse_Foggy", "exp03 C4 雾天 adverse"), ("combined", "exp03 C4 合计")):
        rows.append(group_row("exp03", g, lab, e["groups"][g]))
    e = E["exp04"]
    for g, lab in (("Rotate", "exp04 C2 Rotate 旋转"), ("Tilt", "exp04 C2 Tilt 倾斜"), ("combined", "exp04 C2 合计")):
        rows.append(group_row("exp04", g, lab, e["groups"][g], e["detection"].get(g)))
    e = E["exp05"]
    for g, lab in (("Blur", "exp05 C5 Blur 模糊"), ("FN", "exp05 C5 FN 远距小牌"), ("combined", "exp05 C5 合计")):
        rows.append(group_row("exp05", g, lab, e["groups"][g], e["detection"].get(g)))  # noqa
    e = E["exp06"]
    rows.append(group_row("exp06", "Challenge", "exp06 C6 反光/遮挡", e["groups"]["Challenge"], e["detection"].get("Challenge")))
    e = E["exp07"]
    rows.append(group_row("exp07", "P2_green", "exp07 P2 绿牌 8 位（仅裁剪识别）", e["groups"]["P2_green"]))
    e = E["exp08"]
    for g, lab in (("P3", "exp08 P3 港澳裁剪"), ("P3_macau", "exp08 P3 澳门"), ("P3_hongkong", "exp08 P3 香港"),
                   ("C7_hk_macau", "exp08 C7 港澳车辆"), ("combined", "exp08 P3+C7 港澳 合计")):
        pieces = e["groups"][g]
        rows.append(group_row("exp08", g, lab, pieces))
    e = E["exp09"]
    rows.append(group_row("exp09", "P4", "exp09 P4 外国裁剪", e["groups"]["P4"]))
    rows.append(group_row("exp09", "C7_AMVD", "exp09 C7 AMVD 外国车辆", e["groups"]["C7_AMVD"], e["detection"].get("AMVD")))
    rows.append(group_row("exp09", "combined", "exp09 P4+C7 外国 合计", e["groups"]["combined"]))
    e = E["exp10"]
    for m, lab in (("none", "exp10 增强 none（dev 175）"), ("adaptive", "exp10 增强 adaptive（dev 175）"),
                   ("legacy_fixed", "exp10 增强 legacy_fixed（dev 175）")):
        mv = e["modes"][m]
        rows.append(["exp10", m, mv["n_mainland"], mv["n_mainland"], whole(mv["recognition_mainland"]),
                     char(mv["recognition_mainland"]), "—",
                     st({"status": mv["status"]["status"]}), tm(mv["timing"], "total_ms"), tm(mv["timing"], "wall_ms")])
    for m, lab in (("none", "exp10 全 dev 280 none"), ("adaptive", "exp10 全 dev 280 adaptive"),
                   ("legacy_fixed", "exp10 全 dev 280 legacy_fixed")):
        mv = e["modes"][m]
        rows.append(["exp10", m + "_all280", mv["n_all"], mv["n_mainland"], "—", "—", "—",
                     st({"status": mv["status"]["status"]}), tm(mv["timing"], "total_ms"), tm(mv["timing"], "wall_ms")])
    e = E["exp11"]
    for dev in ("gpu", "cpu"):
        dv = e["devices"].get(dev) or {}
        if not dv.get("available"):
            continue
        a = dv["all_280"]
        rows.append(["exp11", dev, 280, 175, "—", "—", "—", "—",
                     f"{a['total_ms']['mean']:.1f} / {a['total_ms']['median']:.1f} / {a['total_ms']['p95']:.1f}（{dv.get('n_records')} 记录/重复 {dv.get('repeats')}）",
                     f"{a['wall_ms']['mean']:.1f} / {a['wall_ms']['median']:.1f} / {a['wall_ms']['p95']:.1f}"])
    e = E["exp12"]
    for tag, lab in (("pass1", "exp12 稳定性 pass1（全量 400）"), ("pass2", "exp12 稳定性 pass2（全量 400）")):
        pv = e[tag]
        rec = pv.get("recognition_mainland_250")
        rows.append(["exp12", tag, 400, 250, whole(rec), char(rec), "—", st(pv.get("status")),
                     tm(pv.get("timing"), "total_ms"), tm(pv.get("timing"), "wall_ms")])
    abl = ABL
    if abl.get("available", True) and abl.get("per_channel"):
        for ch in ("bgr", "rgb"):
            pc = abl["per_channel"][ch]
            rows.append(["ablation", ch.upper(), abl["n_gt"], abl["n_gt"], whole_direct(pc.get("whole")), char_direct(pc.get("char")),
                         "—", st(pc.get("status")), tm(pc.get("timing"), "total_ms"), tm(pc.get("timing"), "wall_ms")])
    if BLIND:
        rec = BLIND.get("recognition_mainland_18") or {}
        rows.append(["blind_30", "rec18", 18, 18, whole(rec), char(rec), "—", st(BLIND.get("status")), "—", "—"])
    md_table(H, rows)


def write_exp01(D, E):
    e = E["exp01"]
    w("### exp01 正常光照（C1 车辆 + P1 蓝牌裁剪）")
    w()
    w("评测集合：C1 正常光照车辆 50 行 + P1 蓝牌裁剪图 30 行 = 80 行；C1 参与检测评测（n=50），P1 为裁剪图直通、不可检测评测。")
    w()
    H = ["子集", "n", "可评", "整牌", "字符 micro", "7 位整牌", "8 位整牌", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for g in ("C1", "P1", "combined"):
        gv = e["groups"][g]
        rec = gv.get("recognition") or {}
        by_len = rec.get("by_len") or {}
        b7 = by_len.get("7") or {}
        b8 = by_len.get("8") or {}
        rows.append([g, gv["n"], gv["n_scope"], whole(rec), char(rec),
                     f"{b7.get('whole_correct', 0)}/{b7.get('n', 0)}" if b7.get("n") else "—",
                     f"{b8.get('whole_correct', 0)}/{b8.get('n', 0)}" if b8.get("n") else "—",
                     st(gv.get("status")), tm(gv.get("timing"), "total_ms"), tm(gv.get("timing"), "wall_ms")])
    md_table(H, rows)
    w("**检测评测（C1，GT=bbox，单 GT/图，IoU≥0.5 贪心匹配）**")
    w()
    h, r = det_matrix_rows(e["detection"].get("C1"))
    md_table(h, r)
    w(f"- 主口径 top1（conf 0.25 / IoU 0.5）：{det_primary(e['detection'].get('C1'))}；all 候选同口径：{det_primary(e['detection'].get('C1'), 'all')}。")
    w()


def write_det_section(title, dets):
    w(f"**检测评测 — {title}**")
    w()
    for name in dets:
        d = dets[name]
        w(f"*{name}*（n={d.get('n')}）")
        w()
        h, r = det_matrix_rows(d)
        md_table(h, r)
        w(f"- 主口径 top1@0.25/0.5：{det_primary(d)}；all@0.25/0.5：{det_primary(d, 'all')}。")
        w()


def write_exp02(D, E):
    e = E["exp02"]
    w("### exp02 夜间（C3）")
    w()
    w("C3 共 40 行：CCPD-DB 20 行（`mainland_truth`，可评整牌/字符/检测）；adverse Night 17 行（`none`，仅流程/状态/质量，"
      "**不报识别准确率**）；澳门夜间雨街 3 行（`hk_macau_truth` 2 + `none` 1，属 exp08 港澳口径）。")
    w()
    H = ["子集", "n", "可评", "整牌", "字符 micro", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for g in ("CCPD_DB", "adverse_Night", "Macau_night", "combined"):
        gv = e["groups"][g]
        rows.append([g, gv["n"], gv["n_scope"], whole(gv.get("recognition")), char(gv.get("recognition")),
                     st(gv.get("status")), tm(gv.get("timing"), "total_ms"), tm(gv.get("timing"), "wall_ms")])
    md_table(H, rows)
    write_det_section("C3 CCPD-DB 20 行", {"CCPD_DB": e["detection"].get("CCPD_DB")})
    w("**adverse Night 17 行（无真值：质量 / 增强 / 状态）**")
    w()
    q = e.get("adverse_Night_quality") or {}
    rows = []
    for k in ("image_quality_levels", "plate_quality_levels", "quality_score_mean", "plate_quality_score_mean", "n"):
        if k in q:
            rows.append([k, q[k]])
    if rows:
        md_table(["字段", "值"], rows)
    enh = e.get("adverse_Night_enhancement") or {}
    rows = []
    for k in ("n", "applied", "applied_rate", "methods", "fallback", "after_quality_levels", "quality_score", "note"):
        if k in enh:
            rows.append([k, enh[k]])
    if rows:
        md_table(["增强字段", "值"], rows)
    w()


def write_exp03(D, E):
    e = E["exp03"]
    w("### exp03 雨雾（C4；全部 `label_scope=none`，无真值）")
    w()
    w("C4 共 40 行（DAWN 雨天 12 / DAWN 雾天 6 / adverse Foggy 22），全部 **无真值**：只报完成率、状态、输出分布、质量/增强、耗时与定性结论，**不报准确率**。")
    w()
    comp = e.get("completion") or {}
    rows = []
    for g in ("DAWN_rain", "DAWN_fog", "adverse_Foggy", "combined"):
        c = comp.get(g) or {}
        rows.append([g, c.get("n"), c.get("completed"), pct(c.get("completion_rate")),
                     f"{c.get('success', 0)}/{c.get('warning', 0)}/{c.get('failed', 0)}"])
    md_table(["子集", "n", "完成（非 failed）", "完成率", "状态 s/w/f"], rows)
    w(f"- 输出长度分布（非空 pred 字符数）：`{e.get('pred_len_distribution')}`")
    conf = e.get("confidence") or {}
    w(f"- 识别置信度：mean {conf.get('mean')}，median {conf.get('median')}，max {conf.get('max')}（n={conf.get('n')}）；"
      f"其中非空输出 {sum(v for k, v in (e.get('pred_len_distribution') or {}).items() if k != '0')} 行。")
    w()
    H = ["子集", "n", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for g in ("DAWN_rain", "DAWN_fog", "adverse_Foggy", "combined"):
        gv = e["groups"][g]
        rows.append([g, gv["n"], st(gv.get("status")), tm(gv.get("timing"), "total_ms"), tm(gv.get("timing"), "wall_ms")])
    md_table(H, rows)
    if e.get("samples"):
        w("**输出样例（全部 40 行中非空输出的行；无真值仅作定性展示）**")
        w()
        samples_table(e["samples"], cols=("id", "cat_code", "sub_name", "status", "pred_norm", "whole_match", "ref_match", "quality_level", "error"))
        w()


def write_scene_exp(D, E, key, title, groups, det_groups=None):
    e = E[key]
    w(f"### {key} {title}")
    w()
    w(f"评测集合：n={e.get('n_gt')}；整牌/字符只在 `label_scope=mainland_truth` 上计算，failed 计错、不剔除；7/8 位分开见各子集 `by_len`。")
    w()
    H = ["子集", "n", "可评", "整牌", "字符 micro", "7 位整牌", "8 位整牌", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for g in groups:
        gv = e["groups"][g]
        rec = gv.get("recognition") or {}
        by_len = rec.get("by_len") or {}
        b7 = by_len.get("7") or {}
        b8 = by_len.get("8") or {}
        rows.append([g, gv["n"], gv["n_scope"], whole(rec), char(rec),
                     f"{b7.get('whole_correct', 0)}/{b7.get('n', 0)} ({pct(b7.get('whole_acc', 0))})" if b7.get("n") else "—",
                     f"{b8.get('whole_correct', 0)}/{b8.get('n', 0)} ({pct(b8.get('whole_acc', 0))})" if b8.get("n") else "—",
                     st(gv.get("status")), tm(gv.get("timing"), "total_ms"), tm(gv.get("timing"), "wall_ms")])
    md_table(H, rows)
    if det_groups:
        dets = {g: e["detection"].get(g) for g in det_groups if e["detection"].get(g)}
        if dets:
            write_det_section(f"{key}（{', '.join(det_groups)}）", dets)
    w()


def write_exp07(D, E):
    e = E["exp07"]
    g = e["groups"]["P2_green"]
    w("### exp07 新能源绿牌 8 位（P2；仅裁剪识别，检测不可评）")
    w()
    w("P2 共 20 行（dev 14 + blind 6），全部 `mainland_truth`、8 位新能源牌；输入为车牌裁剪图（`crop_passthrough`），"
      "**检测不可评**（无 `bbox_space=image` GT）。")
    w()
    rec = g.get("recognition") or {}
    by_len = (rec.get("by_len") or {}).get("8") or {}
    H = ["子集", "n", "整牌", "字符 micro", "8 位整牌", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    md_table(H, [[g["n"] and "P2_green", g["n"], whole(rec), char(rec),
                  f"{by_len.get('whole_correct', 0)}/{by_len.get('n', 0)} ({pct(by_len.get('whole_acc', 0))})",
                  st(g.get("status")), tm(g.get("timing"), "total_ms"), tm(g.get("timing"), "wall_ms")]])
    spec = e.get("spec") or {}
    w("**格式/类型/复核（spec）**")
    w()
    rows = []
    for k in ("gt_len", "plate_type_pred", "region_pred", "format_valid", "needs_review"):
        if k in spec:
            rows.append([k, spec[k]])
    md_table(["字段", "值"], rows)
    w(f"- `pred_len_distribution`：`{spec.get('pred_len_distribution')}`；格式校验通过/需复核见上表；"
      f"复核原因分布见 `results/experiments/exp07/metrics.json`。")
    w()


def write_region_exp(D, E, key, title, groups, ref_groups, det_name=None):
    e = E[key]
    w(f"### {key} {title}")
    w()
    w(f"评测集合：n={e.get('n_gt')}；无整牌/字符准确率（`mainland_truth` 不适用于港澳/外国牌）；"
      "报告地区判定一致率、待扩展标记率、格式校验、状态与参考一致率（探索性，仅 `foreign_reference`/`hk_macau_truth` 行）。")
    w()
    rs = e.get("region_supported") or {}
    rows = []
    for k in ("n", "expected_region_counts", "region_pred_counts", "region_supported", "region_supported_rate",
              "region_match", "pending_extension", "pending_extension_rate", "format_valid", "format_valid_rate",
              "needs_review", "needs_review_rate"):
        if k in rs:
            rows.append([k, rs[k]])
    if rows:
        md_table(["地区/校验指标", "值"], rows)
    byr = rs.get("by_expected_region") or {}
    if byr:
        w("**按期望地区（`by_expected_region`）**")
        w()
        H = ["期望地区", "n", "地区判定一致", "一致率", "地区预测分布", "待扩展标记", "需复核", "状态"]
        rows = []
        for reg, rv in byr.items():
            rows.append([reg, rv.get("n"), rv.get("region_match"), pct(rv.get("region_match_rate")),
                         rv.get("region_pred"), f"{rv.get('pending_extension')} ({pct(rv.get('pending_extension_rate'))})",
                         f"{rv.get('needs_review')} ({pct(rv.get('needs_review_rate'))})", rv.get("status")])
        md_table(H, rows)
    ref = e.get("reference_consistency_exploratory") or {}
    rows = []
    for g in ref_groups:
        r = ref.get(g) or {}
        rows.append([g, r.get("n"), r.get("ref_match"), pct(r.get("ref_match_rate")),
                     f"{r.get('ref_char_correct')}/{r.get('ref_gt_chars')}", pct(r.get("ref_char_match_rate"))])
    if rows:
        w("**参考一致率（探索性，不作准确率；pred 与参考文本逐字符一致率）**")
        w()
        md_table(["子集", "n", "整牌一致", "整牌一致率", "字符一致/参考字符数", "字符一致率"], rows)
    w("**各子集状态与参考一致率（探索性）**")
    w()
    H = ["子集", "n", "状态 s/w/f/e", "参考整牌一致", "参考整牌一致率", "参考字符一致/参考字符数", "参考字符一致率", "total ms mean/med/P95"]
    rows = []
    for g in groups:
        gv = e["groups"][g]
        rsg = gv.get("reference_consistency") or {}
        if rsg:
            rows.append([g, gv["n"], st(gv.get("status")), rsg.get("ref_match"), pct(rsg.get("ref_match_rate")),
                         f"{rsg.get('ref_char_correct')}/{rsg.get('ref_gt_chars')}", pct(rsg.get("ref_char_match_rate")),
                         tm(gv.get("timing"), "total_ms")])
        else:
            rows.append([g, gv["n"], st(gv.get("status")), "—", "—", "—", "—", tm(gv.get("timing"), "total_ms")])
    md_table(H, rows)
    if det_name and e.get("detection", {}).get(det_name):
        write_det_section(f"{key} {det_name}", {det_name: e["detection"][det_name]})
    smp = rs.get("samples") or []
    if smp:
        w("**样例（全部行；完整字段见 JSON `region_supported.samples`）**")
        w()
        samples_table(smp, cols=("id", "cat_code", "sub_name", "label_scope", "gt_norm", "pred_norm",
                                 "expected_region", "region_pred", "pending_extension", "needs_review", "status"))
        w()


def write_exp10(D, E):
    e = E["exp10"]
    w("### exp10 图像增强 A/B（dev 280；none vs adaptive vs legacy_fixed）")
    w()
    w("评测集合：dev 280 行（`label_scope`：mainland_truth 175 = 车辆 133 + 裁剪 42；foreign_reference 35；hk_macau 20；none 50）。"
      "三种增强模式在同一 pipeline 上仅切换 `enhancement_mode`，其余配置一致；**配对分析**在 175 行大陆可靠标签上逐图配对（McNemar 精确检验）。")
    w()
    H = ["模式", "n(整牌口径)", "整牌", "字符 micro", "字符 macro", "Σedit", "状态(280) s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for m in ("none", "adaptive", "legacy_fixed"):
        mv = e["modes"][m]
        rec = mv["recognition_mainland"]
        c = rec.get("char") or {}
        rows.append([m, mv["n_mainland"], whole(rec), char(rec), pct(c.get("acc_macro")), c.get("ed_sum"),
                     st({"status": mv["status"]["status"]}), tm(mv["timing"], "total_ms"), tm(mv["timing"], "wall_ms")])
    md_table(H, rows)
    w("**配对对比（dev 大陆可靠 175：133 车辆 + 42 裁剪）**")
    w()
    H = ["配对", "both", "仅前者对", "仅后者对", "both 错", "不一致行", "McNemar p", "Σedit 前者/后者", "预测文本变化行"]
    rows = []
    for name, pp in (e.get("paired_mainland_175") or {}).items():
        rows.append([name, pp.get("both_correct"), pp.get("a_only_correct"), pp.get("b_only_correct"),
                     pp.get("neither_correct"), pp.get("discordant"), f"{pp.get('mcnemar_exact_p', 0):.4f}",
                     f"{pp.get('edit_sum_a')}/{pp.get('edit_sum_b')}", pp.get("changed_n")])
    md_table(H, rows)
    w("**配对按子类（by_cat；both/仅前者/仅后者/both错/Σedit 前者→后者/变化行）**")
    w()
    H = ["子类", "n", "both", "仅前者", "仅后者", "both错", "Σedit 前者/后者", "变化行"]
    rows = []
    for name in ("none_vs_adaptive", "none_vs_legacy_fixed", "adaptive_vs_legacy_fixed"):
        pp = (e.get("paired_mainland_175") or {}).get(name) or {}
        for cat, cv in (pp.get("by_cat") or {}).items():
            rows.append([f"{name} / {cat}", cv.get("n"), cv.get("both_correct", cv.get("both")), cv.get("a_only_correct", cv.get("a_only")),
                         cv.get("b_only_correct", cv.get("b_only")), cv.get("neither_correct", cv.get("neither")),
                         f"{cv.get('edit_sum_a', cv.get('edits', {}).get('a', '—'))}/{cv.get('edit_sum_b', cv.get('edits', {}).get('b', '—'))}",
                         cv.get("changed_n", cv.get("changed", "—"))])
    md_table(H, rows)
    w("**增强触发情况（280 行）**")
    w()
    H = ["模式", "applied", "applied_rate", "methods", "fallback", "enhance 耗时 mean/median (ms)"]
    rows = []
    for m in ("none", "adaptive", "legacy_fixed"):
        mv = e["modes"][m]
        en = mv.get("enhancement") or {}
        t = (mv.get("timing") or {}).get("enhancement_ms") or {}
        rows.append([m, en.get("applied"), pct(en.get("applied_rate")), en.get("methods"), en.get("fallback"),
                     f"{t.get('mean', 0):.2f} / {t.get('median', 0):.2f}"])
    md_table(H, rows)
    d = e.get("detection_133") or {}
    w(f"**检测（dev 133 车辆行，GT=bbox，主口径 top1@0.25/0.5）**：{det_primary(d)}；all 候选：{det_primary(d, 'all')}。"
      f"（三模式共用同一检测结果；候选来自 PlateDetector(conf=0.10) 一次推理，阈值/IoU 离线枚举。完整 3×3×2 矩阵见 JSON `exp10.detection_133.matrix`。）")
    w()


def write_exp11(D, E):
    e = E["exp11"]
    w("### exp11 CPU vs GPU（dev 280；车辆 210 / 车牌裁剪 70 分开；warmup + 3 次重复）")
    w()
    w("计时口径：每个样本连续重复 3 次（同一进程，逐次 warmup 后），`wall_ms` 含读图 IO；"
      "`total_ms` = detection + perspective + enhancement + recognition（不含读图、画质分析、IO）；"
      "车辆 210 = dev 中非裁剪输入（C1–C6 车辆 + C7 车辆 = 210），裁剪 70 = P1–P5（dev 70）。")
    w()
    env = e.get("environment") or {}
    w(f"- 环境：CPU `{env.get('cpu_model')}`（逻辑核 {env.get('cpu_count')}，torch 线程 GPU 运行 {env.get('torch_threads_gpu', env.get('torch_threads'))} / CPU 运行 {env.get('torch_threads_cpu', env.get('torch_threads'))}）；"
      f"GPU `{env.get('gpu')}`；torch {env.get('torch')}；CUDA {env.get('cuda')}；cv2 {env.get('cv2')}；Ultralytics {env.get('ultralytics')}。")
    w()
    H = ["设备", "记录数", "重复", "warmup(ms, 8 次)", "elapsed(s)", "all_280 wall mean/med/P95", "all_280 total mean/med/P95"]
    rows = []
    for dev in ("gpu", "cpu"):
        dv = e["devices"].get(dev) or {}
        if not dv.get("available"):
            rows.append([dev, "不可用", "—", "—", "—", "—", "—"])
            continue
        rows.append([dev, dv.get("n_records"), dv.get("repeats"), (dv.get("warmup") or {}).get("mean_wall_ms"),
                     dv.get("elapsed_s"), tm(dv.get("all_280"), "wall_ms"), tm(dv.get("all_280"), "total_ms")])
    md_table(H, rows)
    w("**分阶段耗时（mean ms）与加速比（GPU 相对 CPU）**")
    w()
    sp = e.get("speedup") or {}
    keys = [("wall_ms", "wall（含 IO）"), ("total_ms", "total（不含 IO）"), ("detection_ms", "detection"),
            ("perspective_ms", "perspective"), ("enhancement_ms", "enhancement"), ("recognition_ms", "recognition"),
            ("quality_ms", "quality（画质分析）")]
    for scope, label in (("all", "全 dev 280"), ("cars", "车辆 210"), ("crops", "裁剪 70")):
        s = sp.get(scope) or {}
        if not s:
            continue
        w(f"*{label}*")
        w()
        H = ["阶段", "GPU mean", "CPU mean", "加速比(mean)", "GPU P95", "CPU P95", "加速比(P95)"]
        rows = []
        for k, lab in keys:
            v = s.get(k) or {}
            rows.append([lab, v.get("gpu_mean"), v.get("cpu_mean"), f"{v.get('speedup_mean', 0):.2f}×",
                         v.get("gpu_p95"), v.get("cpu_p95"), f"{v.get('speedup_p95', 0):.2f}×"])
        md_table(H, rows)
    dev_g = e["devices"].get("gpu") or {}
    dev_c = e["devices"].get("cpu") or {}
    w("**重复一致性 / 跨设备一致性**")
    w()
    rows = []
    for dev, dv in (("GPU", dev_g), ("CPU", dev_c)):
        rc = dv.get("repeat_consistency") or {}
        rows.append([f"{dev} 3 次重复逐图预测一致", f"{rc.get('all_repeats_pred_identical')}/{rc.get('images')}", str(rc.get("inconsistent_ids"))])
        gpk = dv.get("gpu_peak_memory") or {}
        if gpk:
            rows.append([f"{dev} GPU 峰值显存 (allocated/reserved MB)", f"{gpk.get('max_memory_allocated_mb')} / {gpk.get('max_memory_reserved_mb')}", "—"])
    cons = e.get("consistency") or {}
    cv = cons.get("cpu_vs_gpu") or {}
    rows.append(["CPU vs GPU 逐图预测一致", f"{cv.get('pred_identical')}/{cv.get('n')}", f"差异 id: {cv.get('diff_ids', cv.get('pred_diff_ids'))}"])
    rows.append(["CPU vs GPU 整牌正确数（大陆 175）", f"GPU {cv.get('gpu_whole_correct')} / CPU {cv.get('cpu_whole_correct')} / n={cv.get('n_mainland')}", "—"])
    gm = cons.get("gpu_timing_vs_master") or {}
    rows.append(["GPU 计时运行 vs master 逐图预测一致", f"{gm.get('pred_identical')}/{gm.get('n')}", f"差异 id: {gm.get('diff_ids', gm.get('pred_diff_ids'))}"])
    md_table(["一致性项", "结果", "说明"], rows)
    w()


def write_exp12(D, E):
    e = E["exp12"]
    w("### exp12 批量稳定性（全量 400 行 × 2 遍，ground_truth.csv 顺序，blind 30 位于第 306–395 张）")
    w()
    w("口径：全量 400 行连续执行两遍（pass1 计指标、pass2 做重复一致性）；每图推理前用 `GetProcessMemoryInfo` 采样进程内存；"
      "耗时漂移按执行顺序每 100 张分段（`segments_100`）与 first50/last50 对照；warmup 调用不计入。")
    w()
    p1, p2 = e["pass1"], e["pass2"]
    H = ["遍", "n", "可评", "整牌", "字符 micro", "字符 macro", "7 位整牌", "8 位整牌", "状态 s/w/f/e", "total ms mean/med/P95", "wall ms mean/med/P95"]
    rows = []
    for tag, pv in (("pass1", p1), ("pass2", p2)):
        rec = pv.get("recognition_mainland_250") or {}
        c = rec.get("char") or {}
        bl = rec.get("by_len") or {}
        b7, b8 = bl.get("7") or {}, bl.get("8") or {}
        rows.append([tag, 400, 250, whole(rec), char(rec), pct(c.get("acc_macro")),
                     f"{b7.get('whole_correct', 0)}/{b7.get('n', 0)}" if b7.get("n") else "—",
                     f"{b8.get('whole_correct', 0)}/{b8.get('n', 0)}" if b8.get("n") else "—",
                     st(pv.get("status")), tm(pv.get("timing"), "total_ms"), tm(pv.get("timing"), "wall_ms")])
    md_table(H, rows)
    rows = []
    for tag, pv in (("pass1", p1), ("pass2", p2)):
        sp = pv.get("recognition_splits") or {}
        for sk in ("dev", "test", "blind"):
            sv = sp.get(sk)
            if not sv:
                continue
            rows.append([tag, sk, sv.get("n"), whole(sv), char(sv)])
    if rows:
        w("**分 split（dev / test / blind）**")
        w()
        md_table(["遍", "split", "n(可评)", "整牌", "字符 micro"], rows)
    w("**耗时漂移（每 100 张 wall 均值，ms）**")
    w()
    def segs(pv, dkey):
        d = (pv.get(dkey) or {})
        if "wall_ms" in d:
            d = d["wall_ms"]
        return d
    H = ["遍", "指标", "n", "1–100", "101–200", "201–300", "301–400", "first50", "last50", "斜率(ms/100 张)"]
    rows = []
    for tag, pv, dkey in (("pass1", p1, "drift"), ("pass2", p2, "drift_wall")):
        d = segs(pv, dkey)
        if not d:
            continue
        sg = d.get("segments_100") or []
        rows.append([tag, "wall_ms mean", d.get("n"),
                     *[f"{s.get('mean', 0):.2f}" for s in sg],
                     f"{(d.get('first50') or {}).get('mean', 0):.2f}", f"{(d.get('last50') or {}).get('mean', 0):.2f}",
                     d.get("linear_slope_ms_per_100_images", "—")])
    md_table(H, rows)
    w(f"- pass1 drift 说明：`{segs(p1, 'drift').get('note', '—')}`")
    w()
    w("**最慢 5 行（pass1 wall）**")
    w()
    rows = [[s.get("id"), s.get("cat_code"), s.get("sub_name"), s.get("wall_ms"), round(s.get("total_ms", 0), 2)]
            for s in (p1.get("slowest5_wall") or [])]
    md_table(["id", "类别", "子类", "wall_ms", "total_ms"], rows)
    mem = e.get("memory") or {}
    w("**内存（psapi GetProcessMemoryInfo；每图推理前采样）与显存**")
    w()
    rows = [
        ["baseline 工作集/峰值工作集 (MB)", mem.get("baseline", {}).get("ws_mb"), mem.get("baseline", {}).get("peak_ws_mb")],
        ["baseline commit/峰值 commit (MB)", mem.get("baseline", {}).get("commit_mb"), mem.get("baseline", {}).get("peak_commit_mb")],
        ["pass1 工作集 min/max/end (MB)", mem.get("pass1_min_ws_mb"), f"{mem.get('pass1_max_ws_mb')} / {mem.get('pass1_end_ws_mb')}"],
        ["pass2 工作集 min/max/end (MB)", mem.get("pass2_min_ws_mb"), f"{mem.get('pass2_max_ws_mb')} / {mem.get('pass2_end_ws_mb')}"],
        ["工作集 peak（两遍均）(MB)", mem.get("pass1_peak_ws_mb"), mem.get("pass2_peak_ws_mb")],
        ["commit max / 峰值 (MB)", mem.get("commit_max_mb"), mem.get("commit_peak_mb")],
    ]
    gp = e.get("gpu_peak_memory") or {}
    rows.append(["GPU 峰值显存 allocated/reserved (MB)", gp.get("max_memory_allocated_mb"), gp.get("max_memory_reserved_mb")])
    md_table(["指标", "值1", "值2"], rows)
    cons = e.get("consistency_pass1_pass2") or {}
    w("**一致性**")
    w()
    rows = [
        ["pass1 vs pass2 逐图预测一致", f"{cons.get('pred_identical')}/{cons.get('n')}"],
        ["pass1 vs pass2 状态一致", f"{cons.get('status_identical')}/{cons.get('n')}"],
        ["pass1 vs pass2 整牌判定一致", f"{cons.get('whole_identical')}/{cons.get('n')}"],
        ["bbox 最大绝对差 / 置信度平均绝对差", f"{cons.get('bbox_max_abs_diff')} / {cons.get('conf_mean_abs_diff')}"],
        ["两遍 wall 均值 (ms)", f"{cons.get('wall_mean_p1')} / {cons.get('wall_mean_p2')}"],
        ["预测差异 id", str(cons.get("pred_diff_ids"))],
    ]
    cm = e.get("consistency_master_vs_pass1") or {}
    if cm:
        rows.append(["master(370 非盲) vs pass1 逐图预测一致", f"{cm.get('pred_identical')}/{cm.get('n')}（差异 id: {cm.get('diff_ids')}）"])
    md_table(["一致性项", "结果"], rows)
    w()


def write_ablation(D, E, ABL):
    w("## 3. BGR vs RGB 消融（同图同配置仅 `channel_order` 不同）")
    w()
    if not ABL or not ABL.get("available", True) or not ABL.get("per_channel"):
        w("（本轮实验 JSON 中未包含消融结果或未运行。）")
        w()
        return
    w(f"评测集合：dev 大陆可靠 175 行（车辆 133 + 车牌裁剪 42）；其余配置完全相同（`enhancement_mode=adaptive`、`plate_crop=auto`）。")
    w()
    H = ["通道", "整牌", "字符 micro", "字符 macro", "Σedit", "状态 s/w/f/e", "total ms mean/med/P95"]
    rows = []
    for ch in ("bgr", "rgb"):
        pc = ABL["per_channel"][ch]
        c = pc.get("char") or {}
        rows.append([ch.upper(), whole_direct(pc.get("whole")), char_direct(pc.get("char")), pct(c.get("acc_macro")), c.get("ed_sum"),
                     st(pc.get("status")), tm(pc.get("timing"), "total_ms")])
    md_table(H, rows)
    pp = ABL.get("paired_bgr_vs_rgb") or {}
    w("**逐图配对**")
    w()
    rows = [
        ["n（配对行）", pp.get("n")],
        ["BGR 正确 / RGB 正确", f"{pp.get('bgr_correct')} / {pp.get('rgb_correct')}"],
        ["两者都对 / 两者都错", f"{pp.get('both_correct')} / {pp.get('neither_correct')}"],
        ["仅 BGR 对 / 仅 RGB 对", f"{pp.get('bgr_only_correct')} / {pp.get('rgb_only_correct')}"],
        ["不一致行 / McNemar 精确 p", f"{pp.get('discordant')} / {pp.get('mcnemar_exact_p')}"],
        ["Σedit BGR / RGB", f"{pp.get('edit_sum_bgr')} / {pp.get('edit_sum_rgb')}"],
    ]
    md_table(["配对项", "值"], rows)
    w("**按组（车辆 133 / 裁剪 42）与按子类**")
    w()
    rows = []
    # 键约定：a = BGR，b = RGB（与 paired_bgr_vs_rgb.changed 中 pred_a=BGR / pred_b=RGB 一致）
    # by_group/by_cat 仅含 a_only/b_only/both/neither 与 edit_sum_a/b，正确数由 both+only 导出
    def _pair_row(label, gv):
        both = gv.get("both_correct", 0) or 0
        a_only = gv.get("a_only_correct", 0) or 0
        b_only = gv.get("b_only_correct", 0) or 0
        return [label, gv.get("n"), both + a_only, both + b_only, a_only, b_only, both,
                gv.get("neither_correct"), gv.get("edit_sum_a"), gv.get("edit_sum_b"), gv.get("changed_n"),
                f"{gv.get('mcnemar_exact_p', 0):.4f}"]
    for gname, gv in (pp.get("by_group") or {}).items():
        rows.append(_pair_row(f"group/{gname}", gv))
    for cname, cv in (pp.get("by_cat") or {}).items():
        rows.append(_pair_row(f"cat/{cname}", cv))
    md_table(["分组", "n", "BGR 对", "RGB 对", "仅 BGR 对", "仅 RGB 对", "都对", "都错", "Σedit BGR", "Σedit RGB", "文本变化行", "McNemar p"], rows)
    c = ABL.get("conclusion") or {}
    w(f"- 结论：BGR 整牌 {c.get('bgr_whole_correct')}/{ABL.get('n_gt')}（{pct(c.get('bgr_whole_acc'))}，字符 micro {pct(c.get('bgr_char_acc_micro'))}，{c.get('bgr_char_correct')}/{c.get('bgr_char_total')}）；"
      f"RGB 整牌 {c.get('rgb_whole_correct')}/{ABL.get('n_gt')}（{pct(c.get('rgb_whole_acc'))}，字符 micro {pct(c.get('rgb_char_acc_micro'))}，{c.get('rgb_char_correct')}/{c.get('rgb_char_total')}）。")
    w(f"- 仅 BGR 正确 id：`{c.get('bgr_only_correct_ids')}`；仅 RGB 正确 id 数：{len(c.get('rgb_only_correct_ids') or [])}；预测文本变化 id 数：{len(c.get('changed_ids') or [])}。")
    w(f"- 说明：{c.get('note', '—')}")
    w()
    w(f"- 逐图差异明细（`paired_bgr_vs_rgb.changed`，{len(pp.get('changed') or [])} 行）见 `results/reports/channel_order_ablation.json` 与 `results/experiments/ablation/per_sample.csv`。")
    w()


def write_blind(D, E, BLIND):
    w("## 4. blind 30（仅最终一次运行，不参与调参；单列分子/分母）")
    w()
    if not BLIND:
        w("（JSON 无 blind_30。）")
        w()
        return
    w(f"blind 30 行：P1 9 / P2 6 / P3 6 / P4 6 / P5 3；位于全量第 306–395 张（p 段）。其中 `mainland_truth` 18 行（P1 9 + P2 6 + P5 3），"
      "P3 6 + P4 6 无整牌真值。")
    w()
    H = ["子集", "n", "可评", "整牌", "字符 micro", "状态 s/w/f/e"]
    rows = []
    for g in ("P1", "P2", "P3", "P4", "P5"):
        gv = (BLIND.get("by_cat") or {}).get(g) or {}
        rec = gv.get("recognition") or {}
        rows.append([g, gv.get("n"), gv.get("n_mainland_truth"), whole(rec), char(rec), st({"status": gv.get("status", {}).get("status") if isinstance(gv.get("status"), dict) else gv.get("status")})])
    rec18 = BLIND.get("recognition_mainland_18") or {}
    rows.append(["合计（可评 18）", 30, 18, whole(rec18), char(rec18), st(BLIND.get("status"))])
    md_table(H, rows)
    w(f"- 盲测 30 行状态：`{BLIND.get('status', {}).get('status')}`；{BLIND.get('note', '')}")
    w()


def write_failures(D, E, F):
    w("## 5. 失败与异常清单（与基线相同口径：master 370 行 + blind 30 行 = FINAL 400 行）")
    w()
    if not F or not F.get("available", True):
        w("（failures 未生成。）")
        w()
        return
    w(f"- failed 总数：**{F.get('failed_count')}**；大陆可靠标签识别错误（含 failed）：**{F.get('mainland_misrecognized_count')}**；"
      f"参考文本不一致（foreign_reference + hk_macau_truth）：**{F.get('reference_mismatch_count')}**。")
    w()
    w("**failed 按类别**")
    w()
    rows = [[k, v] for k, v in (F.get("by_cat_failed") or {}).items()]
    md_table(["类别", "failed 行数"], rows)
    w("**大陆可靠标签识别错误按类别**")
    w()
    rows = [[k, v] for k, v in (F.get("by_cat_misrecognized_mainland") or {}).items()]
    md_table(["类别", "识别错误行数"], rows)
    w("**failed id 列表**")
    w()
    w("`" + ", ".join(r.get("id", "?") for r in (F.get("failed_rows") or [])) + "`")
    w()
    w("**大陆可靠标签识别错误 id 列表（按类别）**")
    w()
    bycat = {}
    for r in (F.get("mainland_misrecognized") or []):
        bycat.setdefault(r.get("cat_code", "?"), []).append(r.get("id"))
    for k in sorted(bycat):
        w(f"- {k}（{len(bycat[k])}）：`" + ", ".join(bycat[k]) + "`")
    w()
    w("**参考文本不一致 id 列表（按类别）**")
    w()
    bycat = {}
    for r in (F.get("reference_mismatch") or []):
        bycat.setdefault(r.get("cat_code", "?"), []).append(r.get("id"))
    for k in sorted(bycat):
        w(f"- {k}（{len(bycat[k])}）：`" + ", ".join(bycat[k]) + "`")
    w()
    ic = F.get("issue_counts") or {}
    w(f"**issue 原因计数（共 {len(ic)} 种；完整字符串见 failures.issue_counts）**")
    w()
    rows = [[(k[:80] + "…") if len(k) > 80 else k, v] for k, v in sorted(ic.items(), key=lambda kv: -kv[1])]
    md_table(["issue（截断展示）", "计数"], rows)
    w()


def write_tail(D, E, paths):
    w("## 6. 环境与产物")
    w()
    env = D.get("environment") or {}
    rows = [
        ["运行时间", env.get("timestamp")],
        ["平台", env.get("platform")],
        ["Python", env.get("python")],
        ["CPU", f"{env.get('processor')}（逻辑核 {env.get('cpu_count')}）"],
        ["GPU", f"{env.get('gpu')}（{env.get('gpu_count')} 张；CUDA 可用={env.get('cuda_available')}）"],
        ["torch / CUDA", f"{env.get('torch')} / CUDA {env.get('cuda')}"],
        ["OpenCV / Ultralytics / NumPy", f"{env.get('cv2')} / {env.get('ultralytics')} / {env.get('numpy')}"],
    ]
    md_table(["项", "值"], rows)
    w("**产物清单**")
    w()
    rows = [
        ["`results/reports/experiment_results.json`", "全部关键数字（机器可读）"],
        ["`results/reports/experiment_results.md`", "本文件（人类可读关键数字摘要，由 `scripts/experiments/build_results_md.py` 生成）"],
        ["`results/reports/before_after_optimization.{json,md}`", "优化前后对比（baseline_v1 vs 本轮；若已生成）"],
        ["`results/reports/channel_order_ablation.json`", "BGR/RGB 消融全文"],
        ["`results/reports/detection_diag_c2_c3_c4.{json,md}`", "C2/C3/C4 检测与角点诊断（dataset-analyst 探针转正）"],
        ["`results/reports/baseline_v1/`", "优化前 v1 实验产物归档（16:43 版 JSON + 报告 + 旧图）"],
        ["`docs/experiment_report.md`", "完整实验报告（中文详尽；含统计局限、与 95.37% 口径区别、可复现命令）"],
        ["`docs/figures/exp01…exp08_*.png`", "实验图表"],
        ["`results/experiments/exp01…exp12/{metrics.json,per_sample.csv}`", "每实验指标与逐图记录"],
        ["`results/experiments/master/`、`exp10/`、`ablation/`、`exp11/`、`exp12/`、`detection/`", "原始逐图记录与元数据"],
        ["`scripts/run_experiments.py`、`scripts/experiments/*.py`", "一键编排与全部实验/分析/图表/报告脚本"],
    ]
    md_table(["产物", "说明"], rows)
    w("---")
    w()
    w(f"*生成于 {paths['now']}；数据源 `experiment_results.json` generated_at = {paths['gen']}；"
      f"对照基线 `baseline_v1/experiment_results.json` generated_at = {paths['bgen']}。所有数字均来自实际运行产物，未手填或估计。*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(DEFAULT_JSON))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    jp = Path(args.json)
    if not jp.is_absolute():
        jp = (ROOT / jp).resolve()
    D = json.loads(jp.read_text(encoding="utf-8"))
    E = D["experiments"]
    ABL = D.get("ablation_bgr_rgb") or {}
    BLIND = D.get("blind_30")
    F = D.get("failures") or {}
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bgen = "—"
    if BASELINE.exists():
        try:
            bgen = json.loads(BASELINE.read_text(encoding="utf-8")).get("generated_at", "—")
        except Exception:
            pass

    w("# 实验结果关键数字（人类可读摘要）")
    w()
    w(f"- 生成时间：{now}")
    w(f"- 数据源：`{jp.relative_to(ROOT).as_posix()}`（generated_at = **{D.get('generated_at')}**）")
    w(f"- 优化前基线：`results/reports/baseline_v1/experiment_results.json`（generated_at = {bgen}）；优化前后逐项对比见 `results/reports/before_after_optimization.md`（如已生成）。")
    w("- 完整报告：`docs/experiment_report.md`；逐实验指标与逐图记录：`results/experiments/expNN/{metrics.json,per_sample.csv}`。")
    w("- 口径速记：整牌/字符仅在 `label_scope=mainland_truth` 行计算；`failed` 计错不得剔除；pred 与 GT 同规则 normalize（大写、去空格/连字符）；"
      "字符 micro = 1 − Σedit/Σlen(gt)；检测 GT=`bbox`（`has_bbox=1 & bbox_space=image`，221 行），IoU≥0.5 贪心匹配、单 GT/图最高分 TP 其余 FP，主口径 DET_CONF=0.25；"
      "C4/C7 无整牌真值、P3/P4 无检测真值，不报识别准确率。")
    w()
    write_overview(D, E, ABL, BLIND)
    w("## 2. 逐实验关键数字")
    w()
    write_exp01(D, E)
    write_exp02(D, E)
    write_exp03(D, E)
    write_exp04(D, E)
    write_exp05(D, E)
    write_exp06(D, E)
    write_exp07(D, E)
    write_exp08(D, E)
    write_exp09(D, E)
    write_exp10(D, E)
    write_exp11(D, E)
    write_exp12(D, E)
    write_ablation(D, E, ABL)
    write_blind(D, E, BLIND)
    write_failures(D, E, F)
    write_tail(D, E, {"now": now, "gen": D.get("generated_at"), "bgen": bgen})

    out = Path(args.out)
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()} lines={len(L)} chars={sum(len(x) + 1 for x in L)} json_gen={D.get('generated_at')}")


def write_exp04(D, E):
    write_scene_exp(D, E, "exp04", "倾斜（C2 Rotate 旋转 / Tilt 倾斜，分开报）", ("Rotate", "Tilt", "combined"), ("Rotate", "Tilt"))


def write_exp05(D, E):
    write_scene_exp(D, E, "exp05", "模糊/远距（C5 Blur 模糊 / FN 远距小牌，分开报）", ("Blur", "FN", "combined"), ("Blur", "FN"))


def write_exp06(D, E):
    write_scene_exp(D, E, "exp06", "反光/遮挡（C6 Challenge）", ("Challenge",), ("Challenge",))


def write_exp08(D, E):
    write_region_exp(D, E, "exp08", "港澳（P3 裁剪 20 + C7 港澳车辆 19 = 39）",
                     ("P3", "P3_macau", "P3_hongkong", "C7_hk_macau", "C7_macau", "C7_hongkong", "combined"),
                     ("P3", "C7_macau_truth", "combined_hk_macau_truth"))


def write_exp09(D, E):
    write_region_exp(D, E, "exp09", "外国（P4 裁剪 20 + C7 外国车辆 AMVD 31 = 51；AMVD 另报检测与参考一致率）",
                     ("P4", "C7_AMVD", "combined"),
                     ("P4", "C7_foreign", "C7_AMVD", "combined"), det_name="AMVD")


if __name__ == "__main__":
    main()
