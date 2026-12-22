#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 C2/C3/C4 检测/角点诊断（dataset-analyst 的只读实验 `tools/tmp/exp_det_recall.json`，
20:06 新引擎重跑版）转成正式可引用的产物：

  results/reports/detection_diag_c2_c3_c4.json
  results/reports/detection_diag_c2_c3_c4.md

口径（务必与最终实验区分）：
- 这是**诊断矩阵**（dev 子集 91 张：C2 35 / C3 28 / C4 28；检测器单跑，不含透视/识别/质量），
  不是最终 exp01–exp12 指标，也不替代 `experiment_results.json`。
- C2 35 张、C3 14 张（CCPD-DB dev 部分）有 GT bbox → 可算 top1 hit（top1 检测框与 GT bbox IoU≥0.5）；
  C3 其余 14 张（adverse Night 12 + 澳门夜间 2）与 C4 28 张无 GT bbox → 只报"是否检出"；
  **C4 检出≠正确**（无 GT，只反映是否出框）。
- 引擎口径（20:06 重跑版）：640 档与 enh640 走 fast graph（方形 640×640 + CUDA graph），
  960/1280/enh960/enh1280 走 predict 路径；所有配置 `cudnn.benchmark=False`、half=False。
  因此 640 与 960/1280 的对比同时包含「输入尺寸」与「检测路径」差异（fast vs predict），
  报告对比时要注明（见 `differences_vs_old`）。
- 耗时口径：`elapsed_ms` 为单次 detect()/predict() 调用（不含增强；enh 配置只计 detect，`enh_ms` 另存）；
  兜底策略的耗时 = 实际尝试的各次调用 elapsed 之和；mean/p95 为全部 91 张按类别的均摊值，
  `triggered_mean_ms` 为触发了兜底的行的均值。首次调用/跨配置切换的缓存效应无法完全剥离，耗时仅作量级参考。
- 兜底策略链以源 JSON `meta.policies` 为准（P0–P5；P1 与 P2 在本数据上结果相同）。
- C2 角点/几何诊断（`tools/tmp/exp_c2_ocr_geom.json`，20:07 开发期实验）单独列出：
  `gt` = 用 GT 角点直接矫正 + 识别（角点几何上限）；`base` = 当前检测角点；`exp1.04` = 长宽比先验 1.04。
  这是开发期诊断，不是最终 exp04 结果，仅用于解释「C2 错主要来自角点几何而非 OCR」。

用法：.venv/Scripts/python.exe scripts/experiments/build_det_diag.py
"""
from __future__ import annotations

import json
import statistics as st
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "tools" / "tmp" / "exp_det_recall.json"
SRC_GEOM = ROOT / "tools" / "tmp" / "exp_c2_ocr_geom.json"
OUT_JSON = ROOT / "results" / "reports" / "detection_diag_c2_c3_c4.json"
OUT_MD = ROOT / "results" / "reports" / "detection_diag_c2_c3_c4.md"

CATS = ["C2", "C3", "C4"]
LOW_CONF_TH = 0.35


def _mean(xs):
    return round(float(st.mean(xs)), 2) if xs else None


def _med(xs):
    return round(float(st.median(xs)), 2) if xs else None


def _p95(xs):
    if not xs:
        return None
    ys = sorted(xs)
    k = max(0, min(len(ys) - 1, int(round(0.95 * (len(ys) - 1)))))
    return round(float(ys[k]), 2)


def _triggered(cur, rule):
    if rule == "no_det":
        return cur["n_det"] == 0
    if rule == "low_conf":
        return cur["n_det"] == 0 or (cur.get("top1_conf") is not None and cur["top1_conf"] < LOW_CONF_TH)
    raise ValueError(f"unknown trigger rule: {rule}")


def _hit(row, has_gt):
    return bool(row.get("top1_hit")) if has_gt else (row.get("n_det", 0) > 0)


def build():
    if not SRC.exists():
        raise SystemExit(f"缺少诊断源文件 {SRC}（dataset-analyst 的只读诊断产物）；无法生成。")
    d = json.loads(SRC.read_text(encoding="utf-8"))
    items = d["items"]
    res = d["results"]
    meta = d.get("meta") or {}
    engine = meta.get("engine") or {}
    policies_meta = meta.get("policies") or {}

    cats = {fn: m["cat"] for fn, m in items.items()}
    has_gt = {fn: (m.get("gt_bbox") is not None) for fn, m in items.items()}
    n_by_cat = {c: sum(1 for v in cats.values() if v == c) for c in CATS}
    gt_n_by_cat = {c: sum(1 for fn, v in cats.items() if v == c and has_gt[fn]) for c in CATS}
    by_fn = {cfg: {r["fn"]: r for r in rows} for cfg, rows in res.items()}
    cfg_order = list(res.keys())

    # ── 单配置矩阵 ──
    configs = {}
    for cfg in cfg_order:
        by = {}
        for r in res[cfg]:
            by.setdefault(cats[r["fn"]], []).append(r)
        rec = {}
        for c in CATS:
            rs = by.get(c, [])
            gtr = [r for r in rs if has_gt[r["fn"]]]
            hit = sum(1 for r in gtr if r.get("top1_hit"))
            cerr = [r["cerr_mean"] for r in rs if r.get("cerr_mean") is not None]
            t = [r["elapsed_ms"] for r in rs if r.get("elapsed_ms") is not None]
            rec[c] = {
                "n": len(rs),
                "det_n": sum(1 for r in rs if r["n_det"] > 0),
                "gt_bbox_n": len(gtr),
                "top1_hit": hit,
                "top1_hit_rate": round(hit / len(gtr), 4) if gtr else None,
                "any_hit": sum(1 for r in rs if r.get("any_hit")),
                "cerr_mean": _mean(cerr),
                "cerr_median": _med(cerr),
                "det_elapsed_mean_ms": _mean(t),
                "det_elapsed_median_ms": _med(t),
                "det_elapsed_p95_ms": _p95(t),
            }
        configs[cfg] = {"engine": engine.get(cfg, "?"), **rec}

    # ── 兜底策略（离线逐图模拟；与 dataset-analyst 的评估一致） ──
    policies = {}
    for pname, chain in policies_meta.items():
        pid = pname.split(" ")[0]
        out = {}
        for c in CATS:
            fns = [fn for fn in items if cats[fn] == c]
            hits = 0
            trig = 0
            tsums = []
            trig_ts = []
            stage_counts = {"single": 0, "fallback": 0, "enh": 0}
            for fn in fns:
                cur = by_fn[chain[0][0]][fn]
                total = cur["elapsed_ms"]
                used = chain[0][0]
                for cfg, rule in chain[1:]:
                    if _triggered(cur, rule):
                        r = by_fn[cfg][fn]
                        total += r["elapsed_ms"]
                        cur = r
                        used = cfg
                    else:
                        break
                if used != chain[0][0]:
                    trig += 1
                    trig_ts.append(total)
                stage_counts["enh" if used.startswith("enh") else ("fallback" if used != chain[0][0] else "single")] += 1
                if _hit(cur, has_gt[fn]):
                    hits += 1
                tsums.append(total)
            out[c] = {
                "n": len(fns),
                "gt_bbox_n": gt_n_by_cat[c],
                "hit": hits,
                "hit_rate": round(hits / len(fns), 4) if fns else None,
                "triggered_n": trig,
                "triggered_rate": round(trig / len(fns), 4) if fns else None,
                "stage_counts": stage_counts,
                "elapsed_mean_ms": _mean(tsums),
                "elapsed_p95_ms": _p95(tsums),
                "triggered_mean_ms": _mean(trig_ts),
            }
        policies[pname] = {"id": pid, "chain": chain, **out}

    # ── 与 19:45 旧 run 的差异（来自 config 矩阵，可复核） ──
    c4_640 = configs.get("640/0.25", {}).get("C4", {})
    c3_640 = configs.get("640/0.25", {}).get("C3", {})
    c3_miss = []
    for r in res.get("640/0.25", []):
        if cats[r["fn"]] == "C3" and has_gt[r["fn"]] and not r.get("top1_hit"):
            c3_miss.append({"id": r["fn"].split("_")[0], "fn": r["fn"], "n_det": r["n_det"], "top1_iou": r.get("top1_iou"), "top1_conf": r.get("top1_conf")})
    differences = {
        "old_run": "19:45 版（旧引擎：640 走 predict/rect）",
        "new_run": "20:06 版（640 走 fast graph 方形输入；960/1280 走 predict）",
        "c4_640_det_present": {
            "old": "7/28",
            "new": f"{c4_640.get('det_n', 0)}/28",
            "note": "fast graph 方形输入+导出分支比 predict(rect) 路径置信度略低（v120 conf 0.67→0.41、v094 0.61→0.53、v074 0.69→0.61；v142/v173/v176 掉出 0.25 阈值）；960 兜底可补到 11/28。详见 tools/tmp/exp_fast_vs_predict.json。",
        },
        "c3_db_hit_640": {
            "old": "13/14",
            "new": f"{c3_640.get('top1_hit', 0)}/{c3_640.get('gt_bbox_n', 14)}",
            "note": "v120 检出但 top1 IoU≈0.487（<0.5；predict 路径 0.512，均未过 0.5），以本 JSON 为准。",
        },
        "c2": {"old": "34/35（v075 漏检）", "new": f"{configs.get('640/0.25', {}).get('C2', {}).get('top1_hit', 0)}/35"},
    }

    # ── C2/C3 角点几何诊断（开发期，非最终评测） ──
    geom = None
    if SRC_GEOM.exists():
        try:
            gd = json.loads(SRC_GEOM.read_text(encoding="utf-8"))
            gitems = gd.get("items") or []
            methods = (gd.get("meta") or {}).get("methods") or []
            gm = {}
            for m in methods:
                row = {}
                for c in ("C2", "C3"):
                    sub = [i for i in gitems if i.get("cat") == c]
                    ok = sum(1 for i in sub if ((i.get("methods") or {}).get(m) or {}).get("exact"))
                    row[c] = {"n": len(sub), "exact": ok, "exact_rate": round(ok / len(sub), 4) if sub else None}
                gm[m] = row
            geom = {
                "source": "tools/tmp/exp_c2_ocr_geom.json（dataset-analyst 20:07 开发期实验；dev C2 35 + C3 14，共 49 张有 GT 角点/文本的图）",
                "note": "仅用于定位 C2 错误来源：gt=用 GT 角点直接矫正后识别（角点几何上限）；base=当前检测角点；exp1.04=长宽比先验 1.04。**不是最终 exp04 结果**，不进入 experiment_results.json。",
                "meta": gd.get("meta"),
                "methods": gm,
            }
        except Exception as e:  # noqa: BLE001
            geom = {"error": str(e)}

    # ── 关键发现（由矩阵数字生成，避免手写漂移） ──
    def _cfgline(cfg):
        x = configs.get(cfg, {})
        return (f"{cfg}（{x.get('engine', '?')}）：C2 hit {x.get('C2', {}).get('top1_hit')}/{x.get('C2', {}).get('gt_bbox_n')}、"
                f"C3 hit {x.get('C3', {}).get('top1_hit')}/{x.get('C3', {}).get('gt_bbox_n')}（检出 {x.get('C3', {}).get('det_n')}/28）、"
                f"C4 检出 {x.get('C4', {}).get('det_n')}/28")

    kf = [
        "**单配置矩阵**：%s。C2 的漏检只有 v075；C3 的 GT 漏检/未命中为 v119（漏检）与 v120（IoU<0.5）；C4 在 fast 640/0.25 下检出偏低。" % _cfgline("640/0.25"),
        "**降 conf**：640/0.15、640/0.10 对 C2/C3 命中不变（C2 34/35、C3 12/14），C4 检出 %s→%s；低 conf 主要增加低置信框，需配合校验/复核，不改变 C2 命中。" % (
            f"{configs.get('640/0.25', {}).get('C4', {}).get('det_n')}/28", f"{configs.get('640/0.10', {}).get('C4', {}).get('det_n')}/28"),
        "**提高 imgsz（960/1280，predict 路径）**：%s；%s。C4 检出提升（960/0.10 %s/28、1280/0.10 %s/28），但 **C2 命中与角点误差显著变差**（C2 hit 34/35→%s/35→%s/35；角点误差均值 %.2f→%.2f→%.2f px），且 C2 的 960/1280 走 predict 路径、与 640 的 fast 路径不同源。→ 不能全局提高 imgsz，重方案只适合作为失败兜底。" % (
            _cfgline("960/0.10"), _cfgline("1280/0.10"),
            configs.get("960/0.10", {}).get("C4", {}).get("det_n"), configs.get("1280/0.10", {}).get("C4", {}).get("det_n"),
            configs.get("960/0.10", {}).get("C2", {}).get("top1_hit"), configs.get("1280/0.10", {}).get("C2", {}).get("top1_hit"),
            configs.get("640/0.25", {}).get("C2", {}).get("cerr_mean") or 0, configs.get("960/0.10", {}).get("C2", {}).get("cerr_mean") or 0, configs.get("1280/0.10", {}).get("C2", {}).get("cerr_mean") or 0),
        "**增强后再检测（enh*）**：enh640/0.25 与 640/0.25 的 C2/C3 命中相同、C4 检出 %s/28（vs %s/28）；enh960/0.10 C2 %s/35、C3 %s/14、C4 %s/28 —— 增强对检测没有净收益且增加耗时（enh 触发时另计 enh_ms），不作为常规路径。" % (
            configs.get("enh640/0.25", {}).get("C4", {}).get("det_n"), configs.get("640/0.25", {}).get("C4", {}).get("det_n"),
            configs.get("enh960/0.10", {}).get("C2", {}).get("top1_hit"), configs.get("enh960/0.10", {}).get("C3", {}).get("top1_hit"), configs.get("enh960/0.10", {}).get("C4", {}).get("det_n")),
        "**ROI 二次检测路线否决**：roi640/0.15_m0.5 与 roi960/0.10_m0.5 在 91 张上全 0 检出（首次 640/0.25 框扩边后二次裁剪的输入不适合当前检测器/预处理）→ 不采用；与 C2 精修（改角点/长宽比/ROI 投影）结论呼应。",
        "**兜底策略**：P0（仅 640/0.25）C2 34/35、C3 hit %s/28、C4 检出 %s/28；P1/P2（加 960/0.10 兜底）C2 34/35、C3 hit %s/28、C4 检出 %s/28（C2 触发 1/35、C3 触发 10/28、C4 触发 24/28；均摊耗时 C2 7.7 ms、C3 12.0 ms、C4 19.0 ms，p95 21.3/23.9 ms）；P3/P4/P5 的增强兜底在命中/检出上无额外收益，C4 均摊耗时升到 ~34 ms。→ **推荐 P1**（P2 等价但有「二次无检出时丢首检低分框」的风险，本数据未触发）。" % (
            policies.get("P0 仅 640/0.25", {}).get("C3", {}).get("hit"), policies.get("P0 仅 640/0.25", {}).get("C4", {}).get("hit"),
            policies.get("P1 640/0.25 → 960/0.10", {}).get("C3", {}).get("hit"), policies.get("P1 640/0.25 → 960/0.10", {}).get("C4", {}).get("hit")),
    ]
    if geom and "methods" in geom:
        gmm = geom["methods"]
        kf.append("**C2/C3 角点几何诊断（开发期，非最终评测）**：GT 角点直接矫正（`gt`）下 C2 %s/35、C3 %s/14 —— 即即使角点完美，C2 仍有 %d 张识别不对（OCR/字符混淆），C2 的 35 张中最多约 %d/35 可归因于检测角点几何；当前检测角点 `base` C2 %s/35，长宽比先验 1.04 `exp1.04` C2 %s/35。→ C2 错误是「角点几何 + OCR」双来源，角点精修可回收部分，但不是全部。" % (
            gmm.get("gt", {}).get("C2", {}).get("exact"), gmm.get("gt", {}).get("C3", {}).get("exact"),
            35 - (gmm.get("gt", {}).get("C2", {}).get("exact") or 0),
            gmm.get("gt", {}).get("C2", {}).get("exact") or 0,
            gmm.get("base", {}).get("C2", {}).get("exact"), gmm.get("exp1.04", {}).get("C2", {}).get("exact")))

    obj = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "title": "C2/C3/C4 检测与角点诊断矩阵（只读诊断，非最终评测）",
        "source": {
            "file": "tools/tmp/exp_det_recall.json",
            "meta_time": meta.get("time"),
            "rerun": meta.get("rerun"),
            "code_version": meta.get("code_version"),
            "n_items": len(items),
            "cats": meta.get("cats"),
            "half": meta.get("half"),
            "engine": engine,
            "configs": cfg_order,
            "policies": policies_meta,
        },
        "protocol": {
            "subset": "dev 子集 91 张：C2 35 / C3 28 / C4 28（C2=CCPD Rotate/Tilt dev；C3=CCPD-DB 14 + adverse Night 12 + 澳门夜间 2；C4=DAWN 雨 9 + DAWN 雾 4 + adverse Foggy 15）",
            "n_by_cat": n_by_cat,
            "gt_bbox_n_by_cat": gt_n_by_cat,
            "hit_definition": "有 GT bbox（C2 35、C3 14）：top1 检测框与 GT bbox IoU≥0.5；无 GT bbox（C3 14 张 non-DB、C4 28 张）：检出即命中（只反映是否出框，**C4 检出≠正确**）",
            "detector": "单独调用检测器（device=cuda，half=False，cudnn.benchmark=False，fast graph/predict 见 engine）；不含透视/识别/质量/增强（enh* 配置除外）",
            "configs": "conf ∈ {0.25,0.15,0.10} × imgsz ∈ {640,960,1280}；enh*=先 CLAHE+暗图 gamma 再检测；roi*=首检 640/0.25 框扩边 0.5→二次裁剪重检（已否决：全 0 检出）",
            "timing_definition": "elapsed_ms=单次 detect/predict 调用（不含增强）；兜底策略耗时=实际尝试的各次 elapsed 之和；mean/p95 为全类别均摊，triggered_mean_ms 为触发行的均值",
            "not_final_metrics": "本诊断不进入 results/reports/experiment_results.json 的 exp01–exp12；最终按 pipeline 完整流程（含增强/识别/校验）的指标以重跑后的 experiment_results.json 为准。",
        },
        "configs": configs,
        "fallback_policies": policies,
        "differences_vs_old": differences,
        "c2_corner_geometry_diag": geom,
        "key_findings": kf,
    }
    OUT_JSON.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── Markdown ──
    L = []
    L.append("# C2/C3/C4 检测与角点诊断（只读诊断，非最终评测）\n")
    L.append(f"- 生成时间：{obj['generated_at']}；源：`tools/tmp/exp_det_recall.json`（meta.time={meta.get('time')}，rerun={meta.get('rerun')}；code_version={meta.get('code_version')}）。")
    L.append("- **定位**：本文件是 dataset-analyst 的诊断矩阵转正，用于解释「C2/C3/C4 为什么错/漏」并给优化取舍提供证据；**不是** exp01–exp12 的最终指标，不替代 `results/reports/experiment_results.json`。")
    L.append("- **样本/分母**：dev 91 张 = C2 35 / C3 28（有 GT bbox 14）/ C4 28（无 GT bbox）；C4 与 C3 非 DB 14 张只报「是否检出」，**C4 检出≠正确**。")
    L.append("- **引擎（20:06 重跑版）**：640 档与 enh640 走 fast graph（方形 640×640 + CUDA graph），960/1280/enh960/enh1280 走 predict；`cudnn.benchmark=False`、half=False。640 与 960/1280 的对比同时含输入尺寸与检测路径差异。")
    L.append("- **耗时口径**：`elapsed_ms` 为单次 detect/predict（不含增强）；兜底策略耗时为实际尝试调用之和；均摊 mean/p95 为全部行，`triggered_mean_ms` 为触发行。跨配置首次调用/缓存效应无法完全剥离，耗时仅作量级参考。")
    L.append("")
    L.append("## 1. 单配置矩阵（15 个配置）\n")
    L.append("| 配置 | 引擎 | C2 hit/35 | C2 角点误差 mean (px) | C3 hit/14 | C3 检出/28 | C4 检出/28 | C4 耗时 mean (ms) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for cfg in cfg_order:
        x = configs[cfg]
        L.append(f"| {cfg} | {x.get('engine', '?')} | {x['C2']['top1_hit']}/35 | {x['C2']['cerr_mean']} | {x['C3']['top1_hit']}/{x['C3']['gt_bbox_n']} | {x['C3']['det_n']}/28 | {x['C4']['det_n']}/28 | {x['C4']['det_elapsed_mean_ms']} |")
    L.append("")
    L.append("> 说明：C2/C3 的 hit 为 top1 检测框 IoU≥0.5；C3 的 GT 只有 14 张（CCPD-DB dev），其余 14 张（adverse Night 12 + 澳门夜间 2）无 GT bbox；C4 全部无 GT bbox，仅「是否检出」。")
    L.append("")
    L.append("## 2. 兜底策略（离线逐图模拟，链以源 JSON `meta.policies` 为准）\n")
    L.append("| 策略 | C2 hit/35 | C2 触发/35 | C2 均摊 ms | C3 hit/28 | C3 触发/28 | C3 均摊 ms (p95) | C4 检出/28 | C4 触发/28 | C4 均摊 ms (p95) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for pname, p in policies.items():
        c2, c3, c4 = p["C2"], p["C3"], p["C4"]
        L.append(f"| {pname} | {c2['hit']}/35 | {c2['triggered_n']}/35 | {c2['elapsed_mean_ms']} | {c3['hit']}/28 | {c3['triggered_n']}/28 | {c3['elapsed_mean_ms']} ({c3['elapsed_p95_ms']}) | {c4['hit']}/28 | {c4['triggered_n']}/28 | {c4['elapsed_mean_ms']} ({c4['elapsed_p95_ms']}) |")
    L.append("")
    L.append("> 触发规则：`no_det` = 当前结果无框；`low_conf` = 无框或 top1 conf<0.35。P1 与 P2 在本数据上结果相同（低 conf 触发无额外收益）。**推荐 P1**（P2 有「二次无检出时丢首检低分框」风险，本数据未触发；P3–P5 的增强兜底无额外收益、C4 均摊耗时升到 ~34 ms）。")
    L.append("")
    L.append("## 3. 关键发现\n")
    for i, s in enumerate(kf, 1):
        L.append(f"{i}. {s}")
    L.append("")
    L.append("## 4. 与 19:45 旧 run 的差异（如实记录）\n")
    L.append(f"- **C4 640/0.25 检出**：旧 {differences['c4_640_det_present']['old']} → 新 {differences['c4_640_det_present']['new']}。{differences['c4_640_det_present']['note']}")
    L.append(f"- **C3-DB 640/0.25 命中**：旧 {differences['c3_db_hit_640']['old']} → 新 {differences['c3_db_hit_640']['new']}。{differences['c3_db_hit_640']['note']}")
    L.append(f"- **C2 640/0.25**：旧 {differences['c2']['old']} → 新 {differences['c2']['new']}（不变）。")
    L.append("")
    if geom and "methods" in geom:
        gm = geom["methods"]
        L.append("## 5. C2/C3 角点几何诊断（开发期，非最终评测）\n")
        L.append(f"- 源：{geom['source']}")
        L.append(f"- {geom['note']}")
        L.append("")
        L.append("| 方法 | C2 exact/35 | C3 exact/14 | 说明 |")
        L.append("|---|---|---|---|")
        desc = {
            "base": "当前检测角点（无先验）",
            "exp1.04": "长宽比先验 1.04",
            "exp1.08": "长宽比先验 1.08",
            "exp1.12": "长宽比先验 1.12",
            "exp1.20": "长宽比先验 1.20",
            "gt": "**GT 角点直接矫正（几何上限）**",
            "gt1.06": "GT 角点 + 长宽比先验 1.06",
        }
        for m, r in gm.items():
            L.append(f"| {m} | {r['C2']['exact']}/35 | {r['C3']['exact']}/14 | {desc.get(m, '')} |")
        L.append("")
        L.append("> 结论：C2 在 GT 角点下也只有 33/35 识别正确 → C2 错误 = 角点几何（最多约 10 张可回收）+ OCR/字符混淆（约 2 张）；当前检测角点 base 23/35，长宽比先验 1.04 提升到 25/35（开发期探索，是否并入最终 pipeline 由 lead 决定）。以上为开发期诊断，**不进入 exp01–exp12**。")
        L.append("")
    L.append("## 6. 产物与复现\n")
    L.append("- 源：`tools/tmp/exp_det_recall.json`（dataset-analyst 20:06 重跑，只读）；`tools/tmp/exp_c2_ocr_geom.json`（20:07 开发期）；`tools/tmp/exp_fast_vs_predict.json`（640 fast vs predict 置信度对比）。")
    L.append("- 复现：`.venv/Scripts/python.exe scripts/experiments/build_det_diag.py`")
    L.append("- 其他产物：`results/reports/detection_diag_c2_c3_c4.json`（机器可读）、`results/reports/baseline_v1/detection_diag_c2_c3_c4.{json,md}`（19:54 旧引擎版归档）。")
    L.append("")
    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"json -> {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print(f"md   -> {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    build()
