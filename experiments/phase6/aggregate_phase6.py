"""汇总阶段六全部实验数据，生成 CSV 与 results/reports/phase6_*.json。"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments" / "phase6"
REPORT_DIR = ROOT / "results" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load(name: str) -> dict:
    return json.loads((EXP / name).read_text(encoding="utf-8"))


def percentile(vals, p):
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    s = sorted(vals)
    rank = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(rank)); hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (rank - lo))


def stats(vals):
    if not vals:
        return {}
    return {
        "mean": round(statistics.mean(vals), 4),
        "p50": round(percentile(vals, 50), 4),
        "p90": round(percentile(vals, 90), 4),
        "p95": round(percentile(vals, 95), 4),
        "p99": round(percentile(vals, 99), 4),
        "max": round(max(vals), 4),
        "min": round(min(vals), 4),
        "le_10ms": sum(1 for v in vals if v <= 10.0),
        "le_10ms_pct": round(sum(1 for v in vals if v <= 10.0) / len(vals), 4),
    }


def accuracy_metrics(items):
    known = [x for x in items if x.get("label_level") == "reliable" and x.get("gt")]
    correct = sum(1 for x in known if x.get("correct"))
    char_correct = sum(sum(1 for a, b in zip(x.get("auto_norm") or "", x["gt"]) if a == b) for x in known)
    char_total = sum(len(x["gt"]) for x in known)
    sc = Counter(x.get("status") for x in items)
    succ_rel = [x for x in known if x.get("status") == "success"]
    succ_correct = sum(1 for x in succ_rel if x.get("correct"))
    succ_all = sum(1 for x in items if x.get("status") == "success")
    return {
        "images": len(items),
        "reliable_gt": len(known),
        "plate_correct": correct,
        "plate_accuracy": round(correct / len(known), 6) if known else None,
        "char_correct": char_correct,
        "char_total": char_total,
        "char_accuracy": round(char_correct / char_total, 6) if char_total else None,
        "status_counts": dict(sc),
        "auto_coverage": round(succ_all / len(items), 6) if items else None,
        "auto_success_accuracy": round(succ_correct / len(succ_rel), 6) if succ_rel else None,
        "error_auto_release_rate": round(1 - succ_correct / len(succ_rel), 6) if succ_rel else None,
    }


def stage_breakdown(items):
    fields = [
        "read_ms", "core_e2e_ms", "wall_with_read_ms", "total_inference_time_ms",
        "detection_time_ms", "perspective_time_ms", "enhancement_time_ms",
        "recognition_time_ms", "quality_time_ms",
        "det_prepare_ms", "det_decode_ms", "det_forward_est_ms", "det_retry_ms", "scan_ms",
        "lpr_preprocess_ms", "lpr_forward_ms", "ctc_decode_ms",
        "validation_ms", "style_ms", "quality_ms", "lpr_other_ms",
    ]
    out = {}
    for f in fields:
        vals = [float(x[f]) for x in items if x.get(f) is not None]
        if vals:
            out[f] = stats(vals)
    return out


def histogram(vals, bins):
    counts = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        if i == len(bins) - 2:
            counts.append(sum(1 for v in vals if lo <= v <= hi))
        else:
            counts.append(sum(1 for v in vals if lo <= v < hi))
    return counts


# 载入全部数据
raw_names = ["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E4Q", "E6D"]
raw_data = {n: load(f"raw_{n}.json") for n in raw_names}
formal = {p: load(f"formal_{p}.json") for p in ("A", "B", "C")}
backends = {
    "backend_torch_fp16_E6": load("backend_torch_fp16_E6.json"),
    "backend_onnx_fp32_E6": load("backend_onnx_fp32_E6.json"),
    "backend_onnx_fp16_E6": load("backend_onnx_fp16_E6.json"),
}
det_eval = load("backend_detection_eval.json")
int8_report = load("int8_quantization_report.json")
load_times = load("profile_load_times.json")

# C 基准（raw E0 round 1；与 formal_C 签名一致）
base_items = raw_data["E0"]["rounds"][0]["per_image"]
base = {x["id"]: x for x in base_items}

config_meta = {
    "E0": {"profile": "C", "change": "原始全功能（对照基准）", "adopted": "C 对照基准"},
    "E1": {"profile": "E1", "change": "禁用 recognition_scan（legacy 一并关闭）", "adopted": "否"},
    "E2": {"profile": "E2", "change": "E1 + 禁用高分辨率重试 high_res_960", "adopted": "否"},
    "E3": {"profile": "E3", "change": "E2 + 禁用旋转重试", "adopted": "否"},
    "E4": {"profile": "E4", "change": "E3 + 禁用自适应增强", "adopted": "否"},
    "E5": {"profile": "E5", "change": "E4 + 精简透视几何（UPSCALE=1、关闭倾斜双几何）", "adopted": "否"},
    "E6": {"profile": "A", "change": "E5 + 跳过原图/车牌质量分析（正式 A 版等价配置）", "adopted": "是（A 版）"},
    "E4Q": {"profile": "B", "change": "E4 + 跳过质量分析，保留完整透视几何（正式 B 版等价配置）", "adopted": "是（B 版）"},
    "E6D": {"profile": "rejected", "change": "E5 + bbox 直裁（跳过透视）", "adopted": "否（准确率崩塌）"},
}
for p in ("A", "B", "C"):
    config_meta[f"formal_{p}"] = {
        "profile": p,
        "change": formal[p]["profile_meta"]["description"],
        "adopted": "是" if p in ("A", "B", "C") else "否",
    }

# ---------- benchmark.csv ----------
bench_rows = []
for n in raw_names:
    d = raw_data[n]
    for rd in d["rounds"]:
        items = rd["per_image"]
        agg = rd["aggregate"]
        am = accuracy_metrics(items)
        bench_rows.append({
            "config": n, "profile": config_meta[n]["profile"], "backend": "torch_fp32_graph",
            "source": f"raw_{n}.json", "round": rd["round"], "images": len(items),
            "core_e2e_mean": agg["core_e2e"]["mean"], "core_e2e_p50": agg["core_e2e"]["p50"],
            "core_e2e_p90": agg["core_e2e"]["p90"], "core_e2e_p95": agg["core_e2e"]["p95"],
            "core_e2e_p99": agg["core_e2e"]["p99"], "core_e2e_max": agg["core_e2e"]["max"],
            "le_10ms": agg["core_e2e"]["le_10ms"], "le_10ms_pct": agg["core_e2e"]["le_10ms_pct"],
            "total_inference_mean": agg["total_inference"]["mean"],
            "total_inference_p95": agg["total_inference"]["p95"],
            "wall_with_read_mean": agg["wall_with_read"]["mean"],
            "wall_with_read_p95": agg["wall_with_read"]["p95"],
            "read_mean": agg["read_ms"]["mean"],
            "plate_correct": am["plate_correct"], "reliable_gt": am["reliable_gt"],
            "plate_accuracy": am["plate_accuracy"], "char_accuracy": am["char_accuracy"],
            "status_success": am["status_counts"].get("success", 0),
            "status_warning": am["status_counts"].get("warning", 0),
            "status_failed": am["status_counts"].get("failed", 0),
            "auto_coverage": am["auto_coverage"], "auto_success_accuracy": am["auto_success_accuracy"],
            "error_auto_release_rate": am["error_auto_release_rate"],
            "path_counts": json.dumps(agg["path_counts"], ensure_ascii=False),
        })
for p in ("A", "B", "C"):
    d = formal[p]
    for rd in d["rounds"]:
        items = rd["per_image"]; agg = rd["aggregate"]; am = accuracy_metrics(items)
        bench_rows.append({
            "config": f"formal_{p}", "profile": p, "backend": "torch_fp32_graph",
            "source": f"formal_{p}.json", "round": rd["round"], "images": len(items),
            "core_e2e_mean": agg["core_e2e"]["mean"], "core_e2e_p50": agg["core_e2e"]["p50"],
            "core_e2e_p90": agg["core_e2e"]["p90"], "core_e2e_p95": agg["core_e2e"]["p95"],
            "core_e2e_p99": agg["core_e2e"]["p99"], "core_e2e_max": agg["core_e2e"]["max"],
            "le_10ms": agg["core_e2e"]["le_10ms"], "le_10ms_pct": agg["core_e2e"]["le_10ms_pct"],
            "total_inference_mean": agg["total_inference"]["mean"],
            "total_inference_p95": agg["total_inference"]["p95"],
            "wall_with_read_mean": agg["wall_with_read"]["mean"],
            "wall_with_read_p95": agg["wall_with_read"]["p95"],
            "read_mean": agg["read_ms"]["mean"],
            "plate_correct": am["plate_correct"], "reliable_gt": am["reliable_gt"],
            "plate_accuracy": am["plate_accuracy"], "char_accuracy": am["char_accuracy"],
            "status_success": am["status_counts"].get("success", 0),
            "status_warning": am["status_counts"].get("warning", 0),
            "status_failed": am["status_counts"].get("failed", 0),
            "auto_coverage": am["auto_coverage"], "auto_success_accuracy": am["auto_success_accuracy"],
            "error_auto_release_rate": am["error_auto_release_rate"],
            "path_counts": json.dumps(agg["path_counts"], ensure_ascii=False),
        })
for name, d in backends.items():
    for rd in d["rounds"]:
        items = rd["per_image"]; agg = rd["aggregate"]; am = accuracy_metrics(items)
        bench_rows.append({
            "config": name, "profile": "E6_backend", "backend": d["backend"],
            "source": f"{name}.json", "round": rd["round"], "images": len(items),
            "core_e2e_mean": agg["core_e2e"]["mean"], "core_e2e_p50": agg["core_e2e"]["p50"],
            "core_e2e_p90": agg["core_e2e"]["p90"], "core_e2e_p95": agg["core_e2e"]["p95"],
            "core_e2e_p99": agg["core_e2e"]["p99"], "core_e2e_max": agg["core_e2e"]["max"],
            "le_10ms": agg["core_e2e"]["le_10ms"], "le_10ms_pct": agg["core_e2e"]["le_10ms_pct"],
            "total_inference_mean": agg["total_inference"]["mean"],
            "total_inference_p95": agg["total_inference"]["p95"],
            "wall_with_read_mean": agg["wall_with_read"]["mean"],
            "wall_with_read_p95": agg["wall_with_read"]["p95"],
            "read_mean": agg["read_ms"]["mean"],
            "plate_correct": am["plate_correct"], "reliable_gt": am["reliable_gt"],
            "plate_accuracy": am["plate_accuracy"], "char_accuracy": am["char_accuracy"],
            "status_success": am["status_counts"].get("success", 0),
            "status_warning": am["status_counts"].get("warning", 0),
            "status_failed": am["status_counts"].get("failed", 0),
            "auto_coverage": am["auto_coverage"], "auto_success_accuracy": am["auto_success_accuracy"],
            "error_auto_release_rate": am["error_auto_release_rate"],
            "path_counts": json.dumps(agg["path_counts"], ensure_ascii=False),
        })

with (EXP / "benchmark.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(bench_rows[0].keys()))
    w.writeheader(); w.writerows(bench_rows)

# ---------- per_image_results.csv ----------
# 每个原始配置/后端取最后一轮；正式 A/B/C 包含全部轮次。
per_rows = []
sources = []
for n in raw_names:
    sources.append((n, n, raw_data[n], "last"))
for name, d in backends.items():
    sources.append((name, "E6_backend", d, "last"))
for p in ("A", "B", "C"):
    sources.append((f"formal_{p}", p, formal[p], "all"))


def add_per_image(config, profile, rd, item, round_label):
    sig = item.get("signature") or {}
    b = base.get(item["id"], {})
    base_text = b.get("auto_norm", "")
    base_status = b.get("status")
    base_path = b.get("actual_path")
    base_sig = b.get("signature") or {}
    text_changed = item.get("auto_norm") != base_text
    status_changed = item.get("status") != base_status
    path_changed = item.get("actual_path") != base_path
    sig_changed = sig != base_sig
    if item.get("correct") is None or b.get("correct") is None:
        change = "no_reliable_gt"
    elif b.get("correct") and not item.get("correct"):
        change = "regressed"
    elif not b.get("correct") and item.get("correct"):
        change = "improved"
    elif b.get("correct") and item.get("correct"):
        change = "both_correct"
    else:
        change = "both_incorrect"
    per_rows.append({
        "config": config, "profile": profile, "round": round_label,
        "id": item.get("id"), "filename": item.get("filename"),
        "cat_code": item.get("cat_code"), "cat_name": item.get("cat_name"),
        "label_level": item.get("label_level"), "gt": item.get("gt"),
        "plate_text": sig.get("plate_text"), "raw_plate_text": sig.get("raw_plate_text"),
        "auto_norm": item.get("auto_norm"), "correct": item.get("correct"),
        "status": item.get("status"), "input_mode": item.get("input_mode"),
        "detection_source": item.get("detection_source"),
        "detection_fallback_mode": item.get("detection_fallback_mode"),
        "actual_path": item.get("actual_path"),
        "core_e2e_ms": item.get("core_e2e_ms"),
        "total_inference_time_ms": item.get("total_inference_time_ms"),
        "read_ms": item.get("read_ms"),
        "detection_time_ms": item.get("detection_time_ms"),
        "perspective_time_ms": item.get("perspective_time_ms"),
        "enhancement_time_ms": item.get("enhancement_time_ms"),
        "recognition_time_ms": item.get("recognition_time_ms"),
        "quality_time_ms": item.get("quality_time_ms"),
        "vs_C_text_changed": text_changed, "vs_C_status_changed": status_changed,
        "vs_C_path_changed": path_changed, "vs_C_signature_changed": sig_changed,
        "vs_C_correct_change": change,
        "bbox": json.dumps(sig.get("bbox"), ensure_ascii=False),
        "error": item.get("error"),
    })


for config, profile, d, mode in sources:
    rounds = d["rounds"] if mode == "all" else [d["rounds"][-1]]
    for rd in rounds:
        for item in rd["per_image"]:
            add_per_image(config, profile, rd, item, rd["round"])

with (EXP / "per_image_results.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(per_rows[0].keys()))
    w.writeheader(); w.writerows(per_rows)

# ---------- 汇总工具 ----------
def round_avg_summary(d, profile_name):
    rounds = d["rounds"]
    out = {"config": profile_name, "rounds": len(rounds)}
    keys = ["core_e2e_mean", "core_e2e_p50", "core_e2e_p90", "core_e2e_p95", "core_e2e_p99",
            "core_e2e_max", "core_e2e_le_10ms", "core_e2e_le_10ms_pct"]
    # 从各轮 aggregate 计算平均，保证 raw/formal/backend 同口径
    for k in keys:
        field = k.replace("core_e2e_", "")
        if field == "mean":
            vals = [r["aggregate"]["core_e2e"]["mean"] for r in rounds]
        else:
            vals = [r["aggregate"]["core_e2e"][field] for r in rounds]
        out[k] = round(statistics.mean(vals), 4)
        if field not in ("le_10ms", "le_10ms_pct"):
            out[k + "_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
    last = rounds[-1]["per_image"]
    am = accuracy_metrics(last)
    out.update(am)
    out["total_inference_mean"] = round(statistics.mean([r["aggregate"]["total_inference"]["mean"] for r in rounds]), 4)
    out["total_inference_p95"] = round(statistics.mean([r["aggregate"]["total_inference"]["p95"] for r in rounds]), 4)
    out["wall_with_read_mean"] = round(statistics.mean([r["aggregate"]["wall_with_read"]["mean"] for r in rounds]), 4)
    out["wall_with_read_p95"] = round(statistics.mean([r["aggregate"]["wall_with_read"]["p95"] for r in rounds]), 4)
    out["read_mean"] = round(statistics.mean([r["aggregate"]["read_ms"]["mean"] for r in rounds]), 4)
    out["path_counts"] = rounds[-1]["aggregate"]["path_counts"]
    out["meets"] = {
        "p50_le_10ms": out["core_e2e_p50"] <= 10.0,
        "p95_le_10ms": out["core_e2e_p95"] <= 10.0,
        "mean_le_10ms": out["core_e2e_mean"] <= 10.0,
        "p99_le_10ms": out["core_e2e_p99"] <= 10.0,
    }
    return out


config_summaries = {}
for n in raw_names:
    config_summaries[n] = round_avg_summary(raw_data[n], n)
for p in ("A", "B", "C"):
    config_summaries[f"formal_{p}"] = round_avg_summary(formal[p], p)
for name, d in backends.items():
    config_summaries[name] = round_avg_summary(d, name)

# ---------- ablation_comparison.csv ----------
ablation_rows = []
exp_map = [
    ("E6-01", "E1", "禁用 recognition_scan", "否（仅用于隔离扫描影响）"),
    ("E6-02", "E1", "禁用 legacy（legacy 仅在 scan 内触发，随 scan 关闭自动关闭）", "否（随 E6-01 自动关闭）"),
    ("E6-03", "E2", "禁用高分辨率重试 high_res_960", "否"),
    ("E6-04", "E3", "禁用旋转重试", "否"),
    ("E6-05", "E5", "精简几何/候选处理（快速路径仅 top1；E5 用 UPSCALE=1+关双几何）", "部分（A 版采用精简几何；候选数未单独削减）"),
    ("E6-06", "E4Q", "简化图像预处理（关增强+跳质量，保留完整透视；另见 E4/E6）", "是（B 版采用）"),
    ("E6-07", "not_run", "替换轻量 YOLO（无可用训练数据/权重）", "否（不可行）"),
    ("E6-08", "backend_onnx_fp32_E6", "YOLO ONNX Runtime CUDA FP32", "否（更慢）"),
    ("E6-09", "backend_torch_fp16_E6", "YOLO PyTorch FP16 CUDA Graph（另测 ONNX FP16）", "否（略快但掉点）"),
    ("E6-10", "not_run", "YOLO INT8（量化预处理失败，未产出模型）", "否（未完成/不采用）"),
    ("E6-11", "not_run", "轻量 LPRNet / 其他识别推理改造", "否（当前 LPRNet 非瓶颈，无轻量权重）"),
    ("E6-12", "formal_A / formal_B", "最佳方案组合：A=E6 / B=E4Q", "是（A、B 版）"),
]
for eid, cfg, desc, adopted in exp_map:
    if cfg == "not_run":
        ablation_rows.append({
            "experiment_id": eid, "config": cfg, "change": desc, "rounds": 0,
            "core_e2e_mean": None, "core_e2e_p50": None, "core_e2e_p95": None,
            "core_e2e_p99": None, "core_e2e_max": None, "le_10ms": None,
            "plate_accuracy": None, "char_accuracy": None, "status_success": None,
            "status_warning": None, "status_failed": None, "path_counts": "",
            "adopted": adopted, "note": desc,
        })
        continue
    if cfg.startswith("formal_"):
        targets = cfg.split(" / ")
        for t in targets:
            s = config_summaries[t]
            ablation_rows.append({
                "experiment_id": eid, "config": t, "change": desc, "rounds": s["rounds"],
                "core_e2e_mean": s["core_e2e_mean"], "core_e2e_p50": s["core_e2e_p50"],
                "core_e2e_p95": s["core_e2e_p95"], "core_e2e_p99": s["core_e2e_p99"],
                "core_e2e_max": s["core_e2e_max"], "le_10ms": s["core_e2e_le_10ms"],
                "plate_accuracy": s["plate_accuracy"], "char_accuracy": s["char_accuracy"],
                "status_success": s["status_counts"].get("success", 0),
                "status_warning": s["status_counts"].get("warning", 0),
                "status_failed": s["status_counts"].get("failed", 0),
                "path_counts": json.dumps(s["path_counts"], ensure_ascii=False),
                "adopted": adopted, "note": desc,
            })
        continue
    if cfg.startswith("backend_"):
        s = config_summaries[cfg]
        ablation_rows.append({
            "experiment_id": eid, "config": cfg, "change": desc, "rounds": s["rounds"],
            "core_e2e_mean": s["core_e2e_mean"], "core_e2e_p50": s["core_e2e_p50"],
            "core_e2e_p95": s["core_e2e_p95"], "core_e2e_p99": s["core_e2e_p99"],
            "core_e2e_max": s["core_e2e_max"], "le_10ms": s["core_e2e_le_10ms"],
            "plate_accuracy": s["plate_accuracy"], "char_accuracy": s["char_accuracy"],
            "status_success": s["status_counts"].get("success", 0),
            "status_warning": s["status_counts"].get("warning", 0),
            "status_failed": s["status_counts"].get("failed", 0),
            "path_counts": json.dumps(s["path_counts"], ensure_ascii=False),
            "adopted": adopted, "note": desc,
        })
        continue
    s = config_summaries[cfg]
    ablation_rows.append({
        "experiment_id": eid, "config": cfg, "change": desc, "rounds": s["rounds"],
        "core_e2e_mean": s["core_e2e_mean"], "core_e2e_p50": s["core_e2e_p50"],
        "core_e2e_p95": s["core_e2e_p95"], "core_e2e_p99": s["core_e2e_p99"],
        "core_e2e_max": s["core_e2e_max"], "le_10ms": s["core_e2e_le_10ms"],
        "plate_accuracy": s["plate_accuracy"], "char_accuracy": s["char_accuracy"],
        "status_success": s["status_counts"].get("success", 0),
        "status_warning": s["status_counts"].get("warning", 0),
        "status_failed": s["status_counts"].get("failed", 0),
        "path_counts": json.dumps(s["path_counts"], ensure_ascii=False),
        "adopted": adopted, "note": desc,
    })
with (EXP / "ablation_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(ablation_rows[0].keys()))
    w.writeheader(); w.writerows(ablation_rows)

# ---------- accuracy_comparison.csv ----------
accuracy_rows = []
for p in ("C", "B", "A"):
    d = formal[p]
    items = d["rounds"][-1]["per_image"]
    overall = accuracy_metrics(items)
    accuracy_rows.append({"profile": p, "scope": "overall", "cat_code": "", "cat_name": "全部", **overall})
    cats = sorted({(x.get("cat_code"), x.get("cat_name")) for x in items})
    for cat_code, cat_name in cats:
        sub = [x for x in items if x.get("cat_code") == cat_code and x.get("cat_name") == cat_name]
        am = accuracy_metrics(sub)
        accuracy_rows.append({"profile": p, "scope": "category", "cat_code": cat_code,
                              "cat_name": cat_name, **am})
with (EXP / "accuracy_comparison.csv").open("w", encoding="utf-8-sig", newline="") as fh:
    fields = ["profile", "scope", "cat_code", "cat_name", "images", "reliable_gt",
              "plate_correct", "plate_accuracy", "char_correct", "char_total", "char_accuracy",
              "status_counts", "auto_coverage", "auto_success_accuracy", "error_auto_release_rate"]
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    for r in accuracy_rows:
        rr = dict(r); rr["status_counts"] = json.dumps(rr.get("status_counts"), ensure_ascii=False)
        w.writerow(rr)

# ---------- 逐图受影响分析 ----------
profile_last = {p: {x["id"]: x for x in formal[p]["rounds"][-1]["per_image"]} for p in ("A", "B", "C")}
profile_time_avg = {}
for p in ("A", "B", "C"):
    by_id = {}
    for rd in formal[p]["rounds"]:
        for x in rd["per_image"]:
            by_id.setdefault(x["id"], []).append(x.get("core_e2e_ms") or 0.0)
    profile_time_avg[p] = {i: round(statistics.mean(v), 4) for i, v in by_id.items()}

def affected_list(profile):
    base_p = profile_last["C"]
    new_p = profile_last[profile]
    entries = []
    for i, base_item in base_p.items():
        new_item = new_p.get(i)
        if new_item is None:
            continue
        b_sig = base_item.get("signature") or {}
        n_sig = new_item.get("signature") or {}
        if (base_item.get("auto_norm") == new_item.get("auto_norm")
                and base_item.get("status") == new_item.get("status")):
            continue
        entries.append({
            "id": i, "filename": new_item.get("filename"),
            "cat_code": new_item.get("cat_code"), "cat_name": new_item.get("cat_name"),
            "gt": new_item.get("gt"),
            "C_text": b_sig.get("plate_text"), "C_auto_norm": base_item.get("auto_norm"),
            "C_status": base_item.get("status"), "C_path": base_item.get("actual_path"),
            "C_correct": base_item.get("correct"),
            "C_core_e2e_ms": profile_time_avg["C"].get(i),
            "new_text": n_sig.get("plate_text"), "new_auto_norm": new_item.get("auto_norm"),
            "new_status": new_item.get("status"), "new_path": new_item.get("actual_path"),
            "new_correct": new_item.get("correct"),
            "new_core_e2e_ms": profile_time_avg[profile].get(i),
            "correct_change": (
                "regressed" if base_item.get("correct") and not new_item.get("correct")
                else "improved" if not base_item.get("correct") and new_item.get("correct")
                else "both_correct" if base_item.get("correct") and new_item.get("correct")
                else "both_incorrect" if base_item.get("correct") is not None and new_item.get("correct") is not None
                else "no_reliable_gt"
            ),
        })
    entries.sort(key=lambda e: (e["correct_change"] != "regressed", e["id"]))
    return entries

affected = {p: affected_list(p) for p in ("A", "B")}
key_ids = ["v262", "v272", "v275", "v138", "v295", "v298", "v122"]
key_samples = {}
for i in key_ids:
    key_samples[i] = {}
    for p in ("C", "B", "A"):
        x = profile_last[p].get(i) or {}
        s = x.get("signature") or {}
        key_samples[i][p] = {
            "filename": x.get("filename"), "cat_name": x.get("cat_name"), "gt": x.get("gt"),
            "plate_text": s.get("plate_text"), "auto_norm": x.get("auto_norm"),
            "status": x.get("status"), "correct": x.get("correct"),
            "actual_path": x.get("actual_path"),
            "core_e2e_ms_round_last": x.get("core_e2e_ms"),
            "core_e2e_ms_avg": profile_time_avg[p].get(i),
        }

# ---------- 延迟分布 ----------
bins = [0, 2, 4, 6, 8, 10, 15, 25, 50, 100, 250, 1000, 100000]
bin_labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins) - 1)]
latency = {
    "metric": "core_e2e_ms = 已解码图像进入 recognize_vehicle 到返回结果；不含磁盘读图；每张真实推理；无缓存",
    "environment": {
        "gpu": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "python": "3.13.14", "torch": "2.9.1+cu128",
        "note": "本机 Windows；所有 400 张同一数据/GT；多轮测量独立进程串行执行",
    },
    "profiles": {},
    "ablation_configs": {},
    "stage_breakdown": {},
    "model_load": load_times,
    "histogram_bins_ms": bin_labels,
}
for p in ("A", "B", "C"):
    d = formal[p]
    r1 = d["rounds"][0]["per_image"]
    vals = [x["core_e2e_ms"] for x in r1]
    slowest = sorted(r1, key=lambda x: x["core_e2e_ms"], reverse=True)[:10]
    latency["profiles"][p] = {
        "rounds": len(d["rounds"]),
        "round1_distribution": stats(vals),
        "per_round_core_e2e": [
            {"round": rd["round"], **rd["aggregate"]["core_e2e"]} for rd in d["rounds"]
        ],
        "histogram_round1": dict(zip(bin_labels, histogram(vals, bins))),
        "slowest_round1": [{
            "id": x["id"], "filename": x["filename"], "cat_name": x.get("cat_name"),
            "core_e2e_ms": x["core_e2e_ms"], "status": x.get("status"),
            "actual_path": x.get("actual_path"),
        } for x in slowest],
        "stage_breakdown_round1": stage_breakdown(r1),
    }
for n in raw_names:
    d = raw_data[n]
    r1 = d["rounds"][-1]["per_image"]
    vals = [x["core_e2e_ms"] for x in r1]
    latency["ablation_configs"][n] = {
        "rounds": len(d["rounds"]), "round_last_distribution": stats(vals),
        "histogram_round_last": dict(zip(bin_labels, histogram(vals, bins))),
        "stage_breakdown_round_last": stage_breakdown(r1),
    }
# E6 详细阶段（含 shadow 工具计时）
latency["stage_instrumentation_note"] = (
    "det_prepare_ms/det_decode_ms/lpr_preprocess_ms/lpr_forward_ms/ctc_decode_ms 来自 shadow 计时包装；"
    "CUDA Graph replay 异步，lpr_forward/det_forward_est 可能低估真实 GPU 时间，"
    "检测同步前向见 backend_detection_eval.json；核心端到端以 core_e2e_ms 为准。"
)

(REPORT_DIR / "phase6_latency_distribution.json").write_text(
    json.dumps(latency, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- speed comparison ----------
speed_comparison = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "metric_definition": latency["metric"],
    "environment": latency["environment"],
    "baseline_phase5": {
        "core_e2e_mean_ms": 145.96, "core_e2e_p50_ms": 7.18,
        "core_e2e_p95_ms": 1150.39, "core_e2e_p99_ms": 1751.26,
        "plate_accuracy": 0.8014, "char_accuracy": 0.9056,
    },
    "formal_profiles": {p: config_summaries[f"formal_{p}"] for p in ("A", "B", "C")},
    "ablation_configs": {n: config_summaries[n] for n in raw_names},
    "backends": {name: config_summaries[name] for name in backends},
    "detection_backend_eval": det_eval,
    "selected": {
        "A": "formal_A (E6)", "B": "formal_B (E4Q)", "C": "formal_C (E0)",
        "A_meets_p95_le_10ms": config_summaries["formal_A"]["core_e2e_p95"] <= 10.0,
        "B_meets_p95_le_10ms": config_summaries["formal_B"]["core_e2e_p95"] <= 10.0,
    },
}
(REPORT_DIR / "phase6_speed_comparison.json").write_text(
    json.dumps(speed_comparison, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- accuracy comparison ----------
accuracy_json = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "definition": "同一 400 张、282 张 reliable GT；plate_accuracy=整牌完全一致；char_accuracy=逐位字符准确率；auto_coverage=status=success 占比；auto_success_accuracy=success 中可靠 GT 正确率；error_auto_release_rate=1-auto_success_accuracy",
    "formal_profiles": {},
    "per_category": {},
    "affected_vs_C": affected,
    "key_samples": key_samples,
    "backends_accuracy": {
        "current_fp32_E6": {"plate_accuracy": config_summaries["formal_A"]["plate_accuracy"],
                            "char_accuracy": config_summaries["formal_A"]["char_accuracy"]},
        "torch_fp16_E6": {"plate_accuracy": config_summaries["backend_torch_fp16_E6"]["plate_accuracy"],
                          "char_accuracy": config_summaries["backend_torch_fp16_E6"]["char_accuracy"]},
        "onnx_fp32_E6": {"plate_accuracy": config_summaries["backend_onnx_fp32_E6"]["plate_accuracy"],
                         "char_accuracy": config_summaries["backend_onnx_fp32_E6"]["char_accuracy"]},
        "onnx_fp16_E6": {"plate_accuracy": config_summaries["backend_onnx_fp16_E6"]["plate_accuracy"],
                         "char_accuracy": config_summaries["backend_onnx_fp16_E6"]["char_accuracy"]},
    },
    "ablations_accuracy": {n: {k: config_summaries[n][k] for k in
                               ("plate_correct", "reliable_gt", "plate_accuracy", "char_accuracy",
                                "status_counts", "auto_coverage", "auto_success_accuracy",
                                "error_auto_release_rate")}
                           for n in raw_names},
}
for p in ("A", "B", "C"):
    s = config_summaries[f"formal_{p}"]
    accuracy_json["formal_profiles"][p] = {
        k: s[k] for k in ("plate_correct", "reliable_gt", "plate_accuracy", "char_accuracy",
                          "char_correct", "char_total", "status_counts", "auto_coverage",
                          "auto_success_accuracy", "error_auto_release_rate")
    }
    accuracy_json["per_category"][p] = [
        r for r in accuracy_rows if r["profile"] == p and r["scope"] == "category"
    ]
(REPORT_DIR / "phase6_accuracy_comparison.json").write_text(
    json.dumps(accuracy_json, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- ablation summary ----------
ablation_summary = {
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "experiments": ablation_rows,
    "config_summaries": {n: config_summaries[n] for n in raw_names},
    "formal_summaries": {p: config_summaries[f"formal_{p}"] for p in ("A", "B", "C")},
    "backends": {name: config_summaries[name] for name in backends},
    "backend_detection_eval": det_eval,
    "int8_quantization": int8_report,
    "tensorrt": {
        "available": False,
        "reason": "本机无 C:\\TensorRT、无 trtexec；onnxruntime TensorrtExecutionProvider 初始化缺 cublas64_12.dll/TensorRT libraries，回退 CUDAExecutionProvider。",
    },
    "lightweight_models": {
        "lightweight_yolo": "不可行：yolov11-lprnet-ccpd/yolov11-pose/datasets/CCPD/train/images 与 val/images 各仅 1 张，无 yolo11n-pose.pt 权重；无法训练/验证轻量检测器。",
        "lightweight_lprnet": "未采用：当前 LPRNet 识别阶段耗时约 0.7-0.8ms（含 CUDA Graph），不是瓶颈；无验证过的轻量识别权重，不替换正式权重。",
    },
    "selection": {
        "A": {"config": "formal_A", "equivalent": "E6", "reason": "唯一平均 core E2E P95≤10ms（7.76ms），均值 4.94ms、P50 4.92ms；整牌 221/282，较 C 减少 5 张正确。"},
        "B": {"config": "formal_B", "equivalent": "E4Q", "reason": "整牌 225/282，较 C 仅少 1 张；均值 6.02ms、P95 10.05ms（未稳定≤10ms），保留完整透视与倾斜双几何。"},
        "C": {"config": "formal_C", "equivalent": "E0", "reason": "完整功能对照/回滚基准，400 张签名与阶段五一致。"},
    },
    "key_answers": {
        "p95_le_10ms_achieved": True,
        "which_profile": "A 版（E6）在 400 张已解码图像进入 pipeline 到结果返回的 core E2E 上：均值 4.94ms、P50 4.92ms、P95 7.76ms、P99 10.01ms、396/400≤10ms（三轮均值；各轮 P95 8.17/8.10/7.00ms）。",
        "deleted_features": "A 版关闭 recognition_scan/legacy、高分辨率重试、旋转重试、自适应增强、原图/车牌质量分析、倾斜双几何，并将透视上采样从 3x 简化为 upscale=1；B 版仅保留完整透视几何与倾斜双几何，其余同 A。",
        "accuracy_loss": "A 版整牌 221/282=78.37%（C 226/282=80.14%，净少 5 张、逐图 11 张退化/6 张改善）；字符 88.57% vs 90.56%。B 版整牌 225/282=79.79%（净少 1 张，8 退化/7 改善）；字符 90.10%。",
        "remaining_bottleneck": "A 版剩余主要耗时：YOLO 检测同步前向约 2.5ms + 解码/后处理约 2.8ms + LPRNet/校验/透视约 1-2ms；P99 约 10ms 的长尾来自少数低置信度回退/大图预处理。继续显著下降需要更轻检测器（无训练数据/预训练权重）或 TensorRT/INT8（当前环境不可用/量化失败）。",
        "next_step": "若继续优化：优先补足轻量车牌检测器训练数据与权重并在本机实测，其次完善 TensorRT/INT8 环境；不建议再对现有扫描/微优化投入。",
    },
}
(REPORT_DIR / "phase6_ablation_summary.json").write_text(
    json.dumps(ablation_summary, ensure_ascii=False, indent=2), encoding="utf-8")

print("written:")
for p in [EXP / "benchmark.csv", EXP / "per_image_results.csv", EXP / "ablation_comparison.csv",
          EXP / "accuracy_comparison.csv", REPORT_DIR / "phase6_speed_comparison.json",
          REPORT_DIR / "phase6_accuracy_comparison.json", REPORT_DIR / "phase6_ablation_summary.json",
          REPORT_DIR / "phase6_latency_distribution.json"]:
    print(" ", p, p.stat().st_size if p.exists() else "MISSING")
print("affected A:", len(affected["A"]), "B:", len(affected["B"]))
for p in ("A", "B"):
    c = Counter(e["correct_change"] for e in affected[p])
    print(p, "set changed vs C:", len(affected[p]), dict(c))
print("formal:", {p: {k: config_summaries[f"formal_{p}"][k] for k in
                      ("core_e2e_mean", "core_e2e_p50", "core_e2e_p95", "core_e2e_p99", "plate_accuracy", "char_accuracy", "status_counts")}
                  for p in ("A", "B", "C")})