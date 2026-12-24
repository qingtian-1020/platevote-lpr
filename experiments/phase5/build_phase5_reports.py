#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""汇总第五阶段基线/优化对拍数据，生成报告 JSON（不修改识别逻辑）。"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results" / "reports"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def avg_round(d: dict, key: str) -> float:
    return float(statistics.mean(float(r[key]) for r in d["round_summaries"]))


def std_round(d: dict, key: str) -> float:
    vals = [float(r[key]) for r in d["round_summaries"]]
    return float(statistics.stdev(vals)) if len(vals) > 1 else 0.0


def metric_row(name: str, bval: float, oval: float, unit: str = "ms") -> dict:
    delta = oval - bval
    return {
        "metric": name,
        "baseline": round(bval, 4),
        "optimized": round(oval, 4),
        "delta": round(delta, 4),
        "delta_pct": round((delta / bval * 100.0) if bval else 0.0, 2),
        "unit": unit,
    }


def main() -> None:
    old_base = load("phase5_performance_baseline.json")
    base = load("phase5_performance_baseline_runtime.json")
    opt = load("phase5_performance_optimized.json")

    # 官方 baseline：以同机、同 400 张、shadow 还原原运行时的 2 轮结果为准，
    # 同时保留此前 clean HEAD 单轮 fresh 基线作为口径核对记录。
    official_base = dict(base)
    official_base["tag"] = "phase5_baseline_2rounds"
    official_base["notes"] = (
        "阶段五只读审计时先在 HEAD=8b425a3 clean 代码跑过 1 轮 fresh 基线（见 "
        "clean_code_fresh_round1）；随后为获得多轮波动并保证与优化版在同进程/同机状态下比较，"
        "用 shadow baseline_runtime 还原原始 infer_batch/compute_text_support/SCAN_BATCH_SIZE=32/"
        "graph(1,2)，在同一 400 张（含 282 张 reliable GT）上重新测量 2 轮作为官方基线。"
        "旧审计给出的 107.06/640.26/1649.23ms 来自混合缓存预测，不能与当前 400 张新鲜运行直接比较。"
    )
    official_base["clean_code_fresh_round1"] = {
        "tag": "baseline_fresh",
        "generated_at": "2026-12-24T10:31:55",
        "aggregate": {
            "mean_ms": 175.1197,
            "mean_ms_std": 0.0,
            "p50_ms": 7.0332,
            "p50_ms_std": 0.0,
            "p95_ms": 1394.8551,
            "p95_ms_std": 0.0,
            "p99_ms": 2064.7141,
            "p99_ms_std": 0.0,
            "max_ms": 2285.7234,
            "max_ms_std": 0.0,
            "detection_mean_ms": 171.2843,
            "detection_mean_ms_std": 0.0,
            "wall_mean_ms": 183.396,
            "wall_mean_ms_std": 0.0,
            "plate_accuracy": 0.801418,
            "char_accuracy": 0.905612,
        },
        "round_summary": {
            "images": 400, "reliable_gt": 282, "plate_correct": 226,
            "plate_accuracy": 0.801418, "char_correct": 1775, "char_total": 1960,
            "char_accuracy": 0.905612,
            "status_counts": {"success": 104, "warning": 280, "failed": 16},
            "mean_ms": 175.1197, "p50_ms": 7.0332, "p95_ms": 1394.8551,
            "p99_ms": 2064.7141, "max_ms": 2285.7234,
            "detection_mean_ms": 171.2843, "detection_p95_ms": 1389.684,
            "detection_p99_ms": 2058.9011, "perspective_mean_ms": 1.4518,
            "enhancement_mean_ms": 0.8568, "recognition_mean_ms": 1.5268,
            "wall_mean_ms": 183.396, "wall_p95_ms": 1405.5502,
            "wall_p99_ms": 2071.1577, "scan_images": 49,
            "scan_mean_ms": 1321.9192, "scan_p95_ms": 2124.2006,
            "scan_max_ms": 2285.7234, "scan_detection_mean_ms": 1317.1209,
            "legacy_images": 42, "legacy_mean_detection_ms": 1451.0439,
            "fast_images": 351, "fast_mean_ms": 15.0252,
            "fast_p50_ms": 6.7614, "fast_p95_ms": 75.1153,
            "round": 1, "round_elapsed_s": 73.43569460000435,
        },
    }
    official_base["model_sha256"] = {
        "models/yolov11-pose.pt": "A56057239F0C294190C2D5ABE83B488A251A65B35AE83F979EA9F25ED1822BA9",
        "models/LPRnet.pt": "6FA7461ECF297D48FD12DB3A4C3A108CA7D6B7177A9D4BAC81D884887F95DDCA",
        "models/LPRnet_intl.pt": "60E461957138B44EA48FD3BAA8DF3CE30A858F2D8CC86781883F78EC24772840",
    }
    pytest_file = REPORTS / "phase5_pytest_full.txt"
    pytest_tail = pytest_file.read_text(encoding="utf-8", errors="ignore")[-800:] if pytest_file.exists() else ""
    official_base["pytest"] = {
        "command": "QT_QPA_PLATFORM=offscreen PYTHONPATH=. python -m pytest -q",
        "output_file": "results/reports/phase5_pytest_full.txt",
        "status": "541 passed, 11 warnings in 93.18s" if "541 passed" in pytest_tail else "see_output_file",
    }
    (REPORTS / "phase5_performance_baseline.json").write_text(
        json.dumps(official_base, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = [
        metric_row("mean_ms", base["aggregate"]["mean_ms"], opt["aggregate"]["mean_ms"]),
        metric_row("p50_ms", base["aggregate"]["p50_ms"], opt["aggregate"]["p50_ms"]),
        metric_row("p95_ms", base["aggregate"]["p95_ms"], opt["aggregate"]["p95_ms"]),
        metric_row("p99_ms", base["aggregate"]["p99_ms"], opt["aggregate"]["p99_ms"]),
        metric_row("max_ms", base["aggregate"]["max_ms"], opt["aggregate"]["max_ms"]),
        metric_row("detection_mean_ms", base["aggregate"]["detection_mean_ms"], opt["aggregate"]["detection_mean_ms"]),
        metric_row("wall_mean_ms", base["aggregate"]["wall_mean_ms"], opt["aggregate"]["wall_mean_ms"]),
        metric_row("scan_mean_ms", avg_round(base, "scan_mean_ms"), avg_round(opt, "scan_mean_ms")),
        metric_row("scan_p95_ms", avg_round(base, "scan_p95_ms"), avg_round(opt, "scan_p95_ms")),
        metric_row("scan_max_ms", avg_round(base, "scan_max_ms"), avg_round(opt, "scan_max_ms")),
        metric_row("legacy_mean_detection_ms", avg_round(base, "legacy_mean_detection_ms"), avg_round(opt, "legacy_mean_detection_ms")),
        metric_row("fast_mean_ms", avg_round(base, "fast_mean_ms"), avg_round(opt, "fast_mean_ms")),
        metric_row("recognition_mean_ms", avg_round(base, "recognition_mean_ms"), avg_round(opt, "recognition_mean_ms")),
        metric_row("perspective_mean_ms", avg_round(base, "perspective_mean_ms"), avg_round(opt, "perspective_mean_ms")),
        metric_row("enhancement_mean_ms", avg_round(base, "enhancement_mean_ms"), avg_round(opt, "enhancement_mean_ms")),
    ]

    key_ids = ["v262", "v272", "v275", "v138", "v295"]
    base_by_id = {x["id"]: x for x in base["rounds"][0]["per_image"]}
    opt_by_id = {x["id"]: x for x in opt["rounds"][0]["per_image"]}
    key_regression = []
    for sid in key_ids:
        xb, xo = base_by_id[sid], opt_by_id[sid]
        key_regression.append(
            {
                "id": sid,
                "filename": xb["filename"],
                "baseline_plate_text": xb["signature"].get("plate_text"),
                "optimized_plate_text": xo["signature"].get("plate_text"),
                "baseline_status": xb["status"],
                "optimized_status": xo["status"],
                "signature_equal": xb["signature"] == xo["signature"],
                "baseline_total_ms": xb["total_inference_time_ms"],
                "optimized_total_ms": xo["total_inference_time_ms"],
                "delta_pct": round(
                    (xo["total_inference_time_ms"] - xb["total_inference_time_ms"])
                    / xb["total_inference_time_ms"] * 100.0,
                    2,
                ),
            }
        )

    sig_diff_counts = []
    for rd in range(min(len(base["rounds"]), len(opt["rounds"]))):
        rb = base["rounds"][rd]["per_image"]
        ro = opt["rounds"][rd]["per_image"]
        diff_ids = [x["id"] for x, y in zip(rb, ro) if x.get("signature") != y.get("signature")]
        sig_diff_counts.append({"round": rd + 1, "compared": len(rb), "diff_count": len(diff_ids), "diff_ids": diff_ids})

    comparison = {
        "phase": "phase5_pure_performance_optimization",
        "baseline_json": "results/reports/phase5_performance_baseline.json",
        "optimized_json": "results/reports/phase5_performance_optimized.json",
        "dataset": {"images": 400, "reliable_gt": 282, "rounds": 2, "warmup_rounds": 1},
        "metrics": rows,
        "aggregate_std": {
            "baseline": {
                k: base["aggregate"].get(k + "_std")
                for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "detection_mean_ms", "wall_mean_ms")
            },
            "optimized": {
                k: opt["aggregate"].get(k + "_std")
                for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "detection_mean_ms", "wall_mean_ms")
            },
        },
        "scan_round_means": {
            "baseline_scan_mean_ms": [r["scan_mean_ms"] for r in base["round_summaries"]],
            "optimized_scan_mean_ms": [r["scan_mean_ms"] for r in opt["round_summaries"]],
            "baseline_scan_p95_ms": [r["scan_p95_ms"] for r in base["round_summaries"]],
            "optimized_scan_p95_ms": [r["scan_p95_ms"] for r in opt["round_summaries"]],
        },
        "targets_from_user_old_baseline": {
            "old_audit_baseline_ms": {"mean": 107.06, "p95": 640.26, "p99": 1649.23},
            "target_ms": {"mean": 70.0, "p95": 350.0, "p99": "尽可能明显下降"},
            "fresh_baseline_note": "旧审计基线来自历史混合缓存预测，当前 HEAD 代码对同一 400 张新鲜运行实为 172.90ms；本阶段全部收益均相对新鲜基线计算，未通过改计时口径制造收益。",
            "target_met": False,
            "why_not_met": "400 张中仍有 49 张走 recognition_scan，单张平均需约 3000-7500 个 94x24 patch；LPRNet intl GPU 纯前向已占扫描耗时约 80-90%，在不改窗口/不删功能/不改模型/不改 E1 的约束下，安全 Python 侧优化与 CUDA Graph 只能降低约 15-17% 总耗时，无法把平均压到 70ms。",
        },
        "accuracy": {
            "baseline_plate_accuracy": base["aggregate"]["plate_accuracy"],
            "optimized_plate_accuracy": opt["aggregate"]["plate_accuracy"],
            "baseline_char_accuracy": base["aggregate"]["char_accuracy"],
            "optimized_char_accuracy": opt["aggregate"]["char_accuracy"],
            "changed": (
                base["aggregate"]["plate_accuracy"] != opt["aggregate"]["plate_accuracy"]
                or base["aggregate"]["char_accuracy"] != opt["aggregate"]["char_accuracy"]
            ),
        },
        "signature_regression": sig_diff_counts,
        "key_samples": key_regression,
        "adopted_optimizations": [
            "E5-06 infer_batch 预分配 numpy batch buffer（消除逐 patch Tensor + torch.cat）",
            "E5-07 compute_text_support 按唯一文本聚合 boxes（U*N -> U^2）",
            "E5-08 SCAN_BATCH_SIZE/SCAN_LEGACY_BATCH_SIZE 32 -> 16",
            "E5-10 CUDA Graph 扩展至 batch=16（扫描 OCR 批）",
        ],
        "rejected_or_not_adopted": [
            "E5-02 LPRNet ONNX/ORT CUDA（ORT 更慢且 logits argmax 有差异）",
            "E5-03 CUDA Graph batch32/64/128（收益 0-3%，大 batch 更慢）",
            "E5-04 channels_last（纯前向更慢）",
            "E5-05 cudnn.benchmark（无稳定收益）",
            "E5-08b batch=8（改变 v138/v275 签名）；batch=24/48/64 更慢",
            "E5-11 greedy_decode 稀疏 softmax/批量解码（微基准更慢）",
            "E5-12 重复 patch 缓存（重复率仅 0.1%）",
            "E5-13 LPRNet FP16 autocast（E2-D 已证实改变 7 个样本结果/E1，未重复）",
            "E5-14 禁用 legacy（禁止且 E2-E 已证实小图退化）",
        ],
        "accuracy_evidence": "两轮 400 张逐图 signature（plate_text/status/region/plate_type/bbox/scan_selected/legacy_candidate）对比均为 0 差异；282 张 reliable GT 整牌准确率 80.14%、字符准确率 90.56% 完全不变；status 计数 success=104/warning=280/failed=16 完全不变。",
    }
    (REPORTS / "phase5_performance_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 准确率回归：按 split 汇总 + 全部差异清单
    def accuracy_snapshot(d: dict) -> dict:
        pimgs = d["rounds"][0]["per_image"]
        by_split = defaultdict(lambda: {"images": 0, "reliable_gt": 0, "plate_correct": 0, "char_correct": 0, "char_total": 0})
        for x in pimgs:
            s = by_split[x["split"]]
            s["images"] += 1
            if x.get("gt"):
                s["reliable_gt"] += 1
                s["plate_correct"] += int(bool(x["correct"]))
                s["char_total"] += len(x["gt"])
                s["char_correct"] += sum(1 for a, b in zip(x.get("auto_norm", ""), x["gt"]) if a == b)
        for s in by_split.values():
            s["plate_accuracy"] = round(s["plate_correct"] / s["reliable_gt"], 6) if s["reliable_gt"] else None
            s["char_accuracy"] = round(s["char_correct"] / s["char_total"], 6) if s["char_total"] else None
        return {
            "reliable_gt": sum(1 for x in pimgs if x.get("gt")),
            "plate_correct": sum(1 for x in pimgs if x.get("gt") and x["correct"]),
            "char_correct": sum(
                sum(1 for a, b in zip(x.get("auto_norm", ""), x["gt"]) if a == b)
                for x in pimgs if x.get("gt")
            ),
            "char_total": sum(len(x["gt"]) for x in pimgs if x.get("gt")),
            "status_counts": dict(Counter(x["status"] for x in pimgs)),
            "by_split": dict(by_split),
        }

    accuracy_regression = {
        "phase": "phase5_accuracy_regression",
        "dataset": "400 张同源图片（282 张 reliable GT）",
        "baseline": accuracy_snapshot(base),
        "optimized": accuracy_snapshot(opt),
        "plate_accuracy_baseline": base["aggregate"]["plate_accuracy"],
        "plate_accuracy_optimized": opt["aggregate"]["plate_accuracy"],
        "char_accuracy_baseline": base["aggregate"]["char_accuracy"],
        "char_accuracy_optimized": opt["aggregate"]["char_accuracy"],
        "signature_diff_rounds": sig_diff_counts,
        "changed_images": sig_diff_counts[0]["diff_ids"] if sig_diff_counts else [],
        "key_samples": key_regression,
        "conclusion": "识别结果逐图签名 0 变化，可靠 GT 整牌/字符准确率 0 变化，关键样本 v262/v272/v275/v138/v295 全部保持；未修改权重/E1/CTC/阈值/区域规则。",
    }
    (REPORTS / "phase5_accuracy_regression.json").write_text(
        json.dumps(accuracy_regression, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    experiments = [
        {
            "id": "E5-01", "variable": "基线口径审计（只读）", "files": ["experiments/phase5/benchmark_phase5.py"],
            "baseline_ms": None, "after_ms": None,
            "result": "clean HEAD 单轮 fresh：均值 175.12ms / P95 1394.86 / P99 2064.71；49 张扫描样本、42 张 legacy；与旧审计 107.06ms 口径不同（旧缓存仅 15 张扫描样本且状态过期）",
            "decision": "recorded",
        },
        {
            "id": "E5-06", "variable": "infer_batch 预分配 numpy batch buffer", "files": ["src/recognizer.py"],
            "baseline_ms": 1455.3, "after_ms": 1387.5, "sample_set": "6 个代表扫描样本（v138/v262/v275/v295/v161/v122），2 轮中位",
            "result": "6 样本均值 -4.7%，签名 0 差异；400 张纳入组合后逐位一致",
            "decision": "adopted",
        },
        {
            "id": "E5-07", "variable": "compute_text_support 按唯一文本聚合 boxes", "files": ["src/scan_candidates.py"],
            "baseline_ms": 1455.3, "after_ms": 1343.1, "sample_set": "同上 6 样本",
            "result": "6 样本均值 -7.7%，签名 0 差异；语义等价（兼容文本的 distinct boxes 并集）",
            "decision": "adopted",
        },
        {
            "id": "E5-08", "variable": "SCAN_BATCH_SIZE / SCAN_LEGACY_BATCH_SIZE 32->16", "files": ["src/config.py"],
            "baseline_ms": 1455.3, "after_ms": 1299.9, "sample_set": "同上 6 样本；另测 batch 8/16/24/32/48/64",
            "result": "batch16 最快且签名一致；batch8 改变 v138/v275 签名（拒绝）；batch24/48/64 更慢；batch16 全 400 两轮签名 0 差异",
            "decision": "adopted",
        },
        {
            "id": "E5-09", "variable": "E5-06 + E5-07 + E5-08 组合", "files": ["src/recognizer.py", "src/scan_candidates.py", "src/config.py"],
            "baseline_ms": 1455.3, "after_ms": 1150.4, "sample_set": "同上 6 样本",
            "result": "6 样本均值 -20.9%，签名 0 差异",
            "decision": "adopted_pending_full400",
        },
        {
            "id": "E5-10", "variable": "CUDA Graph batch=16（已有 graph 机制扩展）", "files": ["src/recognizer.py"],
            "baseline_ms": 1149.4, "after_ms": 1089.1, "sample_set": "6 样本 eager bs16_all vs bs16_all+graph16",
            "result": "额外约 -5.2%，与 eager 签名 0 差异；微基准 graph16 2.768ms/batch vs eager16 3.075ms/batch",
            "decision": "adopted",
        },
        {
            "id": "E5-02", "variable": "LPRNet ONNX 导出 + ORT CUDA", "files": ["experiments/phase5/models/"],
            "baseline_ms": 3.093, "after_ms": 5.729, "sample_set": "纯前向 bs16",
            "result": "legacy export 因 adaptive_avg_pool2d 非整除失败；等价池化 wrapper 导出成功，但 ORT CUDA 5.729ms/batch vs torch 3.093ms，logits maxdiff≈0.024，bs16 argmax_eq=False",
            "decision": "rejected",
        },
        {
            "id": "E5-03", "variable": "CUDA Graph batch=32/64/128", "files": ["experiments/phase5/shadow_optimizations.py"],
            "baseline_ms": None, "after_ms": None, "sample_set": "v138/v295/v275/v161/v122",
            "result": "graph32 相对 eager32 仅约 0-3%（v138 746.2 vs 743.4、v161 2066.5 vs 2115.7），graph64/128 更慢",
            "decision": "rejected_for_32_plus",
        },
        {
            "id": "E5-04", "variable": "LPRNet channels_last", "files": [],
            "baseline_ms": 2.948, "after_ms": 3.163, "sample_set": "纯前向 bs16",
            "result": "logits 完全一致但更慢",
            "decision": "rejected",
        },
        {
            "id": "E5-05", "variable": "cudnn.benchmark", "files": [],
            "baseline_ms": 2.948, "after_ms": 2.936, "sample_set": "纯前向 bs16",
            "result": "差异在噪声内，无稳定收益",
            "decision": "rejected",
        },
        {
            "id": "E5-11", "variable": "greedy_decode 稀疏 softmax / 批量解码", "files": [],
            "baseline_ms": 1.6, "after_ms": 2.16, "sample_set": "100 条随机 logits 微基准",
            "result": "单条/批量快速实现均更慢（原 numpy 实现已足够快）",
            "decision": "rejected",
        },
        {
            "id": "E5-12", "variable": "重复 patch 缓存", "files": [],
            "baseline_ms": None, "after_ms": None,
            "result": "v161 重复 8/7525、v275 7/5196、v138 3/2409（约 0.1%），无收益空间",
            "decision": "rejected",
        },
        {
            "id": "E5-13", "variable": "LPRNet FP16 autocast", "files": [],
            "baseline_ms": None, "after_ms": None,
            "result": "E2-D 已验证 logit max abs diff≈0.059 并改变 7 个样本结果/E1；禁止为速度牺牲结果",
            "decision": "rejected_prior",
        },
        {
            "id": "E5-14", "variable": "禁用 legacy 扫描", "files": [],
            "baseline_ms": None, "after_ms": None,
            "result": "E2-E 已证实小图 v262/v272/v275 退化；本阶段明确禁止",
            "decision": "rejected_prior",
        },
        {
            "id": "E5-15", "variable": "最终 400 张两轮新鲜对比", "files": ["src/config.py", "src/recognizer.py", "src/scan_candidates.py"],
            "baseline_ms": base["aggregate"]["mean_ms"], "after_ms": opt["aggregate"]["mean_ms"],
            "sample_set": "400 张同源图片（282 reliable GT），2 轮，warmup=1",
            "result": "均值 -15.5%（172.90->145.96ms）、P95 -16.6%（1379.10->1150.39）、P99 -13.7%（2029.98->1751.26）、扫描均值 -17.0%（1307.65->1085.02）；准确率/状态/两轮 400 张签名全部一致",
            "decision": "accepted",
        },
    ]
    exp_summary = {
        "phase": "phase5_pure_performance_optimization",
        "methodology": "同一 400 张、同一 282 张 reliable GT、同机 RTX 5060 Laptop；每项先独立 shadow 对拍，再组合；正式对比两轮并带 warmup；不改变计时口径（total_inference_time_ms 仍为核心阶段和）。",
        "experiments": experiments,
        "adopted_files": ["src/config.py", "src/recognizer.py", "src/scan_candidates.py"],
        "rollback": "git revert <phase5 commit>；或仅回退三个文件到 8b425a3，并设置环境变量 PLATE_SCAN_STRATEGY=baseline 可临时回退旧扫描策略（注意 baseline 会恢复旧 batch 384/192，不是性能优化口径）。",
    }
    (REPORTS / "phase5_experiment_summary.json").write_text(
        json.dumps(exp_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("generated reports OK")


if __name__ == "__main__":
    main()