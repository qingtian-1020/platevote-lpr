#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""第五阶段性能基线/消融评测脚本（不修改 src 正式代码）。

用法:
  python experiments/phase5/benchmark_phase5.py --rounds 2 --output results/reports/phase5_performance_baseline.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gui.records import load_ground_truth, normalize_plate_for_compare  # noqa: E402
from src.pipeline import PlateRecognitionPipeline  # noqa: E402

GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    s = sorted(vals)
    rank = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(rank))
    hi = min(lo + 1, len(s) - 1)
    return float(s[lo] + (s[hi] - s[lo]) * (rank - lo))


def load_gt() -> list[dict[str, str]]:
    with GT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def summarize_scan(result: dict[str, Any]) -> dict[str, Any] | None:
    ds = result.get("detection_scan")
    if not isinstance(ds, dict):
        return None
    return {
        "elapsed_ms": ds.get("elapsed_ms"),
        "work_size": ds.get("work_size"),
        "scale": ds.get("scale"),
        "coarse_window_count": ds.get("coarse_window_count"),
        "fine_window_count": ds.get("fine_window_count"),
        "scored_count": ds.get("scored_count"),
        "selected_count": ds.get("selected_count"),
        "discarded_count": ds.get("discarded_count"),
        "legacy_elapsed_ms": ds.get("legacy_elapsed_ms"),
        "legacy_window_count": ds.get("legacy_window_count"),
        "legacy_candidate": ds.get("legacy_candidate"),
        "ranked": [
            {
                "stage": c.get("stage"),
                "scan_text": c.get("scan_text"),
                "scan_confidence": c.get("scan_confidence"),
                "scan_rank_score": c.get("scan_rank_score"),
                "bbox_orig": c.get("bbox_orig"),
                "selected": c.get("selected"),
                "dedup_reason": c.get("dedup_reason"),
            }
            for c in (ds.get("ranked_candidates") or [])
        ],
    }


def result_signature(result: dict[str, Any]) -> dict[str, Any]:
    ds = result.get("detection_scan") or {}
    dets = result.get("detections") or []
    return {
        "input_mode": result.get("input_mode"),
        "plate_text": result.get("plate_text"),
        "raw_plate_text": result.get("raw_plate_text"),
        "status": result.get("status"),
        "region": result.get("region"),
        "plate_type": result.get("plate_type"),
        "format_valid": result.get("format_valid"),
        "detection_source": result.get("detection_source"),
        "detection_fallback_mode": result.get("detection_fallback_mode"),
        "recognizer_branch": result.get("recognizer_branch"),
        "enhancement_mode": result.get("enhancement_mode"),
        "bbox": [round(float(v), 2) for v in result.get("bbox") or []] if result.get("bbox") else None,
        "scan_selected": [
            {
                "bbox": [round(float(v), 2) for v in d.get("bbox") or []],
                "scan_text": d.get("scan_text"),
                "scan_confidence": d.get("scan_confidence"),
                "scan_stage": d.get("scan_stage"),
            }
            for d in dets
            if d.get("detection_source") == "recognition_scan"
        ],
        "legacy_candidate": ds.get("legacy_candidate"),
    }


def run_once(pipeline: PlateRecognitionPipeline, row: dict[str, str]) -> dict[str, Any]:
    image_path = ROOT / "dataset" / row["rel_path"].strip()
    t0 = time.perf_counter()
    res = pipeline.recognize_vehicle(
        str(image_path),
        enable_enhancement=True,
        enhancement_mode="adaptive",
        region_hint=None,
        save_prediction=False,
        return_images=False,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "result": res,
        "wall_measured_ms": wall_ms,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--output", default=str(ROOT / "results/reports/phase5_performance_baseline.json"))
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--only", default="", help="逗号分隔的 id，仅测指定样本（调试）")
    ap.add_argument("--warmup-all", action="store_true", help="正式测量前先完整跑一轮预热")
    ap.add_argument("--variant", default="", help="可选 shadow 补丁名（如 baseline_runtime / batch16_all_graph）")
    args = ap.parse_args()

    if args.variant:
        from experiments.phase5 import shadow_optimizations as so
        so.apply_patch(args.variant)
        print(f"[variant] applied: {args.variant}", flush=True)

    rows = load_gt()
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        rows = [r for r in rows if r.get("id") in wanted or r.get("filename") in wanted]
    gt_map = load_ground_truth()
    row_by_filename = {r["filename"].strip(): r for r in rows}

    pipeline = PlateRecognitionPipeline()
    pipeline.load()
    # 预热：覆盖快速车辆检测、裁剪直通、已知扫描样本，保证 CUDA Graph/权重缓存已就绪
    warm_ids = ["v001", "p001", "v138", "v262", "v272", "v275", "v295", "v136"]
    warm_rows = [r for r in load_gt() if r.get("id") in warm_ids]
    for _ in range(max(0, args.warmup)):
        for r in warm_rows:
            pipeline.recognize_vehicle(
                str(ROOT / "dataset" / r["rel_path"].strip()),
                enable_enhancement=True,
                enhancement_mode="adaptive",
                region_hint=None,
                save_prediction=False,
                return_images=False,
            )
    if args.warmup_all:
        for r in rows:
            run_once(pipeline, r)

    rounds: list[dict[str, Any]] = []
    sig_by_key: dict[str, dict[str, Any]] = {}
    for rd in range(args.rounds):
        print(f"[round {rd + 1}/{args.rounds}] {len(rows)} images ...", flush=True)
        per_image = []
        t_round = time.perf_counter()
        for i, row in enumerate(rows):
            out = run_once(pipeline, row)
            res = out["result"]
            fn = row["filename"].strip()
            gt = gt_map.get(fn)
            auto = normalize_plate_for_compare(res.get("plate_text", ""))
            sig = result_signature(res)
            per_image.append(
                {
                    "id": row.get("id"),
                    "filename": fn,
                    "split": row.get("split"),
                    "cat_code": row.get("cat_code"),
                    "type": row.get("type"),
                    "label_level": row.get("label_level"),
                    "gt": gt,
                    "auto_norm": auto,
                    "correct": (auto == gt) if gt else None,
                    "wall_measured_ms": round(out["wall_measured_ms"], 4),
                    "total_inference_time_ms": round(float(res.get("total_inference_time_ms") or 0.0), 4),
                    "detection_time_ms": round(float(res.get("detection_time_ms") or 0.0), 4),
                    "perspective_time_ms": round(float(res.get("perspective_time_ms") or 0.0), 4),
                    "enhancement_time_ms": round(float(res.get("enhancement_time_ms") or 0.0), 4),
                    "recognition_time_ms": round(float(res.get("recognition_time_ms") or 0.0), 4),
                    "quality_time_ms": round(float(res.get("quality_time_ms") or 0.0), 4),
                    "status": res.get("status"),
                    "input_mode": res.get("input_mode"),
                    "detection_source": res.get("detection_source"),
                    "detection_fallback_mode": res.get("detection_fallback_mode"),
                    "scan": summarize_scan(res),
                    "signature": sig,
                }
            )
            sig_by_key[f"{row.get('id')}|{fn}"] = sig
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
        round_elapsed = time.perf_counter() - t_round
        rounds.append({"round": rd + 1, "round_elapsed_s": round_elapsed, "per_image": per_image})
        print(f"[round {rd + 1}] done in {round_elapsed:.2f}s", flush=True)

    # 汇总（以每轮为单位；图像级误差/性能取所有轮次或均值）
    def round_metrics(per_image: list[dict[str, Any]]) -> dict[str, Any]:
        tot = [x["total_inference_time_ms"] for x in per_image]
        det = [x["detection_time_ms"] for x in per_image]
        scan_cases = [x for x in per_image if x.get("scan")]
        legacy_cases = [x for x in scan_cases if (x.get("scan") or {}).get("legacy_elapsed_ms") is not None]
        fast_cases = [x for x in per_image if not x.get("scan")]
        known = [x for x in per_image if x["gt"]]
        correct = sum(1 for x in known if x["correct"])
        char_total = sum(len(x["gt"]) for x in known)
        char_correct = sum(
            sum(1 for a, b in zip(x["auto_norm"], x["gt"]) if a == b) for x in known
        )
        status_counts = Counter(x["status"] for x in per_image)
        return {
            "images": len(per_image),
            "reliable_gt": len(known),
            "plate_correct": correct,
            "plate_accuracy": round(correct / len(known), 6) if known else None,
            "char_correct": char_correct,
            "char_total": char_total,
            "char_accuracy": round(char_correct / char_total, 6) if char_total else None,
            "status_counts": dict(status_counts),
            "mean_ms": round(statistics.mean(tot), 4) if tot else None,
            "p50_ms": round(percentile(tot, 50) or 0, 4),
            "p95_ms": round(percentile(tot, 95) or 0, 4),
            "p99_ms": round(percentile(tot, 99) or 0, 4),
            "max_ms": round(max(tot), 4) if tot else None,
            "detection_mean_ms": round(statistics.mean(det), 4) if det else None,
            "detection_p95_ms": round(percentile(det, 95) or 0, 4),
            "detection_p99_ms": round(percentile(det, 99) or 0, 4),
            "perspective_mean_ms": round(statistics.mean([x["perspective_time_ms"] for x in per_image]), 4),
            "enhancement_mean_ms": round(statistics.mean([x["enhancement_time_ms"] for x in per_image]), 4),
            "recognition_mean_ms": round(statistics.mean([x["recognition_time_ms"] for x in per_image]), 4),
            "wall_mean_ms": round(statistics.mean([x["wall_measured_ms"] for x in per_image]), 4),
            "wall_p95_ms": round(percentile([x["wall_measured_ms"] for x in per_image], 95) or 0, 4),
            "wall_p99_ms": round(percentile([x["wall_measured_ms"] for x in per_image], 99) or 0, 4),
            "scan_images": len(scan_cases),
            "scan_mean_ms": round(statistics.mean([x["total_inference_time_ms"] for x in scan_cases]), 4) if scan_cases else None,
            "scan_p95_ms": round(percentile([x["total_inference_time_ms"] for x in scan_cases], 95) or 0, 4) if scan_cases else None,
            "scan_max_ms": round(max([x["total_inference_time_ms"] for x in scan_cases]), 4) if scan_cases else None,
            "scan_detection_mean_ms": round(statistics.mean([x["detection_time_ms"] for x in scan_cases]), 4) if scan_cases else None,
            "legacy_images": len(legacy_cases),
            "legacy_mean_detection_ms": round(statistics.mean([x["detection_time_ms"] for x in legacy_cases]), 4) if legacy_cases else None,
            "fast_images": len(fast_cases),
            "fast_mean_ms": round(statistics.mean([x["total_inference_time_ms"] for x in fast_cases]), 4) if fast_cases else None,
            "fast_p50_ms": round(percentile([x["total_inference_time_ms"] for x in fast_cases], 50) or 0, 4),
            "fast_p95_ms": round(percentile([x["total_inference_time_ms"] for x in fast_cases], 95) or 0, 4),
        }

    round_summaries = []
    for rr in rounds:
        m = round_metrics(rr["per_image"])
        m["round"] = rr["round"]
        m["round_elapsed_s"] = rr["round_elapsed_s"]
        round_summaries.append(m)

    # 多轮聚合并计算波动
    keys = ["mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "detection_mean_ms", "wall_mean_ms"]
    aggregate = {}
    for k in keys:
        vals = [float(m[k]) for m in round_summaries if m.get(k) is not None]
        aggregate[k] = round(statistics.mean(vals), 4) if vals else None
        aggregate[k + "_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
    aggregate["plate_accuracy"] = round_summaries[-1]["plate_accuracy"]
    aggregate["char_accuracy"] = round_summaries[-1]["char_accuracy"]

    # 慢样本清单（第一轮）
    first_imgs = sorted(rounds[0]["per_image"], key=lambda x: x["total_inference_time_ms"], reverse=True)
    slow = [
        {
            "id": x["id"],
            "filename": x["filename"],
            "split": x["split"],
            "total_ms": x["total_inference_time_ms"],
            "detection_ms": x["detection_time_ms"],
            "recognition_ms": x["recognition_time_ms"],
            "status": x["status"],
            "plate_text": x["signature"].get("plate_text"),
            "scan": bool(x.get("scan")),
            "legacy": bool((x.get("scan") or {}).get("legacy_elapsed_ms") is not None),
            "scan_ms": (x.get("scan") or {}).get("elapsed_ms"),
            "legacy_ms": (x.get("scan") or {}).get("legacy_elapsed_ms"),
        }
        for x in first_imgs[:35]
    ]

    out = {
        "tag": args.tag,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rounds_requested": args.rounds,
        "warmup": args.warmup,
        "warmup_all": args.warmup_all,
        "round_summaries": round_summaries,
        "aggregate": aggregate,
        "slow_samples_round1": slow,
        "rounds": rounds,
        "signatures": sig_by_key,
        "gt_stats": {
            "total_rows": len(rows),
            "reliable": sum(1 for r in rows if r.get("label_level") == "reliable"),
            "split_counts": dict(Counter(r.get("split", "") for r in rows)),
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_path)
    print(json.dumps({"aggregate": aggregate, "rounds": round_summaries}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())