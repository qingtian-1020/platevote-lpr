"""阶段六正式 A/B/C profile 400 张基准（与 shadow 实验同口径）。

用法:
  python experiments/phase6/benchmark_formal.py --profile A --rounds 3 \
      --output experiments/phase6/formal_A.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase6.benchmark_phase6 import (  # noqa: E402
    WARMUP_IDS,
    aggregate,
    load_rows,
    read_bgr,
    signature,
)
from gui.records import load_ground_truth, normalize_plate_for_compare  # noqa: E402
from src.phase6_profiles import PROFILES, create_pipeline, normalize_profile  # noqa: E402


def classify_formal_path(res: dict) -> str:
    if res.get("input_mode") == "crop_passthrough":
        return "crop_passthrough"
    dets = res.get("detections") or []
    mode = res.get("detection_fallback_mode")
    scan = res.get("detection_scan")
    if mode == "recognition_scan":
        return "scan_output" if dets else "scan_no_candidate"
    if scan is not None and not dets:
        return "scan_no_candidate"
    if scan is not None and dets and not str(res.get("detection_source") or "").startswith(("yolo_fast", "low_conf")):
        return "scan_output"
    if mode == "low_conf":
        return "low_conf"
    if str(mode or "").startswith("high_res"):
        return "retry_high_res"
    if str(mode or "").startswith("rotate"):
        return "retry_rotate"
    if dets and res.get("detection_source") == "yolo_fast":
        return "fast_vehicle_yolo_fast"
    if not dets:
        return "failed_fast"
    return "other"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=sorted(PROFILES))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    profile = normalize_profile(args.profile)
    rows = load_rows()
    gt_map = load_ground_truth()
    warm_rows = [r for r in rows if r.get("id") in WARMUP_IDS]

    pipeline = create_pipeline(profile, auto_warmup=False)
    pipeline.load()
    pipeline.warmup(runs=3)
    for r in warm_rows:
        img = read_bgr(ROOT / "dataset" / r["rel_path"].strip())
        pipeline.recognize_vehicle(img, return_images=False)

    rounds = []
    for rd in range(args.rounds):
        print(f"[profile {profile} round {rd + 1}/{args.rounds}] ...", flush=True)
        per_image = []
        t_round = time.perf_counter()
        for row in rows:
            path = ROOT / "dataset" / row["rel_path"].strip()
            t_read = time.perf_counter()
            img = read_bgr(path)
            read_ms = (time.perf_counter() - t_read) * 1000.0
            t0 = time.perf_counter()
            res = pipeline.recognize_vehicle(img, return_images=False)
            core_ms = (time.perf_counter() - t0) * 1000.0
            fn = row["filename"].strip()
            gt = gt_map.get(fn)
            auto = normalize_plate_for_compare(res.get("plate_text", ""))
            per_image.append({
                "round": rd + 1,
                "id": row.get("id"),
                "filename": fn,
                "rel_path": row.get("rel_path"),
                "split": row.get("split"),
                "cat_code": row.get("cat_code"),
                "cat_name": row.get("cat_name"),
                "label_level": row.get("label_level"),
                "gt": gt,
                "auto_norm": auto,
                "correct": (auto == gt) if gt else None,
                "status": res.get("status"),
                "input_mode": res.get("input_mode"),
                "detection_source": res.get("detection_source"),
                "detection_fallback_mode": res.get("detection_fallback_mode"),
                "actual_path": classify_formal_path(res),
                "scan_invoked": res.get("detection_scan") is not None,
                "profile": profile,
                "core_e2e_ms": round(core_ms, 4),
                "wall_with_read_ms": round(read_ms + core_ms, 4),
                "read_ms": round(read_ms, 4),
                "total_inference_time_ms": round(float(res.get("total_inference_time_ms") or 0.0), 4),
                "detection_time_ms": round(float(res.get("detection_time_ms") or 0.0), 4),
                "perspective_time_ms": round(float(res.get("perspective_time_ms") or 0.0), 4),
                "enhancement_time_ms": round(float(res.get("enhancement_time_ms") or 0.0), 4),
                "recognition_time_ms": round(float(res.get("recognition_time_ms") or 0.0), 4),
                "quality_time_ms": round(float(res.get("quality_time_ms") or 0.0), 4),
                "enhancement_mode": res.get("enhancement_mode"),
                "recognizer_branch": res.get("recognizer_branch"),
                "signature": signature(res),
                "error": res.get("error"),
            })
        elapsed = time.perf_counter() - t_round
        agg = aggregate(per_image)
        agg["round"] = rd + 1
        agg["round_elapsed_s"] = round(elapsed, 3)
        rounds.append({"round": rd + 1, "round_elapsed_s": round(elapsed, 3),
                       "aggregate": agg, "per_image": per_image})
        print(f"  mean={agg['core_e2e']['mean']} p50={agg['core_e2e']['p50']} "
              f"p95={agg['core_e2e']['p95']} p99={agg['core_e2e']['p99']} "
              f"le10={agg['core_e2e']['le_10ms']} plate={agg['plate_accuracy']} "
              f"char={agg['char_accuracy']} paths={agg['path_counts']}", flush=True)

    summary = {}
    for k in ("mean", "p50", "p90", "p95", "p99", "max", "le_10ms", "le_10ms_pct"):
        vals = [r["aggregate"]["core_e2e"][k] for r in rounds]
        summary[f"core_e2e_{k}"] = round(statistics.mean(vals), 4)
        if k not in ("le_10ms", "le_10ms_pct"):
            summary[f"core_e2e_{k}_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
    for key in ("plate_accuracy", "char_accuracy", "status_counts", "path_counts",
                "auto_coverage", "auto_success_accuracy", "error_auto_release_rate"):
        summary[key] = rounds[-1]["aggregate"][key]
    summary["profile"] = profile
    summary["description"] = PROFILES[profile]["description"]
    summary["disabled"] = PROFILES[profile]["disabled"]
    summary["load_info"] = pipeline.load_info

    meta = {k: v for k, v in PROFILES[profile].items() if k != "class"}
    out = {"profile": profile, "rounds_requested": args.rounds,
           "profile_meta": meta, "summary": summary, "rounds": rounds}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())