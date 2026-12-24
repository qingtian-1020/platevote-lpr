"""阶段六检测后端完整 400 张基准（E6 或 E4Q shadow 配置）。

用法:
  python experiments/phase6/benchmark_backends.py --backend onnx_fp32 --profile E6 --rounds 3 \
      --output experiments/phase6/backend_onnx_fp32_E6.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase6 import shadow_variants as sv  # noqa: E402
from experiments.phase6.benchmark_phase6 import (  # noqa: E402
    WARMUP_IDS,
    aggregate,
    classify_path,
    load_rows,
    read_bgr,
    signature,
)
from experiments.phase6.detector_backends import make_backend  # noqa: E402
from gui.records import load_ground_truth, normalize_plate_for_compare  # noqa: E402
from src.pipeline import PlateRecognitionPipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["current", "onnx_fp32", "onnx_fp16", "torch_fp16"])
    ap.add_argument("--profile", default="E6", choices=list(sv.CONFIGS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = sv.apply_config(args.profile)
    rows = load_rows()
    gt_map = load_ground_truth()
    warm_rows = [r for r in rows if r.get("id") in WARMUP_IDS]

    pipeline = PlateRecognitionPipeline(auto_warmup=False)
    backend = make_backend(args.backend)
    if backend is not None:
        pipeline.detector = backend
    pipeline.load()
    pipeline.warmup(runs=3)
    for r in warm_rows:
        img = read_bgr(ROOT / "dataset" / r["rel_path"].strip())
        pipeline.recognize_vehicle(
            img, enable_enhancement=bool(cfg["enhance"]), enhancement_mode="adaptive",
            region_hint=None, save_prediction=False, return_images=False,
        )

    rounds = []
    for rd in range(args.rounds):
        print(f"[{args.backend}/{args.profile} round {rd + 1}/{args.rounds}] ...", flush=True)
        per_image = []
        t_round = time.perf_counter()
        for row in rows:
            path = ROOT / "dataset" / row["rel_path"].strip()
            t_read = time.perf_counter()
            img = read_bgr(path)
            read_ms = (time.perf_counter() - t_read) * 1000.0
            t0 = time.perf_counter()
            res = pipeline.recognize_vehicle(
                img, enable_enhancement=bool(cfg["enhance"]), enhancement_mode="adaptive",
                region_hint=None, save_prediction=False, return_images=False,
            )
            core_ms = (time.perf_counter() - t0) * 1000.0
            fn = row["filename"].strip()
            gt = gt_map.get(fn)
            auto = normalize_plate_for_compare(res.get("plate_text", ""))
            item = {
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
                "actual_path": classify_path(res, cfg, False),
                "scan_invoked": False,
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
                "signature": signature(res),
                "error": res.get("error"),
            }
            per_image.append(item)
        elapsed = time.perf_counter() - t_round
        agg = aggregate(per_image)
        agg["round"] = rd + 1
        agg["round_elapsed_s"] = round(elapsed, 3)
        rounds.append({"round": rd + 1, "round_elapsed_s": round(elapsed, 3),
                       "aggregate": agg, "per_image": per_image})
        print(f"  round {rd + 1}: mean={agg['core_e2e']['mean']} p95={agg['core_e2e']['p95']} "
              f"plate={agg['plate_accuracy']} success_acc={agg['auto_success_accuracy']}", flush=True)

    import statistics
    summary = {}
    for k in ("mean", "p50", "p90", "p95", "p99", "max"):
        vals = [r["aggregate"]["core_e2e"][k] for r in rounds]
        summary[f"core_e2e_{k}"] = round(statistics.mean(vals), 4)
        summary[f"core_e2e_{k}_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
    summary["plate_accuracy"] = rounds[-1]["aggregate"]["plate_accuracy"]
    summary["char_accuracy"] = rounds[-1]["aggregate"]["char_accuracy"]
    summary["status_counts"] = rounds[-1]["aggregate"]["status_counts"]
    summary["path_counts"] = rounds[-1]["aggregate"]["path_counts"]
    summary["auto_coverage"] = rounds[-1]["aggregate"]["auto_coverage"]
    summary["auto_success_accuracy"] = rounds[-1]["aggregate"]["auto_success_accuracy"]
    summary["error_auto_release_rate"] = rounds[-1]["aggregate"]["error_auto_release_rate"]
    summary["le_10ms"] = rounds[-1]["aggregate"]["core_e2e"]["le_10ms"]
    summary["le_10ms_pct"] = rounds[-1]["aggregate"]["core_e2e"]["le_10ms_pct"]
    if backend is not None:
        summary["load_info"] = getattr(backend, "load_info", {})

    out = {
        "backend": args.backend,
        "profile": args.profile,
        "settings": cfg,
        "rounds_requested": args.rounds,
        "summary": summary,
        "rounds": rounds,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())