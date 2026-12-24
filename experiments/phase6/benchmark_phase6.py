"""Phase 6 配置基准：E0-E6 全量 400 张，多轮，单张真实推理计时。

主指标：已解码图像进入 recognize_vehicle 到返回结果的 end-to-end 耗时（不含磁盘读图）。
同时记录：读图耗时、core total_inference_time_ms、各子阶段（通过 shadow 计时，
不修改 src）、结果签名、准确率。

用法:
  python experiments/phase6/benchmark_phase6.py --config E0 --rounds 2 \
      --output experiments/phase6/raw_E0.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase6 import shadow_variants as sv  # noqa: E402
from gui.records import load_ground_truth, normalize_plate_for_compare  # noqa: E402
from src import detector as detector_mod  # noqa: E402
from src import pipeline as pipeline_mod  # noqa: E402
from src import recognizer as recognizer_mod  # noqa: E402
from src.pipeline import PlateRecognitionPipeline  # noqa: E402

GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"
WARMUP_IDS = ("v001", "p001", "v138", "v262", "v272", "v275", "v295", "v136")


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


def load_rows() -> list[dict[str, str]]:
    with GT_CSV.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_bgr(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise RuntimeError(f"图片为空: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"图片解码失败: {path}")
    return img


def signature(res: dict[str, Any]) -> dict[str, Any]:
    ds = res.get("detection_scan") or {}
    dets = res.get("detections") or []
    return {
        "input_mode": res.get("input_mode"),
        "plate_text": res.get("plate_text"),
        "raw_plate_text": res.get("raw_plate_text"),
        "status": res.get("status"),
        "region": res.get("region"),
        "plate_type": res.get("plate_type"),
        "format_valid": res.get("format_valid"),
        "detection_source": res.get("detection_source"),
        "detection_fallback_mode": res.get("detection_fallback_mode"),
        "recognizer_branch": res.get("recognizer_branch"),
        "enhancement_mode": res.get("enhancement_mode"),
        "bbox": [round(float(v), 2) for v in res.get("bbox") or []] if res.get("bbox") else None,
        "scan_selected": [
            {
                "bbox": [round(float(v), 2) for v in d.get("bbox") or []],
                "scan_text": d.get("scan_text"),
                "scan_confidence": d.get("scan_confidence"),
            }
            for d in dets if d.get("detection_source") == "recognition_scan"
        ],
        "legacy_candidate": ds.get("legacy_candidate"),
    }


def classify_path(res: dict[str, Any], cfg: dict[str, Any], scan_called: bool) -> str:
    if res.get("input_mode") == "crop_passthrough":
        return "crop_passthrough"
    dets = res.get("detections") or []
    mode = res.get("detection_fallback_mode")
    if mode == "recognition_scan":
        return "scan_output" if dets else "scan_no_candidate"
    if scan_called and not dets:
        return "scan_no_candidate"
    if mode == "low_conf":
        return "low_conf"
    if str(mode or "").startswith("high_res"):
        return "retry_high_res"
    if str(mode or "").startswith("rotate"):
        return "retry_rotate"
    if dets and res.get("detection_source") == "yolo_fast":
        return "fast_vehicle_yolo_fast"
    if not dets:
        if not cfg["high_res"] and not cfg["rotate"]:
            return "failed_fast"
        return "failed_after_retry"
    return "other"


class Instrumentation:
    """只读计时包装：不改函数语义，只累计各阶段耗时（ms）。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.acc: dict[str, float] = {}
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.acc = {
                "quality_ms": 0.0,
                "det_prepare_ms": 0.0,
                "det_decode_ms": 0.0,
                "det_retry_ms": 0.0,
                "scan_ms": 0.0,
                "lpr_preprocess_ms": 0.0,
                "lpr_forward_ms": 0.0,
                "ctc_decode_ms": 0.0,
                "validation_ms": 0.0,
                "style_ms": 0.0,
            }

    def add(self, key: str, ms: float) -> None:
        with self.lock:
            self.acc[key] = self.acc.get(key, 0.0) + float(ms)

    def snapshot(self) -> dict[str, float]:
        with self.lock:
            return dict(self.acc)


def install_instrumentation(inst: Instrumentation) -> None:
    def wrap_func(mod, attr, key):
        orig = getattr(mod, attr)

        def wrapped(*args, **kwargs):
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            inst.add(key, (time.perf_counter() - t0) * 1000.0)
            return out
        setattr(mod, attr, wrapped)

    wrap_func(pipeline_mod, "analyze_quality", "quality_ms")
    wrap_func(pipeline_mod, "validate_plate", "validation_ms")
    wrap_func(pipeline_mod, "assess_plate_style", "style_ms")
    wrap_func(detector_mod.PlateDetector, "_prepare_input", "det_prepare_ms")
    wrap_func(detector_mod.PlateDetector, "_fast_decode", "det_decode_ms")
    wrap_func(detector_mod.PlateDetector, "_predict_detections", "det_retry_ms")
    wrap_func(recognizer_mod, "preprocess_for_lprnet", "lpr_preprocess_ms")
    wrap_func(recognizer_mod.LPRRecognizer, "_forward_logits", "lpr_forward_ms")
    wrap_func(recognizer_mod, "greedy_decode", "ctc_decode_ms")

    # pipeline.recognize_vehicle 内部用 self._scan_plate_with_intl；包装类方法
    orig_scan = pipeline_mod.PlateRecognitionPipeline._scan_plate_with_intl

    def scan_wrapped(self, image):
        t0 = time.perf_counter()
        out = orig_scan(self, image)
        inst.add("scan_ms", (time.perf_counter() - t0) * 1000.0)
        return out

    pipeline_mod.PlateRecognitionPipeline._scan_plate_with_intl = scan_wrapped


def aggregate(per_image: list[dict[str, Any]]) -> dict[str, Any]:
    e2e = [x["core_e2e_ms"] for x in per_image]
    core = [x["total_inference_time_ms"] for x in per_image]
    wall = [x["wall_with_read_ms"] for x in per_image]
    read = [x["read_ms"] for x in per_image]
    known = [x for x in per_image if x["label_level"] == "reliable" and x["gt"]]
    correct = sum(1 for x in known if x["correct"])
    char_correct = sum(
        sum(1 for a, b in zip((x["auto_norm"] or ""), x["gt"]) if a == b) for x in known
    )
    char_total = sum(len(x["gt"]) for x in known)
    status_counts = Counter(x["status"] for x in per_image)
    succ = sum(1 for x in per_image if x["status"] == "success")
    succ_rel = [x for x in per_image if x["status"] == "success" and x["label_level"] == "reliable" and x["gt"]]
    succ_rel_correct = sum(1 for x in succ_rel if x["correct"])

    def stats(vals: list[float]) -> dict[str, Any]:
        return {
            "mean": round(statistics.mean(vals), 4),
            "p50": round(percentile(vals, 50) or 0, 4),
            "p90": round(percentile(vals, 90) or 0, 4),
            "p95": round(percentile(vals, 95) or 0, 4),
            "p99": round(percentile(vals, 99) or 0, 4),
            "max": round(max(vals), 4),
            "le_10ms": sum(1 for v in vals if v <= 10.0),
            "le_10ms_pct": round(sum(1 for v in vals if v <= 10.0) / len(vals), 4),
        }

    return {
        "images": len(per_image),
        "reliable_gt": len(known),
        "plate_correct": correct,
        "plate_accuracy": round(correct / len(known), 6) if known else None,
        "char_correct": char_correct,
        "char_total": char_total,
        "char_accuracy": round(char_correct / char_total, 6) if char_total else None,
        "status_counts": dict(status_counts),
        "auto_coverage": round(succ / len(per_image), 6) if per_image else None,
        "auto_success_accuracy": round(succ_rel_correct / len(succ_rel), 6) if succ_rel else None,
        "error_auto_release_rate": round(1 - succ_rel_correct / len(succ_rel), 6) if succ_rel else None,
        "core_e2e": stats(e2e),
        "total_inference": stats(core),
        "wall_with_read": stats(wall),
        "read_ms": stats(read),
        "path_counts": dict(Counter(x["actual_path"] for x in per_image)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(sv.CONFIGS))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = sv.apply_config(args.config)
    inst = Instrumentation()
    install_instrumentation(inst)

    rows = load_rows()
    gt_map = load_ground_truth()
    warm_rows = [r for r in rows if r.get("id") in WARMUP_IDS]

    pipeline = PlateRecognitionPipeline()
    pipeline.load()
    for _ in range(max(1, args.warmup)):
        for r in warm_rows:
            img = read_bgr(ROOT / "dataset" / r["rel_path"].strip())
            pipeline.recognize_vehicle(
                img,
                enable_enhancement=bool(cfg["enhance"]),
                enhancement_mode="adaptive",
                region_hint=None,
                save_prediction=False,
                return_images=False,
            )

    rounds: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for rd in range(args.rounds):
        print(f"[{args.config} round {rd + 1}/{args.rounds}] {len(rows)} images...", flush=True)
        per_image: list[dict[str, Any]] = []
        t_round = time.perf_counter()
        for i, row in enumerate(rows):
            path = ROOT / "dataset" / row["rel_path"].strip()
            t_read = time.perf_counter()
            img = read_bgr(path)
            read_ms = (time.perf_counter() - t_read) * 1000.0
            inst.reset()
            t0 = time.perf_counter()
            res = pipeline.recognize_vehicle(
                img,
                enable_enhancement=bool(cfg["enhance"]),
                enhancement_mode="adaptive",
                region_hint=None,
                save_prediction=False,
                return_images=False,
            )
            core_e2e_ms = (time.perf_counter() - t0) * 1000.0
            wall_with_read_ms = read_ms + core_e2e_ms
            acc = inst.snapshot()
            fn = row["filename"].strip()
            gt = gt_map.get(fn)
            auto = normalize_plate_for_compare(res.get("plate_text", ""))
            sig = signature(res)
            scan_called = acc["scan_ms"] > 0.0 and cfg["scan"]
            path_name = classify_path(res, cfg, scan_called)
            det_ms = float(res.get("detection_time_ms") or 0.0)
            # 估计投影: det_total = prepare + forward(graph/eager) + decode + retry + scan
            det_forward_est = max(
                0.0,
                det_ms - acc["det_prepare_ms"] - acc["det_decode_ms"]
                - acc["det_retry_ms"] - acc["scan_ms"],
            )
            rec_ms = float(res.get("recognition_time_ms") or 0.0)
            rec_other = max(
                0.0,
                rec_ms - acc["lpr_preprocess_ms"] - acc["lpr_forward_ms"] - acc["ctc_decode_ms"],
            )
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
                "actual_path": path_name,
                "scan_invoked": bool(scan_called),
                "core_e2e_ms": round(core_e2e_ms, 4),
                "wall_with_read_ms": round(wall_with_read_ms, 4),
                "read_ms": round(read_ms, 4),
                "total_inference_time_ms": round(float(res.get("total_inference_time_ms") or 0.0), 4),
                "detection_time_ms": round(det_ms, 4),
                "det_forward_est_ms": round(det_forward_est, 4),
                "perspective_time_ms": round(float(res.get("perspective_time_ms") or 0.0), 4),
                "enhancement_time_ms": round(float(res.get("enhancement_time_ms") or 0.0), 4),
                "recognition_time_ms": round(rec_ms, 4),
                "quality_time_ms": round(float(res.get("quality_time_ms") or 0.0), 4),
                "enhancement_mode": res.get("enhancement_mode"),
                "double_geometry_triggered": bool((res.get("dual_geometry") or {}).get("triggered")),
                **{k: round(v, 4) for k, v in acc.items()},
                "lpr_other_ms": round(rec_other, 4),
                "signature": sig,
                "error": res.get("error"),
            }
            per_image.append(item)
            all_rows.append(item)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(rows)}", flush=True)
        elapsed = time.perf_counter() - t_round
        agg = aggregate(per_image)
        agg["round"] = rd + 1
        agg["round_elapsed_s"] = round(elapsed, 3)
        rounds.append({"round": rd + 1, "round_elapsed_s": round(elapsed, 3),
                       "aggregate": agg, "per_image": per_image})
        print(f"[{args.config} round {rd + 1}] {elapsed:.2f}s "
              f"mean={agg['core_e2e']['mean']}ms p95={agg['core_e2e']['p95']}ms "
              f"plate={agg['plate_accuracy']}", flush=True)

    # 跨轮统计
    keys = ["mean", "p50", "p90", "p95", "p99", "max"]
    summary = {}
    for k in keys:
        vals = [r["aggregate"]["core_e2e"][k] for r in rounds]
        summary[f"core_e2e_{k}"] = round(statistics.mean(vals), 4)
        summary[f"core_e2e_{k}_std"] = round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0
    summary["plate_accuracy"] = rounds[-1]["aggregate"]["plate_accuracy"]
    summary["char_accuracy"] = rounds[-1]["aggregate"]["char_accuracy"]
    summary["status_counts"] = rounds[-1]["aggregate"]["status_counts"]
    summary["path_counts"] = rounds[-1]["aggregate"]["path_counts"]
    summary["le_10ms"] = rounds[-1]["aggregate"]["core_e2e"]["le_10ms"]
    summary["le_10ms_pct"] = rounds[-1]["aggregate"]["core_e2e"]["le_10ms_pct"]

    out = {
        "config": args.config,
        "settings": cfg,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rounds_requested": args.rounds,
        "summary": summary,
        "rounds": rounds,
        "all_rows": all_rows,
        "model_sha256_note": "weights unchanged; see docs/phase6_final_report.md",
        "pytest_note": "run separately after implementation",
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote", out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())