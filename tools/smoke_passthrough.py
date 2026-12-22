# -*- coding: utf-8 -*-
"""直通模式 + RGB 默认通道冒烟验证（lead 自查用）。"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import get_pipeline, recognize_plate_crop, recognize_vehicle, close_pipeline  # noqa: E402

df = pd.read_csv(ROOT / "dataset" / "annotations" / "ground_truth.csv")


def pick(cat, side="dev"):
    sub = df[(df["cat_code"] == cat) & (df["side"] == side)]
    r = sub.iloc[0]
    return str(ROOT / "dataset" / r["rel_path"]), str(r["plate_text_norm"])


def main():
    out = {}
    c1, c1_gt = pick("C1")
    p1, p1_gt = pick("P1")
    p2, p2_gt = pick("P2")
    print("samples:", c1, c1_gt, "|", p1, p1_gt, "|", p2, p2_gt, flush=True)

    pipe = get_pipeline(auto_warmup=True)
    print("load:", pipe.load_info.get("device"), "| warm:", pipe._warmed, "| ch:", pipe.recognizer.channel_order, flush=True)

    cases = [
        ("C1_vehicle_auto", c1, None, c1_gt),
        ("P1_crop_auto", p1, None, p1_gt),
        ("P2_crop_auto", p2, None, p2_gt),
        ("P1_crop_off(negative)", p1, False, p1_gt),
        ("C1_vehicle_forced_on(negative)", c1, True, c1_gt),
    ]
    for name, path, pc, gt in cases:
        t0 = time.perf_counter()
        r = pipe.recognize_vehicle(path, plate_crop=pc, save_dir=ROOT / "results" / "predictions" / "_smoke_passthrough" / name, return_images=True)
        dt = (time.perf_counter() - t0) * 1000
        rec = {
            "gt": gt, "text": r["plate_text"], "exact": r["plate_text"] == gt,
            "status": r["status"], "trust": round(r["trust_score"], 4),
            "conf": round(r["confidence"], 4), "det_conf": r["detection_confidence"],
            "input_mode": r["input_mode"], "plate_crop": r["plate_crop"], "source_mode": r["source_mode"],
            "issues": r["issues"], "warnings": r["warnings"][:6],
            "t_total_ms": round(r["total_inference_time_ms"], 1), "t_wall_ms": round(dt, 1),
            "t_det": round(r["detection_time_ms"], 1), "t_persp": round(r["perspective_time_ms"], 1),
            "t_enh": round(r["enhancement_time_ms"], 1), "t_rec": round(r["recognition_time_ms"], 1),
            "bbox": r["bbox"], "detections": len(r["detections"]),
            "saved": sorted(r["saved_paths"].keys()),
            "error": r["error"],
        }
        out[name] = rec
        print(name, json.dumps(rec, ensure_ascii=False), flush=True)

    # 便捷入口
    r = recognize_plate_crop(p1)
    out["P1_recognize_plate_crop"] = {"text": r["plate_text"], "mode": r["input_mode"], "status": r["status"]}
    print("P1_recognize_plate_crop", json.dumps(out["P1_recognize_plate_crop"], ensure_ascii=False), flush=True)

    # BGR 对照（同一批样本，仅通道顺序不同）
    pipe_bgr = get_pipeline(channel_order="bgr", auto_warmup=True)
    for name, path, pc, gt in [("C1_vehicle_bgr", c1, None, c1_gt), ("P1_crop_bgr", p1, None, p1_gt), ("P2_crop_bgr", p2, None, p2_gt)]:
        r = pipe_bgr.recognize_vehicle(path, plate_crop=pc)
        rec = {"gt": gt, "text": r["plate_text"], "exact": r["plate_text"] == gt,
               "status": r["status"], "trust": round(r["trust_score"], 4),
               "conf": round(r["confidence"], 4), "t_rec": round(r["recognition_time_ms"], 1)}
        out[name] = rec
        print(name, json.dumps(rec, ensure_ascii=False), flush=True)

    close_pipeline()
    (ROOT / "results" / "experiments" / "lead_smoke_passthrough.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE results/experiments/lead_smoke_passthrough.json")


if __name__ == "__main__":
    main()
