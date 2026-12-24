"""阶段 G：模型冻结后的最终验收脚本（test90 仅在此一次性评估）。

用法：python final_eval.py --detect-model <best.pt> --tag final
输出：experiments/multiregion/audit/final_eval_<tag>.json
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
EVAL = ROOT / "experiments/multiregion/eval"
GT = {r["id"]: r for r in csv.DictReader(open(ROOT / "dataset/annotations/ground_truth.csv", encoding="utf-8-sig"))}
MAN = json.loads((EVAL / "eval_manifest.json").read_text(encoding="utf-8"))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def val_metrics(model, yaml: Path, imgsz: int, conf: float):
    try:
        m = model.val(data=str(yaml), imgsz=imgsz, conf=conf, iou=0.5, batch=8, workers=0,
                      device=0, plots=False, verbose=False, save_json=False)
        b = m.box
        return {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def special_five(detector):
    ids = ["v276", "v278", "v281", "v287", "v289"]
    out = []
    for sid in ids:
        r = GT[sid]
        img = cv2.imdecode(np.fromfile(str(ROOT / "dataset" / r["rel_path"]), dtype=np.uint8), cv2.IMREAD_COLOR)
        res = detector.detect(img)
        dets = res.get("detections") or []
        best = dets[0] if dets else None
        # GT box: AMVD from CSV; Macau from recovered paired labels
        gt_box = None
        if r.get("has_bbox") == "1":
            gt_box = [float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        elif sid in MAN["extra_labels"] and "bbox" in MAN["extra_labels"][sid]:
            gt_box = list(MAN["extra_labels"][sid]["bbox"])
        entry = {"id": sid, "gt_text": r["plate_text_raw"], "detected": best is not None,
                 "iou": None, "conf": None, "bbox": None, "tier": res.get("fallback_mode") or "fast_640",
                 "elapsed_ms": round(res["elapsed_ms"], 2), "n_candidates": len(dets)}
        if best:
            entry.update({"conf": round(best["confidence"], 4), "bbox": [round(v, 1) for v in best["bbox"]]})
            if gt_box:
                entry["iou"] = round(iou(best["bbox"], gt_box), 3)
        out.append(entry)
    return out


def eval_adaptive_on_set(detector, name: str, conf: float = 0.25):
    d = EVAL / name
    rows = []
    lat = []
    for imgp in sorted((d / "images").glob("*.jpg")):
        sid = imgp.stem
        img = cv2.imread(str(imgp)); H, W = img.shape[:2]
        gts = []
        lp = d / "labels" / f"{sid}.txt"
        for ln in lp.read_text().splitlines():
            cx, cy, w, h = map(float, ln.split()[1:5])
            gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        res = detector.detect(img)
        lat.append(res["elapsed_ms"])
        preds = res.get("candidates") or []
        best_iou = 0.0
        for g in gts:
            bi = max([iou(g, p["bbox"]) for p in preds], default=0.0)
            if bi > best_iou:
                best_iou = bi
        meta = GT.get(sid, {})
        rows.append({"id": sid, "cat": meta.get("cat_code", ""), "source": meta.get("source", ""),
                     "iou": round(best_iou, 3), "hit": best_iou >= 0.5, "tier": res.get("fallback_mode") or "fast_640",
                     "ms": round(res["elapsed_ms"], 2), "n_gt": len(gts)})
    lat = np.array(lat)
    n = len(rows); hit = sum(1 for r in rows if r["hit"])
    by = {}
    for r in rows:
        k = r["cat"]
        by.setdefault(k, {"n": 0, "hit": 0})
        by[k]["n"] += 1; by[k]["hit"] += int(r["hit"])
    return {"n": n, "recall@0.5": round(hit / n, 4) if n else None, "hit": hit,
            "by_cat": {k: {"n": v["n"], "recall": round(v["hit"] / v["n"], 4)} for k, v in by.items()},
            "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
                           "mean": round(float(lat.mean()), 2)},
            "tier_counts": {t: sum(1 for r in rows if r["tier"] == t) for t in sorted(set(r["tier"] for r in rows))},
            "misses": [r["id"] for r in rows if not r["hit"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detect-model", required=True)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    from src.adaptive_detector import AdaptivePlateDetector

    out = {"tag": args.tag, "detect_model": args.detect_model}
    base = YOLO(str(ROOT / "models/yolov11-pose.pt"))
    new = YOLO(args.detect_model)
    for setname in ("dev210_bbox", "dev_c7", "test90_bbox_SEALED"):
        y = EVAL / setname / "data.yaml"
        out.setdefault("ultralytics_val", {})[setname] = {
            "baseline_pose_conf0.25": val_metrics(base, y, 640, 0.25),
            "baseline_pose_conf0.10": val_metrics(base, y, 640, 0.10),
            "new_detect_conf0.25": val_metrics(new, y, args.imgsz, 0.25),
            "new_detect_conf0.10": val_metrics(new, y, args.imgsz, 0.10),
        }
    det = AdaptivePlateDetector(args.detect_model)
    det.load(); det.warmup()
    out["adaptive"] = {
        "dev210_bbox": eval_adaptive_on_set(det, "dev210_bbox"),
        "dev_c7": eval_adaptive_on_set(det, "dev_c7"),
        "test90_bbox_SEALED": eval_adaptive_on_set(det, "test90_bbox_SEALED"),
    }
    out["special_five"] = special_five(det)
    p = ROOT / f"experiments/multiregion/audit/final_eval_{args.tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()