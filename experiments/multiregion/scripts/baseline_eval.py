"""E1 基线：原 Pose 检测器在 dev210_bbox / dev_c7 / test90 上的召回与延迟（不改原模型/配置）。"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.detector import PlateDetector

EVAL = ROOT / "experiments/multiregion/eval"


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def run(allow_retry, tag):
    det = PlateDetector(device="auto")
    det.load(); det.warmup()
    out = {"tag": tag, "allow_retry": allow_retry, "sets": {}}
    for name in ("dev210_bbox", "dev_c7", "test90_bbox_SEALED"):
        d = EVAL / name
        hit = 0; n = 0; lat = []; ious = []; by = {}
        for imgp in sorted((d / "images").glob("*.jpg")):
            sid = imgp.stem
            img = cv2.imread(str(imgp)); H, W = img.shape[:2]
            gts = []
            for ln in (d / "labels" / f"{sid}.txt").read_text().splitlines():
                cx, cy, w, h = map(float, ln.split()[1:5])
                gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            r = det.detect(img, allow_retry=allow_retry)
            lat.append(r["elapsed_ms"])
            ds = r.get("detections") or []
            best = max([max([iou(g, dd["bbox"]) for dd in ds], default=0.0) for g in gts], default=0.0)
            n += 1; hit += int(best >= 0.5); ious.append(best)
            cat = sid  # placeholder
            by.setdefault(cat, 0)
        lat = np.array(lat)
        out["sets"][name] = {"n": n, "recall@0.5": round(hit / n, 4), "hit": hit,
                             "mean_iou": round(float(np.mean(ious)), 4),
                             "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 2),
                                            "p95": round(float(np.percentile(lat, 95)), 2)}}
    try:
        det.close()
    except Exception:
        pass
    return out


res = {"B_fast_no_retry": run(False, "B_fast_no_retry"), "C_allow_retry": run(True, "C_allow_retry")}
p = ROOT / "experiments/multiregion/audit/baseline_pose_eval.json"
p.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))