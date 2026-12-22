"""检测专项：对 221 行有 image 坐标真值框的样本跑 PlateDetector(conf=0.10)，
保存全部原始候选，供不同阈值/IoU 口径离线计算（不重复推理）。

输出：
- results/experiments/detection/raw_detections.json：{id: {rel_path, cat_code, sub_name, gt_bbox, dets:[{bbox, conf}], elapsed_ms, image_wh}}
- results/experiments/detection/det_per_sample.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import eval_lib as E  # noqa: E402

OUT_DIR = E.EXP_DIR / "detection"


def main() -> int:
    import cv2
    from src.detector import PlateDetector

    t0 = time.time()
    rows = E.load_gt()
    det_rows = [r for r in rows if E.bbox_of(r) is not None]
    print(f"[detection] {len(det_rows)} 行（CCPD {sum(1 for r in det_rows if r['cat_code'] != 'C7')} + AMVD {sum(1 for r in det_rows if r['cat_code'] == 'C7')}）", flush=True)

    # 低阈值探测：conf=0.10，其余参数与 pipeline 默认一致
    det = PlateDetector(conf=0.10)
    out: dict = {
        "generated_at": E.now_str(),
        "detector": {"conf": 0.10, "iou": 0.45, "imgsz": 640, "max_det": 10, "device": det.device},
        "n": len(det_rows), "rows": {},
    }
    csv_rows = []
    for i, row in enumerate(det_rows, 1):
        img = E.read_image(row)
        t = time.perf_counter()
        res = det.detect(img)
        elapsed = (time.perf_counter() - t) * 1000.0
        dets = []
        for d in res.get("detections") or []:
            b = d.get("bbox")
            if b is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in b]
            dets.append({"bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                         "conf": round(float(d.get("confidence", 0.0)), 5)})
        dets.sort(key=lambda d: d["conf"], reverse=True)
        gt_bbox = E.bbox_of(row)
        out["rows"][row["id"]] = {
            "rel_path": row["rel_path"], "cat_code": row["cat_code"], "sub_name": row["sub_name"],
            "eval_split": row["eval_split"], "group": E.det_group(row),
            "gt_bbox": gt_bbox, "dets": dets,
            "elapsed_ms": round(elapsed, 2),
            "image_wh": [int(img.shape[1]), int(img.shape[0])],
            "detector_elapsed_ms": round(float(res.get("elapsed_ms") or 0.0), 2),
        }
        csv_rows.append({
            "id": row["id"], "cat_code": row["cat_code"], "sub_name": row["sub_name"],
            "eval_split": row["eval_split"], "group": E.det_group(row),
            "gt_bbox": ",".join(f"{v:.1f}" for v in gt_bbox),
            "n_dets": len(dets),
            "dets": ";".join(f"{d['bbox'][0]:.0f},{d['bbox'][1]:.0f},{d['bbox'][2]:.0f},{d['bbox'][3]:.0f}@{d['conf']:.3f}" for d in dets),
            "top1_conf": dets[0]["conf"] if dets else "",
            "elapsed_ms": round(elapsed, 2),
        })
        if i % 40 == 0 or i == len(det_rows):
            print(f"  {i}/{len(det_rows)} ({time.time() - t0:.1f}s)", flush=True)

    E.write_json(OUT_DIR / "raw_detections.json", out)
    E.write_csv(OUT_DIR / "det_per_sample.csv", csv_rows)
    n_any = sum(1 for r in out["rows"].values() if r["dets"])
    n_025 = sum(1 for r in out["rows"].values() if any(d["conf"] >= 0.25 for d in r["dets"]))
    print(f"[detection] 完成：n={len(det_rows)} 有候选(≥0.10)={n_any} 有候选(≥0.25)={n_025} 用时 {time.time() - t0:.1f}s", flush=True)
    print(f"  -> {OUT_DIR / 'raw_detections.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
