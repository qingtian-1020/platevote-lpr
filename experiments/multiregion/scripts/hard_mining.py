"""阶段 D：困难样本挖掘（对验证允许集合 dev210_bbox / dev_c7 预测并归类错误）。"""
from __future__ import annotations
import argparse, csv, json, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "experiments/multiregion/eval"
GT = {r["id"]: r for r in csv.DictReader(open(ROOT / "dataset/annotations/ground_truth.csv", encoding="utf-8-sig"))}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--tag", default="model")
    args = ap.parse_args()
    model = YOLO(args.model)
    rows = []
    for split in ("dev210_bbox", "dev_c7"):
        d = EVAL / split
        for imgp in sorted((d / "images").glob("*.jpg")):
            sid = imgp.stem
            img = cv2.imread(str(imgp))
            H, W = img.shape[:2]
            gts = []
            lp = d / "labels" / f"{sid}.txt"
            if lp.exists():
                for ln in lp.read_text().splitlines():
                    p = ln.split()
                    cx, cy, w, h = map(float, p[1:5])
                    gts.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
            r = model.predict(img, imgsz=args.imgsz, conf=args.conf, iou=0.45, verbose=False, device=0)[0]
            preds = []
            if r.boxes is not None and len(r.boxes) > 0:
                for bb, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    preds.append((bb.tolist(), float(cf)))
            best_iou = 0.0; best_conf = 0.0; n_tp = 0
            for g in gts:
                if preds:
                    ious = [iou(g, p[0]) for p in preds]
                    k = int(np.argmax(ious))
                    if ious[k] > best_iou:
                        best_iou = float(ious[k]); best_conf = preds[k][1]
            for g in gts:
                if preds and max(iou(g, p[0]) for p in preds) >= 0.5:
                    n_tp += 1
            meta = GT.get(sid, {})
            rows.append({
                "split": split, "id": sid, "cat": meta.get("cat_code", ""), "source": meta.get("source", ""),
                "sub_name": meta.get("sub_name", ""), "n_gt": len(gts), "n_pred": len(preds),
                "best_iou": round(best_iou, 3), "best_conf": round(best_conf, 3),
                "matched_gt": n_tp, "extra_boxes": max(0, len(preds) - n_tp),
                "label": ("miss" if best_iou < 0.1 else ("low_iou" if best_iou < 0.5 else ("low_conf" if best_conf < 0.3 else ("extra_boxes" if len(preds) > n_tp else "ok")))),
            })
    out_json = ROOT / f"experiments/multiregion/audit/hard_mining_{args.tag}.json"
    out_csv = ROOT / f"experiments/multiregion/audit/hard_mining_{args.tag}.csv"
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    dev = [r for r in rows if r["split"] == "dev210_bbox"]
    c7 = [r for r in rows if r["split"] == "dev_c7"]
    print("dev210 recall@0.5:", sum(1 for r in dev if r["best_iou"] >= 0.5), "/", len(dev))
    print("dev_c7 recall@0.5:", sum(1 for r in c7 if r["best_iou"] >= 0.5), "/", len(c7))
    print("label dist dev:", dict(Counter(r["label"] for r in dev)))
    print("label dist c7:", dict(Counter(r["label"] for r in c7)))
    print("c7 problems:")
    for r in c7:
        if r["label"] != "ok":
            print(" ", r["id"], r["source"], r["label"], "iou=", r["best_iou"], "conf=", r["best_conf"], r["sub_name"])
    print("dev210 problems by cat:", dict(Counter(r["cat"] for r in dev if r["label"] != "ok")))
    print("top problems:", [(r["id"], r["cat"], r["label"], r["best_iou"]) for r in dev if r["label"] != "ok"][:40])


if __name__ == "__main__":
    main()