"""统一检测评估脚本（用于阶段 C/E/G）。
- 在 dev210_bbox（165 张，含恢复的 Macau/HK 人工框）与 dev_c7（31 张）上运行
- 采用 ultralytics 官方 val 口径（mAP50 / mAP50-95 / precision / recall，conf=0.25 / 0.10 两档）
- 额外测量 P50/P95 单张推理延迟（含预热，CUDA 同步）
用法：python eval_models.py --model path.pt --tag baseline_pose --out results.json
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from pathlib import Path
import numpy as np
import torch, cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / "experiments/multiregion/eval"


def val_one(model, data_yaml: Path, imgsz: int, conf: float):
    try:
        m = model.val(data=str(data_yaml), imgsz=imgsz, conf=conf, iou=0.5, batch=8,
                      workers=0, device=0, plots=False, verbose=False, save_json=False)
        b = m.box
        return {"precision": round(float(b.mp), 4), "recall": round(float(b.mr), 4),
                "mAP50": round(float(b.map50), 4), "mAP50-95": round(float(b.map), 4),
                "n_instances": int(getattr(b, "nt", 0) or 0)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def latency(model, imgsz: int, n: int = 40):
    imgs = sorted((EVAL / "dev210_bbox/images").glob("*.jpg"))[:n]
    # warmup
    for p in imgs[:3]:
        model.predict(str(p), imgsz=imgsz, conf=0.25, verbose=False, device=0)
    torch.cuda.synchronize()
    ts = []
    for p in imgs:
        img = cv2.imread(str(p))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, conf=0.25, verbose=False, device=0)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"p50_ms": round(float(np.percentile(ts, 50)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2),
            "mean_ms": round(float(ts.mean()), 2), "n": len(ts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lat_imgsz", type=int, default=640)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    model = YOLO(args.model)
    res = {"tag": args.tag, "model": args.model, "model_task": model.task, "eval_imgsz": args.imgsz}
    for name in ("dev210_bbox", "dev_c7"):
        y = EVAL / name / "data.yaml"
        res[name] = {"conf_0.25": val_one(model, y, args.imgsz, 0.25), "conf_0.10": val_one(model, y, args.imgsz, 0.10)}
    res["latency"] = latency(model, args.lat_imgsz)
    out = Path(args.out) if args.out else ROOT / f"experiments/multiregion/audit/eval_{args.tag}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()