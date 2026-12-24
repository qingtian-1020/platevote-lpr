"""可重复执行的 YOLO11 Detect 微调脚本（阶段 C 实验）。
用法示例：
  python experiments/multiregion/scripts/train_runner.py --name E2_yolo11n_640 --epochs 20 --imgsz 640 --batch 32 --lr0 0.001 --optimizer AdamW
"""
from __future__ import annotations
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default=str(ROOT / "datasets/multiregion_v1/data.yaml"))
    ap.add_argument("--weights", default=str(ROOT / "models/multiregion/yolo11n.pt"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--optimizer", default="AdamW")
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--degrees", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--mosaic", type=float, default=1.0)
    ap.add_argument("--hsv_h", type=float, default=0.015)
    ap.add_argument("--hsv_s", type=float, default=0.7)
    ap.add_argument("--hsv_v", type=float, default=0.4)
    ap.add_argument("--name_suffix", default="")
    args = ap.parse_args()

    out = ROOT / "experiments/multiregion/runs"
    meta = vars(args).copy()
    meta.update({"started_at": datetime.now().isoformat(timespec="seconds"), "data": str(Path(args.data).relative_to(ROOT))})
    t0 = time.time()
    model = YOLO(args.weights)
    kw = dict(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
        optimizer=args.optimizer, lr0=args.lr0, lrf=args.lrf, cos_lr=True, warmup_epochs=1.0,
        freeze=args.freeze if args.freeze > 0 else None, workers=args.workers, cache=False,
        amp=True, seed=args.seed, deterministic=False, patience=100, plots=False, val=True,
        save=True, save_period=-1, exist_ok=True, project=str(out), name=args.name,
        degrees=args.degrees, scale=args.scale, mosaic=args.mosaic, hsv_h=args.hsv_h,
        hsv_s=args.hsv_s, hsv_v=args.hsv_v,
    )
    model.train(**kw)
    meta["train_seconds"] = round(time.time() - t0, 1)
    meta["best_pt"] = str((out / args.name / "weights/best.pt").relative_to(ROOT))
    (out / args.name / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("DONE", args.name, meta["train_seconds"], meta["best_pt"])


if __name__ == "__main__":
    main()