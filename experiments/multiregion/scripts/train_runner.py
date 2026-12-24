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


def resolve_data_yaml(path: Path) -> Path:
    """把 data.yaml 里相对仓库根目录的 path 解析成绝对路径，写一份临时副本给 Ultralytics。

    Ultralytics 会把 data.yaml 的相对 path 解析到它自己的全局 datasets_dir（与本仓库无关），
    换机器/换目录后会找不到数据集；仓库内 datasets/multiregion_v1/data.yaml 因此保存相对路径，
    训练时由本函数在运行期解析，保证别人 clone 后可直接复现。
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        if ln.strip().startswith("path:"):
            raw = ln.split(":", 1)[1].strip().strip('"\'')
            root = Path(raw)
            if not root.is_absolute():
                root = (ROOT / root).resolve()
            ln = f"path: {root.as_posix()}"
        out.append(ln)
    out_dir = ROOT / "experiments/multiregion/runs"
    tmp = out_dir / f"_data_{Path(path).parent.name}.yaml"
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    return tmp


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
    data_yaml = resolve_data_yaml(Path(args.data))
    t0 = time.time()
    model = YOLO(args.weights)
    kw = dict(
        data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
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