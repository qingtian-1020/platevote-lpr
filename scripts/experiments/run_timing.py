"""exp11：CPU vs GPU 耗时（dev 280：车辆 210 / 车牌 70；warmup + 3 次重复）。

每次单独运行一个 device（避免一次跑两个 device 时中断丢结果）：
  python scripts/experiments/run_timing.py --device cuda:0 --repeats 3
  python scripts/experiments/run_timing.py --device cpu    --repeats 3
输出：results/experiments/exp11/<tag>_per_sample.json/.csv、<tag>_meta.json（tag=gpu|cpu）。
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import eval_lib as E  # noqa: E402
from scripts.experiments.run_batch import CHANNEL, ENH_MODE, CROP_MODE, is_crop, make_pipeline  # noqa: E402

OUT_DIR = E.EXP_DIR / "exp11"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0", help="cuda:0 或 cpu")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup-rows", type=int, default=4)
    args = ap.parse_args()
    tag = "cpu" if args.device == "cpu" else "gpu"

    import torch
    rows = [r for r in E.load_gt() if r["eval_split"] == "dev"]
    cars = [r for r in rows if not is_crop(r)]
    crops = [r for r in rows if is_crop(r)]
    assert len(rows) == 280 and len(cars) == 210 and len(crops) == 70, (len(rows), len(cars), len(crops))
    print(f"== exp11 timing device={args.device} tag={tag} n={len(rows)} (车辆 {len(cars)} / 车牌 {len(crops)}) repeats={args.repeats}", flush=True)

    E.write_json(OUT_DIR / f"{tag}_meta.json", {
        "status": "running", "device_arg": args.device, "started_at": E.now_str(),
        "n": len(rows), "n_cars": len(cars), "n_crops": len(crops), "repeats": args.repeats,
        "config": {"channel_order": CHANNEL, "enhancement_mode": ENH_MODE, "crop_mode": CROP_MODE},
        "env": E.env_info(), "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_model": E.cpu_model(),
    })

    # 图像预解码到内存，避免把磁盘 IO 计入推理耗时（wall 仅含 pipeline 调用）
    preloaded = [(row, E.read_image(row)) for row in rows]
    print(f"  预加载 {len(preloaded)} 张图像完成", flush=True)

    pipe = make_pipeline(channel=CHANNEL, enh_mode=ENH_MODE, device=args.device)
    print(f"  detector.device={getattr(pipe.detector, 'device', '?')} recognizer.device={getattr(pipe.recognizer, 'device', '?')}", flush=True)
    supports_crop = "plate_crop" in inspect.signature(pipe.recognize_vehicle).parameters

    def call(row, img):
        hint = E.hint_for(row)
        kwargs = {"region_hint": hint, "save_prediction": False, "return_images": False}
        if supports_crop:
            kwargs["plate_crop"] = is_crop(row)
        t = time.perf_counter()
        try:
            res = pipe.recognize_vehicle(img, **kwargs)
            err = None
        except Exception as exc:
            res, err = None, f"{type(exc).__name__}: {exc}"
        wall = (time.perf_counter() - t) * 1000.0
        if err is not None:
            res = {"status": "error", "plate_text": "", "error": err, "warnings": [err], "detections": []}
        return res, wall, err

    # warmup：首 warmup_rows 行（前 2 车辆 + 对应 2 车牌）各跑 2 遍，不计入统计
    warm_rows = preloaded[: max(1, args.warmup_rows // 2)] + [x for x in preloaded if is_crop(x[0])][: max(1, args.warmup_rows // 2)]
    warm_walls: list[float] = []
    t_w = time.time()
    for _ in range(2):
        for row, img in warm_rows:
            _, wall, _ = call(row, img)
            warm_walls.append(round(wall, 2))
    print(f"  warmup {len(warm_walls)} 次调用，{time.time() - t_w:.1f}s，wall 均值 {sum(warm_walls) / len(warm_walls):.1f}ms", flush=True)

    records: list[dict] = []
    t0 = time.time()
    for rep in range(1, args.repeats + 1):
        tr = time.time()
        for i, (row, img) in enumerate(preloaded, 1):
            res, wall, err = call(row, img)
            rec = E.build_record(row, res, wall_ms=wall, channel=CHANNEL, enhancement_mode=ENH_MODE,
                                 crop_mode=CROP_MODE, mode="timing")
            rec["device_tag"] = tag
            rec["repeat"] = rep
            rec["seq_index"] = i
            rec["is_crop"] = is_crop(row)
            records.append(rec)
            if i % 70 == 0:
                print(f"  rep {rep} {i}/{len(rows)} ({time.time() - tr:.1f}s)", flush=True)
        print(f"  rep {rep} 完成 {time.time() - tr:.1f}s", flush=True)

    # 结束前记录 GPU 峰值显存（若 CUDA）
    gpu_peak = None
    if torch.cuda.is_available() and args.device != "cpu":
        try:
            gpu_peak = {"max_memory_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 1024 / 1024, 1),
                        "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved(0) / 1024 / 1024, 1)}
        except Exception as exc:
            gpu_peak = {"error": str(exc)}
    try:
        pipe.close()
    except Exception:
        pass
    from src.pipeline import close_pipeline
    close_pipeline()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    E.write_json(OUT_DIR / f"{tag}_per_sample.json", records)
    E.write_csv(OUT_DIR / f"{tag}_per_sample.csv", records)
    meta = {
        "status": "done", "device_arg": args.device, "tag": tag,
        "finished_at": E.now_str(), "elapsed_s": round(time.time() - t0, 1),
        "n": len(rows), "n_cars": len(cars), "n_crops": len(crops), "repeats": args.repeats,
        "n_records": len(records),
        "config": {"channel_order": CHANNEL, "enhancement_mode": ENH_MODE, "crop_mode": CROP_MODE,
                   "explicit_crop_flag": bool(supports_crop)},
        "warmup": {"n_calls": len(warm_walls), "walls_ms": warm_walls,
                   "mean_wall_ms": round(sum(warm_walls) / len(warm_walls), 2)},
        "detector_device": getattr(pipe.detector, "device", None),
        "recognizer_device": getattr(pipe.recognizer, "device", None),
        "torch_version": torch.__version__, "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_peak_memory": gpu_peak,
        "cpu_model": E.cpu_model(), "env": E.env_info(),
    }
    E.write_json(OUT_DIR / f"{tag}_meta.json", meta)
    print(f"== exp11 {tag} 完成：{len(records)} 条记录，{meta['elapsed_s']}s -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
