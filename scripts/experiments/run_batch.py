"""批量推理任务：main（非 blind 370 行，最终主配置）/ ablation（dev 大陆可靠 175，BGR vs RGB）/
exp10（dev 280，none vs legacy_fixed；adaptive 复用 main）。

每个 job 顺序执行；内部只在切换配置时新建 pipeline，并用 close_pipeline() 释放后再建下一个。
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

CHANNEL = "rgb"
ENH_MODE = "adaptive"
CROP_MODE = "auto"  # 由 pipeline 判定（h<=240 且 aspect>=1.8）；若支持 plate_crop 参数则显式传入


def is_crop(row: dict) -> bool:
    return str(row["cat_code"]).upper().startswith("P")


def _supports_crop(pipe) -> bool:
    try:
        return "plate_crop" in inspect.signature(pipe.recognize_vehicle).parameters
    except (TypeError, ValueError):
        return False


def run_rows(pipe, rows, *, channel: str, enh_mode: str, crop_mode: str, mode: str | None = None,
             verbose_every: int = 40) -> list[dict]:
    from scripts.experiments import eval_lib as E
    import cv2  # noqa: F401

    supports_crop = _supports_crop(pipe)
    out: list[dict] = []
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        img = E.read_image(row)
        hint = E.hint_for(row)
        kwargs = {"region_hint": hint, "save_prediction": False, "return_images": False}
        if supports_crop:
            kwargs["plate_crop"] = is_crop(row)
        t = time.perf_counter()
        res = None
        err = None
        try:
            res = pipe.recognize_vehicle(img, **kwargs)
        except Exception as exc:  # 单图异常不中断批次，记为 error 并计入失败
            err = f"{type(exc).__name__}: {exc}"
        wall = (time.perf_counter() - t) * 1000.0
        if err is not None:
            res = {"status": "error", "plate_text": "", "error": err,
                   "warnings": [f"pipeline 调用异常：{err}"], "detections": []}
        rec = E.build_record(row, res, wall_ms=wall, channel=channel, enhancement_mode=enh_mode,
                             crop_mode=crop_mode, mode=mode)
        rec["explicit_crop_flag"] = bool(supports_crop and is_crop(row))
        out.append(rec)
        if i % verbose_every == 0 or i == len(rows):
            ok = sum(1 for r in out if r.get("whole_match") == 1)
            n_gt = sum(1 for r in out if r.get("whole_match") is not None)
            st: dict = {}
            for r in out:
                st[r["status"]] = st.get(r["status"], 0) + 1
            print(f"    {i}/{len(rows)} 用时 {time.time() - t0:.1f}s | 整牌对 {ok}/{n_gt} | 状态 {st}", flush=True)
    return out


def make_pipeline(*, channel: str, enh_mode: str, device: str = "auto"):
    from src.pipeline import PlateRecognitionPipeline
    return PlateRecognitionPipeline(channel_order=channel, enable_enhancement=True,
                                    enhancement_mode=enh_mode, device=device)


def job_main(rows: list[dict], out_dir: Path) -> dict:
    from src.pipeline import close_pipeline
    from src.pipeline import get_pipeline
    non_blind = [r for r in rows if r["eval_split"] != "blind"]
    print(f"[main] 非 blind {len(non_blind)} 行（dev {sum(1 for r in non_blind if r['eval_split'] == 'dev')} / test {sum(1 for r in non_blind if r['eval_split'] == 'test')}）channel={CHANNEL} enh={ENH_MODE}", flush=True)
    pipe = get_pipeline(channel_order=CHANNEL, enable_enhancement=True, enhancement_mode=ENH_MODE, device="auto")
    print(f"  detector.device={getattr(pipe.detector, 'device', '?')} recognizer.channel_order={getattr(pipe.recognizer, 'channel_order', '?')}", flush=True)
    t0 = time.time()
    recs = run_rows(pipe, non_blind, channel=CHANNEL, enh_mode=ENH_MODE, crop_mode=CROP_MODE, mode="main")
    close_pipeline()
    out_dir.mkdir(parents=True, exist_ok=True)
    E.write_json(out_dir / "per_sample.json", recs)
    E.write_csv(out_dir / "per_sample.csv", recs)
    meta = {
        "generated_at": E.now_str(), "job": "main", "n": len(recs),
        "config": {"channel_order": CHANNEL, "enhancement_mode": ENH_MODE, "crop_mode": CROP_MODE,
                   "device": "auto", "explicit_plate_crop_param": bool(recs and recs[0].get("explicit_crop_flag") is not None and "explicit_crop_flag" in recs[0])},
        "elapsed_s": round(time.time() - t0, 1), "env": E.env_info(),
    }
    # 记录是否真正支持 plate_crop 参数（由第一行 explicit_crop_flag 推断：crop 行 True 才说明传入了）
    meta["config"]["plate_crop_param_detected"] = any(r["explicit_crop_flag"] for r in recs)
    E.write_json(out_dir / "meta.json", meta)
    print(f"[main] 完成 {len(recs)} 行，{time.time() - t0:.1f}s", flush=True)
    return meta


def job_ablation(rows: list[dict], out_dir: Path) -> dict:
    from src.pipeline import close_pipeline, get_pipeline
    sel = [r for r in rows if r["eval_split"] == "dev" and r["label_scope"] == "mainland_truth"]
    cars = [r for r in sel if not is_crop(r)]
    crops = [r for r in sel if is_crop(r)]
    print(f"[ablation] dev 大陆可靠 {len(sel)} 行（车辆 {len(cars)} + 车牌 {len(crops)}），通道顺序 RGB 与 BGR 各跑一遍", flush=True)
    all_recs: list[dict] = []
    timings = {}
    for ch in ("rgb", "bgr"):
        t0 = time.time()
        pipe = get_pipeline(channel_order=ch, enable_enhancement=True, enhancement_mode=ENH_MODE, device="auto")
        print(f"  [{ch}] recognizer.channel_order={getattr(pipe.recognizer, 'channel_order', '?')}", flush=True)
        recs = run_rows(pipe, sel, channel=ch, enh_mode=ENH_MODE, crop_mode=CROP_MODE, mode="ablation")
        close_pipeline()
        all_recs.extend(recs)
        timings[ch] = round(time.time() - t0, 1)
        ok = sum(r["whole_match"] for r in recs if r["whole_match"] is not None)
        n = sum(1 for r in recs if r["whole_match"] is not None)
        print(f"  [{ch}] 整牌 {ok}/{n}，{timings[ch]}s", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    E.write_json(out_dir / "per_sample.json", all_recs)
    E.write_csv(out_dir / "per_sample.csv", all_recs)
    meta = {"generated_at": E.now_str(), "job": "ablation", "n_rows": len(sel),
            "n_cars": len(cars), "n_crops": len(crops), "channels": ["rgb", "bgr"],
            "config": {"enhancement_mode": ENH_MODE, "crop_mode": CROP_MODE, "device": "auto"},
            "elapsed_s": timings, "env": E.env_info()}
    E.write_json(out_dir / "meta.json", meta)
    print(f"[ablation] 完成：{len(all_recs)} 条记录，耗时 {timings}", flush=True)
    return meta


def job_exp10(rows: list[dict], out_dir: Path) -> dict:
    from src.pipeline import close_pipeline, get_pipeline
    sel = [r for r in rows if r["eval_split"] == "dev"]
    print(f"[exp10] dev {len(sel)} 行：none / legacy_fixed 各跑一遍（adaptive 复用 main）", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict = {"generated_at": E.now_str(), "job": "exp10", "n": len(sel),
                  "config": {"channel_order": CHANNEL, "crop_mode": CROP_MODE, "device": "auto"},
                  "modes": {}, "env": E.env_info()}
    for mode in ("none", "legacy_fixed"):
        t0 = time.time()
        pipe = get_pipeline(channel_order=CHANNEL, enable_enhancement=True, enhancement_mode=mode, device="auto")
        print(f"  [mode={mode}] pipeline.enhancement_mode={pipe.enhancement_mode}", flush=True)
        recs = run_rows(pipe, sel, channel=CHANNEL, enh_mode=mode, crop_mode=CROP_MODE, mode=mode)
        close_pipeline()
        E.write_json(out_dir / f"mode_{mode}_per_sample.json", recs)
        E.write_csv(out_dir / f"mode_{mode}_per_sample.csv", recs)
        meta["modes"][mode] = {"n": len(recs), "elapsed_s": round(time.time() - t0, 1),
                               "enhancement_applied": sum(1 for r in recs if r["enhancement_applied"])}
        print(f"  [mode={mode}] 完成 {len(recs)} 行，{meta['modes'][mode]['elapsed_s']}s", flush=True)
    E.write_json(out_dir / "meta.json", meta)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", choices=["main", "ablation", "exp10"], required=True)
    args = ap.parse_args()
    rows = E.load_gt()
    tag = {"main": "master", "ablation": "ablation", "exp10": "exp10"}[args.job]
    out_dir = E.EXP_DIR / tag
    print(f"== job={args.job} -> {out_dir}", flush=True)
    if args.job == "main":
        job_main(rows, out_dir)
    elif args.job == "ablation":
        job_ablation(rows, out_dir)
    else:
        job_exp10(rows, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
