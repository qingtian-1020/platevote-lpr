"""exp12：批量稳定性（全量 400 连续两遍；pass1 用于指标，pass2 用于重复一致性）。

- 统计 pass1 的失败/状态分布/耗时漂移/重复一致性；blind 30 行只在 pass1 计入最终指标（blind 不进主批）。
- 内存：Windows ctypes GetProcessMemoryInfo（psapi）采样 WorkingSetSize / PeakWorkingSetSize /
  PagefileUsage(commit) / PeakPagefileUsage；每张图推理前采样一次（基线在 warmup 之后、pass1 之前）。
  同时记录 torch.cuda.max_memory_allocated/reserved（GPU 显存峰值，若可用）。
输出：results/experiments/exp12/{pass1_per_sample.json/.csv, pass2_per_sample.json/.csv,
      memory_timeline.csv, meta.json}
"""
from __future__ import annotations

import ctypes
import inspect
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.experiments import eval_lib as E  # noqa: E402
from scripts.experiments.run_batch import CHANNEL, ENH_MODE, CROP_MODE, is_crop, make_pipeline  # noqa: E402

OUT_DIR = E.EXP_DIR / "exp12"


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_psapi = ctypes.WinDLL("psapi")
_k32 = ctypes.WinDLL("kernel32")
_psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
_k32.GetCurrentProcess.restype = wintypes.HANDLE


def read_memory() -> dict | None:
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    ok = _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        return None
    mb = lambda v: round(float(v) / 1048576.0, 1)  # noqa: E731
    return {"ws_mb": mb(pmc.WorkingSetSize), "peak_ws_mb": mb(pmc.PeakWorkingSetSize),
            "commit_mb": mb(pmc.PagefileUsage), "peak_commit_mb": mb(pmc.PeakPagefileUsage)}


def gpu_peak(torch) -> dict | None:
    if not torch.cuda.is_available():
        return None
    try:
        return {"max_memory_allocated_mb": round(torch.cuda.max_memory_allocated(0) / 1048576.0, 1),
                "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved(0) / 1048576.0, 1)}
    except Exception as exc:
        return {"error": str(exc)}


def main() -> int:
    import torch
    rows = E.load_gt()
    assert len(rows) == 400, len(rows)
    print(f"== exp12 stability：全量 {len(rows)} 行 × 2 遍（pass1 指标用；blind 只在 pass1）", flush=True)
    pipe = make_pipeline(channel=CHANNEL, enh_mode=ENH_MODE, device="auto")
    supports_crop = "plate_crop" in inspect.signature(pipe.recognize_vehicle).parameters
    print(f"  detector.device={getattr(pipe.detector, 'device', '?')} plate_crop_param={supports_crop}", flush=True)
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats(0)
        except Exception:
            pass

    def call(row):
        img = E.read_image(row)
        hint = E.hint_for(row)
        kwargs = {"region_hint": hint, "save_prediction": False, "return_images": False}
        if supports_crop:
            kwargs["plate_crop"] = is_crop(row)
        t = time.perf_counter()
        try:
            res, err = pipe.recognize_vehicle(img, **kwargs), None
        except Exception as exc:
            res, err = None, f"{type(exc).__name__}: {exc}"
        wall = (time.perf_counter() - t) * 1000.0
        if err is not None:
            res = {"status": "error", "plate_text": "", "error": err, "warnings": [err], "detections": []}
        return res, wall

    # warmup：2 车辆 + 1 车牌（dev 非 blind），不计入统计
    warm_rows = [r for r in rows if r["eval_split"] == "dev"][:2] + [r for r in rows if r["cat_code"] == "P1" and r["eval_split"] == "dev"][:1]
    t_w = time.time()
    for row in warm_rows:
        call(row)
    print(f"  warmup {len(warm_rows)} 张，{time.time() - t_w:.1f}s", flush=True)
    base_mem = read_memory()
    print(f"  基线内存（warmup 后）：{base_mem}", flush=True)

    timeline: list[dict] = []
    out: dict = {"pass1": [], "pass2": []}
    gpu_after: dict = {}
    for p in (1, 2):
        recs: list[dict] = []
        t0 = time.time()
        for i, row in enumerate(rows, 1):
            mem = read_memory()
            res, wall = call(row)
            rec = E.build_record(row, res, wall_ms=wall, channel=CHANNEL, enhancement_mode=ENH_MODE,
                                 crop_mode=CROP_MODE, mode="stability")
            rec["pass"] = p
            rec["seq_index"] = i
            rec["is_crop"] = is_crop(row)
            recs.append(rec)
            if mem is not None:
                timeline.append({"pass": p, "seq_index": i, "id": row["id"], "cat_code": row["cat_code"],
                                 "eval_split": row["eval_split"], "is_crop": is_crop(row),
                                 "ws_mb": mem["ws_mb"], "peak_ws_mb": mem["peak_ws_mb"],
                                 "commit_mb": mem["commit_mb"], "peak_commit_mb": mem["peak_commit_mb"],
                                 "wall_ms": round(wall, 2)})
            if i % 50 == 0 or i == len(rows):
                st: dict = {}
                for r in recs:
                    st[r["status"]] = st.get(r["status"], 0) + 1
                print(f"  pass{p} {i}/{len(rows)} ({time.time() - t0:.1f}s) 状态 {st} 内存 {read_memory()}", flush=True)
        out[f"pass{p}"] = recs
        gpu_after[f"pass{p}"] = gpu_peak(torch)
        print(f"  pass{p} 完成 {time.time() - t0:.1f}s，GPU 峰值 {gpu_after[f'pass{p}']}", flush=True)

    try:
        pipe.close()
    except Exception:
        pass
    from src.pipeline import close_pipeline
    close_pipeline()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    E.write_json(OUT_DIR / "pass1_per_sample.json", out["pass1"])
    E.write_csv(OUT_DIR / "pass1_per_sample.csv", out["pass1"])
    E.write_json(OUT_DIR / "pass2_per_sample.json", out["pass2"])
    E.write_csv(OUT_DIR / "pass2_per_sample.csv", out["pass2"])
    E.write_csv(OUT_DIR / "memory_timeline.csv", timeline)
    p1_mem = [t for t in timeline if t["pass"] == 1]
    p2_mem = [t for t in timeline if t["pass"] == 2]
    meta = {
        "generated_at": E.now_str(), "job": "stability", "n_rows": len(rows),
        "n_cars": sum(1 for r in rows if not is_crop(r)), "n_crops": sum(1 for r in rows if is_crop(r)),
        "n_blind": sum(1 for r in rows if r["eval_split"] == "blind"),
        "config": {"channel_order": CHANNEL, "enhancement_mode": ENH_MODE, "crop_mode": CROP_MODE,
                   "device": "auto", "plate_crop_param": supports_crop},
        "order": "ground_truth.csv 顺序（v001..v300, p001..p100）连续执行",
        "memory_metric": "Windows psapi GetProcessMemoryInfo：WorkingSetSize / PeakWorkingSetSize / PagefileUsage(commit) / PeakPagefileUsage，单位 MB；每张图推理前采样；基线在 warmup 后、pass1 前",
        "memory": {
            "baseline": base_mem,
            "pass1_min_ws_mb": min(t["ws_mb"] for t in p1_mem) if p1_mem else None,
            "pass1_max_ws_mb": max(t["ws_mb"] for t in p1_mem) if p1_mem else None,
            "pass1_end_ws_mb": p1_mem[-1]["ws_mb"] if p1_mem else None,
            "pass1_peak_ws_mb": max(t["peak_ws_mb"] for t in p1_mem) if p1_mem else None,
            "pass2_min_ws_mb": min(t["ws_mb"] for t in p2_mem) if p2_mem else None,
            "pass2_max_ws_mb": max(t["ws_mb"] for t in p2_mem) if p2_mem else None,
            "pass2_end_ws_mb": p2_mem[-1]["ws_mb"] if p2_mem else None,
            "pass2_peak_ws_mb": max(t["peak_ws_mb"] for t in p2_mem) if p2_mem else None,
            "commit_max_mb": max(t["commit_mb"] for t in timeline) if timeline else None,
            "commit_peak_mb": max(t["peak_commit_mb"] for t in timeline) if timeline else None,
        },
        "gpu_peak_memory": gpu_after,
        "warmup_rows": [r["id"] for r in warm_rows],
        "env": E.env_info(), "torch_version": torch.__version__,
    }
    E.write_json(OUT_DIR / "meta.json", meta)
    print(f"== exp12 完成 -> {OUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
