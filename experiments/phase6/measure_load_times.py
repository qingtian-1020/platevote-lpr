"""测量 A/B/C 流水线冷加载与预热耗时（单进程顺序测量，加载前清理缓存）。"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from src.phase6_profiles import create_pipeline  # noqa: E402

out = {}
for profile in ("A", "B", "C"):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    p = create_pipeline(profile, auto_warmup=False)
    p.load()
    torch.cuda.synchronize()
    load_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    p.warmup(runs=3)
    torch.cuda.synchronize()
    warm_ms = (time.perf_counter() - t1) * 1000.0
    out[profile] = {
        "load_ms": round(load_ms, 2),
        "warmup_ms": round(warm_ms, 2),
        "cuda_peak_mb_after_warmup": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 2),
    }
    p.close()
    del p
    gc.collect()
    torch.cuda.empty_cache()
path = ROOT / "experiments" / "phase6" / "profile_load_times.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))