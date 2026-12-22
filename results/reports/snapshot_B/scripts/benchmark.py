"""性能基准脚本（单图微基准，task-9）。

目的：在固定样本上反复调用 `PlateRecognitionPipeline.recognize_vehicle()`，
把端到端耗时拆成各阶段（YOLO 检测 / 透视矫正 / 增强 / LPRNet 识别 / 质量分析 /
其他公共开销），用于「优化前 vs 优化后」对比与「10 ms 目标」对照。

设计要点
--------
- 样本固定：默认 `v001`（C1 正常光照车辆图）+ `p001`（P1 蓝牌裁剪图）+ `p031`
  （P2 绿牌 8 位裁剪图，附加覆盖），图像在计时前预解码到内存（wall 不含磁盘读图/写盘）。
- 预热 ≥ 20 次/样本、正式 ≥ 100 次/样本（默认 20/100）；预热不计入统计。
- GPU 计时前后显式 `torch.cuda.synchronize()`；detector / recognizer 内部也已同步
  （见 src/detector.py、src/recognizer.py 的 `_sync`）。
- 记录字段（与 pipeline 现有字段兼容，缺省时回退为 None）：
    wall_ms（外部墙钟，含 pipeline 全流程 + 原图质量分析）
    detection_time_ms / perspective_time_ms / enhancement_time_ms / recognition_time_ms
    quality_time_ms（= 原图质量 + 矫正车牌质量，另计，不在 total 内）
    total_inference_time_ms（= 四项之和）
    quality_original_ms（benchmark 在 wall 之外单独计时的 `analyze_quality(img)`，用于估算原图质量占比）
    other_ms = wall_ms - total_inference_ms - quality_time_ms（校验/格式化/组装等公共开销）
- 输出：
    results/benchmark/<tag>_<device-tag>_per_call.csv   逐次调用记录（warmup+formal）
    results/benchmark/<tag>_<device-tag>_meta.json      环境/代码状态/样本/统计
    results/benchmark.csv                               长表（tag×device×sample×stage，重生成）
    results/reports/benchmark_summary.json              图表数据（report-dev 画 perf_*.png 用）
    results/reports/performance_report.md               性能基准报告
- 旧版（baseline_v1，16:43）实验数字：results/reports/baseline_v1/experiment_results.json，
  同样本旧 exp11 逐图：results/experiments/_archive/baseline_v1_16h43/exp11/{gpu,cpu}_per_sample.csv。

用法
----
  python scripts/benchmark.py --tag baseline --device cuda:0
  python scripts/benchmark.py --tag baseline --device cpu
  python scripts/benchmark.py --tag final    --device cuda:0
  python scripts/benchmark.py --tag final    --device cpu
  python scripts/benchmark.py --report-only            # 仅重生成 benchmark.csv / summary / report
  可选：--samples v001,p001,p031  --warmup 20  --iters 100  --channel rgb  --enhancement adaptive
"""
from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.experiments import eval_lib as E  # noqa: E402

BENCH_DIR = ROOT / "results" / "benchmark"
BENCH_CSV = ROOT / "results" / "benchmark.csv"
REPORTS_DIR = ROOT / "results" / "reports"
SUMMARY_JSON = REPORTS_DIR / "benchmark_summary.json"
REPORT_MD = REPORTS_DIR / "performance_report.md"
ARCHIVE_EXP11 = ROOT / "results" / "experiments" / "_archive" / "baseline_v1_16h43" / "exp11"
BASELINE_JSON = REPORTS_DIR / "baseline_v1" / "experiment_results.json"

DEFAULT_SAMPLES = "v001,p001,p031"
STAGE_ORDER = [
    "wall", "total_inference", "detection", "perspective", "enhancement",
    "recognition", "quality_total", "quality_original", "other",
]
STAGE_LABEL = {
    "wall": "端到端 wall（含全流程+原图质量）",
    "total_inference": "核心推理 total（检测+透视+增强+识别）",
    "detection": "YOLO 检测（detector.detect）",
    "perspective": "透视矫正（perspective.rectify）",
    "enhancement": "增强（质量分析+增强，enhancement_time_ms）",
    "recognition": "LPRNet 识别（recognize）",
    "quality_total": "质量分析合计（原图+矫正车牌，quality_time_ms）",
    "quality_original": "原图质量分析（墙钟外单独计时 analyze_quality(img)）",
    "other": "其他公共开销（wall − total − quality_total）",
}
# 旧 exp11 字段 → 本脚本 stage 名
OLD_STAGE_MAP = {
    "wall_ms": "wall", "total_ms": "total_inference", "detection_ms": "detection",
    "perspective_ms": "perspective", "enhancement_ms": "enhancement",
    "recognition_ms": "recognition", "quality_ms": "quality_total",
}
OLD_STAGE_LABEL = {
    "wall": "wall", "total_inference": "total", "detection": "detection",
    "perspective": "perspective", "enhancement": "enhancement",
    "recognition": "recognition", "quality_total": "quality",
}


# ══════════════════════════════════════════════════════════════
# 小工具
# ══════════════════════════════════════════════════════════════
def _round(v, nd: int = 3):
    if v is None:
        return None
    try:
        return round(float(v), nd)
    except Exception:
        return None


def _stats(vals, nd: int = 3) -> dict:
    a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if a.size == 0:
        return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None,
                "min_ms": None, "std_ms": None}
    return {
        "n": int(a.size),
        "mean_ms": round(float(a.mean()), nd),
        "median_ms": round(float(np.percentile(a, 50)), nd),
        "p95_ms": round(float(np.percentile(a, 95)), nd),
        "max_ms": round(float(a.max()), nd),
        "min_ms": round(float(a.min()), nd),
        "std_ms": round(float(a.std(ddof=1)) if a.size > 1 else 0.0, nd),
    }


def _fmt_ms(v, nd: int = 2) -> str:
    if v is None:
        return "—"
    return f"{float(v):.{nd}f}"


def _fmt_pct(v) -> str:
    """百分比变化：None（如基线为 0 无法计算）时显示 —，避免 NoneType 格式化报错。"""
    if v is None:
        return "—"
    return f"{float(v):+.1f}%"


def _fmt_x(v) -> str:
    """加速比：None（如除数为 0）时显示 —。"""
    if v is None:
        return "—"
    return f"{float(v):.2f}×"


def _device_tag(device_arg: str, cuda_available: bool) -> str:
    d = str(device_arg or "").lower()
    if d == "cpu":
        return "cpu"
    if d.startswith("cuda"):
        return "gpu"
    return "gpu" if cuda_available else "cpu"


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str]) -> str:
    try:
        out = subprocess.run(["git"] + args, cwd=str(ROOT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=20)
        return out.stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"<git error: {exc}>"


def repo_state() -> dict:
    """记录当前代码状态（git HEAD、未提交文件、src/*.py 的 sha256 与 mtime）。"""
    src_dir = ROOT / "src"
    hashes = {}
    mtimes = {}
    for p in sorted(src_dir.glob("*.py")):
        hashes[p.name] = _sha256(p)
        mtimes[p.name] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
    changed = [ln.strip() for ln in _git(["status", "--porcelain"]).splitlines() if ln.strip()]
    untracked = [ln[3:].strip() for ln in changed if ln.startswith("??")]
    modified = [ln[3:].strip() for ln in changed if not ln.startswith("??")]
    return {
        "head": _git(["rev-parse", "HEAD"]),
        "head_subject": _git(["log", "-1", "--format=%h %s"]),
        "modified_files": modified,
        "untracked_top": [u for u in untracked if not u.startswith("results/") and not u.startswith("models/")][:20],
        "src_sha256": hashes,
        "src_mtime": mtimes,
    }


def app_config() -> dict:
    """记录与性能相关的 src/config.py 常量（不存在则 None）。"""
    out = {}
    try:
        from src import config as C
        for k in ("CV2_NUM_THREADS", "DET_FAST", "DET_FAST_IMGSZ", "DET_IMGSZ", "DET_CONF", "DET_IOU",
                  "DET_MAX_DET", "RECOGNIZER_CHANNEL_ORDER", "CROP_PASSTHROUGH_MAX_HEIGHT",
                  "CROP_PASSTHROUGH_MIN_ASPECT", "ENHANCEMENT_MODES"):
            out[k] = getattr(C, k, None)
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _sync(device_arg: str) -> None:
    """GPU 计时同步：调用前后各同步一次，避免异步内核未完成导致 wall 偏小。"""
    d = str(device_arg or "").lower()
    if d.startswith("cuda") or d == "auto":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def _cuda_peak_mb() -> dict | None:
    try:
        import torch
        if torch.cuda.is_available():
            return {
                "max_memory_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1),
                "max_memory_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024 / 1024, 1),
            }
    except Exception:
        pass
    return None


# ══════════════════════════════════════════════════════════════
# 运行基准
# ══════════════════════════════════════════════════════════════
def run(args) -> int:
    tag = args.tag
    device_arg = args.device
    warmup_n = max(0, args.warmup)
    iters = max(1, args.iters)
    sample_ids = [s.strip() for s in args.samples.split(",") if s.strip()]

    # ── 1) 环境/代码状态快照（在 import pipeline 之前尽量多抓）──
    import cv2
    import torch

    env_before = {
        "cv2_threads_before_imports": int(cv2.getNumThreads()),
        "torch_threads_before": int(torch.get_num_threads()),
    }
    state = repo_state()
    env = E.env_info()
    env.update(env_before)
    env["cpu_model"] = E.cpu_model()
    env["git_head"] = state["head"]
    env["torch_num_threads"] = int(torch.get_num_threads())
    env["torch_interop_threads"] = int(torch.get_num_interop_threads())
    env["cuda_version"] = torch.version.cuda
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_count"] = torch.cuda.device_count()
    env["cv2_threads_after_imports"] = int(cv2.getNumThreads())

    # ── 2) 样本 ──
    gt = {r["id"]: r for r in E.load_gt()}
    missing = [s for s in sample_ids if s not in gt]
    if missing:
        print(f"[benchmark] 未知样本 id: {missing}（可选 v001..v300 / p001..p100）", flush=True)
        return 2
    samples = []
    for sid in sample_ids:
        row = gt[sid]
        img = E.read_image(row)
        samples.append({
            "row": row, "img": img, "id": sid,
            "cat_code": row["cat_code"], "kind": "crop" if E.is_crop(row) else "vehicle",
            "plate_crop": bool(E.is_crop(row)), "region_hint": E.hint_for(row),
            "gt_plate": (row.get("plate_text_norm") or row.get("plate_text") or "").strip(),
            "rel_path": row.get("rel_path", ""), "shape": [int(img.shape[0]), int(img.shape[1]), 3],
        })
    print(f"[benchmark] tag={tag} device={device_arg} 样本={[s['id'] for s in samples]} warmup={warmup_n} iters={iters}", flush=True)
    print(f"[benchmark] env: cv2_threads(before={env['cv2_threads_before_imports']}, after_imports={env['cv2_threads_after_imports']}) torch_threads={env['torch_num_threads']} head={state['head'][:10]} modified={state['modified_files']}", flush=True)

    # ── 3) pipeline（单例；按 device/channel/enh 构造一次）──
    from src.pipeline import get_pipeline, close_pipeline
    from src.image_quality import analyze_quality

    pipe = get_pipeline(device=device_arg, channel_order=args.channel, enhancement_mode=args.enhancement)
    supports_crop = "plate_crop" in inspect.signature(pipe.recognize_vehicle).parameters
    env["cv2_threads_at_run"] = int(cv2.getNumThreads())
    env["torch_threads_at_run"] = int(torch.get_num_threads())
    detector_dev = str(getattr(pipe.detector, "device", ""))
    recognizer_dev = str(getattr(pipe.recognizer, "device", ""))
    det_info: dict = {}
    try:
        det_info = {
            "fast_mode": getattr(pipe.detector, "_fast_mode", None),
            "fast_error": getattr(pipe.detector, "_fast_error", None),
            "half": getattr(pipe.detector, "half", None),
            "fast": getattr(pipe.detector, "fast", None),
        }
        li = getattr(pipe.detector, "load_info", None)
        if isinstance(li, dict):
            det_info["load_info"] = {k: li.get(k) for k in ("fast_mode", "fast_error", "fast_imgsz", "device", "half", "fast") if k in li}
    except Exception as exc:
        det_info = {"error": repr(exc)}
    print(f"[benchmark] detector.device={detector_dev} recognizer.device={recognizer_dev} fast_mode={det_info.get('fast_mode')} half={det_info.get('half')} cv2_threads_at_run={env['cv2_threads_at_run']}", flush=True)

    def call(sample, *, do_quality_original: bool):
        """执行一次 pipeline 调用并返回 (stage_ms, wall_ms, output)。"""
        img = sample["img"]
        kwargs = {"region_hint": sample["region_hint"], "save_prediction": False, "return_images": False}
        if supports_crop:
            kwargs["plate_crop"] = sample["plate_crop"]
        _sync(device_arg)
        t0 = time.perf_counter()
        try:
            res = pipe.recognize_vehicle(img, **kwargs)
            err = None
        except Exception as exc:  # 记录失败但不中断基准
            res, err = None, f"{type(exc).__name__}: {exc}"
        _sync(device_arg)
        wall = (time.perf_counter() - t0) * 1000.0

        qorig = None
        if do_quality_original:
            tq = time.perf_counter()
            try:
                analyze_quality(img)
            except Exception:
                pass
            qorig = (time.perf_counter() - tq) * 1000.0

        if err is not None or res is None:
            res = {"status": "error", "plate_text": "", "error": err, "warnings": [err], "detections": []}
        stages = {
            "wall": wall,
            "detection": res.get("detection_time_ms"),
            "perspective": res.get("perspective_time_ms"),
            "enhancement": res.get("enhancement_time_ms"),
            "recognition": res.get("recognition_time_ms"),
            "quality_total": res.get("quality_time_ms"),
            "quality_original": qorig,
        }
        total = res.get("total_inference_time_ms")
        if total is None:
            parts = [stages[k] for k in ("detection", "perspective", "enhancement", "recognition")]
            total = sum(p for p in parts if p is not None) if any(p is not None for p in parts) else None
        stages["total_inference"] = total
        if total is not None and stages["quality_total"] is not None:
            stages["other"] = wall - total - stages["quality_total"]
        else:
            stages["other"] = wall - total if total is not None else None
        output = {
            "status": res.get("status"), "plate_text": res.get("plate_text", ""),
            "confidence": res.get("confidence"), "trust_score": res.get("trust_score"),
            "n_detections": len(res.get("detections") or []),
            "rect_method": (res.get("rectification") or {}).get("method") if isinstance(res.get("rectification"), dict) else None,
            "detection_fallback": bool(res.get("detection_fallback")),
            "error": err or res.get("error"),
        }
        return stages, output

    # ── 4) 逐样本：预热 → 正式 ──
    per_call_rows: list[dict] = []
    sample_stats: dict[str, dict] = {}
    t_start = time.time()
    for sample in samples:
        sid = sample["id"]
        # 4.1 预热（每个样本 ≥ warmup_n 次；不计入统计）
        tw = time.time()
        warm_stages: dict[str, list[float]] = {k: [] for k in STAGE_ORDER if k != "quality_original"}
        warm_out = None
        warm_fb = 0
        for _ in range(warmup_n):
            st, out = call(sample, do_quality_original=False)
            warm_out = out
            warm_fb += 1 if out.get("detection_fallback") else 0
            for k in warm_stages:
                warm_stages[k].append(st.get(k))
            per_call_rows.append({
                "tag": tag, "device": _device_tag(device_arg, env.get("cuda_available", False)),
                "device_arg": device_arg, "sample_id": sid, "cat_code": sample["cat_code"],
                "kind": sample["kind"], "plate_crop": sample["plate_crop"], "phase": "warmup",
                "iter": len(warm_stages["wall"]), **{f"{k}_ms": _round(st.get(k)) for k in STAGE_ORDER},
                **{k: out.get(k) for k in ("status", "plate_text", "confidence", "n_detections", "rect_method", "detection_fallback", "error")},
            })
        # 原图质量分析单独预热（3 次，不计入统计）
        for _ in range(3):
            try:
                analyze_quality(sample["img"])
            except Exception:
                pass
        print(f"  [{sid}] warmup {warmup_n} 次完成 {time.time() - tw:.1f}s（wall 均值 {np.mean([v for v in warm_stages['wall'] if v is not None]):.1f}ms）", flush=True)

        # 4.2 正式（≥ iters 次）
        tf = time.time()
        formal: dict[str, list[float]] = {k: [] for k in STAGE_ORDER}
        formal_out = []
        formal_fb = 0
        for i in range(1, iters + 1):
            st, out = call(sample, do_quality_original=True)
            formal_out.append(out)
            formal_fb += 1 if out.get("detection_fallback") else 0
            for k in STAGE_ORDER:
                formal[k].append(st.get(k))
            per_call_rows.append({
                "tag": tag, "device": _device_tag(device_arg, env.get("cuda_available", False)),
                "device_arg": device_arg, "sample_id": sid, "cat_code": sample["cat_code"],
                "kind": sample["kind"], "plate_crop": sample["plate_crop"], "phase": "formal",
                "iter": i, **{f"{k}_ms": _round(st.get(k)) for k in STAGE_ORDER},
                **{k: out.get(k) for k in ("status", "plate_text", "confidence", "n_detections", "rect_method", "detection_fallback", "error")},
            })
        # 输出一致性：正式循环中 plate_text/status 是否稳定
        texts = sorted({str(o.get("plate_text") or "") for o in formal_out})
        statuses = sorted({str(o.get("status") or "") for o in formal_out})
        sample_stats[sid] = {
            "id": sid, "cat_code": sample["cat_code"], "kind": sample["kind"],
            "plate_crop": sample["plate_crop"], "region_hint": sample["region_hint"],
            "gt_plate": sample["gt_plate"], "rel_path": sample["rel_path"], "shape": sample["shape"],
            "warmup": {k: _stats(v) for k, v in warm_stages.items()},
            "formal": {k: _stats(v) for k, v in formal.items()},
            "output": {
                "plate_text": texts[0] if len(texts) == 1 else texts,
                "status": statuses[0] if len(statuses) == 1 else statuses,
                "confidence": _round(np.mean([o["confidence"] for o in formal_out if o.get("confidence") is not None]), 4) if any(o.get("confidence") is not None for o in formal_out) else None,
                "n_detections": sorted({o.get("n_detections") for o in formal_out}),
                "rect_method": sorted({str(o.get("rect_method")) for o in formal_out}),
            },
            "formal_elapsed_s": round(time.time() - tf, 1),
            "warmup_elapsed_s": round(time.time() - tw, 1),
            "fallback": {
                "warmup_triggers": warm_fb, "formal_triggers": formal_fb, "formal_calls": iters,
                "formal_rate": round(formal_fb / iters, 4) if iters else None,
            },
            "n_errors": sum(1 for o in formal_out if o.get("error")),
        }
        f = sample_stats[sid]["formal"]
        print(f"  [{sid}] formal {iters} 次 {time.time() - tf:.1f}s | wall mean={_fmt_ms(f['wall']['mean_ms'])} med={_fmt_ms(f['wall']['median_ms'])} p95={_fmt_ms(f['wall']['p95_ms'])} max={_fmt_ms(f['wall']['max_ms'])} | total={_fmt_ms(f['total_inference']['mean_ms'])} det={_fmt_ms(f['detection']['mean_ms'])} persp={_fmt_ms(f['perspective']['mean_ms'])} enh={_fmt_ms(f['enhancement']['mean_ms'])} rec={_fmt_ms(f['recognition']['mean_ms'])} q={_fmt_ms(f['quality_total']['mean_ms'])} qorig={_fmt_ms(f['quality_original']['mean_ms'])} | out={sample_stats[sid]['output']['plate_text']!r}/{sample_stats[sid]['output']['status']}", flush=True)

    # ── 5) 收尾：峰值显存 + 关闭 pipeline ──
    gpu_peak = _cuda_peak_mb() if _device_tag(device_arg, env.get("cuda_available", False)) == "gpu" else None
    try:
        pipe.close()
    except Exception:
        pass
    close_pipeline()

    # ── 6) 落盘 ──
    dev_tag = _device_tag(device_arg, env.get("cuda_available", False))
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    call_csv = BENCH_DIR / f"{tag}_{dev_tag}_per_call.csv"
    meta_json = BENCH_DIR / f"{tag}_{dev_tag}_meta.json"
    columns = ["tag", "device", "device_arg", "sample_id", "cat_code", "kind", "plate_crop", "phase", "iter"] \
        + [f"{k}_ms" for k in STAGE_ORDER] + ["status", "plate_text", "confidence", "n_detections", "rect_method", "detection_fallback", "error"]
    E.write_csv(call_csv, per_call_rows, columns)
    meta = {
        "tag": tag, "device": dev_tag, "device_arg": device_arg,
        "captured_at": E.now_str(), "finished_at": E.now_str(),
        "elapsed_s": round(time.time() - t_start, 1),
        "params": {
            "warmup": warmup_n, "iters": iters, "samples": [s["id"] for s in samples],
            "channel_order": args.channel, "enhancement_mode": args.enhancement,
            "crop_mode": "auto", "explicit_crop_flag": bool(supports_crop),
            "input": "预解码 ndarray（wall 不含读图/写盘/绘图）",
            "gpu_sync": bool(dev_tag == "gpu"),
            "stats": "mean / median(p50) / p95(线性插值 percentile) / max / min / std(ddof=1)",
            "other_definition": "wall − total_inference − quality_total（含校验/格式化/组装等公共开销）",
        },
        "stage_order": STAGE_ORDER,
        "stage_label": STAGE_LABEL,
        "samples": [{k: s[k] for k in ("id", "cat_code", "kind", "plate_crop", "region_hint", "gt_plate", "rel_path", "shape")} for s in samples],
        "sample_stats": sample_stats,
        "config": app_config(),
        "repo": state,
        "env": env,
        "detector_device": detector_dev, "recognizer_device": recognizer_dev,
        "detector_info": det_info,
        "gpu_peak_memory": gpu_peak,
        "artifacts": {"per_call_csv": str(call_csv.relative_to(ROOT)).replace("\\", "/")},
    }
    E.write_json(meta_json, meta)
    print(f"[benchmark] 已写 {call_csv.relative_to(ROOT)}（{len(per_call_rows)} 行）与 {meta_json.relative_to(ROOT)}", flush=True)

    rebuild_benchmark_csv()
    build_report()
    return 0


# ══════════════════════════════════════════════════════════════
# 汇总：benchmark.csv / benchmark_summary.json / performance_report.md
# ══════════════════════════════════════════════════════════════
def _load_metas() -> list[dict]:
    metas = []
    if BENCH_DIR.is_dir():
        for p in sorted(BENCH_DIR.glob("*_meta.json")):
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                m["_path"] = str(p.relative_to(ROOT)).replace("\\", "/")
                metas.append(m)
            except Exception as exc:
                print(f"[benchmark] 读取 {p.name} 失败: {exc}", flush=True)
    tag_rank = {"baseline": 0, "final": 1}
    dev_rank = {"gpu": 0, "cpu": 1}
    metas.sort(key=lambda m: (tag_rank.get(m.get("tag"), 9), str(m.get("tag")), dev_rank.get(m.get("device"), 9), str(m.get("device"))))
    return metas


def rebuild_benchmark_csv() -> None:
    """把 results/benchmark/*_meta.json 汇总为长表 results/benchmark.csv（每个 tag×device×sample×stage 一行）。"""
    metas = _load_metas()
    rows: list[dict] = []
    for m in metas:
        for sid, ss in (m.get("sample_stats") or {}).items():
            for stage in STAGE_ORDER:
                st = (ss.get("formal") or {}).get(stage) or {}
                if not st or st.get("n", 0) == 0:
                    continue
                rows.append({
                    "tag": m.get("tag"), "device": m.get("device"), "device_arg": m.get("device_arg"),
                    "sample_id": sid, "cat_code": ss.get("cat_code"), "kind": ss.get("kind"),
                    "stage": stage, "stage_label": STAGE_LABEL.get(stage, stage),
                    "n": st.get("n"), "mean_ms": st.get("mean_ms"), "median_ms": st.get("median_ms"),
                    "p95_ms": st.get("p95_ms"), "max_ms": st.get("max_ms"), "min_ms": st.get("min_ms"),
                    "std_ms": st.get("std_ms"),
                    "warmup": (m.get("params") or {}).get("warmup"), "iters": (m.get("params") or {}).get("iters"),
                    "gpu_sync": (m.get("params") or {}).get("gpu_sync"),
                    "captured_at": m.get("captured_at"),
                    "note": "正式循环统计（预解码 ndarray；wall 不含读图/写盘）",
                })
    cols = ["tag", "device", "device_arg", "sample_id", "cat_code", "kind", "stage", "stage_label",
            "n", "mean_ms", "median_ms", "p95_ms", "max_ms", "min_ms", "std_ms", "warmup", "iters",
            "gpu_sync", "captured_at", "note"]
    E.write_csv(BENCH_CSV, rows, cols)
    print(f"[benchmark] 已写 {BENCH_CSV.relative_to(ROOT)}（{len(rows)} 行，来自 {len(metas)} 个基准运行）", flush=True)


def _old_exp11() -> dict | None:
    """旧版 exp11（baseline_v1 16:43）的 dev 280 均值与同样本逐图；缺失则返回 None。"""
    out: dict = {}
    if BASELINE_JSON.is_file():
        try:
            d = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
            e11 = d["experiments"]["exp11"]
            out["generated_at"] = d.get("generated_at") or d.get("meta", {}).get("generated_at")
            out["dev280"] = {}
            for dev in ("gpu", "cpu"):
                dd = e11.get("devices", {}).get(dev) or {}
                all280 = dd.get("all_280") or {}
                out["dev280"][dev] = {
                    "all_280": {OLD_STAGE_MAP[k]: {"mean_ms": v.get("mean"), "median_ms": v.get("median"), "p95_ms": v.get("p95"), "max_ms": v.get("max")}
                                for k, v in all280.items() if k in OLD_STAGE_MAP},
                    "cars_210": {OLD_STAGE_MAP[k]: {"mean_ms": v.get("mean")} for k, v in (dd.get("cars_210") or {}).items() if k in OLD_STAGE_MAP},
                    "crops_70": {OLD_STAGE_MAP[k]: {"mean_ms": v.get("mean")} for k, v in (dd.get("crops_70") or {}).items() if k in OLD_STAGE_MAP},
                }
            out["source"] = str(BASELINE_JSON.relative_to(ROOT)).replace("\\", "/")
        except Exception as exc:
            out["error"] = repr(exc)
    # 同样本逐图（旧 exp11 per_sample.csv，3 次重复）
    out["same_samples"] = {}
    for dev in ("gpu", "cpu"):
        p = ARCHIVE_EXP11 / f"{dev}_per_sample.csv"
        if not p.is_file():
            continue
        try:
            import csv
            rows = list(csv.DictReader(open(p, "r", encoding="utf-8-sig", newline="")))
            by_id: dict[str, list[dict]] = {}
            for r in rows:
                by_id.setdefault(r["id"], []).append(r)
            for sid in ("v001", "p001", "p031"):
                if sid not in by_id:
                    continue
                recs = by_id[sid]
                stages = {}
                for col, stg in OLD_STAGE_MAP.items():
                    vals = [float(r[col]) for r in recs if r.get(col) not in (None, "")]
                    if vals:
                        stages[stg] = _stats(vals)
                out["same_samples"].setdefault(dev, {})[sid] = {"stages": stages, "n_records": len(recs),
                                                                 "source": str(p.relative_to(ROOT)).replace("\\", "/")}
        except Exception as exc:
            out.setdefault("same_sample_errors", {})[dev] = repr(exc)
    if not out:
        return None
    return out


def _summary_speedup(metas: list[dict]) -> dict:
    """同 tag 下 CPU/GPU 加速比（按样本、按阶段）。"""
    out: dict = {}
    by_tag: dict[str, dict[str, dict]] = {}
    for m in metas:
        by_tag.setdefault(m.get("tag"), {})[m.get("device")] = m
    for tag, devs in by_tag.items():
        if "gpu" not in devs or "cpu" not in devs:
            continue
        g, c = devs["gpu"], devs["cpu"]
        per: dict = {}
        for sid, gss in (g.get("sample_stats") or {}).items():
            css = (c.get("sample_stats") or {}).get(sid)
            if not css:
                continue
            stages = {}
            for stage in STAGE_ORDER:
                gs = (gss.get("formal") or {}).get(stage) or {}
                cs = (css.get("formal") or {}).get(stage) or {}
                if gs.get("mean_ms") and cs.get("mean_ms"):
                    stages[stage] = {
                        "gpu_mean_ms": gs["mean_ms"], "cpu_mean_ms": cs["mean_ms"],
                        "speedup_mean": round(cs["mean_ms"] / gs["mean_ms"], 2) if gs["mean_ms"] else None,
                        "gpu_median_ms": gs.get("median_ms"), "cpu_median_ms": cs.get("median_ms"),
                        "gpu_p95_ms": gs.get("p95_ms"), "cpu_p95_ms": cs.get("p95_ms"),
                    }
            per[sid] = stages
        out[tag] = per
    return out


def _summary_deltas(metas: list[dict]) -> dict:
    """baseline → final 同设备同样本各阶段变化（Δms、降幅%）。"""
    out: dict = {}
    by_pair: dict[tuple[str, str], dict] = {}
    for m in metas:
        by_pair[(m.get("device"), m.get("tag"))] = m
    for dev in ("gpu", "cpu"):
        b = by_pair.get((dev, "baseline"))
        f = by_pair.get((dev, "final"))
        if not b or not f:
            continue
        per: dict = {}
        for sid, bss in (b.get("sample_stats") or {}).items():
            fss = (f.get("sample_stats") or {}).get(sid)
            if not fss:
                continue
            stages = {}
            for stage in STAGE_ORDER:
                bs = (bss.get("formal") or {}).get(stage) or {}
                fs = (fss.get("formal") or {}).get(stage) or {}
                if bs.get("mean_ms") is None or fs.get("mean_ms") is None:
                    continue
                bm, fm = bs["mean_ms"], fs["mean_ms"]
                stages[stage] = {
                    "baseline_mean_ms": bm, "final_mean_ms": fm,
                    "delta_ms": round(fm - bm, 3),
                    "delta_pct": round((fm - bm) / bm * 100.0, 1) if bm else None,
                    "baseline_median_ms": bs.get("median_ms"), "final_median_ms": fs.get("median_ms"),
                    "baseline_p95_ms": bs.get("p95_ms"), "final_p95_ms": fs.get("p95_ms"),
                    "speedup_mean": round(bm / fm, 2) if fm else None,
                }
            per[sid] = stages
        out[dev] = per
    return out


def build_summary(metas: list[dict] | None = None) -> dict:
    metas = metas if metas is not None else _load_metas()
    runs = []
    for m in metas:
        for sid, ss in (m.get("sample_stats") or {}).items():
            runs.append({
                "tag": m.get("tag"), "device": m.get("device"), "device_arg": m.get("device_arg"),
                "sample_id": sid, "cat_code": ss.get("cat_code"), "kind": ss.get("kind"),
                "shape": ss.get("shape"), "gt_plate": ss.get("gt_plate"),
                "warmup": (m.get("params") or {}).get("warmup"), "iters": (m.get("params") or {}).get("iters"),
                "stages": ss.get("formal") or {},
                "warmup_stats": ss.get("warmup") or {},
                "output": ss.get("output") or {},
                "captured_at": m.get("captured_at"),
                "env": m.get("env") or {},
                "config": m.get("config") or {},
                "repo": m.get("repo") or {},
                "detector_info": m.get("detector_info") or {},
                "fallback": ss.get("fallback") or {},
                "gpu_peak_memory": m.get("gpu_peak_memory"),
            })
    return {
        "generated_at": E.now_str(),
        "definition": {
            "unit": "ms",
            "wall_ms": "外部 perf_counter 包住 recognize_vehicle 的墙钟（预解码 ndarray，不含读图/写盘/绘图）；GPU 调用前后 torch.cuda.synchronize()",
            "total_inference_ms": "detection + perspective + enhancement + recognition（pipeline 字段 total_inference_time_ms）",
            "quality_total_ms": "原图质量分析 + 矫正车牌质量分析（pipeline 字段 quality_time_ms，另计，不在 total 内）",
            "quality_original_ms": "benchmark 在 wall 之外单独计时的 analyze_quality(img)（同一原图）",
            "other_ms": "wall − total_inference − quality_total（校验/格式化/组装等公共开销）",
            "stats": "mean / median(p50) / p95（numpy percentile 线性插值）/ max / min / std(ddof=1)",
            "warmup": "每样本预热次数（不计入统计）",
            "iters": "每样本正式次数",
        },
        "runs": runs,
        "speedup": _summary_speedup(metas),
        "deltas": _summary_deltas(metas),
        "old_exp11": _old_exp11(),
        "artifacts": {
            "long_table": "results/benchmark.csv",
            "per_call_csv": "results/benchmark/<tag>_<gpu|cpu>_per_call.csv",
            "meta": "results/benchmark/<tag>_<gpu|cpu>_meta.json",
            "report": "results/reports/performance_report.md",
            "baseline_v1_json": "results/reports/baseline_v1/experiment_results.json",
        },
        "notes": [
            "单图微基准（固定样本循环），与旧 exp11「dev 280 逐图 3 次重复」的混合场景均值口径不同，二者并列仅作参考，不直接相减得结论。",
            "GPU 为 RTX 5060 Laptop 8GB（torch 2.9.1+cu128，CUDA 12.8）；CPU 为 Ryzen 9 7845HX，PyTorch 默认线程（未固定线程数，见 env.torch_threads）。",
            "「10ms 目标」以墙钟 wall 与核心推理 total_inference 对照；各阶段为 pipeline 现有计时字段，未改 src/ 计时实现。",
        ],
    }


def _stage_table(run_rows: list[dict], tag: str, device: str, stages: list[str] | None = None) -> list[str]:
    """生成某 tag×device 的样本×阶段表（mean/median/p95/max）。"""
    ss = [r for r in run_rows if r["tag"] == tag and r["device"] == device]
    if not ss:
        return []
    stages = stages or [s for s in STAGE_ORDER if s != "quality_original"] + ["quality_original"]
    lines = []
    for sid in [r["sample_id"] for r in ss]:
        r = next(x for x in ss if x["sample_id"] == sid)
        lines.append(f"**样本 `{sid}`（{r['cat_code']} / {r['kind']} / {r['shape'][1]}×{r['shape'][0]}，GT={r['gt_plate']}）**")
        lines.append("")
        lines.append("| 阶段 | mean | median | P95 | max | min | 说明 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for st in stages:
            d = (r.get("stages") or {}).get(st) or {}
            if not d or d.get("n", 0) == 0:
                continue
            lines.append(f"| {STAGE_LABEL.get(st, st)} | {_fmt_ms(d.get('mean_ms'))} | {_fmt_ms(d.get('median_ms'))} | {_fmt_ms(d.get('p95_ms'))} | {_fmt_ms(d.get('max_ms'))} | {_fmt_ms(d.get('min_ms'))} | n={d.get('n')} |")
        lines.append("")
    return lines


def _group_table(run_rows: list[dict], tag: str, device: str) -> list[str]:
    """按样本并排的 mean/median/P95/max 紧凑表（wall / total / 各阶段）。"""
    ss = [r for r in run_rows if r["tag"] == tag and r["device"] == device]
    if not ss:
        return []
    lines = []
    lines.append("| 样本 | 阶段 | mean | median | P95 | max |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for r in ss:
        for st in STAGE_ORDER:
            d = (r.get("stages") or {}).get(st) or {}
            if not d or d.get("n", 0) == 0:
                continue
            lines.append(f"| `{r['sample_id']}` | {STAGE_LABEL.get(st, st)} | {_fmt_ms(d.get('mean_ms'))} | {_fmt_ms(d.get('median_ms'))} | {_fmt_ms(d.get('p95_ms'))} | {_fmt_ms(d.get('max_ms'))} |")
    lines.append("")
    return lines


def build_report() -> None:
    """生成 results/reports/performance_report.md 与 benchmark_summary.json。"""
    metas = _load_metas()
    summary = build_summary(metas)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    E.write_json(SUMMARY_JSON, summary)
    runs = summary["runs"]
    tags = sorted({r["tag"] for r in runs}, key=lambda t: ({"baseline": 0, "final": 1}.get(t, 9), t))
    devs = sorted({r["device"] for r in runs}, key=lambda d: ({"gpu": 0, "cpu": 1}.get(d, 9), d))
    old = summary.get("old_exp11") or {}

    L: list[str] = []
    w = L.append
    w("# 性能基准报告（performance_report.md）")
    w("")
    w(f"> 生成时间：{summary['generated_at']}；数据来源：`results/benchmark/<tag>_<gpu|cpu>_meta.json` 与 `results/benchmark.csv`；"
      "优化前（基线）实验数字：`results/reports/baseline_v1/experiment_results.json`。")
    w(">")
    w("> 本文件只回答**单图耗时拆解与「优化前 vs 优化后」对比**；多场景准确率/检测/稳定性仍见 `docs/experiments.md`、`docs/experiment_report.md` 与 `results/reports/experiment_results.json`。")
    w("")
    w("## 1. 结论摘要（先看这里）")
    w("")
    if runs:
        # 找 final（没有则 baseline）的 wall/total
        def _pick(tag, device, sid, stage, field="mean_ms"):
            for r in runs:
                if r["tag"] == tag and r["device"] == device and r["sample_id"] == sid:
                    return ((r.get("stages") or {}).get(stage) or {}).get(field)
            return None
        show_tag = "final" if "final" in tags else tags[0]
        for dev in devs:
            wl = _pick(show_tag, dev, "v001", "wall")
            tl = _pick(show_tag, dev, "v001", "total_inference")
            if wl is not None:
                w(f"- **`{show_tag}` / {dev.upper()} / `v001`（C1 车辆图）**：端到端 wall 均值 {_fmt_ms(wl)} ms（中位 {_fmt_ms(_pick(show_tag, dev, 'v001', 'wall', 'median_ms'))}、P95 {_fmt_ms(_pick(show_tag, dev, 'v001', 'wall', 'p95_ms'))}），核心推理 total 均值 {_fmt_ms(tl)} ms（中位 {_fmt_ms(_pick(show_tag, dev, 'v001', 'total_inference', 'median_ms'))}）。")
        if "final" in tags:
            dl = summary.get("deltas") or {}
            for dev in devs:
                d = (dl.get(dev) or {}).get("v001") or {}
                if d.get("wall"):
                    w(f"- **优化前后（{dev.upper()} / `v001`）**：wall {_fmt_ms(d['wall']['baseline_mean_ms'])} → {_fmt_ms(d['wall']['final_mean_ms'])} ms（{_fmt_pct(d['wall'].get('delta_pct'))}），total {_fmt_ms(d['total_inference']['baseline_mean_ms'])} → {_fmt_ms(d['total_inference']['final_mean_ms'])} ms（{_fmt_pct(d['total_inference'].get('delta_pct'))}），检测 {_fmt_ms(d['detection']['baseline_mean_ms'])} → {_fmt_ms(d['detection']['final_mean_ms'])} ms，透视 {_fmt_ms(d['perspective']['baseline_mean_ms'])} → {_fmt_ms(d['perspective']['final_mean_ms'])} ms。")
        # 10ms 对照
        w("- **「10 ms 目标」对照**：如 §7 表所示，`v001` 单图核心推理 total 仍高于 10 ms；各阶段占比见 §4，是否达成按数据如实判定，不做「已达成」的表述。")
    else:
        w("（尚未有任何基准运行；先执行 `python scripts/benchmark.py --tag baseline --device cuda:0`。）")
    w("")

    # 2. 口径
    w("## 2. 计时口径与协议")
    w("")
    w("- **样本**：固定 `v001`（C1 正常光照车辆图，1280×720）、`p001`（P1 蓝牌裁剪图）、`p031`（P2 绿牌 8 位裁剪图，附加覆盖）；图像在计时前**预解码为 ndarray**，`wall` **不含**磁盘读图、结果绘图与写盘。")
    w("- **预热 / 正式**：每样本先预热（默认 20 次，计入 `per_call.csv` 的 `phase=warmup` 但不参与统计），再正式运行（默认 100 次）；统计仅取正式循环。")
    w("- **`wall_ms`**：外部 `perf_counter()` 包住一次 `recognize_vehicle()` 调用的墙钟；GPU 在调用前后各执行一次 `torch.cuda.synchronize()`（`gpu_sync=true`），并叠加 pipeline 内部 detector/recognizer 的 `_sync`。CPU 无 GPU 同步。")
    w("- **`total_inference_ms`**：pipeline 字段 `total_inference_time_ms` = `detection + perspective + enhancement + recognition`；**不含**原图质量分析、读图、绘图、写盘。")
    w("- **`quality_total_ms`**：pipeline 字段 `quality_time_ms` = 原图质量分析 + 矫正车牌质量分析（另计，不在 total 内；`wall` 包含它）。")
    w("- **`quality_original_ms`**：benchmark 在 `wall` 之外**单独**计时同一原图的 `analyze_quality(img)`（不含在 wall 中，仅用于估算原图质量分析占比）。")
    w("- **`enhancement_ms`**：pipeline 字段 `enhancement_time_ms`（矫正车牌质量分析 + 增强；其内部质量分析同时计入 `quality_time_ms`，因此 `enhancement` 与 `quality_total` 有重叠，勿相加）。")
    w("- **`other_ms`**：`wall − total_inference − quality_total`，含角点校验/格式与地区校验/可信度评分/结果组装等公共开销（以及计时边界差），可能为小负值或较小正值。")
    w("- **统计**：mean / median(P50) / P95（numpy percentile 线性插值）/ max / min / std(ddof=1)。")
    w("- **样本量**：单图循环（非全量评测）；`v001` 覆盖「检测+透视+增强+识别+原图质量」全链路，`p001`/`p031` 覆盖车牌裁剪直通路径（无检测/透视）。")
    w("")

    # 3. 环境与代码状态
    w("## 3. 运行环境与代码状态（每次运行记录）")
    w("")
    w("| tag | 设备 | 运行时间 | 代码状态（HEAD / 未提交改动） | src 关键 sha256（config/detector/perspective/pipeline/recognizer） | 检测模式（fast_mode / half） | 兜底 0.10 触发（正式/预热） | cv2 线程（运行前→运行中） | torch 线程 | GPU（环境） |")
    w("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for m in metas:
        env = m.get("env") or {}
        st = m.get("repo") or {}
        shas = st.get("src_sha256") or {}
        key_hashes = " / ".join(f"{k.split('.')[0]}={str(shas.get(k, '?'))[:8]}" for k in ("config.py", "detector.py", "perspective.py", "pipeline.py", "recognizer.py"))
        mod = ",".join(x for x in (st.get("modified_files") or []) if x.startswith("src/")) or "—"
        di = m.get("detector_info") or {}
        fm = di.get("fast_mode") if di else None
        fm_txt = (f"{fm} / half={di.get('half')}" if fm is not None else "未记录（该次运行 meta 无 fast_mode；baseline 采集于 detector 快速路径合入之前，走 `model.predict`）")
        fbs = [(ss.get("fallback") or {}) for ss in (m.get("sample_stats") or {}).values()]
        if any(fbs):
            fb_f = sum(x.get("formal_triggers") or 0 for x in fbs)
            fb_c = sum(x.get("formal_calls") or 0 for x in fbs)
            fb_w = sum(x.get("warmup_triggers") or 0 for x in fbs)
            fb_txt = f"{fb_f}/{fb_c}（预热 {fb_w}）"
        else:
            fb_txt = "未记录"
        w(f"| {m.get('tag')} | {m.get('device')} | {m.get('captured_at')} | `{str(st.get('head',''))[:10]}` / {mod} | {key_hashes} | {fm_txt} | {fb_txt} | {env.get('cv2_threads_before_imports')}→{env.get('cv2_threads_at_run')} | {env.get('torch_threads_at_run')} | {env.get('gpu') or '—'} |")
    w("")
    # baseline vs final 代码差异（src 哈希）
    bm = next((m for m in metas if m.get("tag") == "baseline"), None)
    fm_ = next((m for m in metas if m.get("tag") == "final"), None)
    if bm and fm_:
        bh = (bm.get("repo") or {}).get("src_sha256") or {}
        fh = (fm_.get("repo") or {}).get("src_sha256") or {}
        changed = [k for k in sorted(set(bh) | set(fh)) if bh.get(k) != fh.get(k)]
        w(f"- **`baseline` → `final` 之间变化的 src 文件**：{'、'.join(f'`{c}`' for c in changed) if changed else '无（src 哈希一致）'}。")
        w("")
    # 细环境（取首条）
    if metas:
        e = metas[0].get("env") or {}
        w(f"- 运行时：Python {e.get('python')}，PyTorch {e.get('torch')}（CUDA {e.get('cuda_version')}），Ultralytics {e.get('ultralytics')}，OpenCV {e.get('cv2')}，NumPy {e.get('numpy')}；GPU：{e.get('gpu') or '—'}；CPU：{e.get('cpu_model')}（逻辑核 {e.get('cpu_count')}）。")
        cfg = metas[0].get("config") or {}
        w(f"- 关键配置（运行结束时读取 `src/config.py`）：CV2_NUM_THREADS={cfg.get('CV2_NUM_THREADS')}，DET_FAST={cfg.get('DET_FAST')}，DET_FAST_IMGSZ={cfg.get('DET_FAST_IMGSZ')}，DET_IMGSZ={cfg.get('DET_IMGSZ')}，channel_order={cfg.get('RECOGNIZER_CHANNEL_ORDER')}。")
        w("- 说明：`cv2 线程（运行前→运行中）` 记录导入 pipeline/ultralytics 之前与正式运行时的 `cv2.getNumThreads()`；torch 线程为 `torch.get_num_threads()`（运行结束时记录）。若各次运行值不同，说明线程数未固定，属对比局限（在 §8 说明）。`兜底 0.10 触发` 统计正式/预热调用中 `detection_fallback=True` 的次数（仅车辆图可能触发；裁剪直通不经过检测）。baseline 运行早于该字段记录，显示「未记录」。")
    w("")

    # 4. 基准结果
    w("## 4. 单图各阶段耗时（正式循环，mean / median / P95 / max，单位 ms）")
    w("")
    for tag in tags:
        for dev in devs:
            if not any(r["tag"] == tag and r["device"] == dev for r in runs):
                continue
            w(f"### 4.{tags.index(tag) * len(devs) + devs.index(dev) + 1} `{tag}` / {dev.upper()}")
            w("")
            L.extend(_group_table(runs, tag, dev))
    # 输出一致性
    w("### 4.x 正式循环输出一致性")
    w("")
    w("| tag | 设备 | 样本 | GT（ground_truth.csv） | plate_text（正式循环内取值） | 与 GT 一致 | status | 置信度均值 | 检测数 | rect_method |")
    w("| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |")
    gt_map = {}
    for r in runs:
        gt_map.setdefault(r["sample_id"], r.get("gt_plate"))
    for r in runs:
        o = r.get("output") or {}
        pt = o.get("plate_text")
        gt = r.get("gt_plate")
        same = "是" if (pt is not None and isinstance(pt, str) and gt and pt == gt) else ("—" if not gt else "否")
        w(f"| {r['tag']} | {r['device']} | `{r['sample_id']}` | {gt} | {pt} | {same} | {o.get('status')} | {o.get('confidence')} | {o.get('n_detections')} | {o.get('rect_method')} |")
    w("")
    w("（注：GT 取自 `dataset/annotations/ground_truth.csv` 的 `plate_text_norm`；本表仅确认单图循环内输出稳定、无异常抖动与是否命中，准确率评测以 exp 系列为准。若 `plate_text` 显示为列表，说明正式循环内出现不一致取值。）")
    w("")

    # 5. CPU vs GPU
    w("## 5. CPU vs GPU 加速比（同 tag、同样本、同阶段；mean 口径）")
    w("")
    sp = summary.get("speedup") or {}
    if sp:
        for tag in sp:
            w(f"### 5.{list(sp.keys()).index(tag) + 1} `{tag}`")
            w("")
            w("| 样本 | 阶段 | GPU mean | CPU mean | 加速比（CPU/GPU） | GPU median | CPU median |")
            w("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
            for sid, stg in (sp.get(tag) or {}).items():
                for s in STAGE_ORDER:
                    d = stg.get(s)
                    if not d:
                        continue
                    w(f"| `{sid}` | {STAGE_LABEL.get(s, s)} | {_fmt_ms(d['gpu_mean_ms'])} | {_fmt_ms(d['cpu_mean_ms'])} | {_fmt_x(d.get('speedup_mean'))} | {_fmt_ms(d.get('gpu_median_ms'))} | {_fmt_ms(d.get('cpu_median_ms'))} |")
            w("")
    else:
        w("（尚无同一 tag 的 GPU+CPU 成对基准；分别运行 `--device cuda:0` 与 `--device cpu` 后自动生成。）")
        w("")

    # 6. 优化前后
    w("## 6. 优化前（baseline）vs 优化后（final）")
    w("")
    dl = summary.get("deltas") or {}
    if dl:
        for dev in devs:
            if dev not in dl:
                continue
            w(f"### 6.{devs.index(dev) + 1} {dev.upper()}：同设备同样本对比（Δ = final − baseline；降幅为负表示变快）")
            w("")
            w("| 样本 | 阶段 | baseline mean | final mean | Δms | Δ% | 加速比（baseline/final） | baseline median | final median | baseline P95 | final P95 |")
            w("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for sid, stg in dl[dev].items():
                for s in STAGE_ORDER:
                    d = stg.get(s)
                    if not d:
                        continue
                    w(f"| `{sid}` | {STAGE_LABEL.get(s, s)} | {_fmt_ms(d['baseline_mean_ms'])} | {_fmt_ms(d['final_mean_ms'])} | {d['delta_ms']:+.2f} | {_fmt_pct(d.get('delta_pct'))} | {_fmt_x(d.get('speedup_mean'))} | {_fmt_ms(d.get('baseline_median_ms'))} | {_fmt_ms(d.get('final_median_ms'))} | {_fmt_ms(d.get('baseline_p95_ms'))} | {_fmt_ms(d.get('final_p95_ms'))} |")
            w("")
    else:
        w("（尚未同时存在 `baseline` 与 `final` 两次基准；运行 `--tag final` 后自动生成对比表。）")
        w("")

    # 7. 与旧实验/10ms 目标对照
    w("## 7. 与旧版 exp11（baseline_v1，16:43）对照及「10 ms 目标」")
    w("")
    w("> 口径提醒：旧 exp11 是 **dev 280 全量混合**（车辆 210 含 C2/C4/C5/C6/C7 等困难图 + 裁剪 70）逐图 3 次重复的均值；本基准是 **v001/p001/p031 三张固定样本**的 100 次循环。二者**不可直接相减**；因此另给「同样本旧 exp11 逐图」对照。")
    w("")
    old_dev = old.get("dev280") or {}
    if old_dev:
        w("### 7.1 旧 exp11 dev 280 均值（口径参考）")
        w("")
        w("| 设备 | wall | total | 检测 | 透视 | 增强 | 识别 | 质量（另计） |")
        w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for dev in ("gpu", "cpu"):
            a = (old_dev.get(dev) or {}).get("all_280") or {}
            vals = [((a.get(s) or {}).get("mean_ms")) for s in ("wall", "total_inference", "detection", "perspective", "enhancement", "recognition", "quality_total")]
            w(f"| {dev.upper()} | " + " | ".join(_fmt_ms(v) for v in vals) + " |")
        w("")
        w("（来源：`results/reports/baseline_v1/experiment_results.json → experiments.exp11.devices.{gpu,cpu}.all_280`；报告说明见 `docs/performance.md` 旧版。）")
        w("")
    same = old.get("same_samples") or {}
    if same:
        w("### 7.2 同样本旧 exp11 逐图（v001/p001/p031，3 次重复）vs 新基准")
        w("")
        w("| 设备 | 样本 | 阶段 | 旧 exp11 mean（3 次） | 新 final mean（100 次） | 变化 | 备注 |")
        w("| --- | --- | --- | ---: | ---: | --- | --- |")
        final_tag = "final" if "final" in tags else (tags[-1] if tags else None)
        for dev in ("gpu", "cpu"):
            for sid, rec in (same.get(dev) or {}).items():
                old_st = rec.get("stages") or {}
                new_r = next((r for r in runs if r["tag"] == final_tag and r["device"] == dev and r["sample_id"] == sid), None)
                for s in STAGE_ORDER:
                    if s == "quality_original" or s not in old_st:
                        continue
                    om = (old_st.get(s) or {}).get("mean_ms")
                    nm = (((new_r or {}).get("stages") or {}).get(s) or {}).get("mean_ms")
                    if om is None or nm is None:
                        continue
                    chg = f"{nm - om:+.2f} ms ({(nm - om) / om * 100:+.1f}%)" if om else "—"
                    w(f"| {dev.upper()} | `{sid}` | {STAGE_LABEL.get(s, s)} | {_fmt_ms(om)} | {_fmt_ms(nm)} | {chg} | 旧=旧代码 3 次重复；新={final_tag} 100 次 |")
        w("")
        w("（旧逐图来源：`results/experiments/_archive/baseline_v1_16h43/exp11/{gpu,cpu}_per_sample.csv`；旧 exp11 的 wall 未显式加 `torch.cuda.synchronize()` 外部同步，但 detector/recognizer 内部已同步；新基准外部再加同步，口径更严格。）")
        w("")
    w("### 7.3 「10 ms 目标」对照")
    w("")
    w("用户诉求为「识别时间没能到 10 ms」。本表把最近一次基准的 `wall`、核心推理 `total_inference` 与 10 ms 直接对照（单位 ms）：")
    w("")
    show_tag = "final" if "final" in tags else (tags[-1] if tags else None)
    if show_tag:
        w("| 设备 | 样本 | wall mean | wall median | total_inference mean | total_inference median | 与 10ms 差距（total mean） | 与 10ms 差距（wall mean） |")
        w("| --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
        for r in runs:
            if r["tag"] != show_tag:
                continue
            st = r.get("stages") or {}
            wm = (st.get("wall") or {}).get("mean_ms")
            wmed = (st.get("wall") or {}).get("median_ms")
            tm = (st.get("total_inference") or {}).get("mean_ms")
            tmed = (st.get("total_inference") or {}).get("median_ms")
            gap_t = f"超出 {tm - 10:.2f} ms（{tm / 10:.2f}×）" if tm is not None and tm > 10 else (f"低于 10 ms（{tm:.2f}）" if tm is not None else "—")
            gap_w = f"超出 {wm - 10:.2f} ms（{wm / 10:.2f}×）" if wm is not None and wm > 10 else (f"低于 10 ms（{wm:.2f}）" if wm is not None else "—")
            w(f"| {r['device'].upper()} | `{r['sample_id']}` | {_fmt_ms(wm)} | {_fmt_ms(wmed)} | {_fmt_ms(tm)} | {_fmt_ms(tmed)} | {gap_t} | {gap_w} |")
        w("")
    w("**判定规则（如实）**：`total_inference`（检测+透视+增强+识别）是「识别时间」最接近的口径；`wall` 另含原图质量分析（20 ms 量级）与公共开销。若 `total_inference` mean > 10 ms，则「10 ms 目标」**未达成**；优化后仍高于 10 ms 时，本报告如实写「未达成 + 差距与主要瓶颈」，不用 median 或裁剪快捷路径替代车辆图主口径。裁剪图（`p001`/`p031`）因跳过检测/透视，其耗时另列于 §4，不能代表车辆图端到端。")
    w("")
    w("**瓶颈分解（以最近一次 `v001` 的 `final` 为准，读 §4 表）**：主要耗时项按 `total_inference` 内各阶段 mean 排序；`detection` 与 `perspective` 为车辆图两大项，`quality_total`（原图+车牌质量分析）与 `enhancement` 在 `wall` 中另占一截。")
    w("")

    # 8. 局限
    w("## 8. 局限与注意事项")
    w("")
    w("1. **单图微基准**：固定 `v001`/`p001`/`p031`，不代表全量 400 张的平均（C2 旋转、C4 雾天、C6 反光等困难图耗时不同）；全量场景均值以重跑后的 exp11/exp12 为准。")
    w("2. **CPU 线程数**：未显式 `torch.set_num_threads`，各次运行记录的实际线程数见 §3；CPU 与 GPU 对比、baseline 与 final 对比的线程数若不同，会引入噪声，属实验局限。")
    w("3. **cv2 线程**：基线运行前/运行中 `cv2.getNumThreads()` 见 §3；若优化引入 `CV2_NUM_THREADS` 恢复，前后差异属于优化内容之一，报告中一并记录。")
    w("4. **系统噪声**：本机同时有 GUI 截图/其他进程、Windows 调度、GPU 时钟波动；正式循环取 100 次统计并给 P95/max，单次离群点不改变结论。")
    w("5. **未做**：batch 推理、ONNX/OpenVINO/TensorRT、量化、FP16 检测混精（若未启用）、其他硬件；结论仅限本机默认配置。")
    w("6. **与准确率的关系**：本基准只计时；优化若改变检测/透视/增强行为，准确率变化由重跑后的 exp01–exp12 报告，二者合并解读才完整。")
    w("")

    # 9. 复现
    w("## 9. 复现命令与产物")
    w("")
    w("```bash")
    w("# 环境变量（与最终重跑一致；CPU 基准/实验固定 BLAS/OpenMP 线程为 8）")
    w("export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8")
    w("# 基线（优化前代码状态；沿用当前仓库状态，建议先 `git status` 记录 HEAD/未提交改动）")
    w("python scripts/benchmark.py --tag baseline --device cuda:0")
    w("python scripts/benchmark.py --tag baseline --device cpu")
    w("# 优化后")
    w("python scripts/benchmark.py --tag final --device cuda:0")
    w("python scripts/benchmark.py --tag final --device cpu")
    w("# 仅重建汇总表/JSON/本报告")
    w("python scripts/benchmark.py --report-only")
    w("```")
    w("")
    w("- 环境变量：最终重跑（`scripts/experiments/run_final.sh` / `scripts/run_experiments.py`）设置 `OPENBLAS_NUM_THREADS=8`、`OMP_NUM_THREADS=8`（`MKL` 未单独设置；PyTorch 线程数未显式固定，见 §3 各次运行记录），复现时请同样设置。")
    w("")
    w("- 产物：`results/benchmark.csv`（长表：tag×device×sample×stage）、`results/benchmark/<tag>_<gpu|cpu>_per_call.csv`（逐次调用）、`results/benchmark/<tag>_<gpu|cpu>_meta.json`（环境/代码状态/统计）、`results/reports/benchmark_summary.json`（图表数据）、`results/reports/performance_report.md`（本文件）。")
    w("- 图表数据字段：`benchmark_summary.json → runs[]`，每条含 `tag/device/sample_id/kind/shape/stages{stage:{mean_ms,median_ms,p95_ms,max_ms,min_ms,std_ms}}`；`speedup[tag][sample][stage]`；`deltas[device][sample][stage]`；`old_exp11`。可直接画 `perf_timing_stages.png` / `perf_speedup.png` / 优化前后对比图（与 `scripts/make_report_figures.py` 中 `perf_*.png` 协作）。")
    w("")
    REPORT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[benchmark] 已写 {REPORT_MD.relative_to(ROOT)}（{len(L)} 行）与 {SUMMARY_JSON.relative_to(ROOT)}", flush=True)


# ══════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="单图性能基准（task-9）")
    ap.add_argument("--tag", default="baseline", help="运行标签：baseline（优化前）/ final（优化后）")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 / cpu / auto")
    ap.add_argument("--samples", default=DEFAULT_SAMPLES, help="样本 id，逗号分隔（默认 v001,p001,p031）")
    ap.add_argument("--warmup", type=int, default=20, help="每样本预热次数（默认 20，不计入统计）")
    ap.add_argument("--iters", type=int, default=100, help="每样本正式次数（默认 100）")
    ap.add_argument("--channel", default="rgb", help="识别 channel_order（默认 rgb，与实验一致）")
    ap.add_argument("--enhancement", default="adaptive", help="增强模式（默认 adaptive，与实验一致）")
    ap.add_argument("--report-only", action="store_true", help="不跑基准，仅重建 benchmark.csv / summary / report")
    ap.add_argument("--no-report", action="store_true", help="跑完不重建 report（仅写本次 per_call/meta 并更新 benchmark.csv）")
    args = ap.parse_args()
    if args.report_only:
        rebuild_benchmark_csv()
        build_report()
        return 0
    rc = run(args)
    if rc == 0 and args.no_report:
        rebuild_benchmark_csv()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
