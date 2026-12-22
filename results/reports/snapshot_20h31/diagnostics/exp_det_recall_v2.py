# -*- coding: utf-8 -*-
"""C2/C3/C4 检测召回 + 角点误差 + 耗时矩阵实验（只读 src/ 与 dataset/，不改 src/）。

用法:
  .venv/Scripts/python.exe -X utf8 tools/tmp/exp_det_recall.py [--cats C2,C3,C4] [--half 0]

实验矩阵（conf × imgsz × 预处理）:
  1) 640/0.25 基线；2) 640/0.15；3) 640/0.10
  4) 960/0.25；5) 960/0.15；6) 960/0.10
  7) 1280/0.25；8) 1280/0.15；9) 1280/0.10
  10) 先增强(CLAHE+暗图gamma)再 640/0.25；11) 增强后 960/0.10；12) 增强后 1280/0.10
另加：ROI 二次精修（首检 640/0.25 的 bbox 扩边裁剪 → 640/0.15 再检，映射回原图），
以及基于逐图记录的“失败兜底”策略离线评估（640/0.25 → 960/0.10 → 增强960/0.10）。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))

from src.config import GROUND_TRUTH_CSV, DATASET_DIR  # noqa: E402
from src.detector import PlateDetector  # noqa: E402

OUT_JSON = ROOT / "tools" / "tmp" / "exp_det_recall.json"
FAST_MODE = None  # graph/traced/predict；由 main 设置


def parse_bbox(s):
    if not s:
        return None
    v = [float(x) for x in str(s).replace(";", ",").replace(" ", ",").split(",") if x.strip() != ""]
    return v if len(v) == 4 else None


def parse_corners(s):
    """GT bbox_corners 顺序 [BR, BL, TL, TR] → [TL, TR, BR, BL]。"""
    if not s:
        return None
    pts = []
    for p in s.split(";"):
        xy = p.replace(" ", ",").split(",")
        if len(xy) == 2:
            pts.append((float(xy[0]), float(xy[1])))
    if len(pts) != 4:
        return None
    return np.float32([pts[2], pts[3], pts[0], pts[1]])


def box_iou(a, b):
    if a is None or b is None:
        return 0.0
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def cerr(kp, gt):
    if kp is None or gt is None:
        return None, None
    kp = np.asarray(kp, dtype=np.float32).reshape(-1, 2)
    d = np.linalg.norm(kp - gt, axis=1)
    return float(d.mean()), float(d.max())


def enhance_for_detect(img):
    """暗图 gamma 提亮 + LAB-L 通道 CLAHE；大图先缩到长边<=1600 再增强（控耗时）。"""
    h, w = img.shape[:2]
    long_side = max(h, w)
    scale = 1.0
    if long_side > 1600:
        scale = 1600.0 / long_side
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    mean = float(L.mean())
    gamma = 0.55 if mean < 70 else (0.70 if mean < 100 else (0.85 if mean < 130 else 1.0))
    if gamma < 1.0:
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        L = cv2.LUT(L, lut)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L = clahe.apply(L)
    lab[:, :, 0] = L
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out, {"mean_before": round(mean, 1), "gamma": gamma, "scale": round(scale, 3)}


def to_orig(pt, scale):
    return np.asarray(pt, dtype=np.float32) / scale


def run_config(det, items, imgs, cfg, enh_cache):
    """跑一个配置，返回逐图记录列表。"""
    kind = cfg["kind"]  # raw | enh | roi
    imgsz = cfg["imgsz"]
    conf = cfg["conf"]
    det.imgsz = imgsz
    det.conf = conf
    det._fast_mode = FAST_MODE if imgsz == 640 else "predict"
    # 预热该 imgsz
    det.detect(imgs[items[0][0]][0])
    det.detect(imgs[items[0][0]][0])
    rows = []
    for fn, meta in items:
        img, enh_img = imgs[fn]
        t_enh = 0.0
        if kind == "enh":
            if fn not in enh_cache:
                t0 = time.perf_counter()
                e, info = enhance_for_detect(img)
                enh_cache[fn] = (e, info, (time.perf_counter() - t0) * 1000.0)
            e, info, t_enh = enh_cache[fn]
            src = e
        else:
            src = img
        t0 = time.perf_counter()
        if kind == "roi":
            # 首检：640/0.25（若当前 cfg 非 640/0.25 则显式用首检参数）
            det.imgsz, det.conf = 640, 0.25
            det._fast_mode = FAST_MODE if FAST_MODE else "predict"
            d0 = det.detect(img)
            det.imgsz, det.conf = imgsz, conf
            det._fast_mode = FAST_MODE if imgsz == 640 else "predict"
            base = d0["detections"][0] if d0["detections"] else None
            if base is None:
                wall = (time.perf_counter() - t0) * 1000.0
                rows.append(dict(fn=fn, n_det=0, top1_conf=None, top1_iou=None, any_hit=False,
                                 top1_hit=False, cerr_mean=None, cerr_max=None,
                                 elapsed_ms=round(d0["elapsed_ms"], 2), wall_ms=round(wall, 2),
                                 enh_ms=0.0, stage="miss_first", det=None))
                continue
            h, w = img.shape[:2]
            x1, y1, x2, y2 = base["bbox"]
            bw, bh = x2 - x1, y2 - y1
            mg = cfg.get("margin", 0.5)
            cx1, cy1 = int(max(0, np.floor(x1 - mg * bw))), int(max(0, np.floor(y1 - mg * bh)))
            cx2, cy2 = int(min(w, np.ceil(x2 + mg * bw))), int(min(h, np.ceil(y2 + mg * bh)))
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                wall = (time.perf_counter() - t0) * 1000.0
                rows.append(dict(fn=fn, n_det=0, top1_conf=None, top1_iou=None, any_hit=False,
                                 top1_hit=False, cerr_mean=None, cerr_max=None,
                                 elapsed_ms=round(d0["elapsed_ms"], 2), wall_ms=round(wall, 2),
                                 enh_ms=0.0, stage="miss_crop", det=None))
                continue
            d1 = det.detect(crop)
            wall = (time.perf_counter() - t0) * 1000.0
            if not d1["detections"]:
                # 回退首检结果
                bb = base["bbox"]; kp = base["keypoints"]
                stage = "roi_miss_keep_first"
            else:
                b1 = d1["detections"][0]
                bb = [b1["bbox"][0] + cx1, b1["bbox"][1] + cy1, b1["bbox"][2] + cx1, b1["bbox"][3] + cy1]
                kp = None
                if b1["keypoints"] is not None:
                    kp = [[p[0] + cx1, p[1] + cy1] for p in b1["keypoints"]]
                stage = "roi"
            rec = dict(fn=fn, n_det=len(d1["detections"]), top1_conf=round(base["confidence"], 4),
                       top1_iou=None, any_hit=False, top1_hit=False,
                       cerr_mean=None, cerr_max=None,
                       elapsed_ms=round(d0["elapsed_ms"] + d1["elapsed_ms"], 2),
                       wall_ms=round(wall, 2), enh_ms=0.0, stage=stage,
                       det=dict(bbox=[round(float(v), 1) for v in bb],
                                conf=round(float(base["confidence"]), 4),
                                kp=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in kp] if kp is not None else None))
            rows.append(rec)
            continue
        d = det.detect(src)
        wall = (time.perf_counter() - t0) * 1000.0
        dets = d["detections"]
        rec = dict(fn=fn, n_det=len(dets), top1_conf=round(dets[0]["confidence"], 4) if dets else None,
                   top1_iou=None, any_hit=False, top1_hit=False, cerr_mean=None, cerr_max=None,
                   elapsed_ms=round(d["elapsed_ms"] + t_enh, 2), wall_ms=round(wall, 2),
                   enh_ms=round(t_enh, 2), stage="ok", det=None)
        if dets:
            b = dets[0]
            rec["det"] = dict(bbox=[round(float(v), 1) for v in b["bbox"]],
                              conf=round(float(b["confidence"]), 4),
                              kp=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in b["keypoints"]] if b["keypoints"] else None)
            if meta["gt_bbox"] is not None:
                ious = [box_iou(x["bbox"], meta["gt_bbox"]) for x in dets]
                rec["top1_iou"] = round(ious[0], 3)
                rec["any_hit"] = bool(max(ious) >= 0.5)
                rec["top1_hit"] = bool(ious[0] >= 0.5)
                rec["best_iou"] = round(max(ious), 3)
            if meta["gt_corners"] is not None:
                ce, cm = cerr(b["keypoints"], meta["gt_corners"])
                if ce is not None:
                    rec["cerr_mean"] = round(ce, 2)
                    rec["cerr_max"] = round(cm, 2)
        rows.append(rec)
    return rows


def summarize(rows, items, cat):
    """按类别汇总一个配置。"""
    gt_rows = [r for r in rows if items_by_fn[r["fn"]]["gt_bbox"] is not None]
    hit = sum(1 for r in gt_rows if r["top1_hit"])
    anyh = sum(1 for r in gt_rows if r["any_hit"])
    det_present = sum(1 for r in rows if r["n_det"] > 0)
    ces = [r["cerr_mean"] for r in rows if r["cerr_mean"] is not None and r["top1_hit"]]
    ts = [r["elapsed_ms"] for r in rows]
    return dict(n=len(rows), gt_n=len(gt_rows), hit=hit, any_hit=anyh,
                det_present=det_present,
                cerr_mean=round(float(np.mean(ces)), 2) if ces else None,
                cerr_med=round(float(np.median(ces)), 2) if ces else None,
                cerr_p90=round(float(np.percentile(ces, 90)), 2) if ces else None,
                t_mean=round(float(np.mean(ts)), 1), t_med=round(float(np.median(ts)), 1),
                t_p95=round(float(np.percentile(ts, 95)), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="C2,C3,C4")
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--skip-roi", action="store_true")
    args = ap.parse_args()
    global FAST_MODE
    cats = [c.strip() for c in args.cats.split(",") if c.strip()]

    gt = list(csv.DictReader(open(GROUND_TRUTH_CSV, encoding="utf-8")))
    rows_gt = [r for r in gt if r.get("side") == "dev" and r.get("cat_code") in cats
               and r.get("filename") and (DATASET_DIR / "vehicles" / "dev" / r["filename"]).is_file()]
    rows_gt.sort(key=lambda r: r["filename"])
    items = []
    for r in rows_gt:
        items.append((r["filename"], dict(
            cat=r["cat_code"], source=r["source"], source_name=r["source_name"],
            gt_bbox=parse_bbox(r.get("bbox", "")), gt_corners=parse_corners(r.get("bbox_corners", "")),
            gt_text=(r.get("plate_text_norm") or "").strip(), truth=(r.get("plate_text") or "").strip(),
            label_scope=r.get("label_scope", ""),
        )))
    global items_by_fn
    items_by_fn = {fn: m for fn, m in items}
    print(f"items={len(items)} cats={cats}", flush=True)

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev, "torch", torch.__version__, flush=True)
    det = PlateDetector(device=dev, imgsz=640, conf=0.25, half=bool(args.half))
    t0 = time.perf_counter()
    det.load()
    torch.backends.cudnn.benchmark = False  # 960/1280 predict 路径避免每输入形状 cuDNN autotune（~1.6s/形状）
    FAST_MODE = getattr(det, "_fast_mode", "predict")
    print(f"load {time.perf_counter()-t0:.1f}s fast_mode={FAST_MODE} cudnn.benchmark=False", flush=True)

    print("loading images...", flush=True)
    t0 = time.perf_counter()
    imgs = {}
    for fn, _ in items:
        img = cv2.imread(str(DATASET_DIR / "vehicles" / "dev" / fn))
        imgs[fn] = (img, None)
    print(f"loaded {len(imgs)} imgs in {time.perf_counter()-t0:.1f}s", flush=True)

    configs = [
        dict(name="640/0.25", kind="raw", imgsz=640, conf=0.25),
        dict(name="640/0.15", kind="raw", imgsz=640, conf=0.15),
        dict(name="640/0.10", kind="raw", imgsz=640, conf=0.10),
        dict(name="960/0.25", kind="raw", imgsz=960, conf=0.25),
        dict(name="960/0.15", kind="raw", imgsz=960, conf=0.15),
        dict(name="960/0.10", kind="raw", imgsz=960, conf=0.10),
        dict(name="1280/0.25", kind="raw", imgsz=1280, conf=0.25),
        dict(name="1280/0.15", kind="raw", imgsz=1280, conf=0.15),
        dict(name="1280/0.10", kind="raw", imgsz=1280, conf=0.10),
        dict(name="enh640/0.25", kind="enh", imgsz=640, conf=0.25),
        dict(name="enh960/0.15", kind="enh", imgsz=960, conf=0.15),
        dict(name="enh960/0.10", kind="enh", imgsz=960, conf=0.10),
        dict(name="enh1280/0.10", kind="enh", imgsz=1280, conf=0.10),
    ]
    if not args.skip_roi:
        configs += [
            dict(name="roi640/0.15_m0.5", kind="roi", imgsz=640, conf=0.15, margin=0.5),
            dict(name="roi960/0.10_m0.5", kind="roi", imgsz=960, conf=0.10, margin=0.5),
        ]

    enh_cache = {}
    results = {}
    for cfg in configs:
        t0 = time.perf_counter()
        rows = run_config(det, items, imgs, cfg, enh_cache)
        results[cfg["name"]] = rows
        dt = time.perf_counter() - t0
        # 逐类打印
        print(f"\n=== {cfg['name']} (run {dt:.1f}s) ===", flush=True)
        for cat in (["C2", "C3", "C4"] if set(cats) >= {"C2", "C3", "C4"} else cats):
            sub = [r for r in rows if items_by_fn[r["fn"]]["cat"] == cat]
            s = summarize(sub, items, cat)
            print(f"  {cat}: n={s['n']} gt_n={s['gt_n']} top1_hit={s['hit']}/{s['gt_n']} any_hit={s['any_hit']}/{s['gt_n']} "
                  f"det_present={s['det_present']}/{s['n']} cerr(mean/med/p90)={s['cerr_mean']}/{s['cerr_med']}/{s['cerr_p90']} "
                  f"t(mean/med/p95)={s['t_mean']}/{s['t_med']}/{s['t_p95']}ms", flush=True)
        # 逐图明细（C2+C3 有 GT 的 + C4 仅记录）
        for r in rows:
            m = items_by_fn[r["fn"]]
            if m["cat"] == "C4":
                continue
            print(f"    {r['fn'][:5]} {m['cat']} det={r['n_det']} conf={r['top1_conf']} iou={r['top1_iou']} hit={int(r['top1_hit'])} "
                  f"cerr={r['cerr_mean']} t={r['elapsed_ms']}", flush=True)

    out = dict(meta=dict(cats=cats, half=bool(args.half), n=len(items), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                         configs=[c["name"] for c in configs],
                         engine={c["name"]: ("fast" if c["imgsz"] == 640 else "predict") for c in configs},
                         rerun="2026-12-22 fast path (graph) for 640; predict for 960/1280; benchmark=False",
                         code_version="src/detector.py fast graph + src/perspective.py ROI warp + robust sort_corners"),
               items={fn: {k: (v if k not in ("gt_corners",) else (v.tolist() if v is not None else None))
                           for k, v in m.items()} for fn, m in items},
               results=results)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\njson ->", args.out, flush=True)

    # ---- 兜底策略离线评估 ----
    def hit_of(r, m):
        if m["gt_bbox"] is not None:
            return r["top1_hit"]
        return r["n_det"] > 0

    print("\n=== 兜底策略评估（按图逐项，触发=无检测或 top1 conf<0.35）===", flush=True)
    policies = {
        "P0 仅 640/0.25": [("640/0.25", None)],
        "P1 640/0.25 → 960/0.10": [("640/0.25", None), ("960/0.10", "no_det")],
        "P2 640/0.25 → conf<0.35 或 miss → 960/0.10": [("640/0.25", None), ("960/0.10", "low_conf")],
        "P3 P2 → 仍 miss → enh960/0.10": [("640/0.25", None), ("960/0.10", "low_conf"), ("enh960/0.10", "no_det")],
        "P4 640/0.25 → 960/0.10 → enh960/0.10（均 no_det）": [("640/0.25", None), ("960/0.10", "no_det"), ("enh960/0.10", "no_det")],
        "P5 640/0.25 → 960/0.15 → enh960/0.10": [("640/0.25", None), ("960/0.15", "low_conf"), ("enh960/0.10", "no_det")],
    }
    out["meta"]["policies"] = {k: [list(x) for x in v] for k, v in policies.items()}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    base = results["640/0.25"]
    for pname, chain in policies.items():
        print(f"\n-- {pname}", flush=True)
        for cat in cats:
            sub = [r for r in base if items_by_fn[r["fn"]]["cat"] == cat]
            hits = 0
            gt_n = 0
            trig = 0
            tsums = []
            per = []
            for r0 in sub:
                fn = r0["fn"]; m = items_by_fn[fn]
                cur = r0
                total = r0["elapsed_ms"]
                used = "640/0.25"
                for name, rule in chain[1:]:
                    r = next(x for x in results[name] if x["fn"] == fn)
                    need = False
                    if rule == "no_det":
                        need = cur["n_det"] == 0
                    elif rule == "low_conf":
                        need = (cur["n_det"] == 0) or (cur["top1_conf"] is not None and cur["top1_conf"] < 0.35)
                    if need:
                        total += r["elapsed_ms"]
                        cur = r
                        used = name
                    else:
                        break
                if used != "640/0.25":
                    trig += 1
                if m["gt_bbox"] is not None:
                    gt_n += 1
                    if cur["top1_hit"]:
                        hits += 1
                elif cur["n_det"] > 0:
                    hits += 1
                tsums.append(total)
                per.append((fn, used, cur["top1_conf"], cur["top1_iou"]))
            tmean = float(np.mean(tsums)); tp95 = float(np.percentile(tsums, 95))
            print(f"  {cat}: hit={hits}/{len(sub)} (gt_n={gt_n}) trig={trig}/{len(sub)} t_mean={tmean:.1f} t_p95={tp95:.1f}ms", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
