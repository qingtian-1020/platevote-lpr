"""冒烟探针：验证 pipeline 在 C1 车辆图与 P1/P2/P5 车牌裁剪图上的行为。

用途（非最终指标，仅诊断）：
1) C1 车辆图 2 张（dev）：完整 pipeline 输出字段；
2) P1/P2/P5 车牌裁剪图各 2 张：检查 YOLO 能否在裁剪图上检测+透视矫正+识别；
3) 扩展：dev 全部 P1/P2/P5 42 张裁剪图，统计检测率/回退率/识别准确率（诊断用），
   并与"裁剪图直通"基线（crop 直接 resize 到 440x140 后交给 LPRNet，不走 YOLO）对比；
4) BGR vs RGB：同图同配置仅 channel_order 不同，验证参数生效并给出初步差异；
5) 低阈值检测探针：det_conf=0.10 时裁剪图上是否有候选框。

输出：results/reports/smoke_probe.json + 控制台摘要。
运行：.venv/Scripts/python.exe scripts/experiments/smoke_probe.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GROUND_TRUTH_CSV, RECOGNIZER_CHANNEL_ORDER, YOLO_WEIGHTS  # noqa: E402
from src.detector import PlateDetector  # noqa: E402
from src.image_enhancement import adaptive_enhance  # noqa: E402
from src.pipeline import PlateRecognitionPipeline  # noqa: E402
from src.recognizer import LPRRecognizer  # noqa: E402

OUT_JSON = ROOT / "results" / "reports" / "smoke_probe.json"


def read_image(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败: {path}")
    return img


def norm_text(s: str) -> str:
    s = (s or "").strip().upper()
    for ch in (" ", "-", "·", ".", "•", "_"):
        s = s.replace(ch, "")
    return s


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_gt() -> list[dict]:
    with open(GROUND_TRUTH_CSV, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dense(obj):
    """把 numpy/torch 等转成可 JSON 序列化的结构。"""
    if isinstance(obj, dict):
        return {str(k): dense(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dense(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def brief_result(r: dict) -> dict:
    rect = r.get("rectification") or {}
    enh = r.get("enhancement") or {}
    return {
        "status": r.get("status"),
        "plate_text": r.get("plate_text"),
        "confidence": round(float(r.get("confidence") or 0.0), 4),
        "trust_score": round(float(r.get("trust_score") or 0.0), 4),
        "detected": bool(r.get("detections")),
        "n_detections": len(r.get("detections") or []),
        "bbox": r.get("bbox"),
        "keypoints": r.get("keypoints"),
        "detection_confidence": r.get("detection_confidence"),
        "rectification_method": rect.get("method"),
        "rectification_warnings": rect.get("warnings"),
        "enhancement_mode": r.get("enhancement_mode"),
        "enhancement_applied": enh.get("applied"),
        "enhancement_methods": enh.get("methods"),
        "detection_time_ms": round(float(r.get("detection_time_ms") or 0.0), 2),
        "perspective_time_ms": round(float(r.get("perspective_time_ms") or 0.0), 2),
        "enhancement_time_ms": round(float(r.get("enhancement_time_ms") or 0.0), 2),
        "recognition_time_ms": round(float(r.get("recognition_time_ms") or 0.0), 2),
        "total_inference_time_ms": round(float(r.get("total_inference_time_ms") or 0.0), 2),
        "region": r.get("region"),
        "region_supported": r.get("region_supported"),
        "plate_type": r.get("plate_type"),
        "format_valid": r.get("format_valid"),
        "needs_review": r.get("needs_review"),
        "warnings": r.get("warnings"),
        "issues": r.get("issues"),
        "error": r.get("error"),
    }


def acc_stats(rows: list[dict]) -> dict:
    """rows: {gt:str, pred:str}（pred 为空/失败视为空）→ 整牌/字符。"""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    correct = 0
    ed_sum = 0
    char_total = 0
    for r in rows:
        gt, pred = r["gt"], r["pred"]
        char_total += len(gt)
        if gt and pred == gt:
            correct += 1
        ed_sum += edit_distance(pred, gt)
    return {
        "n": n,
        "whole_correct": correct,
        "whole_acc": round(correct / n, 4),
        "char_edit_sum": ed_sum,
        "char_total": char_total,
        "char_acc_micro": round(1 - ed_sum / char_total, 4) if char_total else None,
    }


def main() -> int:
    t_start = time.time()
    gt_rows = load_gt()
    by_id = {r["id"]: r for r in gt_rows}

    def img_path(r: dict) -> Path:
        return ROOT / "dataset" / r["rel_path"]

    # 选样：dev 集，避免使用 blind
    smoke_ids = {
        "C1": ["v001", "v002"],
        "P1": ["p001", "p002"],
        "P2": ["p031", "p032"],
        "P5": ["p091", "p093"],  # 仅 dev；blind 行不参与探针
    }
    for cat, ids in smoke_ids.items():
        for i in ids:
            assert i in by_id, i

    report: dict = {
        "probe": "smoke_probe",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "诊断探针，非最终指标；blind 行未使用。",
        "env": {"python": sys.version.split()[0], "cv2": cv2.__version__},
    }

    # 主 pipeline：自适应增强（默认）+ BGR
    print("[1/5] 加载 pipeline (device=auto, adaptive, channel=bgr)...", flush=True)
    pipe = PlateRecognitionPipeline(device="auto", enable_enhancement=True,
                                    enhancement_mode="adaptive", channel_order="bgr")
    report["env"].update({
        "device": pipe.detector.device,
        "channel_order": "bgr",
        "enhancement_mode": "adaptive",
    })

    # ── 1) 关键样本：C1 2 张 + P1/P2/P5 各 2 张 ─────────────────
    print("[2/5] 关键样本跑 pipeline...", flush=True)
    key_ids = [i for ids in smoke_ids.values() for i in ids]
    key_rows = []
    for sid in key_ids:
        g = by_id[sid]
        img = read_image(img_path(g))
        r = pipe.recognize_vehicle(img, region_hint="mainland", return_images=False)
        rec = brief_result(r)
        rec.update({
            "id": sid, "cat_code": g["cat_code"], "rel_path": g["rel_path"],
            "image_hw": [int(img.shape[0]), int(img.shape[1])],
            "gt_text": g["plate_text_norm"], "gt_text_raw": g["plate_text"],
            "pred_norm": norm_text(r.get("plate_text") or ""),
            "whole_match": norm_text(r.get("plate_text") or "") == g["plate_text_norm"],
            "edit": edit_distance(norm_text(r.get("plate_text") or ""), g["plate_text_norm"]),
            "gt_len": len(g["plate_text_norm"]),
        })
        key_rows.append(rec)
        print(f"  {sid} {g['cat_code']} {g['rel_path']} {img.shape[1]}x{img.shape[0]} "
              f"| det={rec['detected']} {rec['rectification_method']} "
              f"| gt={g['plate_text_norm']} pred={r.get('plate_text')!r} "
              f"| status={rec['status']} conf={rec['confidence']} "
              f"| t={rec['total_inference_time_ms']}ms", flush=True)
    report["key_samples"] = key_rows

    # ── 2) dev 全部 P1/P2/P5 裁剪图：pipeline vs 直通基线 ─────────
    print("[3/5] dev 裁剪图 42 张：pipeline 行为统计 + 直通基线...", flush=True)
    crop_rows = [r for r in gt_rows
                 if r["cat_code"] in ("P1", "P2", "P5") and r["eval_split"] == "dev"]
    crop_results = []
    for g in crop_rows:
        img = read_image(img_path(g))
        r = pipe.recognize_vehicle(img, region_hint="mainland", return_images=False)
        rect = r.get("rectification") or {}
        pred = norm_text(r.get("plate_text") or "")
        crop_results.append({
            "id": g["id"], "cat_code": g["cat_code"], "sub_name": g["sub_name"],
            "rel_path": g["rel_path"], "gt": g["plate_text_norm"], "pred": pred,
            "status": r.get("status"),
            "detected": bool(r.get("detections")),
            "detection_confidence": r.get("detection_confidence"),
            "rect_method": rect.get("method"),
            "rect_warnings": rect.get("warnings"),
            "error": r.get("error"),
            "enh_applied": (r.get("enhancement") or {}).get("applied"),
            "conf": r.get("confidence"),
            "whole_match": pred == g["plate_text_norm"],
            "edit": edit_distance(pred, g["plate_text_norm"]),
            "gt_len": len(g["plate_text_norm"]),
            "total_ms": round(float(r.get("total_inference_time_ms") or 0.0), 2),
            "image_size": [int(img.shape[1]), int(img.shape[0])],
        })

    def summarize_crop(rows: list[dict]) -> dict:
        out: dict = {"n": len(rows)}
        out["detected"] = sum(1 for x in rows if x["detected"])
        out["detect_rate"] = round(out["detected"] / len(rows), 4) if rows else None
        out["rect_methods"] = {}
        for x in rows:
            m = str(x["rect_method"])
            out["rect_methods"][m] = out["rect_methods"].get(m, 0) + 1
        out["status"] = {}
        for x in rows:
            out["status"][x["status"]] = out["status"].get(x["status"], 0) + 1
        out["recognition"] = acc_stats([{"gt": x["gt"], "pred": x["pred"]} for x in rows])
        out["recognition_detected_only"] = acc_stats(
            [{"gt": x["gt"], "pred": x["pred"]} for x in rows if x["detected"]])
        out["recognition_missed"] = acc_stats(
            [{"gt": x["gt"], "pred": x["pred"]} for x in rows if not x["detected"]])
        return out

    crop_summary = {"all": summarize_crop(crop_results)}
    for cat in ("P1", "P2", "P5"):
        crop_summary[cat] = summarize_crop([x for x in crop_results if x["cat_code"] == cat])
    report["crop_pipeline"] = {"rows": crop_results, "summary": crop_summary}

    # 直通基线：crop -> resize(440,140) -> (可选 adaptive) -> LPRNet
    print("      直通基线：crop -> 440x140 -> LPRNet（非 YOLO 路径，仅诊断）...", flush=True)
    lpr_bgr = LPRRecognizer(device="auto", channel_order="bgr")
    lpr_auto = LPRRecognizer(device="auto", channel_order="rgb")
    direct_rows = []
    for g in crop_rows:
        img = read_image(img_path(g))
        resized = cv2.resize(img, (440, 140), interpolation=cv2.INTER_LINEAR)
        enh_img, enh_info = adaptive_enhance(resized)
        text_raw = lpr_bgr.recognize(resized)["plate_text"]
        text_enh = lpr_bgr.recognize(enh_img)["plate_text"]
        text_rgb = lpr_auto.recognize(enh_img)["plate_text"]
        direct_rows.append({
            "id": g["id"], "cat_code": g["cat_code"], "gt": g["plate_text_norm"],
            "pred_resize": norm_text(text_raw), "pred_resize_enh": norm_text(text_enh),
            "pred_resize_enh_rgb": norm_text(text_rgb),
            "enh_applied": enh_info.get("applied"),
            "whole_match_resize": norm_text(text_raw) == g["plate_text_norm"],
            "whole_match_resize_enh": norm_text(text_enh) == g["plate_text_norm"],
            "whole_match_resize_enh_rgb": norm_text(text_rgb) == g["plate_text_norm"],
            "edit_resize": edit_distance(norm_text(text_raw), g["plate_text_norm"]),
            "edit_resize_enh": edit_distance(norm_text(text_enh), g["plate_text_norm"]),
            "edit_resize_enh_rgb": edit_distance(norm_text(text_rgb), g["plate_text_norm"]),
            "gt_len": len(g["plate_text_norm"]),
        })
    direct_summary = {}
    for cat in ("all", "P1", "P2", "P5"):
        rows = direct_rows if cat == "all" else [x for x in direct_rows if x["cat_code"] == cat]
        direct_summary[cat] = {}
        for k, p in (("resize", "pred_resize"), ("resize_enh", "pred_resize_enh"),
                     ("resize_enh_rgb", "pred_resize_enh_rgb")):
            direct_summary[cat][k] = acc_stats([{"gt": x["gt"], "pred": x[p]} for x in rows])
    report["crop_direct_baseline"] = {"rows": direct_rows, "summary": direct_summary}

    # ── 3) 低阈值检测探针：det_conf=0.10 在裁剪图上是否有候选 ─────
    print("[4/5] det_conf=0.10 探针（裁剪图是否低分可检）...", flush=True)
    det10 = PlateDetector(conf=0.10)
    low_rows = []
    for g in crop_rows:
        img = read_image(img_path(g))
        d = det10.detect(img)
        dets = d.get("detections") or []
        low_rows.append({
            "id": g["id"], "cat_code": g["cat_code"],
            "n_det": len(dets),
            "confs": [round(float(x.get("confidence", 0)), 4) for x in dets],
            "bboxes": [x.get("bbox") for x in dets],
        })
    report["crop_det_conf010"] = {
        "n": len(low_rows),
        "any_detection": sum(1 for x in low_rows if x["n_det"] > 0),
        "rows": low_rows,
    }
    print(f"      det_conf=0.10 时裁剪图有候选：{report['crop_det_conf010']['any_detection']}/{len(low_rows)}", flush=True)

    # ── 4) BGR vs RGB：C1 2 张（同图同配置，仅 channel_order 不同）──
    print("[5/5] BGR vs RGB（C1 2 张，adaptive）...", flush=True)
    pipe_rgb = PlateRecognitionPipeline(device="auto", enable_enhancement=True,
                                        enhancement_mode="adaptive", channel_order="rgb")
    bgr_rgb_rows = []
    for sid in smoke_ids["C1"]:
        g = by_id[sid]
        img = read_image(img_path(g))
        r_bgr = pipe.recognize_vehicle(img, region_hint="mainland", return_images=False)
        r_rgb = pipe_rgb.recognize_vehicle(img, region_hint="mainland", return_images=False)
        bgr_rgb_rows.append({
            "id": sid, "cat_code": "C1", "gt": g["plate_text_norm"],
            "bgr_text": r_bgr.get("plate_text"), "rgb_text": r_rgb.get("plate_text"),
            "bgr_conf": round(float(r_bgr.get("confidence") or 0), 4),
            "rgb_conf": round(float(r_rgb.get("confidence") or 0), 4),
            "bgr_status": r_bgr.get("status"), "rgb_status": r_rgb.get("status"),
            "bgr_det_conf": r_bgr.get("detection_confidence"),
            "rgb_det_conf": r_rgb.get("detection_confidence"),
            "bgr_bbox": r_bgr.get("bbox"), "rgb_bbox": r_rgb.get("bbox"),
            "same_text": r_bgr.get("plate_text") == r_rgb.get("plate_text"),
            "same_bbox": r_bgr.get("bbox") == r_rgb.get("bbox"),
        })
        print(f"  {sid}: gt={g['plate_text_norm']} bgr={r_bgr.get('plate_text')!r} "
              f"rgb={r_rgb.get('plate_text')!r} same={bgr_rgb_rows[-1]['same_text']}", flush=True)
    report["bgr_vs_rgb_c1"] = bgr_rgb_rows

    pipe.close()
    pipe_rgb.close()

    report["elapsed_s"] = round(time.time() - t_start, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(dense(report), f, ensure_ascii=False, indent=2)

    # 控制台摘要
    print("\n===== SMOKE 摘要 =====", flush=True)
    for k in ("P1", "P2", "P5", "all"):
        s = crop_summary[k]
        print(f"pipeline {k}: n={s['n']} det={s['detected']} ({s['detect_rate']:.1%}) "
              f"rect={s['rect_methods']} status={s['status']} "
              f"whole={s['recognition']['whole_correct']}/{s['recognition']['n']} "
              f"char={s['recognition']['char_acc_micro']}", flush=True)
    for k in ("all", "P1", "P2", "P5"):
        for arm, st in direct_summary[k].items():
            print(f"direct {k:3s} {arm:16s}: whole={st['whole_correct']}/{st['n']} "
                  f"char={st['char_acc_micro']}", flush=True)
    print(f"det_conf=0.10 裁剪图有候选: {report['crop_det_conf010']['any_detection']}/{len(low_rows)}", flush=True)
    print(f"JSON -> {OUT_JSON}  (elapsed {report['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
