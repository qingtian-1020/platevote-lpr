"""诊断：BGR vs RGB 通道顺序（C1 dev 35 车辆图 + dev 裁剪图直通 2x2）。

仅用于给 lead 的 channel_order 决策提供早期证据；正式消融见 channel_order_ablation.py。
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

from src.config import GROUND_TRUTH_CSV  # noqa: E402
from src.image_enhancement import adaptive_enhance  # noqa: E402
from src.pipeline import PlateRecognitionPipeline  # noqa: E402
from src.recognizer import LPRRecognizer  # noqa: E402

OUT = ROOT / "results" / "reports" / "channel_probe_diag.json"


def read_image(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


def norm(s: str) -> str:
    return (s or "").strip().upper().replace(" ", "").replace("-", "")


def ed(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def rec_acc(rows: list[dict], key: str, gtkey: str = "gt") -> dict:
    n = len(rows)
    corr = sum(1 for r in rows if r[key] == r[gtkey])
    ed_sum = sum(ed(r[key], r[gtkey]) for r in rows)
    ct = sum(len(r[gtkey]) for r in rows)
    return {"n": n, "whole": corr, "whole_acc": round(corr / n, 4) if n else None,
            "char_ed": ed_sum, "char_total": ct,
            "char_acc": round(1 - ed_sum / ct, 4) if ct else None}


def main() -> int:
    t0 = time.time()
    rows = list(csv.DictReader(open(GROUND_TRUTH_CSV, encoding="utf-8-sig")))
    by_id = {r["id"]: r for r in rows}
    out: dict = {"probe": "channel_probe_diag", "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "note": "诊断用；正式消融在 channel_order_ablation.json。"}

    # ---- 1) C1 dev 35 车辆图：先 RGB 再 BGR（一次只加载一套 pipeline，省内存）----
    c1 = [r for r in rows if r["cat_code"] == "C1" and r["eval_split"] == "dev"]
    c1_res: dict[str, list[dict]] = {}
    for ch in ("rgb", "bgr"):
        print(f"[C1 dev 35] pipeline channel_order={ch} ...", flush=True)
        pipe = PlateRecognitionPipeline(device="auto", enable_enhancement=True,
                                        enhancement_mode="adaptive", channel_order=ch)
        arm = []
        for g in c1:
            img = read_image(ROOT / "dataset" / g["rel_path"])
            r = pipe.recognize_vehicle(img, region_hint="mainland", return_images=False)
            arm.append({"id": g["id"], "gt": g["plate_text_norm"], "pred": norm(r.get("plate_text")),
                        "pred_raw": r.get("plate_text"), "status": r.get("status"),
                        "conf": round(float(r.get("confidence") or 0), 4),
                        "det_conf": r.get("detection_confidence"),
                        "rect_method": (r.get("rectification") or {}).get("method"),
                        "total_ms": round(float(r.get("total_inference_time_ms") or 0), 2)})
        pipe.close()
        c1_res[ch] = arm
    c1_join = []
    for b, r in zip(c1_res["bgr"], c1_res["rgb"]):
        c1_join.append({"id": b["id"], "gt": b["gt"],
                        "bgr": b["pred"], "rgb": r["pred"],
                        "bgr_raw": b["pred_raw"], "rgb_raw": r["pred_raw"],
                        "bgr_ok": b["pred"] == b["gt"], "rgb_ok": r["pred"] == r["gt"],
                        "bgr_conf": b["conf"], "rgb_conf": r["conf"],
                        "bgr_det_conf": b["det_conf"], "rgb_det_conf": r["det_conf"]})
    out["c1_dev"] = {
        "bgr": rec_acc(c1_res["bgr"], "pred"),
        "rgb": rec_acc(c1_res["rgb"], "pred"),
        "diffs": [x for x in c1_join if x["bgr_ok"] != x["rgb_ok"]],
        "rows": c1_join,
    }
    print("C1 dev35: BGR", out["c1_dev"]["bgr"], "| RGB", out["c1_dev"]["rgb"], flush=True)

    # ---- 2) dev 裁剪图 42 张直通：{bgr,rgb} x {raw, adaptive} ----
    crops = [r for r in rows if r["cat_code"] in ("P1", "P2", "P5") and r["eval_split"] == "dev"]
    print(f"[crop direct] {len(crops)} 张 {2}x{2} 组合 ...", flush=True)
    rec_bgr = LPRRecognizer(device="auto", channel_order="bgr")
    rec_rgb = LPRRecognizer(device="auto", channel_order="rgb")
    crop_rows = []
    for g in crops:
        img = read_image(ROOT / "dataset" / g["rel_path"])
        base = cv2.resize(img, (440, 140), interpolation=cv2.INTER_LINEAR)
        enh, info = adaptive_enhance(base)
        row = {"id": g["id"], "cat_code": g["cat_code"], "gt": g["plate_text_norm"],
               "enh_applied": info.get("applied")}
        for tag, im in (("raw", base), ("enh", enh)):
            for ch, rec in (("bgr", rec_bgr), ("rgb", rec_rgb)):
                row[f"{tag}_{ch}"] = norm(rec.recognize(im)["plate_text"])
        crop_rows.append(row)
    crop_sum = {}
    for cat in ("all", "P1", "P2", "P5"):
        sub = crop_rows if cat == "all" else [x for x in crop_rows if x["cat_code"] == cat]
        crop_sum[cat] = {f"{tag}_{ch}": rec_acc(sub, f"{tag}_{ch}")
                         for tag in ("raw", "enh") for ch in ("bgr", "rgb")}
    out["crop_direct_2x2"] = {"summary": crop_sum, "rows": crop_rows}
    print("crop direct 2x2:", json.dumps(crop_sum["all"], ensure_ascii=False), flush=True)
    for cat in ("P1", "P2", "P5"):
        print(f"  {cat}: " + " | ".join(f"{k}={v['whole']}/{v['n']}" for k, v in crop_sum[cat].items()), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"JSON -> {OUT} ({out['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
