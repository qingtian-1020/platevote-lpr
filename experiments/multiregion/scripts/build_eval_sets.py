"""清理不可解码图片，并构建 dev210/C7 验收集（只读原始 dataset，复制到 experiments/multiregion/eval）。

附加人工标签来源（不是 AI 猜测）：
  P3 车牌裁剪记录 bbox 字段 = 人工在原图定位裁剪的原始坐标；同 group_id 且裁剪尺寸==框尺寸；
  香港 8 张通过 matchTemplate 复核 loc 与 bbox 完全一致（score>0.996）。
"""
from __future__ import annotations
import csv, json, shutil
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT / "datasets" / "multiregion_v1"
EVAL = ROOT / "experiments" / "multiregion" / "eval"

# 1) 清理不可解码图片
bad = 0
for split in ("train", "val"):
    for p in list((DS / "images" / split).glob("*")):
        try:
            with Image.open(p) as im:
                im.verify()
            Image.open(p).load()
        except Exception:
            p.unlink(missing_ok=True)
            (DS / "labels" / split / f"{p.stem}.txt").unlink(missing_ok=True)
            bad += 1
print("removed undecodable:", bad)
print("train:", len(list((DS / "images/train").glob("*"))), "val:", len(list((DS / "images/val").glob("*"))))
# data.yaml 保存仓库根相对路径（跨机器可复现）；train_runner.py 会在运行期解析为绝对路径
(DS / "data.yaml").write_text(
    "path: datasets/multiregion_v1\ntrain: images/train\nval: images/val\nnames:\n  0: license_plate\n", encoding="utf-8")

# 2) 构建验收集
rows = list(csv.DictReader(open(ROOT / "dataset/annotations/ground_truth.csv", encoding="utf-8-sig")))
by_id = {r["id"]: r for r in rows}
extra = {}
# Macau P3 -> vehicle (group_id 配对, 仅 dev)
for r in rows:
    if r["cat_code"] == "P3" and r["source"] == "Macau":
        gid = r["group_id"]
        veh = [v for v in rows if v["type"] == "车辆照片" and v["group_id"] == gid]
        if len(veh) == 1 and r["bbox"]:
            v = veh[0]
            x1, y1, x2, y2 = [int(float(x)) for x in r["bbox"].split(",")]
            if int(r["width"]) == x2 - x1 and int(r["height"]) == y2 - y1:
                extra[v["id"]] = {"bbox": (x1, y1, x2, y2), "src": f"paired:{r['id']}"}
# HK frames: 由 P3 crop 在视频帧中匹配（loc==bbox 已核验）
for vid, pid in [("v293", "p063"), ("v294", "p064"), ("v294", "p065"), ("v296", "p066"),
                 ("v297", "p067"), ("v297", "p068"), ("v300", "p069"), ("v300", "p070")]:
    r = by_id[pid]
    x1, y1, x2, y2 = [int(float(x)) for x in r["bbox"].split(",")]
    extra.setdefault(vid, {"boxs": []})["boxs"].append((x1, y1, x2, y2, f"paired:{pid}"))


def make_eval(name: str, ids: list[str]):
    d = EVAL / name
    if d.exists():
        shutil.rmtree(d)
    (d / "images").mkdir(parents=True); (d / "labels").mkdir(parents=True)
    n = 0
    for i in ids:
        r = by_id[i]
        src = ROOT / "dataset" / r["rel_path"]
        dst = d / "images" / f"{i}.jpg"
        shutil.copy2(src, dst)
        W, H = int(r["width"]), int(r["height"])
        boxes = []
        if r["has_bbox"] == "1":
            x1, y1, x2, y2 = [float(r[k]) for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            boxes.append((x1, y1, x2, y2, "gt"))
        if i in extra:
            e = extra[i]
            if "bbox" in e:
                boxes.append((*e["bbox"], e["src"]))
            for b in e.get("boxs", []):
                boxes.append(b)
        lines = []
        for (x1, y1, x2, y2, _s) in boxes:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            if bw > 0 and bh > 0:
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        if lines:
            (d / "labels" / f"{i}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            n += 1
    (d / "data.yaml").write_text(
        f"path: {d.as_posix()}\nval: images\nnames:\n  0: license_plate\n", encoding="utf-8")
    print(name, "images_with_labels:", n, "total:", len(ids))


dev_bbox = [r["id"] for r in rows if r["type"] == "车辆照片" and r["eval_split"] == "dev" and (r["has_bbox"] == "1" or r["id"] in extra)]
dev_c7 = [r["id"] for r in rows if r["type"] == "车辆照片" and r["eval_split"] == "dev" and r["cat_code"] == "C7" and (r["has_bbox"] == "1" or r["id"] in extra)]
# 封存的 test90 验收集：最终冻结后才运行
test90 = [r["id"] for r in rows if r["type"] == "车辆照片" and r["eval_split"] == "test" and (r["has_bbox"] == "1" or r["id"] in extra)]
make_eval("dev210_bbox", dev_bbox)
make_eval("dev_c7", dev_c7)
make_eval("test90_bbox_SEALED", test90)
(EVAL / "eval_manifest.json").write_text(json.dumps({
    "dev210_bbox": dev_bbox, "dev_c7": dev_c7, "test90_bbox_SEALED": test90, "extra_labels": {k: v for k, v in extra.items()},
}, ensure_ascii=False, indent=1), encoding="utf-8")