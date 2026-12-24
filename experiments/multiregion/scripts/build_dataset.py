"""阶段 B：构建统一 YOLO Detect 单类别（0: license_plate）多地区数据集。

来源（均为明确许可的真实公开数据 / 本项目已有真实标注）：
  - CCPD 1k（zenitsu09/ccpd-100k-yolo ccpd_test_1k.zip, Apache-2.0；bbox 由 CCPD 文件名解码）
  - Roboflow Vehicle Registration Plates（keremberke/license-plate-object-detection valid.zip, CC BY 4.0；COCO 转 YOLO）
不包含：原始 dataset 的 dev/test/blind 图片（全部保持只读，作为验收集，禁止训练）。
"""
from __future__ import annotations
import csv, hashlib, json, random, re, shutil, sys, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[3]
DS = ROOT / "datasets" / "multiregion_v1"
RAW = ROOT / "datasets" / "_downloads"
AUD = ROOT / "experiments" / "multiregion" / "audit"
AUD.mkdir(parents=True, exist_ok=True)
random.seed(42)

if DS.exists():
    shutil.rmtree(DS)
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (DS / sub).mkdir(parents=True, exist_ok=True)

stats = defaultdict(Counter)
issues = []
dup_hashes = set()
seen_hashes = {}


def md5_file(p: Path):
    return hashlib.md5(p.read_bytes()).hexdigest()


def add_sample(img_path: Path, boxes_norm, source: str, split: str, note: str, region: str):
    """boxes_norm: list [(cx, cy, w, h, cls)]"""
    h = md5_file(img_path)
    if h in seen_hashes:
        issues.append({"type": "duplicate", "source": source, "file": img_path.name, "dup_of": seen_hashes[h]})
        return False
    seen_hashes[h] = img_path.name
    ok_boxes = []
    for (cx, cy, w, hh, cls) in boxes_norm:
        if not (w > 0 and hh > 0):
            issues.append({"type": "nonpositive_wh", "file": img_path.name}); continue
        if cx < 0 or cy < 0 or cx > 1 or cy > 1 or cx - w / 2 < -1e-4 or cy - hh / 2 < -1e-4 or cx + w / 2 > 1 + 1e-4 or cy + hh / 2 > 1 + 1e-4:
            issues.append({"type": "out_of_bounds", "file": img_path.name}); continue
        ok_boxes.append((min(max(cx, 0), 1), min(max(cy, 0), 1), min(w, 1), min(hh, 1), 0))
    if not ok_boxes:
        issues.append({"type": "empty_label", "file": img_path.name, "source": source})
        return False
    stem = f"{source}_{img_path.stem[:48]}"
    ext = img_path.suffix.lower()
    dst_img = DS / "images" / split / f"{stem}{ext}"
    dst_lbl = DS / "labels" / split / f"{stem}.txt"
    shutil.copy2(img_path, dst_img)
    dst_lbl.write_text("\n".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {hh:.6f}" for cx, cy, w, hh, _ in ok_boxes) + "\n", encoding="utf-8")
    stats[split][source] += 1
    stats[split][f"region:{region}"] += 1
    stats[split]["boxes"] += len(ok_boxes)
    return True


def build_ccpd():
    z = zipfile.ZipFile(RAW / "ccpd_test_1k.zip")
    tmp = DS / "_tmp_ccpd"; tmp.mkdir(parents=True, exist_ok=True)
    items = []
    parses = Counter()
    for n in z.namelist():
        if not n.lower().endswith(".jpg"):
            continue
        name = Path(n).name
        try:
            segs = name[:-4].split("-")
            # CCPD: area-tilt-bbox-vertices-plate-chars-brightness-blurriness[-...]
            bbox_seg = segs[2]
            x1y1, x2y2 = bbox_seg.split("_")
            x1, y1 = [int(v) for v in x1y1.split(",")]
            x2, y2 = [int(v) for v in x2y2.split(",")]
            sub = "ccpd_green" if "ccpd_green" in name else ("ccpd_challenge" if "ccpd_challenge" in name else ("ccpd_db" if "ccpd_db" in name else ("ccpd_blur" if "ccpd_blur" in name else ("ccpd_fn" if "ccpd_fn" in name else ("ccpd_tilt" if "ccpd_tilt" in name else "ccpd_base")))))
            items.append((n, name, x1, y1, x2, y2, sub))
            parses[sub] += 1
        except Exception as e:
            issues.append({"type": "ccpd_parse_fail", "file": name, "err": str(e)})
    random.shuffle(items)
    n_val = 150
    for idx, (n, name, x1, y1, x2, y2, sub) in enumerate(items):
        data = z.read(n)
        p = tmp / name
        p.write_bytes(data)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            issues.append({"type": "decode_fail", "file": name}); p.unlink(); continue
        H, W = img.shape[:2]
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        split = "val" if idx < n_val else "train"
        add_sample(p, [(cx, cy, bw, bh, 0)], "ccpd", split, sub, "mainland")
        p.unlink()
    shutil.rmtree(tmp, ignore_errors=True)
    print("CCPD parsed:", dict(parses))


def build_keremberke():
    z = zipfile.ZipFile(RAW / "keremberke_valid.zip")
    tmp = DS / "_tmp_k"; tmp.mkdir(parents=True, exist_ok=True)
    for n in z.namelist():
        if n.endswith("/"):
            continue
        (tmp / Path(n).name).write_bytes(z.read(n))
    coco = json.loads((tmp / "_annotations.coco.json").read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in coco["images"]}
    anns = defaultdict(list)
    for a in coco["annotations"]:
        if a.get("iscrowd", 0):
            continue
        x, y, w, h = a["bbox"]
        anns[a["image_id"]].append((x, y, w, h))
    keys = sorted(imgs.keys()); random.shuffle(keys)
    n_val = int(len(keys) * 0.22)
    for idx, iid in enumerate(keys):
        im = imgs[iid]
        p = tmp / Path(im["file_name"]).name
        if not p.is_file():
            issues.append({"type": "missing_image", "file": im["file_name"]}); continue
        if not anns.get(iid):
            issues.append({"type": "no_annotation", "file": im["file_name"]}); continue
        W, H = im["width"], im["height"]
        real = cv2.imread(str(p))
        if real is not None:
            H, W = real.shape[:2]
        boxes = []
        for (x, y, w, h) in anns[iid]:
            boxes.append(((x + w / 2) / W, (y + h / 2) / H, w / W, h / H, 0))
        split = "val" if idx < n_val else "train"
        add_sample(p, boxes, "roboflow", split, "international", "foreign")
    shutil.rmtree(tmp, ignore_errors=True)


build_ccpd()
build_keremberke()

data_yaml = f"""# 多地区车牌检测数据集 v1（单类别 0: license_plate）
# 仅包含许可明确的公开真实标注数据；原始 dataset/（含 test90）未参与训练。
path: {DS.as_posix()}
train: images/train
val: images/val
names:
  0: license_plate
"""
(DS / "data.yaml").write_text(data_yaml, encoding="utf-8")
summary = {
    "stats": {k: dict(v) for k, v in stats.items()},
    "issues_count": len(issues),
    "issues": issues[:30],
    "total_train": len(list((DS / "images/train").glob("*"))),
    "total_val": len(list((DS / "images/val").glob("*"))),
    "license": {
        "ccpd": "Apache-2.0 (zenitsu09/ccpd-100k-yolo, HuggingFace)",
        "roboflow": "CC BY 4.0 (keremberke/license-plate-object-detection, Roboflow Vehicle Registration Plates)",
    },
}
(AUD / "dataset_build_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))