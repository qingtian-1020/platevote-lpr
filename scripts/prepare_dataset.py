#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""prepare_dataset.py — 车牌识别数据集复制、校验、清点与真值表生成（task-2 可复现脚本）。

功能（一条命令完成）：
  1. 把只读源数据集复制到工作区 dataset/（保留目录结构；源目录绝不写入）；
  2. 全量校验副本：文件数 / 字节数 / 逐文件 SHA-256 / 逐张图片完整解码与宽高；
  3. 校验 manifest.csv、manifest.json、splits.json、数据集清单.xlsx 之间的一致性；
  4. 校验 CCPD 文件名解码与 manifest.plate_text 是否一致、bbox 与四角点关系；
  5. 校验 bbox 越界 / 异常、车牌裁剪图与裁剪框的倍率关系；
  6. 生成 dataset/annotations/ground_truth.csv（带 label_level / label_scope / gt_caveat /
     bbox_space 等字段）与 dataset/annotations/dataset_stats.json（全部统计与检查项）。

用法（在工作区根目录执行，Windows 示例）：
  python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset
  python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset --copy skip
  python scripts/prepare_dataset.py --src "D:/workbuddyhuancun/车牌识别/dataset" --dst dataset --copy always

依赖：Python 3.8+ 标准库；Pillow（可选，用于完整解码图片，缺失时退回纯标准库解析 JPEG/PNG 文件头，
      此时“图片可读”仅代表文件头可解析，不等价于完整解码）；openpyxl（可选，用于逐格校验 xlsx，
      缺失时仅做 zip 完整性校验并给出 WARN）。
输出：<dst>/annotations/ground_truth.csv（UTF-8 无 BOM）、<dst>/annotations/dataset_stats.json。
退出码：0 = 无 FAIL 检查项；1 = 存在 FAIL 检查项；2 = 参数/路径错误。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import struct
import sys
import time
import zipfile
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = Path(r"D:\workbuddyhuancun\车牌识别\dataset")
DEFAULT_DST = REPO_ROOT / "dataset"

VEHICLE_TYPE = "车辆照片"
PLATE_TYPE = "车牌照片"
SPLIT_DEV = "开发测试"
SPLIT_TEST = "独立测试"
SPLIT_BLIND = "最终盲测"

QUOTA_VEHICLES = OrderedDict([("C1", 50), ("C2", 50), ("C3", 40), ("C4", 40), ("C5", 40), ("C6", 30), ("C7", 50)])
QUOTA_PLATES = OrderedDict([("P1", 30), ("P2", 20), ("P3", 20), ("P4", 20), ("P5", 10)])

EXPECTED_COUNTS = {
    "vehicles_dev": 210, "vehicles_test": 90, "plates_dev": 70, "plates_blind": 30,
    "vehicles_total": 300, "plates_total": 100, "total": 400,
    "ccpd_vehicles": 190, "ccpd_plates": 60,
    "amvd_vehicles": 31, "amvd_plates": 20,
    "hk_vehicles": 8, "hk_plates": 8,
    "macau_vehicles": 14, "macau_plates": 12,
    "adverse_vehicles": 39, "dawn_vehicles": 18,
}

# CCPD 车牌字符编码表（与 yolov11-lprnet-ccpd/LPRnet/src/utils/generate_labels.py 一致）
PROVINCE = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣", "鲁",
            "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "西", "陕", "甘", "青", "宁", "新"]
ALPHA = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")  # 24 字母（无 I/O）+ 10 数字，共 34 个

MANIFEST_COLUMNS = ["id", "type", "filename", "rel_path", "split", "side", "cat_code", "cat_name", "sub_name",
                    "source", "source_name", "source_detail", "group_id", "plate_text", "plate_bbox",
                    "width", "height", "note"]

# ground_truth.csv 列顺序（前 31 列是 lead 建议字段 + 少量扩展；最后 2 列是与 manifest 对齐的兼容别名）
GT_COLUMNS = [
    "id", "type", "filename", "rel_path", "split", "side", "eval_split",
    "cat_code", "cat_name", "sub_name", "source", "source_name", "group_id",
    "plate_text_raw", "plate_text_norm", "plate_text_alt",
    "label_level", "label_basis", "label_scope", "gt_caveat",
    "has_bbox", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "bbox_space", "bbox_check", "bbox_corners",
    "width", "height", "note",
    "plate_text", "bbox",
]

# 人工辨读但需注意的样本（见 README 已知局限）
NIGHT_IDS = {"v138", "v140", "p061", "p062"}
CAVEATS = {
    "v138": "night_dashcam;low_confidence_manual;paired_plate=p061",
    "v140": "night_dashcam;low_confidence_manual;paired_plate=p062",
    "p061": "night_blur_overlay;low_confidence_manual;paired_vehicle=v138",
    "p062": "night_dashcam;low_confidence_manual;dual_plate_secondary=ZM6134;paired_vehicle=v140",
    "p068": "low_res_75x23;self_defined_plate",
    # 2026-12-22 人工复核：AMVD 外国车辆集混入中国绿牌车（图为中国绿牌「闽A·D00008」，参考文本 BA-D0000 为误读）。
    # 保留 weak / foreign_reference（不计准确率分母），仅加 caveat 供报告解释 C7 的 success 归因。
    "v260": "foreign_class_mislabeled_cn_green;true_text=闽AD00008;manual_recheck",
}

# 2026-12-24 人工复核：逐张放大对照原图后更正的参考文本（原值均为字符级误读）。
# 键 = id，值 = (plate_text_raw 更正后, plate_text_norm 更正后)。
TEXT_CORRECTIONS = {
    "v251": ("MH01AV8866", "MH01AV8866"),   # 原 MH01AY8866：第 6 位为 V
    "v256": ("DL1N4268", "DL1N4268"),       # 原 DL1N4266：末位为 8
    "v260": ("闽A·D00008", "闽AD00008"),     # 原 BA-D0000：实为中国绿牌 闽A·D00008
    "v265": ("KA02A6579", "KA02A6579"),     # 原 KA02A6578：末位为 9
    "p063": ("GT 8335", "GT8335"),          # 原 GJ 8335：第 2 位为 T
    "p087": ("MMN 306", "MMN306"),          # 原 MNN4306：实为 MMN 306（小字 03/16 为附加标贴）
}

# 无有效车牌文本（看不清 / 无号牌 / 非目标车牌）统一记为「无效」。
INVALID_TEXT = "无效"

GENERATED_DIR = "annotations"  # dst 下由本脚本生成的目录，不计入“副本额外文件”
XLSX_SHEETS = ["总览", "车辆照片清单", "车牌照片清单", "配额与划分", "来源与分组", "说明与局限"]

CHECKS = []  # [{name, status: PASS|WARN|FAIL, detail}]


def check(name, ok, detail="", warn=False):
    """记录一条校验结果；ok=False 且 warn=True 时为 WARN，否则 FAIL。"""
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    CHECKS.append({"name": name, "status": status, "detail": str(detail)})
    return ok


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def sha256_file(path, bufsize=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(bufsize)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def walk_rel_files(root):
    """返回 {相对路径(posix): 字节数}，只含普通文件。"""
    root = Path(root)
    out = {}
    for dirpath, _dirnames, filenames in os_walk_sorted(root):
        for fn in filenames:
            p = Path(dirpath) / fn
            rel = p.relative_to(root).as_posix()
            out[rel] = p.stat().st_size
    return out


def os_walk_sorted(root):
    """确定性的 os.walk（排序目录与文件名），便于稳定输出。"""
    import os
    for dirpath, dirnames, filenames in os.walk(str(root)):
        dirnames.sort()
        filenames.sort()
        yield dirpath, dirnames, filenames


def median_int(vals):
    if not vals:
        return None
    m = statistics.median(vals)
    return int(m) if float(m).is_integer() else round(float(m), 1)


def dims_summary(widths, heights):
    if not widths:
        return {"n": 0}
    return {
        "n": len(widths),
        "w": {"min": min(widths), "median": median_int(widths), "max": max(widths)},
        "h": {"min": min(heights), "median": median_int(heights), "max": max(heights)},
    }


def parse_image_dims_stdlib(data):
    """纯标准库解析 JPEG/PNG 文件头，返回 (format, width, height)；不可解析的宽高为 None。"""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        if len(data) >= 24 and data[12:16] == b"IHDR":
            w, h = struct.unpack(">II", data[16:24])
            return "PNG", w, h
        return "PNG", None, None
    if data[:2] == b"\xff\xd8":
        i, n = 2, len(data)
        while i + 4 <= n:
            if data[i] != 0xFF:
                i += 1
                continue
            while i < n and data[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = data[i]
            i += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if i + 2 > n:
                break
            seglen = struct.unpack(">H", data[i:i + 2])[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if i + 7 <= n:
                    h, w = struct.unpack(">HH", data[i + 3:i + 7])
                    return "JPEG", w, h
                return "JPEG", None, None
            if seglen < 2:
                break
            i += seglen
        return "JPEG", None, None
    return "UNKNOWN", None, None


def read_image_info(path):
    """完整解码（有 Pillow 时）或仅解析文件头（无 Pillow 时）。

    返回 {"format","width","height","fully_decoded","error"}；读取失败时 width/height 为 None。
    """
    try:
        from PIL import Image  # type: ignore
    except Exception:
        Image = None
    if Image is not None:
        try:
            with Image.open(str(path)) as im:
                fmt = im.format or "UNKNOWN"
                im.load()  # 完整解码，可发现截断/损坏
                w, h = im.size
                return {"format": fmt, "width": int(w), "height": int(h), "fully_decoded": True, "error": None}
        except Exception as exc:  # noqa: BLE001
            return {"format": None, "width": None, "height": None, "fully_decoded": False, "error": "%s: %s" % (type(exc).__name__, exc)}
    try:
        data = Path(path).read_bytes()
        fmt, w, h = parse_image_dims_stdlib(data)
        return {"format": fmt, "width": w, "height": h, "fully_decoded": False, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"format": None, "width": None, "height": None, "fully_decoded": False, "error": "%s: %s" % (type(exc).__name__, exc)}


# --------------------------------------------------------------------------- #
# 清单 / 划分 / CCPD 解码
# --------------------------------------------------------------------------- #
def load_manifest_csv(path):
    with open(str(path), "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = [dict(r) for r in reader]
        fieldnames = list(reader.fieldnames or [])
    return rows, fieldnames


def load_manifest_json(path):
    with open(str(path), "r", encoding="utf-8") as f:
        return json.load(f)


def decode_ccpd(source_detail):
    """从 CCPD 原始文件名解码车牌号；返回 (text, code, parts)。

    source_detail 形如：
      <面积>-<倾斜>_<倾斜>-<bbox x1,y1_x2,y2>-<四角点>-<7或8个字符索引>-<亮度>-<模糊度>_<原始文件名>
    注意总段数为 7（模糊度与原始文件名用 '_' 相连），字符索引段位于 parts[4]。
    """
    base = source_detail[:-4] if source_detail.lower().endswith(".jpg") else source_detail
    parts = base.split("-")
    if len(parts) < 7:
        return None, None, parts
    for p in reversed(parts):
        sub = p.split("_")
        if len(sub) in (7, 8) and all(x.isdigit() for x in sub):
            code = [int(x) for x in sub]
            if 0 <= code[0] < len(PROVINCE) and all(0 <= c < len(ALPHA) for c in code[1:]):
                return PROVINCE[code[0]] + "".join(ALPHA[c] for c in code[1:]), code, parts
    return None, None, parts


def parse_ccpd_geometry(source_detail):
    """解析 CCPD 文件名中的 bbox（段 2）、四角点（段 3）、字符索引（段 4）、模糊度。"""
    base = source_detail[:-4] if source_detail.lower().endswith(".jpg") else source_detail
    parts = base.split("-")
    bpts = [tuple(int(v) for v in q.split(",")) for q in parts[2].split("_")]
    cpts = [tuple(int(v) for v in q.split(",")) for q in parts[3].split("_")]
    bbox = [bpts[0][0], bpts[0][1], bpts[1][0], bpts[1][1]]
    return bbox, cpts, parts[4], parts[6]


def parse_plate_bbox(raw):
    raw = (raw or "").strip()
    if not raw:
        return None
    vals = [int(x) for x in raw.split(",")]
    if len(vals) != 4:
        raise ValueError("plate_bbox 不是 4 个整数: %r" % raw)
    return vals


def normalize_text(raw):
    """规范化文本：转大写、去空格与连字符；若含括号，括号内为副牌（alt），主牌为括号前部分。

    - 'MP-26-22' -> ('MP2622', '')
    - 'GJ 8335'  -> ('GJ8335', '')
    - 'MP-86-57 (ZM 6134)' -> ('MP8657', 'ZM6134')
    """
    t = (raw or "").strip().upper()
    alt = ""
    if "(" in t:
        prim, rest = t.split("(", 1)
        alt = rest.split(")", 1)[0]
    else:
        prim = t
    norm = re.sub(r"[\s\-]", "", prim)
    alt = re.sub(r"[\s\-]", "", alt)
    return norm, alt


def extract_ref_text(note):
    """从备注提取 AMVD 参考文本：'人工辨读车牌约 XXXX（已按车辆去重）' -> 'XXXX'。"""
    m = re.search(r"人工辨读车牌约\s*([^（(；;]+)", note or "")
    return m.group(1).strip() if m else None


# --------------------------------------------------------------------------- #
# 复制与副本校验
# --------------------------------------------------------------------------- #
def copy_dataset(src, dst, mode):
    """复制数据集（只读 src -> dst）。mode: auto | always | skip。返回 (copied, skipped)。"""
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise SystemExit("错误：--src 与 --dst 指向同一目录，拒绝写入只读源数据集。")
    if mode == "skip":
        return [], []
    copied, skipped = [], []
    for rel, size in sorted(walk_rel_files(src).items()):
        sp, dp = src / rel, dst / rel
        if mode == "auto" and dp.exists() and dp.stat().st_size == size:
            skipped.append(rel)
            continue
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(sp), str(dp))
        copied.append(rel)
    return copied, skipped


def verify_copy(src, dst, mode):
    """校验 src 的每个文件在 dst 中存在且 SHA-256 相同；auto 模式下自动修复缺失/不一致文件。"""
    src, dst = Path(src), Path(dst)
    info = {"src_file_count": 0, "src_total_bytes": 0, "missing_in_dst": [], "size_mismatch": [],
            "hash_mismatch": [], "repaired": [], "extra_dst_files": [], "dst_generated_files": [],
            "hash_pairs": 0, "duplicate_groups": []}
    if not src.exists():
        info["note"] = "源目录不存在，跳过源/副本比对（仅校验 dst 内部一致性）"
        return info
    src_files = walk_rel_files(src)
    info["src_file_count"] = len(src_files)
    info["src_total_bytes"] = sum(src_files.values())
    repair = mode == "auto"
    hashes = {}
    for rel, size in sorted(src_files.items()):
        sp, dp = src / rel, dst / rel
        if not dp.exists():
            info["missing_in_dst"].append(rel)
            if repair:
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(sp), str(dp))
                info["repaired"].append(rel)
        elif dp.stat().st_size != size:
            info["size_mismatch"].append({"rel": rel, "src": size, "dst": dp.stat().st_size})
            if repair:
                shutil.copy2(str(sp), str(dp))
                info["repaired"].append(rel)
        if dp.exists():
            sh_s, sh_d = sha256_file(sp), sha256_file(dp)
            info["hash_pairs"] += 1
            if sh_s != sh_d:
                info["hash_mismatch"].append({"rel": rel, "src": sh_s, "dst": sh_d})
                if repair:
                    shutil.copy2(str(sp), str(dp))
                    info["repaired"].append(rel)
                    if sha256_file(dp) == sh_s:
                        info["hash_mismatch"][-1]["repaired"] = True
            hashes.setdefault(sh_s, []).append(rel)
    # dst 中不属于 src 的文件：annotations/ 视为生成物；其他列入 extra
    dst_files = walk_rel_files(dst)
    for rel in sorted(dst_files):
        if rel not in src_files:
            if rel.startswith(GENERATED_DIR + "/"):
                info["dst_generated_files"].append(rel)
            else:
                info["extra_dst_files"].append(rel)
    info["duplicate_groups"] = [sorted(v) for v in hashes.values() if len(v) > 1]
    return info


# --------------------------------------------------------------------------- #
# 清点与校验
# --------------------------------------------------------------------------- #
def build_blocks(rows):
    """按 type / side / split / cat / source / group 预先分组。"""
    by_id = {r["id"]: r for r in rows}
    veh = [r for r in rows if r["type"] == VEHICLE_TYPE]
    pl = [r for r in rows if r["type"] == PLATE_TYPE]
    return by_id, veh, pl


def validate_manifest(rows, fieldnames, jdata):
    out = {"csv_rows": len(rows), "json_rows": len(jdata) if isinstance(jdata, list) else None,
           "columns_ok": fieldnames == MANIFEST_COLUMNS,
           "fieldnames": fieldnames,
           "json_csv_diffs": [], "json_keys_ok": None, "id_order_same": None,
           "dup_ids": [], "rel_path_mismatch": [], "missing_files": [], "unknown_type": [],
           "unknown_side": [], "split_side_mismatch": [], "ids_sorted": None}
    ids = [r["id"] for r in rows]
    out["dup_ids"] = [k for k, v in Counter(ids).items() if v > 1]
    out["ids_sorted"] = ids == sorted(ids, key=lambda s: (0 if s[:1] == "v" else 1, int(s[1:]) if s[1:].isdigit() else 0))
    out["expected_order_ok"] = ids == ["v%03d" % i for i in range(1, 301)] + ["p%03d" % i for i in range(1, 101)]
    # rel_path / filename 规则：
    #   车辆：vehicles/<side>/<fn>（dev|test）
    #   车牌：plates/<dir>/<fn>，其中最终盲测行 side=='test' 但目录是 plates/blind（以 manifest.rel_path 为准）
    for r in rows:
        typ, side, fn = r["type"], r["side"], r["filename"]
        if typ == VEHICLE_TYPE:
            d = side
        elif typ == PLATE_TYPE:
            d = "blind" if r["split"] == SPLIT_BLIND else side
        else:
            d = "?"
        sub = "vehicles" if typ == VEHICLE_TYPE else ("plates" if typ == PLATE_TYPE else "?")
        exp = "%s/%s/%s" % (sub, d, fn)
        if r["rel_path"] != exp:
            out["rel_path_mismatch"].append({"id": r["id"], "rel_path": r["rel_path"], "expected": exp})
        if not fn.startswith(r["id"] + "_"):
            out["rel_path_mismatch"].append({"id": r["id"], "filename": fn, "reason": "filename 未以 id_ 开头"})
    # 枚举值
    for r in rows:
        if r["type"] not in (VEHICLE_TYPE, PLATE_TYPE):
            out["unknown_type"].append((r["id"], r["type"]))
        exp = "dev" if r["side"] == "dev" else ("test" if r["side"] == "test" else "?")
        if exp == "?":
            out["unknown_side"].append((r["id"], r["side"]))
        exp_split = SPLIT_DEV if r["side"] == "dev" else (SPLIT_BLIND if r["type"] == PLATE_TYPE else SPLIT_TEST)
        if exp != "?" and r["split"] != exp_split:
            out["split_side_mismatch"].append({"id": r["id"], "split": r["split"], "side": r["side"], "expected_split": exp_split})
    # json vs csv
    if isinstance(jdata, list):
        out["json_keys_ok"] = all(list(j.keys()) == MANIFEST_COLUMNS for j in jdata)
        out["id_order_same"] = [j.get("id") for j in jdata] == ids
        for a, b in zip(rows, jdata):
            for k in MANIFEST_COLUMNS:
                va, vb = a[k], b.get(k)
                if isinstance(vb, (int, float)):
                    va = str(va)
                if va != str(vb if vb is not None else ""):
                    out["json_csv_diffs"].append({"id": a["id"], "field": k, "csv": a[k], "json": vb})
    return out


def validate_splits(rows, splits):
    out = {"keys": {}, "details": {}, "mismatch": []}
    out["keys"] = {k: list(v.keys()) for k, v in splits.items()} if isinstance(splits, dict) else {}
    by_id, veh, pl = build_blocks(rows)
    expect = {
        "vehicles.dev": ([r["id"] for r in veh if r["side"] == "dev"], splits.get("vehicles", {}).get("dev", [])),
        "vehicles.test": ([r["id"] for r in veh if r["side"] == "test"], splits.get("vehicles", {}).get("test", [])),
        "plates.dev": ([r["id"] for r in pl if r["side"] == "dev"], splits.get("plates", {}).get("dev", [])),
        # 关键映射：manifest 中车牌最终盲测的 side == "test"、split == "最终盲测"，splits.json 键名为 "blind"
        "plates.blind": ([r["id"] for r in pl if r["side"] == "test" and r["split"] == SPLIT_BLIND],
                         splits.get("plates", {}).get("blind", [])),
    }
    for key, (exp, got) in expect.items():
        got = list(got)
        d = {"expected_n": len(exp), "actual_n": len(got), "set_equal": set(exp) == set(got),
             "dup": len(got) - len(set(got)), "missing": sorted(set(exp) - set(got)),
             "extra": sorted(set(got) - set(exp))}
        out["details"][key] = d
        if not (d["set_equal"] and d["dup"] == 0):
            out["mismatch"].append({"key": key, **{k: d[k] for k in ("expected_n", "actual_n", "missing", "extra")}})
    # 覆盖性：四组并集 == 全部 400，且两两不交
    all_ids = [r["id"] for r in rows]
    union = []
    for k in ("vehicles.dev", "vehicles.test", "plates.dev", "plates.blind"):
        exp, _ = expect[k]
        union.extend(exp)
    out["coverage_ok"] = sorted(union) == sorted(all_ids)
    out["coverage_n"] = len(union)
    return out


def validate_groups(rows):
    out = {"group_count": 0, "group_size_dist": {}, "cross_side_groups": [], "plate_text_cross_side": [],
           "plate_text_multi_rows": []}
    g2s = defaultdict(set)
    g2ids = defaultdict(list)
    for r in rows:
        g2s[r["group_id"]].add(r["side"])
        g2ids[r["group_id"]].append(r["id"])
    out["group_count"] = len(g2s)
    out["group_size_dist"] = {str(k): v for k, v in sorted(Counter(len(v) for v in g2ids.values()).items())}
    out["cross_side_groups"] = [{"group_id": g, "sides": sorted(s), "ids": g2ids[g]} for g, s in g2s.items() if len(s) > 1]
    t2s = defaultdict(set)
    for r in rows:
        if r["plate_text"].strip():
            p, _ = normalize_text(r["plate_text"])
            t2s[p].add(r["side"])
    out["plate_text_cross_side"] = [{"text": k, "sides": sorted(v)} for k, v in t2s.items() if len(v) > 1]
    multi = Counter(normalize_text(r["plate_text"])[0] for r in rows if r["plate_text"].strip())
    out["plate_text_multi_rows"] = [{"text": k, "count": v, "ids": [r["id"] for r in rows if r["plate_text"].strip() and normalize_text(r["plate_text"])[0] == k]} for k, v in multi.items() if v > 1]
    out["distinct_plate_texts"] = len(multi)
    return out


def validate_ccpd(rows):
    """CCPD：文件名解码 vs manifest.plate_text；bbox vs 源文件名；bbox vs 四角点。"""
    out = {"n": 0, "decode_match": 0, "decode_mismatch": [], "bbox_src_mismatch": [],
           "char_seg_len_mismatch": [], "parse_fail": [],
           "bbox_eq_corner_minmax": 0, "all_corners_inside_bbox": 0, "any_corner_outside_bbox": 0,
           "corner_out_of_image": 0, "corner_out_of_source_frame": 0, "max_abs_delta": {}, "per_sub": {}}
    ccpd = [r for r in rows if r["source"] == "CCPD"]
    out["n"] = len(ccpd)
    deltas_all = []
    per_sub = defaultdict(lambda: {"n": 0, "exact": 0, "all_corners_inside": 0, "any_outside": 0,
                                  "max_abs_delta": 0, "sum_abs_delta": 0})
    for r in ccpd:
        try:
            bbox, cpts, chars, _blur = parse_ccpd_geometry(r["source_detail"])
        except Exception as exc:  # noqa: BLE001
            out["parse_fail"].append({"id": r["id"], "error": str(exc)})
            continue
        txt, code, parts = decode_ccpd(r["source_detail"])
        if txt == r["plate_text"]:
            out["decode_match"] += 1
        else:
            out["decode_mismatch"].append({"id": r["id"], "manifest": r["plate_text"], "decoded": txt})
        if len(chars.split("_")) != len(r["plate_text"]):
            out["char_seg_len_mismatch"].append({"id": r["id"], "chars": chars, "text": r["plate_text"]})
        mb = parse_plate_bbox(r["plate_bbox"])
        if mb != bbox:
            out["bbox_src_mismatch"].append({"id": r["id"], "manifest": mb, "source_detail": bbox})
        xs = [c[0] for c in cpts]
        ys = [c[1] for c in cpts]
        mm = [min(xs), min(ys), max(xs), max(ys)]
        d = [mm[i] - bbox[i] for i in range(4)]
        deltas_all.append(d)
        exact = d == [0, 0, 0, 0]
        inside = all(bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3] for cx, cy in cpts)
        w, h = int(r["width"]), int(r["height"])
        # 注意：CCPD 四角点始终在“原始 720×1160 帧”坐标系。
        #  - 车辆图：原图即 720×1160 帧，角点应全部落在图内；
        #  - 车牌裁剪图（P1/P2/P5，1.20× 裁剪）：角点是原帧坐标，落在裁剪图外属正常设计，
        #    只要求落在原帧 720×1160 内。
        if r["type"] == VEHICLE_TYPE:
            if any(not (0 <= cx <= w and 0 <= cy <= h) for cx, cy in cpts):
                out["corner_out_of_image"] += 1
        else:
            if any(not (0 <= cx <= 720 and 0 <= cy <= 1160) for cx, cy in cpts):
                out["corner_out_of_source_frame"] += 1
        if exact:
            out["bbox_eq_corner_minmax"] += 1
        if inside:
            out["all_corners_inside_bbox"] += 1
        else:
            out["any_corner_outside_bbox"] += 1
        sub = r["sub_name"]
        ps = per_sub[sub]
        ps["n"] += 1
        ps["exact"] += int(exact)
        ps["all_corners_inside"] += int(inside)
        ps["any_outside"] += int(not inside)
        ps["max_abs_delta"] = max(ps["max_abs_delta"], max(abs(x) for x in d))
        ps["sum_abs_delta"] += sum(abs(x) for x in d)
    if deltas_all:
        for i, name in enumerate(["x1", "y1", "x2", "y2"]):
            vals = [abs(d[i]) for d in deltas_all]
            out["max_abs_delta"][name] = {"max": max(vals), "mean": round(statistics.mean(vals), 2),
                                          "median": median_int(vals)}
    out["per_sub"] = {k: dict(v, mean_abs_delta=round(v["sum_abs_delta"] / max(1, v["n"] * 4), 2)) for k, v in per_sub.items()}
    return out


def validate_bboxes(rows, by_id, dims_by_id):
    """bbox 越界/异常；车牌裁剪图与裁剪框倍率关系；生成每条样本的 bbox 元信息。"""
    meta = {}
    out = {"vehicles": {"with_bbox": 0, "invalid": [], "space_counts": {}, "by_cat": {}, "by_source": {},
                        "area": {}, "rel_width": {}},
           "plates": {"with_bbox": 0, "invalid": [], "by_cat": {}, "by_source": {}, "space_counts": {},
                      "check_counts": {}, "edge_clipped": [], "crop_ratio": {}},
           "space_counts": {}, "check_counts": {}}
    veh = [r for r in rows if r["type"] == VEHICLE_TYPE]
    pl = [r for r in rows if r["type"] == PLATE_TYPE]

    # 车辆：bbox 必须在本图内，x2>x1, y2>y1
    v_areas, v_relw = [], defaultdict(list)
    for r in veh:
        b = parse_plate_bbox(r["plate_bbox"])
        if b is None:
            meta[r["id"]] = {"has_bbox": 0, "bbox": None, "space": "", "check": "no_bbox", "corners": ""}
            continue
        out["vehicles"]["with_bbox"] += 1
        w, h = int(r["width"]), int(r["height"])
        ok = b[2] > b[0] and b[3] > b[1] and b[0] >= 0 and b[1] >= 0 and b[2] <= w and b[3] <= h
        if not ok:
            out["vehicles"]["invalid"].append({"id": r["id"], "cat": r["cat_code"], "bbox": b, "size": [w, h]})
        corners = ""
        if r["source"] == "CCPD":
            try:
                _bb, cpts, _ch, _bl = parse_ccpd_geometry(r["source_detail"])
                corners = ";".join("%d,%d" % (x, y) for x, y in cpts)
            except Exception:  # noqa: BLE001
                corners = ""
        meta[r["id"]] = {"has_bbox": 1, "bbox": b, "space": "image", "check": "ok" if ok else "bbox_oob",
                         "corners": corners}
        out["vehicles"]["space_counts"]["image"] = out["vehicles"]["space_counts"].get("image", 0) + 1
        ck = "ok" if ok else "bbox_oob"
        out["vehicles"]["by_cat"].setdefault(r["cat_code"], Counter())[ck] += 1
        out["vehicles"]["by_source"].setdefault(r["source"], Counter())[ck] += 1
        v_areas.append((b[2] - b[0]) * (b[3] - b[1]))
        v_relw[r["cat_code"]].append((b[2] - b[0]) / float(w))

    # 车牌：bbox 是“原图坐标系下的框”，需要按类别核对坐标范围 + 裁剪倍率
    crop_rows = {"P1": (0.10, (720, 1160)), "P2": (0.10, (720, 1160)), "P5": (0.10, (720, 1160)), "P4": (0.12, None)}
    for r in pl:
        raw = r["plate_bbox"]
        b = parse_plate_bbox(raw)
        w, h = int(r["width"]), int(r["height"])
        cat, sid = r["cat_code"], r["id"]
        if b is None:
            meta[sid] = {"has_bbox": 0, "bbox": None, "space": "", "check": "no_bbox", "corners": ""}
            continue
        out["plates"]["with_bbox"] += 1
        check = "ok"
        space = ""
        bw, bh = b[2] - b[0], b[3] - b[1]
        if cat == "P3":
            space = "crop_rect"
            # P3：bbox 即裁剪框，裁剪图尺寸应与 bbox 完全相等；且 bbox 应落在配对车辆原图范围内
            pair = None
            for v in veh:
                if v["group_id"] == r["group_id"]:
                    pair = v
                    break
            if (bw, bh) != (w, h):
                check = "crop_rect_mismatch"
            if pair is not None:
                ow, oh = int(pair["width"]), int(pair["height"])
                if not (0 <= b[0] < b[2] <= ow and 0 <= b[1] < b[3] <= oh):
                    check = "bbox_oob"
        else:
            frac, fixed_orig = crop_rows[cat]
            ow, oh = fixed_orig if fixed_orig else (None, None)
            if ow is None:
                m = re.search(r"原图\s*(\d+)x(\d+)", r["note"] or "")
                ow, oh = (int(m.group(1)), int(m.group(2))) if m else (None, None)
            space = "source_frame_crop_1.24x" if cat == "P4" else "source_frame_crop_1.20x"
            if ow is None:
                check = "cannot_verify_orig"
            else:
                if not (0 <= b[0] < b[2] <= ow and 0 <= b[1] < b[3] <= oh):
                    check = "bbox_oob"
                rw, rh = w / float(bw), h / float(bh)
                ratio = (rw, rh)
                out["plates"]["crop_ratio"].setdefault(cat, []).append({"id": sid, "w_ratio": round(rw, 3), "h_ratio": round(rh, 3)})
                if cat == "P4":
                    # 名义 1.24×；若某边被原图边界截断，则对应比例会明显小于 1.20
                    if rw < 1.20 or rh < 1.20:
                        check = "ok_edge_clipped"
                        out["plates"]["edge_clipped"].append(sid)
                    elif not (1.20 <= rw <= 1.28 and 1.20 <= rh <= 1.28):
                        check = "crop_ratio_mismatch"
                else:
                    if not (1.17 <= rw <= 1.23 and 1.17 <= rh <= 1.23):
                        check = "crop_ratio_mismatch"
        meta[sid] = {"has_bbox": 1, "bbox": b, "space": space, "check": check, "corners": ""}
        out["plates"]["space_counts"][space] = out["plates"]["space_counts"].get(space, 0) + 1
        out["plates"]["check_counts"][check] = out["plates"]["check_counts"].get(check, 0) + 1
        out["plates"]["by_cat"].setdefault(cat, Counter())[check] += 1
        out["plates"]["by_source"].setdefault(r["source"], Counter())[check] += 1
        if check not in ("ok", "ok_edge_clipped"):
            out["plates"]["invalid"].append({"id": sid, "cat": cat, "bbox": b, "size": [w, h], "check": check})

    # 汇总
    for m in meta.values():
        if m["has_bbox"]:
            out["space_counts"][m["space"]] = out["space_counts"].get(m["space"], 0) + 1
            out["check_counts"][m["check"]] = out["check_counts"].get(m["check"], 0) + 1
    if v_areas:
        out["vehicles"]["area"] = {"min": min(v_areas), "median": median_int(v_areas), "max": max(v_areas)}
        out["vehicles"]["rel_width"] = {
            "min": round(min(min(v) for v in v_relw.values()), 3),
            "median": round(statistics.median([x for v in v_relw.values() for x in v]), 3),
            "max": round(max(max(v) for v in v_relw.values()), 3),
            "by_cat": {k: {"min": round(min(v), 3), "median": round(statistics.median(v), 3), "max": round(max(v), 3)} for k, v in v_relw.items()},
        }
    out["vehicles"]["by_cat"] = {k: dict(v) for k, v in out["vehicles"]["by_cat"].items()}
    out["vehicles"]["by_source"] = {k: dict(v) for k, v in out["vehicles"]["by_source"].items()}
    out["plates"]["by_cat"] = {k: dict(v) for k, v in out["plates"]["by_cat"].items()}
    out["plates"]["by_source"] = {k: dict(v) for k, v in out["plates"]["by_source"].items()}
    return out, meta


# --------------------------------------------------------------------------- #
# 标签 / 真值表
# --------------------------------------------------------------------------- #
def label_of(r, ref_text):
    """判定 label_level / label_basis / label_scope / plate_text_raw。

    规则（与 docs/dataset_analysis.md §4 一致）：
      reliable + mainland_truth : CCPD（文件名解码，已与 manifest.plate_text 逐条核对一致）
      reliable + hk_macau_truth : 香港/澳门人工辨读（manifest.plate_text 非空；香港车辆帧无文本，不在此列）
      weak     + foreign_reference : AMVD（manifest.plate_text 为空，仅备注“人工辨读车牌约 X”）
      none     + none : 无文本（adverse / DAWN / 香港车辆帧 / 澳门无文本车辆）
    """
    sid, src, typ = r["id"], r["source"], r["type"]
    text = r["plate_text"].strip()
    if src == "CCPD":
        return "reliable", "ccpd_filename_decode", "mainland_truth", text
    if src == "Macau" and text:
        basis = "manual_reading_macau_night" if sid in NIGHT_IDS else "manual_reading_macau"
        return "reliable", basis, "hk_macau_truth", text
    if src == "HK" and typ == PLATE_TYPE and text:
        basis = "manual_reading_hk_lowres" if sid == "p068" else "manual_reading_hk"
        return "reliable", basis, "hk_macau_truth", text
    if src == "AMVD" and ref_text:
        return "weak", "reference_text_amvd", "foreign_reference", ref_text
    return "none", "no_text", "none", ""


def build_ground_truth(rows, meta, dims_by_id):
    gt_rows = []
    issues = []
    for r in rows:
        sid = r["id"]
        ref_text = extract_ref_text(r["note"]) if r["source"] == "AMVD" else None
        level, basis, scope, raw = label_of(r, ref_text)
        norm, alt = normalize_text(raw)
        note = r["note"]
        plate_text = r["plate_text"]
        if sid in TEXT_CORRECTIONS:
            old_raw = raw
            raw, norm = TEXT_CORRECTIONS[sid]
            plate_text = raw
            note = (note + "；" if note else "") + "2026-12-24 人工放大复核更正：原参考文本「%s」→「%s」" % (old_raw, norm)
        if level == "none":
            raw = norm = INVALID_TEXT
            plate_text = INVALID_TEXT
            note = (note + "；" if note else "") + "无可读有效车牌文本，标注「%s」" % INVALID_TEXT
        if level == "reliable" and not norm:
            issues.append({"id": sid, "issue": "reliable 但 norm 为空"})
        if sid == "p062":
            if alt != "ZM6134":
                issues.append({"id": sid, "issue": "p062 副牌解析异常: %r" % alt})
        elif alt:
            issues.append({"id": sid, "issue": "意外副牌: %r" % alt})
        if r["source"] == "AMVD" and not ref_text:
            issues.append({"id": sid, "issue": "AMVD 备注未解析出参考文本"})
        m = meta[sid]
        b = m["bbox"]
        row = {
            "id": sid, "type": r["type"], "filename": r["filename"], "rel_path": r["rel_path"],
            "split": r["split"], "side": r["side"],
            "eval_split": "blind" if r["type"] == PLATE_TYPE and r["side"] == "test" else r["side"],
            "cat_code": r["cat_code"], "cat_name": r["cat_name"], "sub_name": r["sub_name"],
            "source": r["source"], "source_name": r["source_name"], "group_id": r["group_id"],
            "plate_text_raw": raw, "plate_text_norm": norm, "plate_text_alt": alt,
            "label_level": level, "label_basis": basis, "label_scope": scope,
            "gt_caveat": CAVEATS.get(sid, ""),
            "has_bbox": m["has_bbox"],
            "bbox_x1": b[0] if b else "", "bbox_y1": b[1] if b else "",
            "bbox_x2": b[2] if b else "", "bbox_y2": b[3] if b else "",
            "bbox_space": m["space"], "bbox_check": m["check"], "bbox_corners": m["corners"],
            "width": r["width"], "height": r["height"], "note": note,
            # 兼容别名：与 manifest 一致；经人工更正的行写更正后文本，无文本行写「无效」
            "plate_text": plate_text, "bbox": r["plate_bbox"],
        }
        gt_rows.append(row)
    return gt_rows, issues


def write_ground_truth(gt_rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in gt_rows:
            w.writerow(row)
    return sha256_file(path)


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def summarize_subset(gt_rows, ids):
    sel = [r for r in gt_rows if r["id"] in ids]
    d = Counter()
    for r in sel:
        d["n"] += 1
        d[r["type"]] += 1
        d["eval_split_" + r["eval_split"]] += 1
        d["level_" + r["label_level"]] += 1
        d["scope_" + r["label_scope"]] += 1
        if r["has_bbox"]:
            d["bbox"] += 1
            if r["bbox_space"] == "image":
                d["bbox_image"] += 1
        if r["label_scope"] == "mainland_truth":
            d["mainland_chars"] += len(r["plate_text_norm"])
    return {
        "n": len(sel),
        "vehicles": d.get(VEHICLE_TYPE, 0),
        "plates": d.get(PLATE_TYPE, 0),
        "dev": d.get("eval_split_dev", 0),
        "test": d.get("eval_split_test", 0),
        "blind": d.get("eval_split_blind", 0),
        "reliable": d.get("level_reliable", 0),
        "weak": d.get("level_weak", 0),
        "none": d.get("level_none", 0),
        "mainland_truth": d.get("scope_mainland_truth", 0),
        "hk_macau_truth": d.get("scope_hk_macau_truth", 0),
        "foreign_reference": d.get("scope_foreign_reference", 0),
        "mainland_chars": d.get("mainland_chars", 0),
        "bbox": d.get("bbox", 0),
        "bbox_image": d.get("bbox_image", 0),
        "bbox_all": d.get("bbox", 0),
    }


def build_subsets(gt_rows, by_id):
    ids_all = {r["id"] for r in gt_rows}
    veh = {r["id"] for r in gt_rows if r["type"] == VEHICLE_TYPE}
    pl = {r["id"] for r in gt_rows if r["type"] == PLATE_TYPE}
    dev = {r["id"] for r in gt_rows if r["eval_split"] == "dev"}
    test = {r["id"] for r in gt_rows if r["eval_split"] == "test"}
    blind = {r["id"] for r in gt_rows if r["eval_split"] == "blind"}
    rel = {r["id"] for r in gt_rows if r["label_level"] == "reliable"}
    weak = {r["id"] for r in gt_rows if r["label_level"] == "weak"}
    none = {r["id"] for r in gt_rows if r["label_level"] == "none"}
    mainland = {r["id"] for r in gt_rows if r["label_scope"] == "mainland_truth"}
    hkm = {r["id"] for r in gt_rows if r["label_scope"] == "hk_macau_truth"}
    foreign = {r["id"] for r in gt_rows if r["label_scope"] == "foreign_reference"}
    strict = {r["id"] for r in gt_rows if r["label_level"] == "reliable" and not r["gt_caveat"]}
    by_cat = defaultdict(set)
    for r in gt_rows:
        by_cat[r["cat_code"]].add(r["id"])

    def cat_ids(*cats):
        s = set()
        for c in cats:
            s |= by_cat[c]
        return s

    subsets = OrderedDict()
    subsets["all_400"] = summarize_subset(gt_rows, ids_all)
    subsets["vehicles_300"] = summarize_subset(gt_rows, veh)
    subsets["vehicles_dev_210"] = summarize_subset(gt_rows, veh & dev)
    subsets["vehicles_test_90"] = summarize_subset(gt_rows, veh & test)
    subsets["plates_100"] = summarize_subset(gt_rows, pl)
    subsets["plates_dev_70"] = summarize_subset(gt_rows, pl & dev)
    subsets["plates_blind_30"] = summarize_subset(gt_rows, pl & blind)
    subsets["dev_280"] = summarize_subset(gt_rows, dev)
    for c in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "P1", "P2", "P3", "P4", "P5"]:
        subsets["cat_" + c] = summarize_subset(gt_rows, by_cat[c])
    # 12 项实验对应子集（实验编号与 docs/architecture_contract.md §5 一致）
    subsets["exp01_C1_P1"] = summarize_subset(gt_rows, cat_ids("C1", "P1"))
    subsets["exp02_C3"] = summarize_subset(gt_rows, cat_ids("C3"))
    subsets["exp03_C4"] = summarize_subset(gt_rows, cat_ids("C4"))
    subsets["exp04_C2"] = summarize_subset(gt_rows, cat_ids("C2"))
    subsets["exp05_C5"] = summarize_subset(gt_rows, cat_ids("C5"))
    subsets["exp06_C6"] = summarize_subset(gt_rows, cat_ids("C6"))
    subsets["exp07_P2"] = summarize_subset(gt_rows, cat_ids("P2"))
    hk_macau_c7 = {r["id"] for r in gt_rows if r["cat_code"] == "C7" and r["source"] in ("HK", "Macau")}
    subsets["exp08_P3_C7_hk_macau"] = summarize_subset(gt_rows, cat_ids("P3") | hk_macau_c7)
    foreign_c7 = {r["id"] for r in gt_rows if r["cat_code"] == "C7" and r["source"] == "AMVD"}
    subsets["exp09_P4_C7_foreign"] = summarize_subset(gt_rows, cat_ids("P4") | foreign_c7)
    subsets["exp10_dev_mainland_truth"] = summarize_subset(gt_rows, dev & mainland)
    subsets["exp10_dev_weak"] = summarize_subset(gt_rows, dev & weak)
    subsets["exp10_dev_none"] = summarize_subset(gt_rows, dev & none)
    subsets["exp11_speed_dev_280"] = summarize_subset(gt_rows, dev)
    subsets["exp12_batch_all_400"] = summarize_subset(gt_rows, ids_all)
    # 评测切片
    subsets["mainland_truth"] = summarize_subset(gt_rows, mainland)
    subsets["mainland_dev"] = summarize_subset(gt_rows, mainland & dev)
    subsets["mainland_test"] = summarize_subset(gt_rows, mainland & test)
    subsets["mainland_blind"] = summarize_subset(gt_rows, mainland & blind)
    subsets["hk_macau_truth"] = summarize_subset(gt_rows, hkm)
    subsets["hk_macau_strict"] = summarize_subset(gt_rows, hkm & strict)
    subsets["foreign_reference"] = summarize_subset(gt_rows, foreign)
    subsets["strict_reliable"] = summarize_subset(gt_rows, strict)
    subsets["bbox_image_rows"] = summarize_subset(gt_rows, {r["id"] for r in gt_rows if r["bbox_space"] == "image"})
    return subsets


def build_stats(gt_rows, meta, rows):
    by_id, veh, pl = build_blocks(rows)
    stats = OrderedDict()

    # ---- 配额与划分 ----
    quota = {"vehicles": [], "plates": []}
    for cat, target in QUOTA_VEHICLES.items():
        rs = [r for r in veh if r["cat_code"] == cat]
        dev_n = sum(1 for r in rs if r["side"] == "dev")
        test_n = sum(1 for r in rs if r["side"] == "test")
        quota["vehicles"].append({"cat": cat, "name": rs[0]["cat_name"] if rs else "", "target": target,
                                  "dev": dev_n, "test": test_n, "actual": len(rs),
                                  "ok": len(rs) == target, "ok_split": (dev_n, test_n) == (target * 7 // 10, target - target * 7 // 10)})
    for cat, target in QUOTA_PLATES.items():
        rs = [r for r in pl if r["cat_code"] == cat]
        dev_n = sum(1 for r in rs if r["side"] == "dev")
        test_n = sum(1 for r in rs if r["side"] == "test")
        quota["plates"].append({"cat": cat, "name": rs[0]["cat_name"] if rs else "", "target": target,
                                "dev": dev_n, "test": test_n, "actual": len(rs),
                                "ok": len(rs) == target, "ok_split": (dev_n, test_n) == (target * 7 // 10, target - target * 7 // 10)})
    stats["quota"] = quota

    # ---- 交叉表 ----
    cross = {"vehicles": [], "plates": []}
    for typ, key in ((VEHICLE_TYPE, "vehicles"), (PLATE_TYPE, "plates")):
        g = defaultdict(lambda: {"dev": 0, "test": 0})
        order = []
        for r in rows:
            if r["type"] != typ:
                continue
            k = (r["cat_code"], r["cat_name"], r["sub_name"], r["source"])
            if k not in g:
                order.append(k)
            g[k]["dev" if r["side"] == "dev" else "test"] += 1
        for k in order:
            cross[key].append({"cat": k[0], "cat_name": k[1], "sub_name": k[2], "source": k[3],
                               "dev": g[k]["dev"], "test": g[k]["test"], "total": g[k]["dev"] + g[k]["test"]})
    stats["crosstab"] = cross

    src_counts = OrderedDict()
    for src in ["CCPD", "adverse", "DAWN", "HK", "Macau", "AMVD"]:
        rs = [r for r in rows if r["source"] == src]
        src_counts[src] = {"total": len(rs),
                           "vehicles": sum(1 for r in rs if r["type"] == VEHICLE_TYPE),
                           "plates": sum(1 for r in rs if r["type"] == PLATE_TYPE),
                           "dev": sum(1 for r in rs if r["side"] == "dev"),
                           "test": sum(1 for r in rs if r["side"] == "test"),
                           "name": rs[0]["source_name"] if rs else ""}
    stats["sources"] = src_counts

    split_counts = OrderedDict()
    for typ, side, sp in [(VEHICLE_TYPE, "dev", SPLIT_DEV), (VEHICLE_TYPE, "test", SPLIT_TEST),
                          (PLATE_TYPE, "dev", SPLIT_DEV), (PLATE_TYPE, "test", SPLIT_BLIND)]:
        split_counts["%s/%s" % ("vehicles" if typ == VEHICLE_TYPE else "plates", side)] = {
            "split": sp, "side": side, "n": sum(1 for r in rows if r["type"] == typ and r["side"] == side)}
    stats["split_side"] = split_counts

    # ---- 标签统计 ----
    def lab_counter(key):
        c = Counter(r[key] for r in gt_rows)
        return OrderedDict(sorted(c.items()))

    labels = {"by_level": lab_counter("label_level"), "by_scope": lab_counter("label_scope"),
              "by_basis": lab_counter("label_basis"), "by_level_type": {}, "by_scope_type": {},
              "by_type_eval_split": {}, "caveats": [], "strict_reliable": {}, "char_totals": {}}
    for typ in (VEHICLE_TYPE, PLATE_TYPE):
        sub = [r for r in gt_rows if r["type"] == typ]
        labels["by_level_type"][typ] = dict(sorted(Counter(r["label_level"] for r in sub).items()))
        labels["by_scope_type"][typ] = dict(sorted(Counter(r["label_scope"] for r in sub).items()))
    for typ in (VEHICLE_TYPE, PLATE_TYPE):
        key = "vehicles" if typ == VEHICLE_TYPE else "plates"
        labels["by_type_eval_split"][key] = {}
        for es in ["dev", "test", "blind"]:
            sub = [r for r in gt_rows if r["type"] == typ and r["eval_split"] == es]
            if not sub:
                continue
            labels["by_type_eval_split"][key][es] = {
                "n": len(sub), "reliable": sum(1 for r in sub if r["label_level"] == "reliable"),
                "weak": sum(1 for r in sub if r["label_level"] == "weak"),
                "none": sum(1 for r in sub if r["label_level"] == "none"),
                "mainland_truth": sum(1 for r in sub if r["label_scope"] == "mainland_truth"),
                "hk_macau_truth": sum(1 for r in sub if r["label_scope"] == "hk_macau_truth"),
                "foreign_reference": sum(1 for r in sub if r["label_scope"] == "foreign_reference"),
                "strict_reliable": sum(1 for r in sub if r["label_level"] == "reliable" and not r["gt_caveat"]),
            }
    labels["caveats"] = [{"id": r["id"], "type": r["type"], "cat": r["cat_code"], "source": r["source"],
                          "label_level": r["label_level"], "plate_text_raw": r["plate_text_raw"],
                          "plate_text_norm": r["plate_text_norm"], "gt_caveat": r["gt_caveat"]}
                         for r in gt_rows if r["gt_caveat"]]
    for scope in ["mainland_truth", "hk_macau_truth", "foreign_reference"]:
        for typ, key in ((VEHICLE_TYPE, "vehicles"), (PLATE_TYPE, "plates")):
            ls = [r for r in gt_rows if r["label_scope"] == scope and r["type"] == typ]
            st = [r for r in ls if not r["gt_caveat"]]
            labels["strict_reliable"][scope + "/" + key] = {
                "n": len(ls), "strict": len(st),
                "chars": sum(len(r["plate_text_norm"]) for r in ls),
                "strict_chars": sum(len(r["plate_text_norm"]) for r in st),
                "dev": sum(1 for r in ls if r["eval_split"] == "dev"),
                "test": sum(1 for r in ls if r["eval_split"] == "test"),
                "blind": sum(1 for r in ls if r["eval_split"] == "blind"),
                "dev_chars": sum(len(r["plate_text_norm"]) for r in ls if r["eval_split"] == "dev"),
                "test_chars": sum(len(r["plate_text_norm"]) for r in ls if r["eval_split"] == "test"),
                "blind_chars": sum(len(r["plate_text_norm"]) for r in ls if r["eval_split"] == "blind"),
            }
    labels["char_totals"] = {
        "mainland_truth": sum(len(r["plate_text_norm"]) for r in gt_rows if r["label_scope"] == "mainland_truth"),
        "hk_macau_truth": sum(len(r["plate_text_norm"]) for r in gt_rows if r["label_scope"] == "hk_macau_truth"),
        "foreign_reference": sum(len(r["plate_text_norm"]) for r in gt_rows if r["label_scope"] == "foreign_reference"),
    }
    stats["labels"] = labels

    # ---- 文本统计 ----
    ccpd = [r for r in rows if r["source"] == "CCPD"]
    prov = Counter(decode_ccpd(r["source_detail"])[0][0] for r in ccpd)
    norm_len = Counter()
    green = []
    for r in ccpd:
        txt, _code, _parts = decode_ccpd(r["source_detail"])
        norm, _ = normalize_text(txt)
        norm_len[len(norm)] += 1
        if len(norm) == 8:
            green.append({"id": r["id"], "type": r["type"], "cat": r["cat_code"], "text": norm})
    all_len = Counter()
    for r in gt_rows:
        if r["plate_text_norm"]:
            all_len[len(r["plate_text_norm"])] += 1
    refs = []
    for r in gt_rows:
        if r["label_scope"] == "foreign_reference":
            refs.append({"id": r["id"], "type": r["type"], "cat": r["cat_code"], "raw": r["plate_text_raw"],
                         "norm": r["plate_text_norm"]})
    stats["text"] = {
        "ccpd_province": dict(prov.most_common()),
        "ccpd_norm_len": dict(sorted(norm_len.items())),
        "green": {"total": len(green), "vehicles": sum(1 for g in green if g["type"] == VEHICLE_TYPE),
                  "plates": sum(1 for g in green if g["type"] == PLATE_TYPE), "rows": green},
        "norm_len_all": dict(sorted(all_len.items())),
        "foreign_refs": refs,
        "ref_text_count": len(refs),
        "dual_plate_rows": [{"id": r["id"], "raw": r["plate_text_raw"], "norm": r["plate_text_norm"], "alt": r["plate_text_alt"]}
                            for r in gt_rows if r["plate_text_alt"]],
        "hk_rows": [{"id": r["id"], "type": r["type"], "raw": r["plate_text_raw"], "norm": r["plate_text_norm"]}
                    for r in gt_rows if r["source"] == "HK" and r["plate_text_raw"]],
        "macau_rows": [{"id": r["id"], "type": r["type"], "raw": r["plate_text_raw"], "norm": r["plate_text_norm"]}
                       for r in gt_rows if r["source"] == "Macau" and r["plate_text_raw"]],
    }

    # ---- 尺寸 ----
    dims = {}
    for typ, key in ((VEHICLE_TYPE, "vehicles"), (PLATE_TYPE, "plates")):
        rs = [r for r in rows if r["type"] == typ]
        widths = [int(r["width"]) for r in rs]
        heights = [int(r["height"]) for r in rs]
        d = {"overall": dims_summary(widths, heights), "by_cat": {}, "by_source": {}, "by_sub": {}}
        for c in sorted(set(r["cat_code"] for r in rs)):
            sub = [r for r in rs if r["cat_code"] == c]
            d["by_cat"][c] = dims_summary([int(r["width"]) for r in sub], [int(r["height"]) for r in sub])
        for s in sorted(set(r["source"] for r in rs)):
            sub = [r for r in rs if r["source"] == s]
            d["by_source"][s] = dims_summary([int(r["width"]) for r in sub], [int(r["height"]) for r in sub])
        for s in sorted(set(r["sub_name"] for r in rs)):
            sub = [r for r in rs if r["sub_name"] == s]
            d["by_sub"][s] = dims_summary([int(r["width"]) for r in sub], [int(r["height"]) for r in sub])
        dims[key] = d
    small = [{"id": r["id"], "type": r["type"], "cat": r["cat_code"], "source": r["source"],
              "width": int(r["width"]), "height": int(r["height"])}
             for r in rows if int(r["width"]) < 100 or int(r["height"]) < 40]
    large = [{"id": r["id"], "type": r["type"], "cat": r["cat_code"], "source": r["source"],
              "width": int(r["width"]), "height": int(r["height"])}
             for r in rows if int(r["width"]) > 2000 or int(r["height"]) > 2000]
    dims["anomalies"] = {"small_w_lt100_or_h_lt40": small, "large_w_or_h_gt2000_count": len(large),
                         "large_rows": large}
    stats["dims"] = dims

    # ---- 子集摘要 ----
    stats["subsets"] = build_subsets(gt_rows, by_id)
    return stats


def check_xlsx(path, rows):
    """用 openpyxl（可选）逐格核对 数据集清单.xlsx 与 manifest；缺 openpyxl 时仅校验 zip。"""
    out = {"readable": False, "zip_ok": None, "sheets": [], "row_counts": {}, "checks": [], "mismatches": []}
    try:
        with zipfile.ZipFile(str(path)) as z:
            out["zip_ok"] = z.testzip() is None
    except Exception as exc:  # noqa: BLE001
        out["zip_ok"] = False
        out["error"] = str(exc)
        return out
    try:
        import openpyxl  # type: ignore
    except Exception as exc:  # noqa: BLE001
        out["note"] = "openpyxl 不可用（%s），仅校验 zip 完整性" % type(exc).__name__
        return out
    try:
        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
        return out
    out["readable"] = True
    out["sheets"] = list(wb.sheetnames)
    sheet_data = {}
    for name in wb.sheetnames:
        ws = wb[name]
        sheet_data[name] = [list(r) for r in ws.iter_rows(values_only=True)]

    def s(v):
        return "" if v is None else str(v).strip()

    # 1) 清单表逐行核对
    by_id = {r["id"]: r for r in rows}
    col_map = {
        "车辆照片清单": {"filename": "文件名", "split": "划分", "cat_code": "类别代码", "source": "来源",
                     "group_id": "来源组ID", "plate_text": "车牌号(已知)", "plate_bbox": "车牌框(x1,y1,x2,y2)",
                     "width": "宽", "height": "高", "note": "备注"},
        "车牌照片清单": {"filename": "文件名", "split": "划分", "cat_code": "类别代码", "source": "来源",
                     "group_id": "来源组ID", "plate_text": "车牌号(已知)", "plate_bbox": "车牌框/裁剪框",
                     "width": "宽", "height": "高", "note": "备注"},
    }
    for sheet, cmap in col_map.items():
        data = sheet_data.get(sheet)
        if data is None:
            out["checks"].append({"name": "xlsx:%s 存在" % sheet, "ok": False, "detail": "缺少工作表"})
            continue
        hidx = None
        for i, row in enumerate(data):
            if row and s(row[0]) == "编号":
                hidx = i
                break
        if hidx is None:
            out["checks"].append({"name": "xlsx:%s 表头" % sheet, "ok": False, "detail": "未找到 '编号' 表头"})
            continue
        header = [s(x) for x in data[hidx]]
        idx = {s(v): i for i, v in enumerate(header) if s(v)}
        body = [row for row in data[hidx + 1:] if row and s(row[0])]
        out["row_counts"][sheet] = len(body)
        mism = []
        seen = set()
        for row in body:
            rid = s(row[0])
            seen.add(rid)
            exp = by_id.get(rid)
            if exp is None:
                mism.append({"id": rid, "field": "id", "xlsx": "多余行", "manifest": None})
                continue
            for field, colname in cmap.items():
                if colname not in idx:
                    mism.append({"id": rid, "field": field, "xlsx": "缺列:" + colname, "manifest": exp[field]})
                    continue
                got = s(row[idx[colname]]) if idx[colname] < len(row) else ""
                want = s(exp[field])
                if got != want:
                    mism.append({"id": rid, "field": field, "xlsx": got, "manifest": want})
        missing_ids = sorted(set(by_id) - seen & {rid for rid, rr in by_id.items() if (rr["type"] == VEHICLE_TYPE) == (sheet == "车辆照片清单")})
        out["checks"].append({"name": "xlsx:%s 行数=%d" % (sheet, len(body)), "ok": len(body) == (300 if sheet == "车辆照片清单" else 100),
                              "detail": "行数 %d" % len(body)})
        out["checks"].append({"name": "xlsx:%s 逐字段与 manifest 一致" % sheet, "ok": len(mism) == 0 and not missing_ids,
                              "detail": "mismatch=%d missing_ids=%d" % (len(mism), len(missing_ids))})
        out["mismatches"].extend(mism[:50])
        if missing_ids:
            out["mismatches"].append({"id": ",".join(missing_ids[:10]), "field": "missing", "xlsx": None, "manifest": None})

    # 2) 配额与划分表核对
    qdata = sheet_data.get("配额与划分")
    q_ok, q_detail = True, []
    if qdata is None:
        q_ok = False
        q_detail.append("缺少工作表")
    else:
        found = {}
        for row in qdata:
            if not row or s(row[0]) not in list(QUOTA_VEHICLES) + list(QUOTA_PLATES):
                continue
            cat = s(row[0])
            try:
                target, dev_n, test_n, total_n = int(row[2]), int(row[3]), int(row[4]), int(row[5])
                mark = s(row[6]) if len(row) > 6 else ""
            except Exception:  # noqa: BLE001
                q_ok = False
                q_detail.append("%s 行解析失败" % cat)
                continue
            src = [r for r in rows if r["cat_code"] == cat]
            exp_dev = sum(1 for r in src if r["side"] == "dev")
            exp_test = sum(1 for r in src if r["side"] == "test")
            exp_target = (QUOTA_VEHICLES if cat.startswith("C") else QUOTA_PLATES)[cat]
            found[cat] = True
            if (target, dev_n, test_n, total_n, mark) != (exp_target, exp_dev, exp_test, exp_target, "OK"):
                q_ok = False
                q_detail.append("%s: 表内(%d,%d,%d,%d,%r) vs 期望(%d,%d,%d,%d,'OK')" % (cat, target, dev_n, test_n, total_n, mark, exp_target, exp_dev, exp_test, exp_target))
        missing = [c for c in list(QUOTA_VEHICLES) + list(QUOTA_PLATES) if c not in found]
        if missing:
            q_ok = False
            q_detail.append("缺行:" + ",".join(missing))
    out["checks"].append({"name": "xlsx:配额与划分 目标/实际/划分/校验列全部一致", "ok": q_ok,
                          "detail": "; ".join(q_detail) if q_detail else "17 行全部一致"})

    # 3) 总览关键行核对
    ov = sheet_data.get("总览")
    ov_ok, ov_detail = True, []
    if ov is None:
        ov_ok = False
        ov_detail.append("缺少工作表")
    else:
        want = {"目标总数": [300, 100, 400], "实际合计": [300, 100, 400],
                "开发测试集": [210, 70, 280], "独立测试 / 最终盲测": [90, 30, 120]}
        for row in ov:
            if row and s(row[0]) in want:
                got = [row[i] for i in range(1, 4)]
                if got != want[s(row[0])]:
                    ov_ok = False
                    ov_detail.append("%s: %r != %r" % (s(row[0]), got, want[s(row[0])]))
    out["checks"].append({"name": "xlsx:总览 数量行一致", "ok": ov_ok, "detail": "; ".join(ov_detail) if ov_detail else "4 行一致"})

    # 4) 来源构成核对（来源与分组表 + 总览）
    src_map = {"CCPD": "CCPD", "adverse_lpr": "adverse", "DAWN": "DAWN", "HK 视频": "HK",
               "Roboflow 澳门": "Macau", "andrewmvd": "AMVD"}
    sdata = sheet_data.get("来源与分组")
    s_ok, s_detail = True, []
    if sdata is None:
        s_ok = False
        s_detail.append("缺少工作表")
    else:
        found = set()
        for row in sdata:
            if not row or s(row[0]) not in src_map:
                continue
            src = src_map[s(row[0])]
            found.add(src)
            try:
                v_n, p_n = int(row[2]), int(row[3])
            except Exception:  # noqa: BLE001
                s_ok = False
                s_detail.append("%s 行解析失败" % src)
                continue
            exp_v = sum(1 for r in rows if r["source"] == src and r["type"] == VEHICLE_TYPE)
            exp_p = sum(1 for r in rows if r["source"] == src and r["type"] == PLATE_TYPE)
            if (v_n, p_n) != (exp_v, exp_p):
                s_ok = False
                s_detail.append("%s: 表内(%d,%d) vs 实际(%d,%d)" % (src, v_n, p_n, exp_v, exp_p))
        if found != set(src_map.values()):
            s_ok = False
            s_detail.append("来源行缺失:" + ",".join(sorted(set(src_map.values()) - found)))
    out["checks"].append({"name": "xlsx:来源与分组 来源计数一致", "ok": s_ok, "detail": "; ".join(s_detail) if s_detail else "6 个来源全部一致"})

    out["ok"] = all(c["ok"] for c in out["checks"])
    wb.close()
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description="数据集复制、校验、清点与真值表生成（task-2 可复现脚本）")
    ap.add_argument("--src", default=str(DEFAULT_SRC), help="只读源数据集目录（默认 %(default)s）")
    ap.add_argument("--dst", default=str(DEFAULT_DST), help="工作区目标目录（默认 %(default)s）")
    ap.add_argument("--copy", choices=["auto", "always", "skip"], default="auto",
                    help="auto=缺则补/不一致则修（默认）；always=全部重拷；skip=不复制，仅校验与生成标注")
    ap.add_argument("--gt-csv", default=None, help="真值表输出路径（默认 <dst>/annotations/ground_truth.csv）")
    ap.add_argument("--stats-json", default=None, help="统计 JSON 输出路径（默认 <dst>/annotations/dataset_stats.json）")
    ap.add_argument("--skip-image-decode", action="store_true", help="跳过图片解码与宽高实测（不推荐；宽高改用 manifest）")
    ap.add_argument("--skip-xlsx", action="store_true", help="跳过 xlsx 校验")
    args = ap.parse_args(argv)

    t0 = time.time()
    src = Path(args.src).expanduser().resolve() if args.src else DEFAULT_SRC
    dst = Path(args.dst).expanduser().resolve()
    gt_path = Path(args.gt_csv).expanduser().resolve() if args.gt_csv else dst / "annotations" / "ground_truth.csv"
    stats_path = Path(args.stats_json).expanduser().resolve() if args.stats_json else dst / "annotations" / "dataset_stats.json"
    if src == dst:
        print("错误：--src 与 --dst 不能相同。", file=sys.stderr)
        return 2
    if not dst.exists():
        if args.copy == "skip":
            print("错误：--dst 不存在且 --copy skip。", file=sys.stderr)
            return 2
        dst.mkdir(parents=True, exist_ok=True)
    if not src.exists() and args.copy != "skip":
        print("错误：源目录不存在：%s（如只需从已有副本重生成标注，请加 --copy skip --src 任意）" % src, file=sys.stderr)
        return 2

    print("=" * 78)
    print("prepare_dataset.py  src=%s" % src)
    print("                     dst=%s  copy=%s" % (dst, args.copy))
    print("=" * 78)

    # 1) 复制
    copied, skipped = copy_dataset(src, dst, args.copy)
    print("[1/7] 复制：copied=%d skipped_same_size=%d" % (len(copied), len(skipped)))

    # 2) 副本校验
    cp = verify_copy(src, dst, args.copy)
    print("[2/7] 副本校验：src_files=%d total_bytes=%d hash_pairs=%d missing=%d size_mismatch=%d hash_mismatch=%d repaired=%d extra=%d" % (
        cp["src_file_count"], cp["src_total_bytes"], cp["hash_pairs"], len(cp["missing_in_dst"]),
        len(cp["size_mismatch"]), len(cp["hash_mismatch"]), len(cp["repaired"]), len(cp["extra_dst_files"])))
    check("副本：源文件数=407" if cp["src_file_count"] else "副本：源文件数", cp["src_file_count"] in (0, 407), "src_file_count=%d" % cp["src_file_count"])
    check("副本：无缺失文件", not cp["missing_in_dst"], "%d 个：%s" % (len(cp["missing_in_dst"]), cp["missing_in_dst"][:5]))
    check("副本：无大小不一致", not cp["size_mismatch"], "%d 个" % len(cp["size_mismatch"]))
    check("副本：逐文件 SHA-256 一致", not cp["hash_mismatch"], "%d 对中 %d 个不一致" % (cp["hash_pairs"], len(cp["hash_mismatch"])))
    check("副本：无未预期额外文件", not cp["extra_dst_files"], "extra=%s" % cp["extra_dst_files"][:5])
    check("副本：无重复内容文件（不同路径同哈希）", not cp["duplicate_groups"], "duplicate_groups=%d" % len(cp["duplicate_groups"]))

    # 3) 清单读取与校验
    mpath = dst / "manifest.csv"
    jpath = dst / "manifest.json"
    spath = dst / "splits.json"
    rows, fieldnames = load_manifest_csv(mpath)
    jdata = load_manifest_json(jpath)
    splits = load_manifest_json(spath)
    by_id, veh, pl = build_blocks(rows)
    mcheck = validate_manifest(rows, fieldnames, jdata)
    print("[3/7] manifest：rows=%d json_rows=%s cols_ok=%s json_csv_diffs=%d" % (
        mcheck["csv_rows"], mcheck["json_rows"], mcheck["columns_ok"], len(mcheck["json_csv_diffs"])))
    check("manifest：CSV 400 行", mcheck["csv_rows"] == 400, "rows=%d" % mcheck["csv_rows"])
    check("manifest：CSV 列名与约定一致", mcheck["columns_ok"], ",".join(mcheck["fieldnames"]))
    check("manifest：JSON 与 CSV 逐字段一致", bool(mcheck["json_keys_ok"] and mcheck["id_order_same"] and not mcheck["json_csv_diffs"]),
          "keys_ok=%s order_same=%s diffs=%d" % (mcheck["json_keys_ok"], mcheck["id_order_same"], len(mcheck["json_csv_diffs"])))
    check("manifest：id 唯一且有序（v001–v300, p001–p100）",
          not mcheck["dup_ids"] and mcheck["ids_sorted"] and mcheck["expected_order_ok"],
          "dup=%s sorted=%s expected_order=%s" % (mcheck["dup_ids"], mcheck["ids_sorted"], mcheck["expected_order_ok"]))
    check("manifest：rel_path 与目录规则一致（车辆 vehicles/<side>/；车牌 plates/dev|blind/，盲测行 side=test 但目录为 plates/blind）",
          not mcheck["rel_path_mismatch"], "%d 处" % len(mcheck["rel_path_mismatch"]))
    check("manifest：type/side/split 枚举合法且互相一致", not (mcheck["unknown_type"] or mcheck["unknown_side"] or mcheck["split_side_mismatch"]),
          "unknown_type=%d unknown_side=%d split_side=%d" % (len(mcheck["unknown_type"]), len(mcheck["unknown_side"]), len(mcheck["split_side_mismatch"])))

    # 4) 图片解码与宽高
    measured = {}
    img_stats = {"count": 0, "readable": 0, "fully_decoded": 0, "formats": {}, "dim_mismatch": [], "errors": [], "method": None}
    if args.skip_image_decode:
        img_stats["method"] = "skipped"
        for r in rows:
            measured[r["id"]] = {"format": None, "width": int(r["width"]), "height": int(r["height"]),
                                 "fully_decoded": False, "error": None}
        check("图片：完整解码（已跳过）", True, "--skip-image-decode", warn=True)
    else:
        try:
            import PIL  # noqa: F401
            img_stats["method"] = "Pillow %s" % getattr(PIL, "__version__", "?")
        except Exception:  # noqa: BLE001
            img_stats["method"] = "stdlib-header-only"
        for r in rows:
            p = dst / r["rel_path"]
            info = read_image_info(p)
            measured[r["id"]] = info
            img_stats["count"] += 1
            if info["error"] is None and info["width"] is not None:
                img_stats["readable"] += 1
                if info["fully_decoded"]:
                    img_stats["fully_decoded"] += 1
                img_stats["formats"][info["format"]] = img_stats["formats"].get(info["format"], 0) + 1
                if (info["width"], info["height"]) != (int(r["width"]), int(r["height"])):
                    img_stats["dim_mismatch"].append({"id": r["id"], "manifest": [int(r["width"]), int(r["height"])],
                                                      "measured": [info["width"], info["height"]]})
            else:
                img_stats["errors"].append({"id": r["id"], "path": r["rel_path"], "error": info["error"]})
            # 若跳过/解析失败，GT 仍用 manifest 宽高；实测一致时用实测
    print("[4/7] 图片：%s，可读/可解析=%d/%d，完整解码=%d，格式=%s，宽高不一致=%d，错误=%d" % (
        img_stats["method"], img_stats["readable"], img_stats["count"], img_stats["fully_decoded"],
        img_stats["formats"], len(img_stats["dim_mismatch"]), len(img_stats["errors"])))
    check("图片：400 张全部可读且完整解码", img_stats["readable"] == 400 and img_stats["fully_decoded"] == 400,
          "readable=%d fully_decoded=%d method=%s" % (img_stats["readable"], img_stats["fully_decoded"], img_stats["method"]))
    check("图片：实测宽高与 manifest 一致", not img_stats["dim_mismatch"], "%d 处不一致" % len(img_stats["dim_mismatch"]))
    check("图片：全部为 JPEG（README 声称）", set(img_stats["formats"].keys()) == {"JPEG"}, "formats=%s" % img_stats["formats"])
    dims_by_id = {rid: (info["width"] if info["width"] else int(by_id[rid]["width"]),
                        info["height"] if info["height"] else int(by_id[rid]["height"])) for rid, info in measured.items()}
    # 用实测宽高回填 rows（一致时等价），保证 GT 的 width/height 是实测值
    for r in rows:
        w, h = dims_by_id[r["id"]]
        r["width"], r["height"] = str(w), str(h)

    # 5) splits / groups / CCPD / bbox
    schk = validate_splits(rows, splits)
    print("[5/7] splits：%s mismatch=%d coverage_ok=%s" % (
        {k: (v["actual_n"], v["set_equal"]) for k, v in schk["details"].items()}, len(schk["mismatch"]), schk["coverage_ok"]))
    check("splits：四组集合与 manifest 完全一致", not schk["mismatch"], "%s" % schk["mismatch"][:3])
    check("splits：四组并集=400 且两两不交", schk["coverage_ok"], "coverage_n=%d" % schk["coverage_n"])
    check("splits：plates.blind 对应 manifest 中 side=test / split=最终盲测 的 30 张",
          schk["details"]["plates.blind"]["set_equal"], "n=%d" % schk["details"]["plates.blind"]["actual_n"])

    gchk = validate_groups(rows)
    print("[5/7] groups：groups=%d size_dist=%s cross_side=%d plate_text_cross_side=%d" % (
        gchk["group_count"], gchk["group_size_dist"], len(gchk["cross_side_groups"]), len(gchk["plate_text_cross_side"])))
    check("分组：无来源组跨 dev/test（防泄漏）", not gchk["cross_side_groups"], "%d 组跨侧" % len(gchk["cross_side_groups"]))
    check("分组：同一车牌号不跨 dev/test", not gchk["plate_text_cross_side"], "%d 个跨侧" % len(gchk["plate_text_cross_side"]))
    check("分组：来源组数=373（360 单条 + 12 澳门车+牌 + 1 香港组 16 条）",
          gchk["group_count"] == 373 and gchk["group_size_dist"] == {"1": 360, "2": 12, "16": 1},
          "groups=%d dist=%s" % (gchk["group_count"], gchk["group_size_dist"]))

    cchk = validate_ccpd(rows)
    print("[5/7] CCPD：n=%d decode_match=%d mismatch=%d bbox_src_mismatch=%d exact=%d corners_inside=%d corners_outside=%d corner_oob_vehicle=%d corner_oob_plate_srcframe=%d" % (
        cchk["n"], cchk["decode_match"], len(cchk["decode_mismatch"]), len(cchk["bbox_src_mismatch"]),
        cchk["bbox_eq_corner_minmax"], cchk["all_corners_inside_bbox"], cchk["any_corner_outside_bbox"],
        cchk["corner_out_of_image"], cchk["corner_out_of_source_frame"]))
    check("CCPD：250 条文件名解码与 manifest.plate_text 完全一致",
          cchk["n"] == 250 and cchk["decode_match"] == 250 and not cchk["decode_mismatch"],
          "match=%d/%d mismatch=%s" % (cchk["decode_match"], cchk["n"], cchk["decode_mismatch"][:5]))
    check("CCPD：plate_bbox 与 source_detail 段 2 完全一致", not cchk["bbox_src_mismatch"], "%d 处" % len(cchk["bbox_src_mismatch"]))
    check("CCPD：字符索引段长度与 plate_text 字符数一致", not cchk["char_seg_len_mismatch"], "%d 处" % len(cchk["char_seg_len_mismatch"]))
    check("CCPD：车辆图四角点均落在 720×1160 图内（车牌裁剪图的角点属原帧坐标，落在裁剪图外属正常）",
          cchk["corner_out_of_image"] == 0 and cchk["corner_out_of_source_frame"] == 0,
          "vehicle_oob=%d plate_srcframe_oob=%d" % (cchk["corner_out_of_image"], cchk["corner_out_of_source_frame"]))

    bchk, meta = validate_bboxes(rows, by_id, dims_by_id)
    print("[5/7] bbox：vehicles with_bbox=%d invalid=%d；plates with_bbox=%d invalid=%d edge_clipped=%s；space=%s" % (
        bchk["vehicles"]["with_bbox"], len(bchk["vehicles"]["invalid"]), bchk["plates"]["with_bbox"],
        len(bchk["plates"]["invalid"]), bchk["plates"]["edge_clipped"], bchk["space_counts"]))
    check("bbox：车辆 bbox 全部在图像范围内且 x2>x1, y2>y1", not bchk["vehicles"]["invalid"],
          "with_bbox=%d invalid=%d" % (bchk["vehicles"]["with_bbox"], len(bchk["vehicles"]["invalid"])))
    check("bbox：车辆 bbox 数量=221（CCPD 190 + AMVD 31）", bchk["vehicles"]["with_bbox"] == 221, "n=%d" % bchk["vehicles"]["with_bbox"])
    check("bbox：车牌裁剪图 bbox 均有效（原图范围内；P3 裁剪框=裁剪尺寸；P1/P2/P5 1.20×；P4 1.24× 或贴边截断）",
          not bchk["plates"]["invalid"], "invalid=%d edge_clipped=%s" % (len(bchk["plates"]["invalid"]), bchk["plates"]["edge_clipped"]))
    check("bbox：车牌 bbox 数量=100（P1 30 + P2 20 + P3 20 + P4 20 + P5 10）", bchk["plates"]["with_bbox"] == 100, "n=%d" % bchk["plates"]["with_bbox"])

    # 6) 真值表
    gt_rows, gt_issues = build_ground_truth(rows, meta, dims_by_id)
    gt_sha = write_ground_truth(gt_rows, gt_path)
    print("[6/7] ground_truth.csv：rows=%d cols=%d sha256=%s issues=%d" % (len(gt_rows), len(GT_COLUMNS), gt_sha[:16], len(gt_issues)))
    check("GT：行数=400 且列数=%d" % len(GT_COLUMNS), len(gt_rows) == 400, "rows=%d" % len(gt_rows))
    check("GT：标签判定无异常（reliable 文本非空 / p062 副牌 / AMVD 参考文本可解析）", not gt_issues, "%s" % gt_issues[:5])
    # GT 内部一致性复核
    gt_bad = []
    for g in gt_rows:
        b = [g["bbox_x1"], g["bbox_y1"], g["bbox_x2"], g["bbox_y2"]]
        if g["has_bbox"]:
            if any(x == "" for x in b):
                gt_bad.append((g["id"], "has_bbox=1 但 bbox 坐标为空"))
            else:
                b = [int(x) for x in b]
                if not (b[2] > b[0] and b[3] > b[1]):
                    gt_bad.append((g["id"], "bbox 退化"))
        elif any(x != "" for x in b):
            gt_bad.append((g["id"], "has_bbox=0 但 bbox 坐标非空"))
        if g["label_level"] != "reliable" and g["label_scope"] == "mainland_truth":
            gt_bad.append((g["id"], "scope/level 不一致"))
        if g["label_level"] == "none" and not (
            g["plate_text_norm"] == INVALID_TEXT and g["plate_text_raw"] == INVALID_TEXT and g["plate_text"] == INVALID_TEXT
        ):
            gt_bad.append((g["id"], "none 行的文本应为「%s」" % INVALID_TEXT))
        # 与 manifest 一致（GT 的 plate_text / bbox 是 manifest 同名列 plate_text / plate_bbox 的兼容别名；
        # 人工复核更正的 6 行与无文本记「无效」的 none 行除外）
        mr = by_id[g["id"]]
        overridden = g["id"] in TEXT_CORRECTIONS or g["label_level"] == "none"
        for k in ("filename", "rel_path", "split", "side", "cat_code", "source", "plate_text", "note"):
            if overridden and k in ("plate_text", "note"):
                continue
            if g[k] != mr[k]:
                gt_bad.append((g["id"], "GT 字段 %s 与 manifest 不一致" % k))
        if g["bbox"] != mr["plate_bbox"]:
            gt_bad.append((g["id"], "GT 字段 bbox 与 manifest.plate_bbox 不一致"))
        if g["type"] == VEHICLE_TYPE and int(g["width"]) != int(mr["width"]):
            gt_bad.append((g["id"], "width 不一致"))
    check("GT：内部一致且与 manifest 对齐", not gt_bad, "%s" % gt_bad[:5])

    # 7) 统计 + xlsx + 预览
    stats = build_stats(gt_rows, meta, rows)
    stats["schema_version"] = SCHEMA_VERSION
    stats["generated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    stats["paths"] = {"repo_root": str(REPO_ROOT), "src": str(src), "dst": str(dst),
                      "gt_csv": str(gt_path), "stats_json": str(stats_path)}
    stats["args"] = {"copy": args.copy, "skip_image_decode": args.skip_image_decode, "skip_xlsx": args.skip_xlsx}
    stats["copy"] = cp
    stats["images"] = img_stats
    stats["manifest"] = mcheck
    stats["splits"] = schk
    stats["groups"] = gchk
    stats["ccpd"] = cchk
    stats["bbox"] = bchk
    previews = {}
    for name in ["preview_vehicles.jpg", "preview_plates.jpg"]:
        p = dst / name
        if p.exists():
            info = read_image_info(p)
            previews[name] = {"exists": True, "bytes": p.stat().st_size, "width": info["width"], "height": info["height"],
                              "format": info["format"], "error": info["error"]}
        else:
            previews[name] = {"exists": False}
    stats["previews"] = previews
    check("预览图：preview_vehicles.jpg / preview_plates.jpg 存在且可解码",
          all(v.get("exists") and v.get("error") is None and v.get("width") for v in previews.values()),
          "%s" % {k: (v.get("width"), v.get("height")) for k, v in previews.items()})

    if args.skip_xlsx:
        xchk = {"skipped": True, "ok": None}
        check("xlsx：数据集清单.xlsx 校验（已跳过）", True, "--skip-xlsx", warn=True)
    else:
        xpath = dst / "数据集清单.xlsx"
        if not xpath.exists():
            xchk = {"ok": False, "error": "文件不存在"}
            check("xlsx：数据集清单.xlsx 存在", False, "文件不存在")
        else:
            xchk = check_xlsx(xpath, rows)
            for c in xchk["checks"]:
                check("xlsx：" + c["name"].replace("xlsx:", ""), c["ok"], c["detail"])
            if xchk.get("note"):
                check("xlsx：openpyxl 可用（缺失时仅校验 zip）", False, xchk["note"], warn=True)
            print("[7/7] xlsx：readable=%s sheets=%s ok=%s row_counts=%s" % (
                xchk.get("readable"), xchk.get("sheets"), xchk.get("ok"), xchk.get("row_counts")))
    stats["xlsx"] = xchk

    # 汇总检查
    fails = [c for c in CHECKS if c["status"] == "FAIL"]
    warns = [c for c in CHECKS if c["status"] == "WARN"]
    stats["checks"] = CHECKS
    stats["summary"] = {"checks_total": len(CHECKS), "pass": sum(1 for c in CHECKS if c["status"] == "PASS"),
                        "warn": len(warns), "fail": len(fails)}
    stats["outputs"] = {"gt_csv": str(gt_path), "gt_rows": len(gt_rows), "gt_columns": GT_COLUMNS, "gt_sha256": gt_sha,
                        "stats_json": str(stats_path), "elapsed_sec": round(time.time() - t0, 2)}
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(stats_path), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("-" * 78)
    print("检查项：PASS=%d WARN=%d FAIL=%d（共 %d）" % (stats["summary"]["pass"], len(warns), len(fails), len(CHECKS)))
    for c in fails:
        print("  [FAIL] %s | %s" % (c["name"], c["detail"]))
    for c in warns:
        print("  [WARN] %s | %s" % (c["name"], c["detail"]))
    print("标签统计：label_level=%s  label_scope=%s" % (stats["labels"]["by_level"], stats["labels"]["by_scope"]))
    print("输出：%s" % gt_path)
    print("      %s" % stats_path)
    print("耗时：%.2fs" % (time.time() - t0))
    print("=" * 78)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
