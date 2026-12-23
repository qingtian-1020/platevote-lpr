"""Round-3 read-only audit of dataset, baseline predictions and correction feasibility.

Writes only under experiments/round3_audit/. Does not modify production code,
model weights, thresholds, test90 data, or original prediction files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.plate_region import (  # noqa: E402
    classify_region,
    evaluate_auto_region,
    normalize_text,
    repair_overlong_mainland_text,
    validate_region_format,
)

OUT = Path(__file__).resolve().parent
GT_PATH = ROOT / "dataset" / "annotations" / "ground_truth.csv"
DEV_PRED_PATH = ROOT / "tools" / "tmp" / "dev210_round2.json"
TEST_PRED_PATH = ROOT / "tools" / "tmp" / "test90_round2.json"

ALL_REGIONS = ["mainland", "hongkong", "macau", "foreign", "unknown"]


def norm_text(t):
    return "".join(str(t or "").split()).replace("-", "").replace("·", "").strip()


def lev(a, b):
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


def edit_type(pred, gt):
    if pred == gt:
        return "same"
    if not pred:
        return "empty"
    if len(pred) == len(gt) - 1:
        return "deletion"
    if len(pred) == len(gt) + 1:
        return "insertion"
    if len(pred) == len(gt) and lev(pred, gt) == 1:
        return "substitution"
    return "mixed"


def stats_region_counts(seq):
    c = Counter(seq)
    return {r: c.get(r, 0) for r in ALL_REGIONS if c.get(r, 0)} | {
        r: c.get(r, 0) for r in seq if r not in ALL_REGIONS
    }


def load_rows():
    rows = list(csv.DictReader(open(GT_PATH, encoding="utf-8-sig")))
    for r in rows:
        r["_gt_norm"] = norm_text(r["plate_text_norm"])
    return rows


def load_preds():
    dev = json.load(open(DEV_PRED_PATH, encoding="utf-8"))
    test = json.load(open(TEST_PRED_PATH, encoding="utf-8"))
    return {"dev": dev, "test": test}


def data_distribution(rows):
    out = {"total": len(rows)}
    out["by_type"] = dict(Counter(r["type"] for r in rows))
    out["by_eval_split"] = dict(Counter(r["eval_split"] for r in rows))
    out["by_type_split"] = {}
    for typ in ("车辆照片", "车牌照片"):
        sub = [r for r in rows if r["type"] == typ]
        out["by_type_split"][typ] = {
            "n": len(sub),
            "by_eval_split": dict(Counter(r["eval_split"] for r in sub)),
            "by_label_scope": dict(Counter(r["label_scope"] for r in sub)),
            "by_label_level": dict(Counter(r["label_level"] for r in sub)),
            "by_cat": dict(Counter(r["cat_code"] for r in sub)),
            "by_source": dict(Counter(r["source"] for r in sub)),
            "by_caveat": [{k: r[k] for k in ("id", "type", "eval_split", "cat_code", "source", "label_level",
                                              "label_scope", "plate_text_raw", "gt_caveat")}
                          for r in sub if r["gt_caveat"]],
            "by_scope_split": {
                split: dict(Counter(r["label_scope"] for r in sub if r["eval_split"] == split))
                for split in sorted(set(r["eval_split"] for r in sub))
            },
            "by_cat_split": {
                cat: dict(Counter(r["eval_split"] for r in sub if r["cat_code"] == cat))
                for cat in sorted(set(r["cat_code"] for r in sub))
            },
            "by_cat_name": {
                cat: sorted(set(r["cat_name"] for r in sub if r["cat_code"] == cat))
                for cat in sorted(set(r["cat_code"] for r in sub))
            },
            "by_sub_split": {
                subn: dict(Counter(r["eval_split"] for r in sub if r["sub_name"] == subn))
                for subn in sorted(set(r["sub_name"] for r in sub))
            },
            "width_height": {
                "min_width": min(int(r["width"]) for r in sub),
                "max_width": max(int(r["width"]) for r in sub),
                "min_height": min(int(r["height"]) for r in sub),
                "max_height": max(int(r["height"]) for r in sub),
            },
        }
    # ground-truth regional/text scope counts on vehicles (the evaluated subset)
    veh = [r for r in rows if r["type"] == "车辆照片"]
    out["vehicles_by_scope_split"] = {
        split: dict(Counter(r["label_scope"] for r in veh if r["eval_split"] == split))
        for split in ("dev", "test")
    }
    out["plates_gt_color_hint"] = {
        "P1_blue": sum(1 for r in rows if r["cat_code"] == "P1"),
        "P2_green": sum(1 for r in rows if r["cat_code"] == "P2"),
        "P3_hk_macau": sum(1 for r in rows if r["cat_code"] == "P3"),
        "P4_foreign": sum(1 for r in rows if r["cat_code"] == "P4"),
        "P5_blur_reflect_angle": sum(1 for r in rows if r["cat_code"] == "P5"),
    }
    out["vehicles_gt_type_note"] = "车辆照片没有人工车牌颜色标签；颜色统计见预测 plate_style 分布，仅作为模型估计而非真值"
    return out


def _dhash(path, size=8):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    px = list(im.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def leakage_audit(rows, splits):
    out = {}
    rels = [r["rel_path"] for r in rows]
    missing = [p for p in rels if not (ROOT / "dataset" / p).is_file()]
    disk = set()
    for d in ("dataset/vehicles", "dataset/plates"):
        for p in (ROOT / d).rglob("*.jpg"):
            disk.add(str(p.relative_to(ROOT / "dataset")).replace("\\", "/"))
    extra = sorted(disk - set(rels))
    out["paths"] = {"expected": len(rels), "missing": missing, "disk_jpg": len(disk), "extra": extra}

    # exact byte duplicates across all 400 images
    by_hash = defaultdict(list)
    by_dhash = defaultdict(list)
    for r in rows:
        p = ROOT / "dataset" / r["rel_path"]
        h = _sha256(p)
        by_hash[h].append(r["id"])
        by_dhash[_dhash(p)].append(r["id"])
    out["exact_duplicate_groups"] = [v for v in by_hash.values() if len(v) > 1]

    # perceptual near-duplicate pairs (dHash Hamming distance <= 6)
    ids = [r["id"] for r in rows]
    row_by_id = {r["id"]: r for r in rows}
    hashes = [_dhash(ROOT / "dataset" / row_by_id[i]["rel_path"]) for i in ids]
    near_pairs = []
    cross_split_pairs = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            d = bin(hashes[a] ^ hashes[b]).count("1")
            if d <= 6:
                ra, rb = row_by_id[ids[a]], row_by_id[ids[b]]
                item = {"a": ids[a], "b": ids[b], "distance": d,
                        "a_split": ra["eval_split"], "b_split": rb["eval_split"],
                        "a_cat": ra["cat_code"], "b_cat": rb["cat_code"]}
                near_pairs.append(item)
                if ra["eval_split"] != rb["eval_split"]:
                    cross_split_pairs.append(item)
    out["dhash_near_duplicates_le6"] = {
        "total_pairs": len(near_pairs),
        "examples": sorted(near_pairs, key=lambda x: x["distance"])[:20],
        "cross_split_pairs": cross_split_pairs,
    }

    # grouping / label leakage
    by_group = defaultdict(list)
    by_text = defaultdict(list)
    for r in rows:
        by_group[r["group_id"]].append(r)
        if r["_gt_norm"]:
            by_text[r["_gt_norm"]].append(r)
    out["group_cross_split"] = [
        {"group_id": g, "ids": [r["id"] for r in rs],
         "splits": sorted(set(r["eval_split"] for r in rs))}
        for g, rs in sorted(by_group.items())
        if len(set(r["eval_split"] for r in rs)) > 1
    ]
    out["group_multi_rows_within_split"] = [
        {"group_id": g, "ids": [r["id"] for r in rs],
         "types": [r["type"] for r in rs], "split": sorted(set(r["eval_split"] for r in rs))}
        for g, rs in sorted(by_group.items()) if len(rs) > 1
    ]
    out["plate_text_cross_split"] = [
        {"text": t, "ids": [r["id"] for r in rs],
         "splits": sorted(set(r["eval_split"] for r in rs))}
        for t, rs in sorted(by_text.items()) if len(set(r["eval_split"] for r in rs)) > 1
    ]
    out["plate_text_multi_rows_same_split"] = [
        {"text": t, "ids": [r["id"] for r in rs],
         "splits": sorted(set(r["eval_split"] for r in rs))}
        for t, rs in sorted(by_text.items())
        if len(rs) > 1 and len(set(r["eval_split"] for r in rs)) == 1
    ]

    # splits.json vs ground truth membership
    split_check = {}
    for typ, keys in (("vehicles", None), ("plates", None)):
        for side, ids in splits.get(typ, {}).items():
            exp = [r["id"] for r in rows if (r["type"] == ("车辆照片" if typ == "vehicles" else "车牌照片")
                                            and r["eval_split"] == side)]
            split_check[f"{typ}.{side}"] = {
                "n_splits": len(ids), "n_gt": len(exp),
                "same_set": set(ids) == set(exp),
                "diff": sorted(set(ids) ^ set(exp))[:10],
            }
    out["splits_json_vs_ground_truth"] = split_check
    out["blind_plates_note"] = "blind 30 张车牌照片不进入 dev210/test90 车辆预测，本审计不运行其预测"
    out["training_overlap_note"] = (
        "本仓库数据集只有 dev/test/blind 评测划分，没有本地训练图像清单；"
        "YOLOv11/LPRNet 为外部预训练权重，无法在本地文件层面比对训练集与评测集的图片重叠。"
    )
    return out


def _scope_metrics(rows, preds):
    by_scope = {}
    for scope in sorted(set(r["label_scope"] for r in rows)):
        sub = [r for r in rows if r["label_scope"] == scope]
        item = {"n": len(sub), "pred_region": stats_region_counts(
            [preds.get(r["id"], {}).get("region") or "unknown" for r in sub])}
        if scope == "mainland_truth":
            em = chars_ok = chars_tot = empty = 0
            for r in sub:
                pred = norm_text(preds.get(r["id"], {}).get("plate_text"))
                gt = r["_gt_norm"]
                if not pred:
                    empty += 1
                if pred == gt:
                    em += 1
                chars_ok += max(0, len(gt) - lev(pred, gt))
                chars_tot += len(gt)
            item.update({"em": em, "em_rate": em / len(sub), "char_acc": chars_ok / chars_tot,
                         "empty": empty, "chars_total": chars_tot})
            item["mis_to_overseas"] = sum(item["pred_region"].get(k, 0) for k in ("hongkong", "macau", "foreign"))
            item["mis_to_unknown"] = item["pred_region"].get("unknown", 0)
        if scope == "hk_macau_truth":
            item["region_correct_exact"] = sum(
                1 for r in sub if (preds.get(r["id"], {}).get("region") in ("hongkong", "macau")))
            item["mis_to_mainland"] = item["pred_region"].get("mainland", 0)
            item["unknown"] = item["pred_region"].get("unknown", 0)
        if scope == "foreign_reference":
            item["region_correct"] = item["pred_region"].get("foreign", 0)
            item["mis_to_mainland"] = item["pred_region"].get("mainland", 0)
            item["unknown"] = item["pred_region"].get("unknown", 0)
        by_scope[scope] = item
    return by_scope


def _group_text_metrics(rows, preds, key):
    out = {}
    for k in sorted(set(r[key] for r in rows)):
        sub = [r for r in rows if r[key] == k]
        item = {"n": len(sub)}
        mt = [r for r in sub if r["label_scope"] == "mainland_truth"]
        if mt:
            em = chars_ok = chars_tot = 0
            for r in mt:
                pred = norm_text(preds.get(r["id"], {}).get("plate_text"))
                gt = r["_gt_norm"]
                em += int(pred == gt)
                chars_ok += max(0, len(gt) - lev(pred, gt))
                chars_tot += len(gt)
            item.update({"mainland_n": len(mt), "mainland_em": em,
                         "mainland_em_rate": em / len(mt),
                         "mainland_char_acc": chars_ok / chars_tot if chars_tot else None})
        item["pred_region"] = stats_region_counts(
            [preds.get(r["id"], {}).get("region") or "unknown" for r in sub])
        out[str(k)] = item
    return out


def pred_distributions(rows, preds):
    out = {"n": len(rows)}
    out["status"] = dict(Counter((preds.get(r["id"], {}).get("status") or "missing") for r in rows))
    out["region"] = stats_region_counts((preds.get(r["id"], {}).get("region") or "unknown" for r in rows))
    styles = []
    for r in rows:
        st = preds.get(r["id"], {}).get("plate_style")
        styles.append(st.get("style") if isinstance(st, dict) else None)
    out["plate_style"] = dict(Counter(styles))
    out["plate_style_reliable"] = dict(Counter(
        bool((preds.get(r["id"], {}).get("plate_style") or {}).get("reliable")) if isinstance(
            preds.get(r["id"], {}).get("plate_style"), dict) else None for r in rows))
    out["plate_style_conflict"] = sum(
        1 for r in rows if isinstance(preds.get(r["id"], {}).get("plate_style"), dict)
        and preds[r["id"]]["plate_style"].get("conflict"))
    out["plate_style_none"] = sum(1 for r in rows if not isinstance(
        preds.get(r["id"], {}).get("plate_style"), dict))
    out["plate_type"] = dict(Counter((preds.get(r["id"], {}).get("plate_type") or "missing") for r in rows))
    out["trust_bins"] = {
        "lt_0.55": sum(1 for r in rows if (preds.get(r["id"], {}).get("trust_score") or 0) < 0.55),
        "0.55_0.80": sum(1 for r in rows if 0.55 <= (preds.get(r["id"], {}).get("trust_score") or 0) < 0.80),
        "ge_0.80": sum(1 for r in rows if (preds.get(r["id"], {}).get("trust_score") or 0) >= 0.80),
    }
    bright = []
    for r in rows:
        st = preds.get(r["id"], {}).get("plate_style")
        if isinstance(st, dict) and isinstance(st.get("brightness"), (int, float)):
            bright.append(float(st["brightness"]))
    out["brightness_bins"] = {
        "lt_40": sum(1 for v in bright if v < 40),
        "40_100": sum(1 for v in bright if 40 <= v < 100),
        "100_180": sum(1 for v in bright if 100 <= v < 180),
        "180_245": sum(1 for v in bright if 180 <= v < 245),
        "ge_245": sum(1 for v in bright if v >= 245),
        "n_available": len(bright),
    }
    out["brightness_stats"] = {
        "min": min(bright) if bright else None,
        "median": sorted(bright)[len(bright) // 2] if bright else None,
        "max": max(bright) if bright else None,
    }
    # warning text categories (prefix before colon)
    wc = Counter()
    for r in rows:
        for w in (preds.get(r["id"], {}).get("warnings") or []):
            wc[str(w).split("：")[0]] += 1
    out["warning_prefix_counts"] = dict(wc.most_common())
    out["samples_with_plate_quality_warning"] = sum(
        1 for r in rows if any("矫正车牌画质" in str(w) for w in (preds.get(r["id"], {}).get("warnings") or [])))
    out["samples_with_low_char_warning"] = sum(
        1 for r in rows if any("低置信度字符" in str(w) for w in (preds.get(r["id"], {}).get("warnings") or [])))
    out["samples_with_high_highlight"] = sum(
        1 for r in rows if isinstance(preds.get(r["id"], {}).get("plate_style"), dict)
        and (preds[r["id"]]["plate_style"].get("highlight_ratio") or 0) > 0.55)
    return out


def replay_auto_region(norm, style):
    norm = norm_text(norm)
    if not norm:
        return "unknown", {"action": "empty", "matched_rule": "unknown_empty"}
    cls = classify_region(norm, hint=None)
    if cls["region"] == "mainland" and cls["plate_type"] != "特殊车牌" and isinstance(style, dict):
        ev = evaluate_auto_region(norm, style)
        if ev.get("action") == "unknown":
            return "unknown", {"action": "unknown", "matched_rule": ev.get("matched_rule"),
                               "reason": ev.get("reason")}
        if ev.get("action") == "foreign":
            return "foreign", {"action": "foreign", "matched_rule": ev.get("matched_rule"),
                               "reason": ev.get("reason")}
    return cls["region"], {"action": "keep", "matched_rule": cls.get("matched_rule"),
                           "reason": cls.get("reason")}


def candidate_analysis(raw_norm, raw_conf, style, gt_norm=""):
    """Offline analysis of single-char deletion candidates for an 8-char raw text.

    Uses the frozen baseline's format rules and baseline char confidences; does not
    change production code or thresholds. Scores are heuristic, not calibrated probabilities.
    """
    raw_norm = norm_text(raw_norm)
    info = {
        "raw_norm": raw_norm,
        "is_len8": len(raw_norm) == 8,
        "starts_with_province": bool(raw_norm) and raw_norm[0] in "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领",
        "already_valid_8": bool(raw_norm) and validate_region_format(raw_norm, "mainland")["format_valid"],
        "has_8_scores": isinstance(raw_conf, list) and len(raw_conf) == 8,
    }
    if len(raw_norm) != 8 or not info["starts_with_province"] or info["already_valid_8"] or not info["has_8_scores"]:
        return info
    # only well-formed numeric scores are used for the offline score proxy
    try:
        scores = [float(v) for v in raw_conf]
    except (TypeError, ValueError):
        info["has_8_scores"] = False
        return info
    if not all(0.0 <= v <= 1.0 for v in scores):
        info["has_8_scores"] = False
        return info
    dels = []
    for i in range(8):
        cand = raw_norm[:i] + raw_norm[i + 1:]
        if not validate_region_format(cand, "mainland")["format_valid"]:
            continue
        kept = [scores[j] for j in range(8) if j != i]
        kept_mean = sum(kept) / len(kept)
        dels.append({
            "index": i,
            "removed_char": raw_norm[i],
            "removed_conf": round(scores[i], 4),
            "candidate": cand,
            "kept_mean": round(kept_mean, 6),
            "gt_match": bool(gt_norm and cand == gt_norm),
        })
    # dedupe by candidate text: adjacent identical characters can yield the same text
    by_text = {}
    for d in dels:
        prev = by_text.get(d["candidate"])
        if prev is None or d["kept_mean"] > prev["kept_mean"]:
            by_text[d["candidate"]] = dict(d)
    unique = sorted(by_text.values(), key=lambda x: (x["kept_mean"], -x["index"]), reverse=True)
    for rank, d in enumerate(unique, 1):
        d["rank"] = rank
    info["valid_deletions"] = dels
    info["valid_deletions_count"] = len(dels)
    info["unique_candidates"] = unique
    info["unique_candidate_count"] = len(unique)
    info["duplicate_text_collisions"] = len(dels) - len(unique)
    if len(unique) >= 2:
        info["top1_top2_kept_mean_margin"] = round(unique[0]["kept_mean"] - unique[1]["kept_mean"], 6)
        info["top1_top2_removed_conf_margin"] = round(
            round(unique[1]["removed_conf"], 4) - round(unique[0]["removed_conf"], 4), 4)
    else:
        info["top1_top2_kept_mean_margin"] = None
        info["top1_top2_removed_conf_margin"] = None
    if gt_norm:
        matches = [d for d in unique if d["gt_match"]]
        info["gt_in_unique_candidates"] = bool(matches)
        info["gt_best_rank"] = matches[0]["rank"] if matches else None
    return info


def prediction_audit(rows, preds_by_split):
    out = {}
    for split in ("dev", "test"):
        rows_s = [r for r in rows if r["type"] == "车辆照片" and r["eval_split"] == split]
        preds = preds_by_split[split]
        item = {"n_gt_vehicle": len(rows_s), "n_pred": len(preds)}
        item["scope_metrics"] = _scope_metrics(rows_s, preds)
        item["by_cat"] = _group_text_metrics(rows_s, preds, "cat_code")
        item["by_source"] = _group_text_metrics(rows_s, preds, "source")
        # predicted style groups
        style_rows = defaultdict(list)
        for r in rows_s:
            st = preds.get(r["id"], {}).get("plate_style")
            style_rows[(st or {}).get("style") if isinstance(st, dict) else "none"].append(r)
        style_metrics = {}
        for st, sub in style_rows.items():
            mt = [r for r in sub if r["label_scope"] == "mainland_truth"]
            em = chars_ok = chars_tot = 0
            for r in mt:
                pred = norm_text(preds.get(r["id"], {}).get("plate_text"))
                gt = r["_gt_norm"]
                em += int(pred == gt)
                chars_ok += max(0, len(gt) - lev(pred, gt))
                chars_tot += len(gt)
            style_metrics[st] = {
                "n": len(sub), "mainland_n": len(mt), "mainland_em": em,
                "mainland_em_rate": em / len(mt) if mt else None,
                "mainland_char_acc": chars_ok / chars_tot if chars_tot else None,
            }
        item["by_pred_style"] = style_metrics
        item["distributions"] = pred_distributions(rows_s, preds)
        # trace availability in saved JSON
        traces_missing = [r["id"] for r in rows_s if not isinstance(preds.get(r["id"], {}).get("region_decision"), dict)]
        trace_mismatch = [r["id"] for r in rows_s if isinstance(preds.get(r["id"], {}).get("region_decision"), dict)
                          and preds[r["id"]]["region_decision"].get("final_region") != preds.get(r["id"], {}).get("region")]
        stale_trace = [r["id"] for r in rows_s if isinstance(preds.get(r["id"], {}).get("region_decision"), dict)
                       and preds[r["id"]]["region_decision"].get("source") == "auto_style"
                       and preds[r["id"]]["region_decision"].get("final_region") == "mainland"
                       and preds.get(r["id"], {}).get("plate_text") != preds.get(r["id"], {}).get("raw_plate_text")]
        item["saved_trace_audit"] = {
            "missing_region_decision": len(traces_missing),
            "final_region_mismatch": len(trace_mismatch),
            "auto_style_with_repaired_mainland": len(stale_trace),
            "stale_trace_ids": stale_trace,
            "note": ("dev210_round2.json 由最终 9634d28 代码重跑，可用于追踪审计；"
                     "test90_round2.json 为冻结的早期保存结果，其 region_decision 是追踪一致性修正前生成，"
                     "仅文本/地区/样式/后处理字段用于本审计，追踪字段不作为当前代码缺陷证据。"),
        }
        out[split] = item
    return out


def correction_and_error_audit(rows, preds_by_split):
    all_cases = []
    summaries = {}
    error_rows_dev = []
    for split in ("dev", "test"):
        rows_s = [r for r in rows if r["type"] == "车辆照片" and r["eval_split"] == split]
        preds = preds_by_split[split]
        s = {
            "n_samples": len(rows_s),
            "repair_applied_n": 0,
            "repair_applied_by_scope": Counter(),
            "outcome_mainland_truth": Counter(),
            "outcome_mainland_truth_by_cat": Counter(),
            "raw_vs_gt_mainland_truth": Counter(),
            "final_vs_gt_mainland_truth": Counter(),
            "region_changed_by_repair_n": 0,
            "region_changed_cases": [],
            "repaired_non_mainland_scope": [],
            "rejected_len8_mainland_cases": [],
            "high_trust_or_success_wrong": [],
            "errors": {"total": 0, "edit_types": Counter(), "status": Counter(),
                       "trust_ge_0.8": 0, "trust_ge_0.9": 0, "region": Counter(),
                       "repair_applied": 0},
        }
        for r in rows_s:
            p = preds.get(r["id"], {})
            raw = p.get("raw_plate_text") if p.get("raw_plate_text") is not None else p.get("plate_text")
            final = p.get("plate_text")
            raw_n, final_n, gt_n = norm_text(raw), norm_text(final), r["_gt_norm"]
            post = p.get("postprocess") if isinstance(p.get("postprocess"), dict) else {}
            applied = bool(post.get("repair_applied"))
            style = p.get("plate_style")
            raw_region, raw_ev = replay_auto_region(raw_n, style)
            region = p.get("region") or "unknown"
            if applied:
                s["repair_applied_n"] += 1
                s["repair_applied_by_scope"][r["label_scope"]] += 1
                if r["label_scope"] == "mainland_truth":
                    raw_ok, final_ok = raw_n == gt_n, final_n == gt_n
                    s["raw_vs_gt_mainland_truth"]["correct" if raw_ok else "wrong"] += 1
                    s["final_vs_gt_mainland_truth"]["correct" if final_ok else "wrong"] += 1
                    if not raw_ok and final_ok:
                        outcome = "fixed_wrong_to_right"
                    elif raw_ok and not final_ok:
                        outcome = "broke_correct"
                    elif raw_ok and final_ok:
                        outcome = "repaired_but_still_correct"
                    else:
                        outcome = "still_wrong"
                    s["outcome_mainland_truth"][outcome] += 1
                    s["outcome_mainland_truth_by_cat"][f"{r['cat_code']}:{outcome}"] += 1
                else:
                    s["repaired_non_mainland_scope"].append({
                        "id": r["id"], "cat": r["cat_code"], "scope": r["label_scope"],
                        "gt_ref": r["plate_text_norm"], "raw": raw, "final": final,
                        "region": region, "trust_score": p.get("trust_score"),
                        "removed_char": post.get("removed_char"),
                        "removed_index": post.get("removed_index"),
                        "style": (style or {}).get("style") if isinstance(style, dict) else None,
                    })
                changed = raw_region != region
                if changed:
                    s["region_changed_by_repair_n"] += 1
                    s["region_changed_cases"].append({
                        "id": r["id"], "scope": r["label_scope"], "raw": raw, "final": final,
                        "raw_replay_region": raw_region, "final_region": region,
                        "raw_ev": raw_ev,
                    })
                all_cases.append({
                    "split": split, "id": r["id"], "cat": r["cat_code"], "source": r["source"],
                    "label_scope": r["label_scope"], "gt_ref": r["plate_text_norm"],
                    "raw": raw, "final": final, "raw_match_gt": raw_n == gt_n,
                    "final_match_gt": final_n == gt_n,
                    "repair_applied": applied,
                    "repair_reason": post.get("repair_reason"),
                    "removed_char": post.get("removed_char"),
                    "removed_index": post.get("removed_index"),
                    "removed_confidence": post.get("removed_confidence"),
                    "style": (style or {}).get("style") if isinstance(style, dict) else None,
                    "style_conf": (style or {}).get("confidence") if isinstance(style, dict) else None,
                    "raw_replay_region": raw_region,
                    "final_region": region,
                    "region_changed_by_repair": changed,
                    "status": p.get("status"), "trust_score": p.get("trust_score"),
                    "format_valid": p.get("format_valid"),
                    "region_decision_source": (p.get("region_decision") or {}).get("source"),
                    "matched_rule": (p.get("region_decision") or {}).get("matched_rule"),
                })
            else:
                # record rejected cases that pass the structural 8-char mainland condition
                if (len(raw_n) == 8 and raw_n and raw_n[0] in "京津沪渝冀豫云黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
                        and not validate_region_format(raw_n, "mainland")["format_valid"]):
                    s["rejected_len8_mainland_cases"].append({
                        "id": r["id"], "scope": r["label_scope"], "raw": raw,
                        "repair_reason": post.get("repair_reason"),
                        "postprocess": post, "raw_char_confidences": p.get("raw_char_confidences"),
                    })
            # error / high trust analysis for mainland_truth
            if r["label_scope"] == "mainland_truth" and final_n != gt_n:
                et = edit_type(final_n, gt_n)
                rec = {
                    "split": split, "id": r["id"], "cat": r["cat_code"], "source": r["source"],
                    "gt": gt_n, "raw": raw, "final": final, "edit_type": et,
                    "raw_was_correct": raw_n == gt_n,
                    "repair_applied": applied,
                    "postprocess_reason": post.get("repair_reason") if applied else "",
                    "status": p.get("status"), "trust_score": p.get("trust_score"),
                    "format_valid": p.get("format_valid"), "region": region,
                    "region_decision_source": (p.get("region_decision") or {}).get("source"),
                    "matched_rule": (p.get("region_decision") or {}).get("matched_rule"),
                    "confidence": p.get("confidence"),
                    "issues": " | ".join(p.get("issues") or []),
                    "warnings": " | ".join(p.get("warnings") or []),
                }
                if split == "dev":
                    error_rows_dev.append(rec)
                e = s["errors"]
                e["total"] += 1
                e["edit_types"][et] += 1
                e["status"][str(p.get("status"))] += 1
                e["region"][str(region)] += 1
                e["repair_applied"] += int(applied)
                e["trust_ge_0.8"] += int((p.get("trust_score") or 0) >= 0.80)
                e["trust_ge_0.9"] += int((p.get("trust_score") or 0) >= 0.90)
                if (p.get("status") == "success" or (p.get("trust_score") or 0) >= 0.80):
                    s["high_trust_or_success_wrong"].append(
                        {"id": r["id"], "gt": gt_n, "final": final, "status": p.get("status"),
                         "trust_score": p.get("trust_score"), "edit_type": et,
                         "repair_applied": applied})
        s["repair_applied_by_scope"] = dict(s["repair_applied_by_scope"])
        s["outcome_mainland_truth"] = dict(s["outcome_mainland_truth"])
        s["outcome_mainland_truth_by_cat"] = dict(s["outcome_mainland_truth_by_cat"])
        s["raw_vs_gt_mainland_truth"] = dict(s["raw_vs_gt_mainland_truth"])
        s["final_vs_gt_mainland_truth"] = dict(s["final_vs_gt_mainland_truth"])
        for key in ("edit_types", "status", "region"):
            s["errors"][key] = dict(s["errors"][key])
        summaries[split] = s

    # write all correction cases CSV
    if all_cases:
        cols = list(all_cases[0].keys())
        with open(OUT / "correction_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(all_cases)
    if error_rows_dev:
        cols = list(error_rows_dev[0].keys())
        with open(OUT / "error_cases_dev.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(error_rows_dev)
    rej = []
    for split in ("dev", "test"):
        for c in summaries[split]["rejected_len8_mainland_cases"]:
            rej.append({"split": split, "id": c["id"], "scope": c["scope"], "raw": c["raw"],
                        "repair_reason": c.get("repair_reason"),
                        "has_postprocess": bool(c.get("postprocess"))})
    if rej:
        with open(OUT / "rejected_len8_cases.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rej[0].keys()))
            w.writeheader()
            w.writerows(rej)
    return summaries


def candidate_feasibility(rows, preds_by_split):
    out = {}
    all_dev_cases = []
    all_dev_rows = [r for r in rows if r["type"] == "车辆照片" and r["eval_split"] == "dev"]
    dev_preds = preds_by_split["dev"]
    for r in all_dev_rows:
        p = dev_preds.get(r["id"], {})
        raw = p.get("raw_plate_text") if p.get("raw_plate_text") is not None else p.get("plate_text")
        raw_n = norm_text(raw)
        style = p.get("plate_style")
        ca = candidate_analysis(raw_n, p.get("raw_char_confidences"), style, r["_gt_norm"])
        if ca.get("valid_deletions_count") is not None:
            ca["id"] = r["id"]
            ca["cat"] = r["cat_code"]
            ca["source"] = r["source"]
            ca["label_scope"] = r["label_scope"]
            ca["gt"] = r["_gt_norm"]
            ca["baseline_final"] = p.get("plate_text")
            ca["baseline_repair_applied"] = bool((p.get("postprocess") or {}).get("repair_applied"))
            ca["baseline_removed_index"] = (p.get("postprocess") or {}).get("removed_index")
            ca["baseline_removed_char"] = (p.get("postprocess") or {}).get("removed_char")
            ca["baseline_removed_conf"] = (p.get("postprocess") or {}).get("removed_confidence")
            # keep report JSON compact: drop raw duplicate deletions list, keep counts and unique list
            ca_for_json = {k: v for k, v in ca.items() if k != "valid_deletions"}
            ca_for_json["valid_deletions"] = [
                {k: d[k] for k in ("index", "removed_char", "removed_conf", "candidate", "kept_mean", "gt_match")}
                for d in ca["valid_deletions"]
            ]
            all_dev_cases.append(ca_for_json)
    # dev summary
    eligible = [c for c in all_dev_cases]
    with_valid = [c for c in eligible if c["unique_candidate_count"] >= 1]
    multiple = [c for c in eligible if c["unique_candidate_count"] >= 2]
    collisions = [c for c in eligible if c["duplicate_text_collisions"] > 0]
    mt = [c for c in eligible if c["label_scope"] == "mainland_truth"]
    gt_available = [c for c in mt if c.get("gt_in_unique_candidates")]
    gt_rank1 = [c for c in gt_available if c.get("gt_best_rank") == 1]
    baseline_applied = [c for c in eligible if c["baseline_repair_applied"]]
    out["dev"] = {
        "n_vehicle": len(all_dev_rows),
        "n_len8_invalid_mainland_with_8_scores": len(eligible),
        "n_with_any_valid_deletion": len(with_valid),
        "n_no_valid_deletion_ids": [c["id"] for c in eligible if c["unique_candidate_count"] == 0],
        "n_ambiguous_multiple_unique_candidates": len(multiple),
        "n_duplicate_text_collisions": len(collisions),
        "n_mainland_truth": len(mt),
        "n_gt_in_unique_candidates": len(gt_available),
        "n_gt_rank1_by_kept_mean": len(gt_rank1),
        "n_baseline_repair_applied": len(baseline_applied),
        "baseline_repair_applied_ids": [c["id"] for c in baseline_applied],
        "multiple_unique_candidate_ids": [c["id"] for c in multiple],
        "gt_in_candidates_but_not_rank1": [
            {"id": c["id"], "gt": c["gt"], "gt_best_rank": c.get("gt_best_rank"),
             "top1": c["unique_candidates"][0]["candidate"], "top1_score": c["unique_candidates"][0]["kept_mean"],
             "margin": c.get("top1_top2_kept_mean_margin")}
            for c in gt_available if c.get("gt_best_rank") != 1],
    }
    out["dev"]["cases"] = all_dev_cases

    # v279 case detail from saved test90 (single known risk case; not used for tuning)
    test_preds = preds_by_split["test"]
    v279_row = next(r for r in rows if r["id"] == "v279")
    p = test_preds["v279"]
    ca = candidate_analysis(norm_text(p.get("raw_plate_text")), p.get("raw_char_confidences"),
                            p.get("plate_style"), v279_row["_gt_norm"])
    ca["id"] = "v279"
    ca["cat"] = v279_row["cat_code"]
    ca["source"] = v279_row["source"]
    ca["label_scope"] = v279_row["label_scope"]
    ca["gt"] = v279_row["_gt_norm"]
    ca["raw_plate_text"] = p.get("raw_plate_text")
    ca["final_plate_text"] = p.get("plate_text")
    ca["final_region"] = p.get("region")
    ca["raw_replay_region"], ca["raw_replay_ev"] = replay_auto_region(
        p.get("raw_plate_text"), p.get("plate_style"))
    ca["baseline_postprocess"] = p.get("postprocess")
    ca["baseline_trust_score"] = p.get("trust_score")
    ca["baseline_status"] = p.get("status")
    out["v279"] = ca
    return out


def main():
    rows = load_rows()
    splits = json.load(open(ROOT / "dataset" / "splits.json", encoding="utf-8"))
    preds = load_preds()
    data = data_distribution(rows)
    leak = leakage_audit(rows, splits)
    pred = prediction_audit(rows, preds)
    corr = correction_and_error_audit(rows, preds)
    cand = candidate_feasibility(rows, preds)

    json.dump(data, open(OUT / "data_distribution.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(leak, open(OUT / "leakage_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(pred, open(OUT / "prediction_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(corr, open(OUT / "correction_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    json.dump(cand, open(OUT / "candidate_feasibility.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("wrote audit outputs to", OUT)
    print("dev scope:", json.dumps(pred["dev"]["scope_metrics"], ensure_ascii=False))
    print("test scope:", json.dumps(pred["test"]["scope_metrics"], ensure_ascii=False))
    print("dev repair:", corr["dev"]["repair_applied_n"], "outcomes:", corr["dev"]["outcome_mainland_truth"],
          "region_changed:", corr["dev"]["region_changed_by_repair_n"])
    print("test repair:", corr["test"]["repair_applied_n"], "outcomes:", corr["test"]["outcome_mainland_truth"],
          "region_changed:", corr["test"]["region_changed_by_repair_n"])
    print("candidate dev:", {k: v for k, v in cand["dev"].items() if k != "cases"})


if __name__ == "__main__":
    main()