"""实验评测公共库：数据口径、归一化、编辑距离、指标汇总、逐样本记录与 IO。

口径来源：docs/dataset_analysis.md §6.2 + docs/architecture_contract.md §2/§5。
- 整牌/字符准确率只在 label_scope == "mainland_truth" 上计算；
- 检测只在 has_bbox==1 & bbox_space=="image" 的 221 行上计算（CCPD 190 + AMVD 31）；
- failed 计错/计 FN，不剔除；blind 只进最终运行并单列。
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.plate_region import hint_from_category  # noqa: E402

GT_CSV = ROOT / "dataset" / "annotations" / "ground_truth.csv"
DATASET_DIR = ROOT / "dataset"
EXP_DIR = ROOT / "results" / "experiments"
REPORTS_DIR = ROOT / "results" / "reports"
FIG_DIR = ROOT / "docs" / "figures"

CROP_CATS = {"P1", "P2", "P3", "P4", "P5"}
VEHICLE_CATS = {"C1", "C2", "C3", "C4", "C5", "C6", "C7"}
MAINLAND_CATS = ["C1", "C2", "C3", "C4", "C5", "C6", "P1", "P2", "P5"]

CAT_NAMES = {
    "C1": "正常光照 C1", "C2": "倾斜 C2", "C3": "夜间 C3", "C4": "雨雾 C4",
    "C5": "模糊/远距 C5", "C6": "反光/遮挡 C6", "C7": "港澳/外国 C7",
    "P1": "蓝牌裁剪 P1", "P2": "绿牌裁剪 P2", "P3": "港澳牌裁剪 P3",
    "P4": "外国牌裁剪 P4", "P5": "混合裁剪 P5",
}

# 实验 → 样本选择（在分析阶段按 per-sample 记录过滤）
EXP_DEFS = OrderedDict([
    ("exp01", {"title": "正常光照（C1 车辆 + P1 车牌裁剪）", "cats": ["C1", "P1"]}),
    ("exp02", {"title": "夜间（C3：CCPD-DB + 夜间 adverse + 澳门夜间）", "cats": ["C3"]}),
    ("exp03", {"title": "雨雾（C4：DAWN 雨/雾 + adverse Foggy，无真值）", "cats": ["C4"]}),
    ("exp04", {"title": "倾斜（C2：Rotate / Tilt 分开）", "cats": ["C2"]}),
    ("exp05", {"title": "模糊与远距（C5：Blur / FN 分开）", "cats": ["C5"]}),
    ("exp06", {"title": "反光/遮挡/复杂场景（C6 CCPD-Challenge）", "cats": ["C6"]}),
    ("exp07", {"title": "新能源绿牌（P2，8 位，仅裁剪识别）", "cats": ["P2"]}),
    ("exp08", {"title": "港澳（P3 + C7 港澳：地区判定/格式校验/待扩展，不报准确率）", "cats": ["P3", "C7_hk_macau"]}),
    ("exp09", {"title": "外国（P4 + C7 AMVD：待扩展/参考一致率探索，不报准确率）", "cats": ["P4", "C7_amvd"]}),
    ("exp10", {"title": "增强 A/B（none / adaptive / legacy_fixed，dev 280）", "cats": ["dev280"]}),
    ("exp11", {"title": "CPU vs GPU 耗时（dev 280，车辆 210 / 车牌 70）", "cats": ["dev280"]}),
    ("exp12", {"title": "批量稳定性（全量 400 × 2 遍 + 盲测单列）", "cats": ["all400"]}),
])

# 图/表用：检测分组（仅 CCPD + AMVD 的 image 标注）
DET_GROUPS = OrderedDict([
    ("C1", ["C1"]),
    ("C2_Rotate", ["C2::CCPD-Rotate 旋转"]),
    ("C2_Tilt", ["C2::CCPD-Tilt 倾斜"]),
    ("C3_DB", ["C3::CCPD-DB 极暗光"]),
    ("C5_Blur", ["C5::CCPD-Blur 模糊"]),
    ("C5_FN", ["C5::CCPD-FN 远距离小牌"]),
    ("C6", ["C6"]),
    ("AMVD", ["C7::AMVD"]),
])


# ══════════════════════════════════════════════════════════════
# 数据读取与口径
# ══════════════════════════════════════════════════════════════
def load_gt() -> list[dict]:
    with open(GT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 400, f"ground_truth.csv 应有 400 行，实际 {len(rows)}"
    return rows


def is_crop(row: dict) -> bool:
    return row["cat_code"] in CROP_CATS


def hint_for(row: dict) -> str:
    """按 label_scope / 子类来源给出地区提示（数据集契约与 dataset_analysis §6 的"按来源"）。

    - mainland_truth → "mainland"
    - hk_macau_truth → 按 sub_name：澳门→macau，香港→hongkong
    - foreign_reference → "foreign"
    - none：C3 澳门夜间 3 行按来源→"macau"；C7 香港/澳门按 sub_name；其余用 hint_from_category
    """
    scope = row.get("label_scope", "")
    sub = row.get("sub_name", "") or ""
    h = hint_from_category(row["cat_code"], sub)
    if scope == "foreign_reference":
        return "foreign"
    if scope == "hk_macau_truth":
        return "macau" if ("澳门" in sub or "澳門" in sub) else ("hongkong" if "香港" in sub else h)
    if row["cat_code"] == "C3" and ("澳门" in sub or "澳門" in sub):
        return "macau"
    if row["cat_code"] == "C7":
        if "澳门" in sub or "澳門" in sub:
            return "macau"
        if "香港" in sub:
            return "hongkong"
    return h or "mainland"


def expected_region(row: dict) -> str | None:
    """港澳/外国样本的期望 region 输出（用于地区判定一致率）；大陆/无真值行返回 None。"""
    scope = row.get("label_scope", "")
    if scope == "hk_macau_truth":
        return "macau" if ("澳门" in row["sub_name"] or "澳門" in row["sub_name"]) else "hongkong"
    if scope == "foreign_reference":
        return "foreign"
    if row["cat_code"] == "C7":
        if "澳门" in row["sub_name"] or "澳門" in row["sub_name"]:
            return "macau"
        if "香港" in row["sub_name"]:
            return "hongkong"
    return None


def is_amvd(row: dict) -> bool:
    return row["cat_code"] == "C7" and "外国" in (row.get("sub_name") or "")


def is_c7_hk_macau(row: dict) -> bool:
    return row["cat_code"] == "C7" and ("香港" in row["sub_name"] or "澳门" in row["sub_name"] or "澳門" in row["sub_name"])


def is_ccpd(row: dict) -> bool:
    return row["cat_code"] in {"C1", "C2", "C3", "C5", "C6"} or (row["cat_code"] == "C7" and is_amvd(row) is False)


def bbox_of(row: dict) -> list[float] | None:
    if row.get("has_bbox") != "1" or row.get("bbox_space") != "image":
        return None
    try:
        parts = [float(x) for x in row["bbox"].split(",")]
    except Exception:
        return None
    if len(parts) != 4:
        return None
    return parts


def det_group(row: dict) -> str | None:
    """检测指标分组键；仅 221 行有 image 坐标真值框。"""
    if bbox_of(row) is None:
        return None
    c = row["cat_code"]
    sub = row["sub_name"]
    if c == "C2":
        return "C2_Rotate" if "Rotate" in sub else "C2_Tilt"
    if c == "C5":
        return "C5_Blur" if "Blur" in sub else "C5_FN"
    if c == "C7":
        return "AMVD"
    return c


# ══════════════════════════════════════════════════════════════
# 文本归一化与编辑距离
# ══════════════════════════════════════════════════════════════
_STRIP = str.maketrans("", "", " \t\r\n-－·•")


def norm_text(s: str | None) -> str:
    """评测统一归一化：大写 + 去空格/连字符（含全角/间隔点）。"""
    if not s:
        return ""
    return str(s).strip().upper().translate(_STRIP)


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def align(gt: str, pred: str) -> list[tuple[str, str, str]]:
    """Levenshtein 对齐，返回 [(op, gt_ch, pred_ch)]，op ∈ {match,sub,del,ins}。"""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if gt[i - 1] == pred[j - 1] else 1):
            ops.append(("match" if gt[i - 1] == pred[j - 1] else "sub", gt[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", gt[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", "", pred[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def per_position(gt: str, pred: str) -> list[int]:
    """每个 GT 位置是否被正确对齐（1/0），长度 = len(gt)。"""
    res = [0] * len(gt)
    gi = 0
    for op, g, _p in align(gt, pred):
        if op in ("match", "sub", "del"):
            res[gi] = 1 if op == "match" else 0
            gi += 1
    return res


# ══════════════════════════════════════════════════════════════
# 指标汇总
# ══════════════════════════════════════════════════════════════
def _welch_ci(k: int, n: int) -> list[float] | None:
    """Wilson 95% 置信区间（二项比例，小样本更稳）。"""
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _mix_edit(gt_chars: int, n: int, ed_sum: int) -> float | None:
    return round(1 - ed_sum / gt_chars, 4) if gt_chars else None


def recognition_metrics(records: list[dict], *, pred_key: str = "pred_norm",
                        gt_key: str = "gt_norm") -> dict:
    """整牌/字符指标。records 每条至少含 gt_key、pred_key（可为空串/None）。"""
    recs = [r for r in records if (r.get(gt_key) or "")]
    n = len(recs)
    if n == 0:
        return {"n": 0, "n_with_gt": 0, "whole": {"correct": 0, "n": 0, "acc": None, "ci95": None},
                "char": {"correct": 0, "total": 0, "acc_micro": None, "acc_macro": None, "ed_sum": 0},
                "per_position": [], "by_len": {}, "status_counts": {}, "failed": 0}
    whole_correct = 0
    ed_sum = 0
    gt_chars = 0
    macro_vals: list[float] = []
    pos_total: list[int] = []
    pos_correct: list[int] = []
    by_len: dict[str, dict] = {}
    for r in recs:
        gt = norm_text(r.get(gt_key))
        pred = norm_text(r.get(pred_key))
        ed = edit_distance(pred, gt)
        ok = 1 if pred == gt else 0
        whole_correct += ok
        ed_sum += ed
        gt_chars += len(gt)
        macro_vals.append(1 - ed / len(gt))
        pc = per_position(gt, pred)
        if len(pos_total) < len(gt):
            pos_total.extend([0] * (len(gt) - len(pos_total)))
            pos_correct.extend([0] * (len(gt) - len(pos_correct)))
        for i, v in enumerate(pc):
            pos_total[i] += 1
            pos_correct[i] += v
        key = str(len(gt))
        d = by_len.setdefault(key, {"n": 0, "whole_correct": 0, "ed_sum": 0, "gt_chars": 0})
        d["n"] += 1
        d["whole_correct"] += ok
        d["ed_sum"] += ed
        d["gt_chars"] += len(gt)
    for k, d in by_len.items():
        d["whole_acc"] = round(d["whole_correct"] / d["n"], 4) if d["n"] else None
        d["char_acc_micro"] = _mix_edit(d["gt_chars"], d["n"], d["ed_sum"])
        d["char_correct"] = d["gt_chars"] - d["ed_sum"]
        d["gt_chars"] = d["gt_chars"]
        d["n"] = d["n"]
    return {
        "n": n,
        "whole": {"correct": whole_correct, "n": n, "acc": round(whole_correct / n, 4),
                  "ci95": _welch_ci(whole_correct, n)},
        "char": {"correct": gt_chars - ed_sum, "total": gt_chars,
                 "acc_micro": _mix_edit(gt_chars, n, ed_sum),
                 "acc_macro": round(sum(macro_vals) / n, 4),
                 "ed_sum": ed_sum},
        "per_position": [{"pos": i + 1, "correct": pos_correct[i], "total": pos_total[i],
                          "acc": round(pos_correct[i] / pos_total[i], 4) if pos_total[i] else None}
                         for i in range(len(pos_total))],
        "by_len": by_len,
        "status_counts": dict(Counter(r.get("status", "?") for r in recs)),
        "failed": sum(1 for r in recs if r.get("status") == "failed"),
    }


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def detection_metrics(rows: list[dict], *, conf_thr: float, iou_thr: float, mode: str = "top1") -> dict:
    """检测指标。rows 每条：{bbox: gt, dets: [{bbox, conf}]}（dets 可含任意 conf，内部按阈值过滤）。

    - top1：conf≥阈值的最高分候选；IoU≥阈值→TP，否则 FP+FN；无候选→FN。
    - all ：conf≥阈值的全部候选按 conf 降序贪心匹配（单 GT/图）：最高分匹配者 TP，其余 FP；无 TP→FN。
    """
    n = len(rows)
    tp = fp = fn = 0
    for r in rows:
        gt = r["bbox"]
        dets = sorted([d for d in (r.get("dets") or []) if float(d.get("conf", 0)) >= conf_thr],
                      key=lambda d: float(d.get("conf", 0)), reverse=True)
        if mode == "top1":
            if not dets:
                fn += 1
            elif _iou(dets[0]["bbox"], gt) >= iou_thr:
                tp += 1
            else:
                fp += 1
                fn += 1
        elif mode == "all":
            matched = False
            for d in dets:
                if not matched and _iou(d["bbox"], gt) >= iou_thr:
                    tp += 1
                    matched = True
                else:
                    fp += 1
            if not matched:
                fn += 1
        else:
            raise ValueError(mode)
    p = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * p * rec / (p + rec)) if (p is not None and rec is not None and (p + rec) > 0) else None
    return {"n": n, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4) if p is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
            "precision_ci95": _welch_ci(tp, tp + fp) if (tp + fp) else None,
            "recall_ci95": _welch_ci(tp, tp + fn) if (tp + fn) else None}


def detection_matrix(rows: list[dict], confs=(0.10, 0.25, 0.50), ious=(0.3, 0.5, 0.7)) -> dict:
    """rows: 带 bbox + dets 的样本。返回 {mode: {conf: {iou: metrics}}}。"""
    out: dict = {"top1": {}, "all": {}}
    for mode in ("top1", "all"):
        for c in confs:
            out[mode][f"{c:.2f}"] = {f"{i:.1f}": detection_metrics(rows, conf_thr=c, iou_thr=i, mode=mode)
                                     for i in ious}
    return out


def status_summary(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    st = Counter(r.get("status", "?") for r in records)
    review = sum(1 for r in records if r.get("needs_review"))
    warned = sum(1 for r in records if r.get("warnings"))
    errs = sum(1 for r in records if r.get("error"))
    detected = sum(1 for r in records if r.get("det_count", 0) > 0)
    enh_applied = sum(1 for r in records if r.get("enhancement_applied"))
    confs = [float(r["confidence"]) for r in records if r.get("confidence") is not None]
    trusts = [float(r["trust_score"]) for r in records if r.get("trust_score") is not None]
    return {
        "n": n,
        "status": {k: st.get(k, 0) for k in ("success", "warning", "failed")},
        "status_all": dict(st),
        "needs_review": review,
        "needs_review_rate": round(review / n, 4),
        "with_warnings": warned,
        "with_error": errs,
        "detected": detected,
        "detect_rate": round(detected / n, 4),
        "enhancement_applied": enh_applied,
        "enhancement_applied_rate": round(enh_applied / n, 4),
        "confidence_mean": round(sum(confs) / len(confs), 4) if confs else None,
        "confidence_median": round(sorted(confs)[len(confs) // 2], 4) if confs else None,
        "trust_mean": round(sum(trusts) / len(trusts), 4) if trusts else None,
        "issue_counts": dict(Counter(i for r in records for i in (r.get("issues") or []))),
        "warning_counts": dict(Counter(w for r in records for w in (r.get("warnings") or []))),
        "rect_methods": dict(Counter(r.get("rect_method") or "none" for r in records)),
        "region_counts": dict(Counter(r.get("region_pred") or "unknown" for r in records)),
        "plate_type_counts": dict(Counter(r.get("plate_type") or "未知" for r in records)),
        "format_valid": sum(1 for r in records if r.get("format_valid")),
        "quality_levels": dict(Counter(r.get("quality_level") or "unknown" for r in records)),
    }


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 2)


def timing_summary(records: list[dict], keys=("total_ms", "detection_ms", "perspective_ms",
                                              "enhancement_ms", "recognition_ms", "quality_ms", "wall_ms")) -> dict:
    out: dict = {"n": len(records)}
    for k in keys:
        vals = [float(r[k]) for r in records if r.get(k) is not None]
        if not vals:
            out[k] = None
            continue
        out[k] = {
            "n": len(vals), "mean": round(sum(vals) / len(vals), 2),
            "median": _pct(vals, 0.5), "p95": _pct(vals, 0.95), "max": round(max(vals), 2),
            "min": round(min(vals), 2),
            "std": round(math.sqrt(sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)), 2),
        }
    return out


# ══════════════════════════════════════════════════════════════
# 逐样本记录（pipeline result → 扁平记录）
# ══════════════════════════════════════════════════════════════
def build_record(row: dict, result: dict | None, *, wall_ms: float | None = None,
                 channel: str | None = None, enhancement_mode: str | None = None,
                 crop_mode: str | None = None, mode: str | None = None,
                 extra: dict | None = None) -> dict:
    """把一条 GT + pipeline 结果压成 per-sample 记录。result 为 None 表示调用异常。"""
    r = result or {}
    rect = r.get("rectification") or {}
    enh = r.get("enhancement") or {}
    q = r.get("quality") or {}
    pq = r.get("plate_quality") or {}
    dets = r.get("detections") or []
    pred_raw = r.get("plate_text") or ""
    pred = norm_text(pred_raw)
    gt = norm_text(row.get("plate_text_norm"))
    scope = row.get("label_scope")
    is_mt = scope == "mainland_truth"

    rec: dict = {
        "id": row["id"], "cat_code": row["cat_code"], "sub_name": row["sub_name"],
        "eval_split": row["eval_split"], "is_blind": row["eval_split"] == "blind",
        "label_scope": scope, "label_level": row.get("label_level"),
        "gt_caveat": row.get("gt_caveat"), "gt_norm": gt if (is_mt or scope in ("hk_macau_truth", "foreign_reference")) else "",
        "hint": hint_for(row), "expected_region": expected_region(row),
        "channel_order": channel, "enhancement_mode": enhancement_mode,
        "crop_mode": crop_mode, "mode": mode,
        "input_mode": r.get("input_mode"), "plate_crop": bool(r.get("plate_crop", False)),
        "source_mode": r.get("source_mode"),
        # 预测
        "pred_raw": pred_raw, "pred_norm": pred,
        "status": r.get("status", "error"), "confidence": _f(r.get("confidence")),
        "trust_score": _f(r.get("trust_score")),
        "region_pred": r.get("region", "unknown"),
        "region_supported": bool(r.get("region_supported", False)),
        "pending_extension": bool((not r.get("region_supported", False))
                                  and any("待扩展" in str(x) for x in (r.get("issues") or []))),
        "region_match": (int(r.get("region", "unknown") == expected_region(row))
                         if expected_region(row) is not None else None),
        "plate_type": r.get("plate_type"),
        "format_valid": bool(r.get("format_valid", False)),
        "needs_review": bool(r.get("needs_review", False)),
        # 检测
        "det_count": len(dets),
        "detection_confidence": _f(r.get("detection_confidence")),
        "detection_fallback": bool(r.get("detection_fallback", False)),
        "detection_fallback_conf": _f(r.get("detection_fallback_conf")),
        "pipeline_wall_ms": _f(r.get("wall_time_ms")),
        "bbox": r.get("bbox"),
        "rect_method": rect.get("method"),
        "rect_methods_tried": rect.get("methods_tried"),
        "rect_warnings": rect.get("warnings") or [],
        # 增强
        "enhancement_applied": bool(enh.get("applied", False)),
        "enhancement_methods": enh.get("methods") or [],
        "enh_fallback": bool(enh.get("fallback", False)),
        "enh_before_quality_score": _f((enh.get("before_quality") or {}).get("quality_score")),
        "enh_after_quality_score": _f((enh.get("after_quality") or {}).get("quality_score")),
        "enh_before_level": (enh.get("before_quality") or {}).get("level"),
        "enh_after_level": (enh.get("after_quality") or {}).get("level"),
        "enh_before_brightness": _f((enh.get("before_quality") or {}).get("brightness")),
        "enh_after_brightness": _f((enh.get("after_quality") or {}).get("brightness")),
        "enh_before_contrast": _f((enh.get("before_quality") or {}).get("contrast")),
        "enh_after_contrast": _f((enh.get("after_quality") or {}).get("contrast")),
        "enh_before_sharpness": _f((enh.get("before_quality") or {}).get("sharpness")),
        "enh_after_sharpness": _f((enh.get("after_quality") or {}).get("sharpness")),
        "enh_before_noise": _f((enh.get("before_quality") or {}).get("noise")),
        "enh_after_noise": _f((enh.get("after_quality") or {}).get("noise")),
        # 质量
        "quality_level": q.get("level"), "quality_score": _f(q.get("quality_score")),
        "brightness": _f(q.get("brightness")), "contrast": _f(q.get("contrast")),
        "sharpness": _f(q.get("sharpness")), "noise": _f(q.get("noise")),
        "plate_quality_level": pq.get("level"), "plate_quality_score": _f(pq.get("quality_score")),
        "plate_brightness": _f(pq.get("brightness")),
        # 耗时（ms）
        "detection_ms": _f(r.get("detection_time_ms")),
        "perspective_ms": _f(r.get("perspective_time_ms")),
        "enhancement_ms": _f(r.get("enhancement_time_ms")),
        "recognition_ms": _f(r.get("recognition_time_ms")),
        "quality_ms": _f(r.get("quality_time_ms")),
        "total_ms": _f(r.get("total_inference_time_ms")),
        "wall_ms": round(float(wall_ms), 2) if wall_ms is not None else None,
        "warnings": list(r.get("warnings") or []),
        "issues": list(r.get("issues") or []),
        "error": r.get("error"),
    }
    # 文本指标（仅大陆真值）
    if is_mt and gt:
        ed = edit_distance(pred, gt)
        pc = per_position(gt, pred)
        rec.update({
            "whole_match": int(pred == gt), "edit": ed, "gt_len": len(gt),
            "char_correct": len(gt) - ed, "pos_correct": sum(pc), "pos_total": len(gt),
        })
    else:
        rec.update({"whole_match": None, "edit": None, "gt_len": len(gt) if gt else None,
                    "char_correct": None, "pos_correct": None, "pos_total": None})
    # 港澳/外国参考一致（探索性）
    if scope in ("hk_macau_truth", "foreign_reference") and gt:
        ed = edit_distance(pred, gt)
        rec.update({"ref_match": int(pred == gt), "ref_edit": ed,
                    "ref_char_correct": len(gt) - ed, "ref_gt_len": len(gt)})
    else:
        rec.update({"ref_match": None, "ref_edit": None, "ref_char_correct": None, "ref_gt_len": None})
    if extra:
        rec.update(extra)
    return rec


def _f(v):
    if v is None:
        return None
    try:
        return round(float(v), 4)
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════
# 写盘
# ══════════════════════════════════════════════════════════════
def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, Path):
            return str(o)
        if hasattr(o, "item"):
            return o.item()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = []
        for r in rows:
            for k in r:
                if k not in columns:
                    columns.append(k)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in columns:
                v = r.get(k)
                if isinstance(v, (list, dict, tuple)):
                    v = json.dumps(v, ensure_ascii=False)
                elif isinstance(v, bool):
                    v = int(v)
                out[k] = v
            w.writerow(out)


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ══════════════════════════════════════════════════════════════
# 读图（中文路径安全）
# ══════════════════════════════════════════════════════════════
def read_image(row_or_path) -> "object":
    import cv2
    import numpy as np
    p = Path(row_or_path["rel_path"]) if isinstance(row_or_path, dict) else Path(row_or_path)
    if not p.is_absolute():
        p = DATASET_DIR / p
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败: {p}")
    return img


def image_size(rel_path: str) -> tuple[int, int]:
    import cv2
    p = Path(rel_path)
    if not p.is_absolute():
        p = DATASET_DIR / p
    img = cv2.imdecode(__import__("numpy").fromfile(str(p), dtype=__import__("numpy").uint8), cv2.IMREAD_COLOR)
    return (int(img.shape[1]), int(img.shape[0])) if img is not None else (0, 0)


# ══════════════════════════════════════════════════════════════
# 时间/环境信息
# ══════════════════════════════════════════════════════════════
def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def env_info() -> dict:
    import platform
    info = {
        "timestamp": now_str(), "platform": platform.platform(),
        "python": sys.version.split()[0], "processor": platform.processor(),
        "cpu_count": __import__("os").cpu_count(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
        info["torch_threads"] = torch.get_num_threads()
    except Exception as exc:
        info["torch_error"] = repr(exc)
    try:
        import cv2
        info["cv2"] = cv2.__version__
    except Exception:
        pass
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except Exception:
        pass
    return info


def cpu_model() -> str:
    """读取 CPU 型号（Windows 注册表；失败则退回环境变量）。"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        import os
        return os.environ.get("PROCESSOR_IDENTIFIER", "unknown")
